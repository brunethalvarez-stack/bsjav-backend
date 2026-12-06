import os
import json
import uuid
import shutil
import gc
import subprocess
import requests
from typing import Optional, List
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from faster_whisper import WhisperModel
from google import genai
from google.genai import types

app = FastAPI(title="BSJAV AI PRO Engine (AutoClip Core)")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _resolve_writable_dir(env_name: str, default: str, fallback_name: str) -> str:
    """Lee la carpeta de una variable de entorno; si el default no se puede
    crear (sin permisos), usa como respaldo <directorio de main.py>/<fallback>."""
    path = os.environ.get(env_name) or default
    try:
        os.makedirs(path, exist_ok=True)
    except OSError:
        path = os.path.join(BASE_DIR, fallback_name)
        os.makedirs(path, exist_ok=True)
    return path


WORKDIR = _resolve_writable_dir("BSJAV_WORKDIR", "/app/workdir", "workdir")
EXPORTS_DIR = _resolve_writable_dir("BSJAV_EXPORTS_DIR", "/app/exports", "exports")

app.mount("/exports", StaticFiles(directory=EXPORTS_DIR), name="exports")

# Whisper perezoso: el modelo (~400-500 MB en RAM) solo se instancia la
# primera vez que se necesita (camino de respaldo sin subtítulos). Al importar
# el módulo NO se carga nada, para no agotar la RAM de Render Free.
_whisper_model = None


def get_whisper_model():
    """Devuelve el modelo Whisper tiny, instanciándolo solo la primera vez."""
    global _whisper_model
    if _whisper_model is None:
        _whisper_model = WhisperModel("tiny", device="cpu", compute_type="int8")
    return _whisper_model


def unload_whisper_model():
    """Libera el modelo Whisper de la memoria antes de renderizar con FFmpeg.

    En Render Free (512 MB) el modelo cargado + FFmpeg a 1080p superan la
    memoria y el contenedor muere (502). Sin el modelo cargado, el render cabe.
    La próxima transcripción lo vuelve a cargar (tarda unos segundos).
    """
    global _whisper_model
    if _whisper_model is not None:
        _whisper_model = None
        gc.collect()


def resolve_key(env_name: str, req_value: str) -> str:
    """Variable de entorno PRIMERO, valor del pedido como respaldo."""
    env_value = os.environ.get(env_name)
    if env_value:
        return env_value
    return req_value or ""


GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash")

# Almacén en memoria del estado de los trabajos
JOBS = {}


class RadarRequest(BaseModel):
    channel_input: str
    youtube_api_key: str = ""
    max_results: int = 8


class UrlProcessRequest(BaseModel):
    video_url: str
    gemini_api_key: str = ""
    folder_name: str = "General"
    clip_count: int = 3


class RenderClipRequest(BaseModel):
    job_id: str
    clip_index: int
    start_time: float
    end_time: float
    viral_title: str
    caption_color: str = "&H0000FFFF"  # Amarillo en formato BGR ASS
    burn_captions: bool = True


def format_ass_time(seconds: float) -> str:
    hrs = int(seconds // 3600)
    mins = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    cs = int((seconds - int(seconds)) * 100)
    return f"{hrs}:{mins:02d}:{secs:02d}.{cs:02d}"


def generate_karaoke_ass(words: list, start_offset: float, end_offset: float, ass_path: str, highlight_color: str):
    """Genera un archivo de subtítulos .ASS con efecto resaltado palabra por palabra."""
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,68,&H00FFFFFF,{highlight_color},&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,4,2,2,60,60,340,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    clip_words = [
        w for w in words
        if w["end"] >= start_offset and w["start"] <= end_offset
    ]

    lines = []
    chunk_size = 3  # 3 palabras por línea: con 4, las líneas largas se cortan en el borde a 720p.
    for i in range(0, len(clip_words), chunk_size):
        chunk = clip_words[i:i + chunk_size]
        if not chunk:
            continue
        chunk_start = max(0.0, chunk[0]["start"] - start_offset)
        chunk_end = max(chunk_start + 0.2, chunk[-1]["end"] - start_offset)

        karaoke_text = ""
        for w in chunk:
            dur_cs = max(10, int((w["end"] - w["start"]) * 100))
            clean_word = w["word"].strip().upper()
            karaoke_text += f"{{\\k{dur_cs}}}{clean_word} "

        lines.append(
            f"Dialogue: 0,{format_ass_time(chunk_start)},{format_ass_time(chunk_end)},Default,,0,0,0,,{karaoke_text.strip()}"
        )

    with open(ass_path, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(lines))


def _srt_time_to_seconds(ts: str) -> float:
    """Convierte un tiempo SRT 'HH:MM:SS,mmm' a segundos (float)."""
    try:
        hms, ms = ts.strip().split(",")
        h, m, s = hms.split(":")
        return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0
    except (ValueError, AttributeError):
        return 0.0


def parse_srt(path: str) -> list:
    """Lee un archivo .srt y devuelve segmentos [{"start", "end", "text"}]."""
    segments = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        content = f.read()
    for block in content.strip().split("\n\n"):
        lines = [ln.strip() for ln in block.strip().splitlines() if ln.strip()]
        if len(lines) < 2:
            continue
        # La línea de tiempo es la segunda (tras el índice) o la primera si
        # el bloque no trae índice numérico.
        time_line = lines[1] if "-->" in lines[1] else (lines[0] if "-->" in lines[0] else None)
        if not time_line:
            continue
        start_s, end_s = time_line.split("-->")
        text_lines = lines[2:] if "-->" in lines[1] else lines[1:]
        text = " ".join(text_lines).strip()
        if not text:
            continue
        segments.append({
            "start": round(_srt_time_to_seconds(start_s), 2),
            "end": round(_srt_time_to_seconds(end_s), 2),
            "text": text,
        })
    return segments


def download_subtitles(video_url: str, job_dir: str) -> Optional[str]:
    """Descarga subtítulos (es, automáticos incluidos) con yt-dlp SIN bajar el
    video. Devuelve la ruta del primer .srt encontrado en job_dir, o None."""
    try:
        cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-subs",
            "--write-auto-subs",
            "--sub-lang", "es",
            "--convert-subs", "srt",
            "-o", os.path.join(job_dir, "subs.%(ext)s"),
            video_url,
        ]
        subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        for f in sorted(os.listdir(job_dir)):
            if f.lower().endswith(".srt"):
                return os.path.join(job_dir, f)
    except Exception:
        pass
    return None


def get_video_duration_ffprobe(video_path: str) -> float:
    """Duración del video en segundos vía ffprobe; 0.0 si no se puede leer."""
    try:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", video_path],
            check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )
        return float(out.stdout.decode("utf-8", errors="ignore").strip() or 0)
    except Exception:
        return 0.0


def analyze_with_gemini(transcript_segments: list, gemini_api_key: str, clip_count: int) -> list:
    """Usa Gemini 2.5 Flash para detectar los momentos más virales estilo AutoClip."""
    client = genai.Client(api_key=gemini_api_key)

    formatted_transcript = "\n".join(
        [f"[{seg['start']:.1f}s - {seg['end']:.1f}s]: {seg['text']}" for seg in transcript_segments]
    )

    prompt = f"""
Eres un editor experto en retención viral para TikTok, Reels y YouTube Shorts.
Analiza la siguiente transcripción con marcas de tiempo y extrae los {clip_count} mejores fragmentos con mayor potencial viral (ganchos fuertes, polémica, humor, aprendizaje clave o emoción).
Cada clip debe durar entre 15 y 58 segundos.

TRANSCRIPCIÓN:
{formatted_transcript[:28000]}

Devuelve ÚNICAMENTE un JSON válido con esta estructura exacta (sin markdown ni texto extra):
[
  {{
    "title": "Título corto y gancho viral",
    "start": 12.5,
    "end": 45.0,
    "score": 94,
    "reason": "Explicación breve de por qué este momento retiene audiencia",
    "hook": "Frase gancho sugerida para portada"
  }}
]
"""
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.4,
        ),
    )

    try:
        clips = json.loads(response.text)
        return clips
    except Exception:
        return []


def analyze_and_finish(job_id: str, segments: list, all_words: list, duration: float,
                        gemini_api_key: str, folder_name: str, clip_count: int):
    """Análisis con Gemini + fallback + cierre del job. Compartido por el
    camino SRT (sin Whisper) y el camino Whisper (respaldo)."""
    JOBS[job_id]["status"] = "analyzing"
    JOBS[job_id]["progress"] = 70
    JOBS[job_id]["message"] = "Gemini IA evaluando Viral Score (0-100) y ganchos..."

    clips = analyze_with_gemini(segments, gemini_api_key, clip_count)

    # Fallback por si el video no tiene voz clara
    if not clips:
        dur = min(duration, 30.0) if duration else 25.0
        clips = [{
            "title": "Momento Destacado #1",
            "start": 0.0,
            "end": round(dur, 1),
            "score": 82,
            "reason": "Fragmento inicial con alta energía visual.",
            "hook": "Mira esto hasta el final"
        }]

    JOBS[job_id]["status"] = "completed"
    JOBS[job_id]["progress"] = 100
    JOBS[job_id]["message"] = "Extracción completada"
    JOBS[job_id]["duration"] = round(duration, 2) if duration else 60.0
    JOBS[job_id]["words"] = all_words
    JOBS[job_id]["clips"] = clips
    JOBS[job_id]["folder"] = folder_name


def srt_segments_to_words(segments: list) -> list:
    """Aproxima el tiempo por palabra en segmentos SRT: divide cada segmento
    en palabras y reparte su duración uniformemente entre ellas.
    NOTA: el tiempo por palabra es aproximado (el SRT no trae marcas por
    palabra); sirve para el karaoke, pero no es tan preciso como Whisper."""
    all_words = []
    for seg in segments:
        words = seg["text"].split()
        if not words:
            continue
        seg_dur = max(0.0, seg["end"] - seg["start"])
        word_dur = seg_dur / len(words) if words else 0.0
        for i, w in enumerate(words):
            w_start = seg["start"] + i * word_dur
            all_words.append({
                "start": round(w_start, 2),
                "end": round(w_start + word_dur, 2),
                "word": w,
            })
    return all_words


def run_autoclip_pipeline(job_id: str, video_path: str, gemini_api_key: str, folder_name: str, clip_count: int):
    """Camino de respaldo con faster-whisper (solo cuando NO hay subtítulos)."""
    try:
        JOBS[job_id]["status"] = "transcribing"
        JOBS[job_id]["progress"] = 35
        JOBS[job_id]["message"] = "Transcribiendo audio y marcas por palabra con Whisper..."

        segments_gen, info = get_whisper_model().transcribe(video_path, word_timestamps=True)
        segments = []
        all_words = []

        for seg in segments_gen:
            segments.append({
                "start": round(seg.start, 2),
                "end": round(seg.end, 2),
                "text": seg.text.strip()
            })
            if seg.words:
                for w in seg.words:
                    all_words.append({
                        "start": round(w.start, 2),
                        "end": round(w.end, 2),
                        "word": w.word
                    })

        analyze_and_finish(
            job_id, segments, all_words,
            info.duration if info.duration else 0.0,
            gemini_api_key, folder_name, clip_count,
        )

    except Exception as e:
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["message"] = f"Error en procesamiento: {str(e)}"


def run_srt_pipeline(job_id: str, video_path: str, segments: list, gemini_api_key: str,
                     folder_name: str, clip_count: int):
    """Camino principal: subtítulos SRT descargados, SIN Whisper (ahorra RAM)."""
    try:
        JOBS[job_id]["status"] = "transcribing"
        JOBS[job_id]["progress"] = 35
        JOBS[job_id]["message"] = "Usando subtítulos del video (sin transcripción)..."

        all_words = srt_segments_to_words(segments)
        # La duración sale del último segmento o de ffprobe, no de Whisper.
        duration = segments[-1]["end"] if segments else 0.0
        if not duration:
            duration = get_video_duration_ffprobe(video_path)

        analyze_and_finish(
            job_id, segments, all_words, duration,
            gemini_api_key, folder_name, clip_count,
        )

    except Exception as e:
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["message"] = f"Error en procesamiento: {str(e)}"


def download_and_process_task(job_id: str, video_url: str, gemini_api_key: str, folder_name: str, clip_count: int):
    job_dir = os.path.join(WORKDIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    output_template = os.path.join(job_dir, "source.%(ext)s")

    try:
        JOBS[job_id]["status"] = "downloading"
        JOBS[job_id]["progress"] = 15
        JOBS[job_id]["message"] = "Descargando video multi-red con yt-dlp..."

        cmd = [
            "yt-dlp",
            "-f", "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best",
            "--merge-output-format", "mp4",
            "--no-playlist",
            "-o", output_template,
            video_url
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

        downloaded_files = [f for f in os.listdir(job_dir) if f.startswith("source.")]
        if not downloaded_files:
            raise RuntimeError("yt-dlp no pudo obtener el archivo de video.")

        video_path = os.path.join(job_dir, downloaded_files[0])
        JOBS[job_id]["video_path"] = video_path

        # Subtítulos primero: si el video trae subtítulos en español, se
        # procesa SIN Whisper (ahorra ~400-500 MB de RAM). Solo si no hay
        # subtítulos se usa el camino de respaldo con faster-whisper.
        srt_path = download_subtitles(video_url, job_dir)
        if srt_path:
            segments = parse_srt(srt_path)
        else:
            segments = []
        if segments:
            run_srt_pipeline(job_id, video_path, segments, gemini_api_key, folder_name, clip_count)
        else:
            run_autoclip_pipeline(job_id, video_path, gemini_api_key, folder_name, clip_count)

    except subprocess.CalledProcessError as e:
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["message"] = f"Error descargando enlace (verifica que sea público): {e.stderr.decode('utf-8', errors='ignore')[:200]}"
    except Exception as e:
        JOBS[job_id]["status"] = "error"
        JOBS[job_id]["message"] = str(e)


@app.get("/")
def health_check():
    return {"status": "online", "engine": "BSJAV AI PRO / AutoClip Core"}


@app.post("/api/radar")
def scan_youtube_channel(req: RadarRequest):
    """Resuelve CUALQUIER canal (@handle, URL o ID) de YouTube y calcula su potencial viral."""
    query = req.channel_input.strip()
    api_key = resolve_key("YOUTUBE_API_KEY", req.youtube_api_key).strip()

    if not api_key:
        raise HTTPException(status_code=400, detail="Falta YouTube Data API v3 Key (variable YOUTUBE_API_KEY o campo youtube_api_key)")

    # Extraer @handle o término de búsqueda desde URLs completas
    if "youtube.com/" in query:
        parts = query.rstrip("/").split("/")
        query = parts[-1]

    channel_id = None
    channel_title = query
    channel_thumb = ""

    # 1. Intentar buscar por @handle exacto
    if query.startswith("@"):
        resp = requests.get(
            "https://www.googleapis.com/youtube/v3/channels",
            params={"part": "snippet,statistics,contentDetails", "forHandle": query, "key": api_key}
        ).json()
        if resp.get("items"):
            item = resp["items"][0]
            channel_id = item["id"]
            channel_title = item["snippet"]["title"]
            channel_thumb = item["snippet"]["thumbnails"]["default"]["url"]

    # 2. Si no se halló por handle, buscar canal general
    if not channel_id:
        search_resp = requests.get(
            "https://www.googleapis.com/youtube/v3/search",
            params={"part": "snippet", "q": query, "type": "channel", "maxResults": 1, "key": api_key}
        ).json()
        if not search_resp.get("items"):
            raise HTTPException(status_code=404, detail=f"No se encontró el canal: {req.channel_input}")
        item = search_resp["items"][0]
        channel_id = item["snippet"]["channelId"]
        channel_title = item["snippet"]["title"]
        channel_thumb = item["snippet"]["thumbnails"]["default"]["url"]

    # 3. Obtener los videos más recientes del canal
    videos_search = requests.get(
        "https://www.googleapis.com/youtube/v3/search",
        params={
            "part": "snippet",
            "channelId": channel_id,
            "order": "date",
            "type": "video",
            "maxResults": req.max_results,
            "key": api_key
        }
    ).json()

    video_ids = [v["id"]["videoId"] for v in videos_search.get("items", [])]
    if not video_ids:
        return {"channel": {"id": channel_id, "title": channel_title, "thumb": channel_thumb}, "videos": []}

    # 4. Obtener estadísticas reales (vistas, likes, comentarios) para calcular Viral Score
    stats_resp = requests.get(
        "https://www.googleapis.com/youtube/v3/videos",
        params={"part": "snippet,statistics,contentDetails", "id": ",".join(video_ids), "key": api_key}
    ).json()

    results = []
    for v in stats_resp.get("items", []):
        stats = v.get("statistics", {})
        views = int(stats.get("viewCount", 0))
        likes = int(stats.get("likeCount", 0))
        comments = int(stats.get("commentCount", 0))

        # Fórmula de engagement y velocidad viral (0 - 99)
        engagement_ratio = ((likes + comments * 3) / max(views, 1)) * 100
        base_score = min(99, int(55 + (engagement_ratio * 6) + (min(views, 500000) / 25000)))

        results.append({
            "video_id": v["id"],
            "url": f"https://www.youtube.com/watch?v={v['id']}",
            "title": v["snippet"]["title"],
            "thumbnail": v["snippet"]["thumbnails"]["high"]["url"],
            "published_at": v["snippet"]["publishedAt"][:10],
            "views": views,
            "likes": likes,
            "viral_score": base_score
        })

    results.sort(key=lambda x: x["viral_score"], reverse=True)
    return {
        "channel": {"id": channel_id, "title": channel_title, "thumb": channel_thumb},
        "videos": results
    }


@app.post("/api/process-url")
def process_video_url(req: UrlProcessRequest, background_tasks: BackgroundTasks):
    gemini_api_key = resolve_key("GEMINI_API_KEY", req.gemini_api_key).strip()
    if not gemini_api_key:
        raise HTTPException(status_code=400, detail="Falta la clave de Gemini (variable GEMINI_API_KEY o campo gemini_api_key)")

    job_id = str(uuid.uuid4())[:8]
    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 5,
        "message": "Iniciando motor AutoClip...",
        "source": req.video_url,
        "clips": []
    }
    background_tasks.add_task(
        download_and_process_task,
        job_id,
        req.video_url,
        gemini_api_key,
        req.folder_name,
        req.clip_count
    )
    return {"job_id": job_id}


@app.post("/api/process-upload")
async def process_uploaded_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    gemini_api_key: str = Form(""),
    folder_name: str = Form("Subidas Locales"),
    clip_count: int = Form(3)
):
    gemini_api_key = resolve_key("GEMINI_API_KEY", gemini_api_key).strip()
    if not gemini_api_key:
        raise HTTPException(status_code=400, detail="Falta la clave de Gemini (variable GEMINI_API_KEY o campo gemini_api_key)")

    job_id = str(uuid.uuid4())[:8]
    job_dir = os.path.join(WORKDIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    video_path = os.path.join(job_dir, "source.mp4")

    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 15,
        "message": "Video recibido. Preparando transcripción...",
        "source": file.filename,
        "video_path": video_path,
        "clips": []
    }

    background_tasks.add_task(
        run_autoclip_pipeline,
        job_id,
        video_path,
        gemini_api_key,
        folder_name,
        clip_count
    )
    return {"job_id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job_status(job_id: str):
    if job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado")
    data = JOBS[job_id].copy()
    data.pop("words", None)  # No enviar miles de palabras en cada polling
    return data


@app.post("/api/render-clip")
def render_vertical_clip(req: RenderClipRequest):
    """Recorta, convierte a 9:16 HD 720x1280 con fondo desenfocado y quema subtítulos karaoke.

    720p a propósito: el export a 1080p con blur supera los 512 MB del plan
    gratis de Render y tumba el servidor (OOM verificado dos veces en Events).
    720p sigue siendo HD y cabe en memoria.
    """
    if req.job_id not in JOBS:
        raise HTTPException(status_code=404, detail="Sesión de video expirada o no encontrada")

    job = JOBS[req.job_id]
    video_path = job.get("video_path")
    if not video_path or not os.path.exists(video_path):
        raise HTTPException(status_code=400, detail="Archivo fuente no disponible")

    # Liberar Whisper antes de FFmpeg: si no, el render a 1080p se queda sin
    # memoria en el plan gratis y tumba el servidor (502).
    unload_whisper_model()

    duration = max(1.0, req.end_time - req.start_time)
    out_filename = f"BSJAV_{req.job_id}_clip{req.clip_index}_{uuid.uuid4().hex[:4]}.mp4"
    out_path = os.path.join(EXPORTS_DIR, out_filename)
    ass_path = os.path.join(WORKDIR, req.job_id, f"subs_{req.clip_index}.ass")

    # Filtro 9:16: fondo con zoom + desenfoque suave y video principal centrado.
    # 720p (no 1080p) y SIN boxblur: el blur se come la RAM y tumbó el
    # servidor dos veces (OOM verificado). El desenfoque se logra bajando el
    # fondo a 180x320 y volviéndolo a subir: se ve borroso y usa poca memoria.
    vf_chain = (
        "[0:v]scale=720:1280:force_original_aspect_ratio=increase,crop=720:1280,scale=180:320,scale=720:1280[bg];"
        "[0:v]scale=720:-2:force_original_aspect_ratio=decrease[fg];"
        "[bg][fg]overlay=(W-w)/2:(H-h)/2"
    )

    if req.burn_captions and job.get("words"):
        generate_karaoke_ass(job["words"], req.start_time, req.end_time, ass_path, req.caption_color)
        escaped_ass = ass_path.replace("\\", "/").replace(":", "\\:")
        vf_chain += f",ass='{escaped_ass}'"

    cmd = [
        "ffmpeg", "-y",
        "-threads", "1",
        "-ss", str(req.start_time),
        "-t", str(duration),
        "-i", video_path,
        "-filter_complex", vf_chain,
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-c:a", "aac",
        "-b:a", "128k",
        out_path
    ]

    try:
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"Error FFmpeg: {e.stderr.decode('utf-8', errors='ignore')[-300:]}")

    return {
        "download_url": f"/exports/{out_filename}",
        "filename": out_filename
    }