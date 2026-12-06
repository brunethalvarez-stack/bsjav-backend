FROM python:3.11-slim

# Instalar FFmpeg y dependencias del sistema necesarias para yt-dlp y audio
RUN apt-get update && apt-get install -y \
    ffmpeg \
    git \
    curl \
    fonts-dejavu-core \
    fontconfig \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-descargar el modelo Whisper 'tiny' en la imagen para ahorrar RAM y tiempo en Render
RUN python -c "from faster_whisper import WhisperModel; WhisperModel('tiny', device='cpu', compute_type='int8')"

COPY main.py .

# Crear carpetas temporales para descargas y clips exportados
RUN mkdir -p /app/workdir /app/exports

EXPOSE 10000

CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "10000"]