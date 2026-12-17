# Imagen del agente (Python). Ollama y Qdrant van en sus propios contenedores: ver docker-compose.yml.
FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONIOENCODING=utf-8 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# El código, los datos procesados y los modelos entrenados. En docker-compose además se monta la carpeta del
# proyecto encima (/app), para que un cambio en src/config.py se aplique sin reconstruir la imagen.
COPY . .

CMD ["python", "-m", "src.agent.agente"]
