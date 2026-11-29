# Imagem para Hugging Face Spaces (SDK Docker) ou qualquer servidor
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV PORT=7860 HOST=0.0.0.0
EXPOSE 7860
CMD ["sh", "-c", "gunicorn main:server --workers 2 --threads 4 --timeout 120 --bind 0.0.0.0:${PORT}"]
