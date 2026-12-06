FROM python:3.11-slim
WORKDIR /app
COPY core_service/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY core_service/ /app/
COPY data/ /data/
ENV SITES_FILE=/data/sites.json PYTHONUNBUFFERED=1
COPY frontend/ /frontend/
ENV FRONTEND_DIR=/frontend
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
