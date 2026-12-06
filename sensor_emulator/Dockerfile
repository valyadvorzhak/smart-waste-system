FROM python:3.11-slim
WORKDIR /app

COPY sensor_emulator/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY sensor_emulator/ /app/
COPY data/ /data/
ENV SITES_FILE=/data/sites.json PYTHONUNBUFFERED=1
CMD ["python", "emulator.py"]
