import json
import os
import shutil
import requests
import random
import paho.mqtt.publish as publish
from fastapi import FastAPI, UploadFile, File, HTTPException
from ultralytics import YOLO
import cv2
import uvicorn

app = FastAPI(title="Smart Waste AI API")

MODEL_PATH = "models/best.pt"
CORE_SERVICE_URL = "http://127.0.0.1:8000/log-trash/"

# ВАЖЛИВО: Оскільки ми запускаємо локально, стукаємо на localhost
MQTT_BROKER = "127.0.0.1"
MQTT_TOPIC = "waste/alerts"

if os.path.exists(MODEL_PATH):
    model = YOLO(MODEL_PATH, task='detect')
    print(f"✅ Модель {MODEL_PATH} успішно завантажена")
else:
    print(f"❌ Помилка: Файл {MODEL_PATH} не знайдено!")

BIN_MAPPING = {"plastic": 1, "paper": 2, "glass": 3, "metal": 4}

# Глобальний словник для симуляції наповненості баків (від 0 до 100%)
bin_fill_levels = {1: 0, 2: 0, 3: 0, 4: 0, 99: 0}


@app.get("/")
async def root():
    return {"message": "Система розпізнавання сміття працює!"}


# --- Ендпоінт для ФОТО ---
@app.post("/detect-photo")
async def detect_trash_in_photo(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
        raise HTTPException(status_code=400, detail="Дозволені лише зображення")

    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    results = model(temp_path, conf=0.15)
    detected_items = []
    unique_types = set()

    for r in results:
        for box in r.boxes:
            class_id = int(box.cls[0])
            label = model.names[class_id]
            conf = float(box.conf[0])
            detected_items.append({"class": label, "confidence": round(conf, 2)})
            unique_types.add(label)

    os.remove(temp_path)
    process_pipeline(unique_types)  # Запускаємо наш пайплайн!

    return {"filename": file.filename, "detected_items": detected_items}


# --- Ендпоінт для ВІДЕО ---
@app.post("/detect-video")
async def detect_trash_in_video(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(('.mp4', '.avi', '.mov')):
        raise HTTPException(status_code=400, detail="Дозволені лише відеофайли")

    temp_path = f"temp_{file.filename}"
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    cap = cv2.VideoCapture(temp_path)
    all_detected_classes = set()
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_count += 1
        if frame_count % 10 != 0:
            continue

        results = model(frame, conf=0.15, verbose=False)
        for r in results:
            for box in r.boxes:
                class_id = int(box.cls[0])
                all_detected_classes.add(model.names[class_id])

    cap.release()
    os.remove(temp_path)

    # Запускаємо наш пайплайн!
    telegram_alerts = process_pipeline(all_detected_classes)

    return {
        "filename": file.filename,
        "unique_trash_found": list(all_detected_classes),
        "telegram_alerts_sent": telegram_alerts
    }


# --- ФУНКЦІЯ ПАЙПЛАЙНУ (Об'єднує всі сервіси) ---
def process_pipeline(detected_classes):
    alerts_sent = []
    for trash_type in detected_classes:
        bin_id = BIN_MAPPING.get(trash_type, 99)

        # 1. Відправляємо в Core Service (базу даних)
        try:
            requests.post(CORE_SERVICE_URL, json={"bin_id": bin_id, "trash_type": trash_type, "confidence": 0.9})
        except Exception as e:
            print(f"❌ Core Service недоступний: {e}")

        # 2. Додаємо +40% до кошика
        bin_fill_levels[bin_id] += 40
        print(f"🗑️ Бак #{bin_id} ({trash_type}) наповнено на {bin_fill_levels[bin_id]}%")

        # 3. Якщо бак повний (100% або більше) - діємо!
        if bin_fill_levels[bin_id] >= 100:
            # Створюємо базовий текст для Телеграму
            alert_text = f"🚨 Бак #{bin_id} ({trash_type}) ПЕРЕПОВНЕНИЙ ({bin_fill_levels[bin_id]}%)!\n"

            # --- НОВЕ: Звертаємося до Логістики за маршрутом ---
            try:
                log_response = requests.post("http://127.0.0.1:8003/generate-route", json={"full_bins": [bin_id]})
                if log_response.status_code == 200:
                    route_data = log_response.json()
                    alert_text += f"\n🚚 ПРИЗНАЧЕНО: {route_data['assigned_truck']}"
                    alert_text += f"\n⏱️ Час у дорозі: ~{route_data['estimated_time_minutes']} хв"
                    alert_text += f"\n🗺️ МАРШРУТ: {' ➡️ '.join(route_data['route_steps'])}"
            except Exception as e:
                print(f"⚠️ Логістика недоступна: {e}")
            # -----------------------------------------------------

            # Відправляємо фінальне повідомлення в Telegram (через MQTT)
            message = {
                "bin_id": bin_id,
                "message": alert_text,
                "fill_level": bin_fill_levels[bin_id]
            }
            try:
                publish.single(MQTT_TOPIC, json.dumps(message), hostname=MQTT_BROKER)
                alerts_sent.append(alert_text)
                print(f"📲 Telegram-сигнал з маршрутом відправлено!")
                # Обнуляємо кошик
                bin_fill_levels[bin_id] = 0
            except Exception as e:
                print(f"❌ Помилка MQTT: {e}")

    return alerts_sent


# --- Ендпоінт для імітації ДАТЧИКА НАПОВНЕНОСТІ ---
@app.post("/simulate-sensor")
async def simulate_bin_sensor(bin_id: int = 1):
    fullness_level = random.randint(80, 100)
    message = {
        "bin_id": bin_id,
        "message": f"Датчик: Критичний рівень у баку #{bin_id}!",
        "fill_level": fullness_level
    }
    try:
        publish.single(MQTT_TOPIC, json.dumps(message), hostname=MQTT_BROKER)
        return {"message": "Сигнал успішно відправлено в Telegram", "data": message}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Помилка відправки: {str(e)}")


if __name__ == "__main__":
    print("🚀 Запускаємо AI Service на порту 8002...")
    uvicorn.run("main:app", host="127.0.0.1", port=8002, reload=True)