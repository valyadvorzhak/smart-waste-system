import paho.mqtt.client as mqtt
import json

BROKER = "127.0.0.1"  # Адреса брокера (якщо запускаємо локально)
PORT = 1883
TOPIC = "waste/alerts"

client = mqtt.Client()


def connect_mqtt():
    try:
        client.connect(BROKER, PORT)
        client.loop_start()  # ВАЖЛИВО! Запускаємо фоновий цикл для відправки
        print("✅ Core Service успішно підключено до MQTT Broker!")
    except Exception as e:
        print(f"❌ Помилка підключення до MQTT: {e}")


def send_alert(bin_id: int, trash_type: str):
    payload = {
        "bin_id": bin_id,
        "message": f"Увага! Бак {bin_id} поповнився ({trash_type}). Можливо, потрібне вивезення!"
    }

    msg_str = json.dumps(payload)

    # Відправляємо повідомлення
    result = client.publish(TOPIC, msg_str)

    # Виводимо в термінал FastAPI для контролю
    print(f"🚀 Спроба відправити в MQTT: {msg_str}")
    print(f"📊 Статус відправки (0 = успішно): {result.rc}")