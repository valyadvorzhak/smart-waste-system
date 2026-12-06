"""MQTT bridge: sensor readings in, alerts and 'collected' commands out."""
import json
import os
from datetime import datetime

import paho.mqtt.client as mqtt

BROKER = os.getenv("MQTT_HOST", "127.0.0.1")
PORT = int(os.getenv("MQTT_PORT", 1883))
SENSOR_TOPIC = "waste/sensors/+"
ALERT_TOPIC = "waste/alerts"
COLLECTED_TOPIC = "waste/collected"

try:
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="core-service")
except AttributeError:  # paho-mqtt < 2.0
    client = mqtt.Client(client_id="core-service")

_on_reading = None


def _on_connect(c, userdata, flags, rc, *args):
    c.subscribe(SENSOR_TOPIC)
    print("✅ Core Service підключено до MQTT, підписка на", SENSOR_TOPIC)


def _on_message(c, userdata, msg):
    try:
        data = json.loads(msg.payload)
        if _on_reading:
            _on_reading(data["container_id"], float(data["fill_level"]),
                        datetime.fromisoformat(data["ts"]) if "ts" in data else datetime.utcnow())
    except Exception as e:  # never kill the network loop
        print("⚠️ Некоректне повідомлення датчика:", e)


def connect_mqtt(on_reading=None):
    global _on_reading
    _on_reading = on_reading
    client.on_connect = _on_connect
    client.on_message = _on_message
    try:
        client.connect(BROKER, PORT)
        client.loop_start()
    except Exception as e:
        print(f"❌ MQTT недоступний ({e}); сервіс працює без потоку датчиків")


def publish(topic, payload: dict):
    try:
        client.publish(topic, json.dumps(payload, ensure_ascii=False, default=str))
    except Exception as e:
        print("❌ Помилка MQTT:", e)


def send_alert(site_id: str, text: str, **extra):
    publish(ALERT_TOPIC, {"site_id": site_id, "message": text, **extra})
