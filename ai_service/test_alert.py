import paho.mqtt.client as mqtt
import json

# Підключаємось до того ж самого публічного брокера
broker = "broker.emqx.io"
port = 1883
topic = "waste/alerts"

# Створюємо повідомлення (начебто штучний інтелект побачив, що бак повний)
alert_data = {
    "bin_id": "Смітник_Біля_Входу",
    "status": "full",
    "fill_level": 95,
    "message": "Увага! Бак заповнений на 95%!"
}

# Підключаємось і відправляємо
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
client.connect(broker, port)

# Перетворюємо наші дані в текст (JSON) і публікуємо
client.publish(topic, json.dumps(alert_data))
print(f"Відправлено тестове повідомлення для {alert_data['bin_id']}!")

client.disconnect()