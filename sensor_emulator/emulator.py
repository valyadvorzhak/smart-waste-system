"""Fill-level sensor emulator: runs the digital twin and publishes readings over MQTT.

Topic waste/sensors/<container_id>, payload {"container_id", "fill_level", "ts"}.
Listens to waste/collected to empty containers after a truck visit.
SPEED = simulated hours per real minute (default 60: one simulated hour per second).
"""
import json
import os
import random
import time
from datetime import datetime, timedelta

import paho.mqtt.client as mqtt

from twin import PROFILE, City, Container

HOST = os.getenv("MQTT_HOST", "127.0.0.1")
SPEED = float(os.getenv("SPEED", 60))
FAILURE = float(os.getenv("SENSOR_FAILURE", 0.05))
SITES_FILE = os.getenv("SITES_FILE", os.path.join(os.path.dirname(__file__), "..", "data", "sites.json"))


def load_city():
    data = json.load(open(SITES_FILE, encoding="utf-8"))
    rng = random.Random(7)
    cs = []
    for s in data["sites"]:
        for c in s["containers"]:
            k = Container(c["id"], s["id"], c["fraction"], s["lat"], s["lon"], c["volume_m3"],
                          c["rate_per_h"], c.get("initial_fill", 0.0))
            if rng.random() < FAILURE:
                k.sensor_ok, k.stuck_value = False, rng.uniform(0.1, 0.4)
            cs.append(k)
    return City(cs, rng=rng)


def main():
    city = load_city()
    by_id = city.by_id()
    try:
        cl = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="sensor-emulator")
    except AttributeError:
        cl = mqtt.Client(client_id="sensor-emulator")

    def on_message(c, u, msg):
        for cid in json.loads(msg.payload).get("containers", []):
            if cid in by_id:
                by_id[cid].x = 0.0

    cl.on_message = on_message
    while True:
        try:
            cl.connect(HOST, 1883)
            break
        except Exception as e:
            print("очікую MQTT брокер…", e)
            time.sleep(3)
    cl.subscribe("waste/collected")
    cl.loop_start()
    sim_t = datetime.utcnow().replace(minute=0, second=0, microsecond=0)
    print(f"🛰️ Емулятор: {len(city.containers)} датчиків, {SPEED} год моделі за хвилину")
    while True:
        city.step()
        sim_t += timedelta(hours=1)
        for c in city.containers:
            cl.publish(f"waste/sensors/{c.id}", json.dumps({
                "container_id": c.id, "fill_level": round(c.sensor(city.rng), 3), "ts": sim_t.isoformat()}))
        time.sleep(60.0 / SPEED)


if __name__ == "__main__":
    main()
