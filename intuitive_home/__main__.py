"""python -m intuitive_home --homes 10 --days 14 --out lake [--via-mqtt]"""
import argparse
import os
from datetime import date

from . import lake, simulate


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--homes", type=int, default=10)
    ap.add_argument("--days", type=int, default=14)
    ap.add_argument("--out", default="lake")
    ap.add_argument("--start", default="2026-06-01")
    ap.add_argument("--via-mqtt", action="store_true", help="route events through a real MQTT broker")
    a = ap.parse_args()
    start = date.fromisoformat(a.start)
    events = list(simulate.simulate(a.homes, start, a.days))
    bronze, silver, gold = (f"{a.out}/{x}" for x in ("bronze", "silver", "gold"))
    if a.via_mqtt:
        from . import mqtt
        broker = mqtt.Broker_(port=1883).start()
        col = mqtt.Collector(port=1883)
        sent = mqtt.publish(events)
        col.wait_for(sent)
        n = col.flush(bronze)
        col.close()
        broker.stop()
    else:
        n = lake.to_bronze(events, bronze)
    salt = os.environ.get("INTUITIVE_HOME_SALT", "demo-salt")  # synthetic data: demo salt is fine; real data needs a secret
    print("bronze rows:", n)
    print("silver:", lake.build_silver(bronze, silver, salt))
    print("gold rows:", lake.build_gold(silver, gold))


main()
