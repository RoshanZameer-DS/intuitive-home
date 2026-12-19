"""MQTT transport: publish device events, collect them into the bronze layer.

Topic: homes/<home_id>/<entity_id>. QoS 1 = at-least-once, so duplicates are possible and silver dedupes.
`Broker` is an in-process amqtt broker so the whole stack runs on a laptop with no install.
"""
import asyncio
import json
import threading
import time

import paho.mqtt.client as mqtt
from amqtt.broker import Broker

from .lake import to_bronze


class Broker_:
    def __init__(self, port=1883):
        self.port, self._loop, self._ready = port, None, threading.Event()

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()
        if not self._ready.wait(15):
            raise RuntimeError("MQTT broker did not start")
        return self

    def _run(self):
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        cfg = {"listeners": {"default": {"type": "tcp", "bind": f"127.0.0.1:{self.port}"}},
               "sys_interval": 0,
               "plugins": {"amqtt.plugins.authentication.AnonymousAuthPlugin": {"allow_anonymous": True}}}
        self._broker = Broker(cfg, loop=self._loop)
        self._loop.run_until_complete(self._broker.start())
        self._ready.set()
        self._loop.run_forever()

    def stop(self):
        fut = asyncio.run_coroutine_threadsafe(self._broker.shutdown(), self._loop)
        fut.result(10)
        self._loop.call_soon_threadsafe(self._loop.stop)


def _client(port):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    c.connect("127.0.0.1", port)
    return c


class Collector:
    """Subscribes to homes/# and buffers events; flush() writes them to bronze."""

    def __init__(self, port=1883):
        self.buf, self.lock = [], threading.Lock()
        self.client = _client(port)
        self.client.on_message = self._on_message
        self.client.subscribe("homes/#", qos=1)
        self.client.loop_start()

    def _on_message(self, _c, _u, msg):
        try:
            ev = json.loads(msg.payload)
        except ValueError:  # malformed payload from a device: skip, never crash the ingester
            return
        with self.lock:
            self.buf.append(ev)

    def wait_for(self, n, timeout=60):
        end = time.time() + timeout
        while time.time() < end:
            with self.lock:
                if len(self.buf) >= n:
                    return True
            time.sleep(0.05)
        return False

    def flush(self, bronze_dir):
        with self.lock:
            batch, self.buf = self.buf, []
        return to_bronze(batch, bronze_dir)

    def close(self):
        self.client.loop_stop()
        self.client.disconnect()


def publish(events, port=1883):
    """Publish events as device messages. Returns count sent."""
    c = _client(port)
    c.loop_start()
    n = 0
    for ev in events:
        info = c.publish(f"homes/{ev['home_id']}/{ev['entity_id']}", json.dumps(ev), qos=1)
        n += 1
    info.wait_for_publish(30)
    c.loop_stop()
    c.disconnect()
    return n
