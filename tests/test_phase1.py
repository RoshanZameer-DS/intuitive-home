import json
from datetime import date

import pandas as pd
import pytest

from intuitive_home import lake, simulate
from intuitive_home.ha_export import load_ha_export

START = date(2026, 6, 1)


def test_simulator_is_deterministic_and_realistic():
    a = simulate.simulate_home(3, START, 3)
    assert a == simulate.simulate_home(3, START, 3)
    assert a != simulate.simulate_home(4, START, 3)
    ents = {e["entity_id"] for e in a}
    assert {"person.resident", "sensor.indoor_temp", "sensor.energy_kw", "binary_sensor.motion_living"} <= ents
    temps = [e["value"] for e in a if e["entity_id"] == "sensor.indoor_temp"]
    assert 15 < min(temps) and max(temps) < 45


def test_silver_dedupes_drops_faults_and_hides_home_id(tmp_path):
    ev = simulate.simulate_home(0, START, 2)
    dup = ev[:50]  # at-least-once delivery
    bad = [{**ev[-1], "entity_id": "sensor.indoor_temp", "value": 999.0, "ts": "2026-06-01T00:00:01Z"}]
    lake.to_bronze(ev + dup + bad, tmp_path / "b")
    rep = lake.build_silver(tmp_path / "b", tmp_path / "s", "salt")
    assert rep["duplicates"] == 50 and rep["out_of_range"] == 1 and rep["silver"] == len(ev)
    df = lake.query("SELECT DISTINCT home_key FROM read_parquet('{s}/**/*.parquet')", s=tmp_path / "s")
    assert "home_00000" not in df.home_key.tolist() and len(df.home_key[0]) == 12


def test_gold_hourly_values_are_correct(tmp_path):
    rows = [
        {"ts": "2026-06-01T10:05:00Z", "home_id": "h", "entity_id": "person.resident", "domain": "person", "state": "home", "value": None, "source": "mqtt"},
        {"ts": "2026-06-01T10:10:00Z", "home_id": "h", "entity_id": "sensor.indoor_temp", "domain": "sensor", "state": None, "value": 22.0, "source": "mqtt"},
        {"ts": "2026-06-01T10:40:00Z", "home_id": "h", "entity_id": "sensor.indoor_temp", "domain": "sensor", "state": None, "value": 24.0, "source": "mqtt"},
        {"ts": "2026-06-01T10:40:00Z", "home_id": "h", "entity_id": "sensor.energy_kw", "domain": "sensor", "state": None, "value": 1.5, "source": "mqtt"},
        {"ts": "2026-06-01T11:10:00Z", "home_id": "h", "entity_id": "person.resident", "domain": "person", "state": "not_home", "value": None, "source": "mqtt"},
        {"ts": "2026-06-01T11:20:00Z", "home_id": "h", "entity_id": "sensor.indoor_temp", "domain": "sensor", "state": None, "value": 26.0, "source": "mqtt"},
    ]
    lake.to_bronze(rows, tmp_path / "b")
    lake.build_silver(tmp_path / "b", tmp_path / "s", "salt")
    assert lake.build_gold(tmp_path / "s", tmp_path / "g") == 2
    g = pd.read_parquet(tmp_path / "g" / "hourly_features.parquet").sort_values("hour").reset_index(drop=True)
    assert g.temp_mean[0] == 23.0 and g.kw_max[0] == 1.5
    # hour 10 starts before the first person event (10:05) so it is not_home by carry-forward; hour 11 is "home" from 10:05
    assert list(g.present) == [False, True]


def test_ha_export_loads_and_rejects_wrong_file(tmp_path):
    csv = tmp_path / "ha.csv"
    csv.write_text("entity_id,state,last_changed\nsensor.indoor_temp,23.5,2026-06-01T10:00:00+00:00\nlight.living,on,2026-06-01T10:01:00+00:00\nsensor.indoor_temp,bad-ts,not a date\n")
    assert load_ha_export(csv, "h1", tmp_path / "b") == 2
    df = lake.query("SELECT entity_id, state, value FROM read_parquet('{b}/**/*.parquet') ORDER BY entity_id", b=tmp_path / "b")
    assert df.value.tolist()[1] == 23.5 and df.state.tolist()[0] == "on"
    (tmp_path / "x.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        load_ha_export(tmp_path / "x.csv", "h1", tmp_path / "b")


def test_mqtt_roundtrip_through_real_broker(tmp_path):
    from intuitive_home import mqtt
    broker = mqtt.Broker_(port=18830).start()
    try:
        col = mqtt.Collector(port=18830)
        ev = simulate.simulate_home(1, START, 1)[:200]
        sent = mqtt.publish(ev, port=18830)
        assert col.wait_for(sent, 30)
        assert col.flush(tmp_path / "b") == len(ev)
        col.close()
    finally:
        broker.stop()
    assert lake.query("SELECT count(*) AS n FROM read_parquet('{b}/**/*.parquet')", b=tmp_path / "b").n[0] == len(ev)


def test_silver_rebuild_is_idempotent(tmp_path):
    lake.to_bronze(simulate.simulate_home(0, START, 2), tmp_path / "b")
    first = lake.build_silver(tmp_path / "b", tmp_path / "s", "salt")
    again = lake.build_silver(tmp_path / "b", tmp_path / "s", "salt")
    n = lake.query("SELECT count(*) AS n FROM read_parquet('{s}/**/*.parquet')", s=tmp_path / "s").n[0]
    assert first == again and n == first["silver"]
