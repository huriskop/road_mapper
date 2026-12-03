"""Capture log persistence, disk budget cleanup, GPS RMC fix, and JPEG frame splitting."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.capture import CaptureStore  # noqa: E402
from app.sensors import Camera, Gps   # noqa: E402


def test_capture_store_persists_and_marks_interrupted(tmp_path):
    store = CaptureStore(tmp_path, keep=10)
    a = store.add(b"img1", "down", -0.6, {"lat": 37.4, "lng": 126.7, "fix": True, "speed_kmh": 30.0}, "2026-12-03T00:00:00Z")
    b = store.add(b"img2", "up", 0.7, {"fix": False}, "2026-12-03T00:00:05Z")
    store.update(a["id"], analysis={"status": "done", "verdict": "pothole"})
    store.update(b["id"], analysis={"status": "running"})

    reloaded = CaptureStore(tmp_path, keep=10)
    items = reloaded.all()
    assert [i["id"] for i in items] == [1, 2]
    assert items[0]["analysis"]["status"] == "done"
    assert items[1]["analysis"]["status"] == "skipped"

    c = reloaded.add(b"img3", "manual", None, {"fix": False}, "2026-12-03T00:00:10Z")
    assert c["id"] == 3 and c["seq"] > items[1]["seq"]


def test_capture_store_enforces_disk_budget_avi_first(tmp_path):
    avi1 = tmp_path / "20261203-000001_down.avi"
    jpg1 = tmp_path / "20261203-000001_down.jpg"
    avi1.write_bytes(b"v" * 200)
    jpg1.write_bytes(b"j" * 80)
    os.utime(avi1, (1000, 1000))
    os.utime(jpg1, (1001, 1001))

    store = CaptureStore(tmp_path, keep=10, max_bytes=150)
    store.add(b"k" * 50, "down", -0.5, {"fix": False}, "2026-12-03T00:00:02Z")

    assert not avi1.exists()
    assert jpg1.exists()
    total = sum(p.stat().st_size for p in tmp_path.iterdir() if p.suffix in (".avi", ".jpg"))
    assert total <= 150


def test_gps_rmc_updates_fix_state():
    gps = Gps.__new__(Gps)
    import threading
    gps.lock = threading.Lock()
    gps.sentences = 0
    gps.d = {"fix": False, "quality": 0, "sats": None, "hdop": None, "lat": None, "lng": None,
             "alt": None, "speed_kmh": None, "course": None, "utc": None, "in_view": None}

    gps._parse("$GPRMC,123519,A,3727.378,N,12642.312,E,022.4,084.4,230394,003.1,W*6A")
    assert gps.d["fix"] is True
    assert gps.d["speed_kmh"] == round(22.4 * 1.852, 1)

    gps._parse("$GPRMC,123520,V,,,,,,,230394,,,N*53")
    assert gps.d["fix"] is False


def test_camera_frames_skips_leading_garbage_and_splits_chunks(monkeypatch):
    chunks = [
        b"garbage\xff",
        b"\xd8frame1\xff\xd9tail\xff\xd8fra",
        b"me2\xff\xd9",
        b"",
    ]

    class FakeStdout:
        def fileno(self):
            return 1

    class FakeProc:
        stdout = FakeStdout()

    monkeypatch.setattr("app.sensors.select.select", lambda *_: ([1], [], []))
    monkeypatch.setattr("app.sensors.os.read", lambda *_: chunks.pop(0))

    cam = Camera.__new__(Camera)
    cam._stop = __import__("threading").Event()
    cam.STALL_S = 1.0

    gen = cam._frames(FakeProc())
    assert next(gen) == b"\xff\xd8frame1\xff\xd9"
    assert next(gen) == b"\xff\xd8frame2\xff\xd9"
