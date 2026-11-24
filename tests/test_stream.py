"""Stream mode with a fake webcam and a fake model: no camera, window or network."""

import json
import time
from types import SimpleNamespace

import cv2
import numpy as np

import live_camera
from qwen_client import Analysis

RealCapture = cv2.VideoCapture


class FakeCamera:
    """Claims 30 fps but delivers about 15, like many webcams."""

    def __init__(self, index):
        assert index == 0

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0

    def read(self):
        time.sleep(1 / 15)
        return True, np.full((120, 160, 3), 200, np.uint8)

    def release(self):
        pass


class FakeClient:
    timeout_s = 5

    def analyze(self, frames, span_s=0.0, previous=None, detector_labels=None):
        return Analysis(["cup"], "A cup.", 0.1, "")


def test_stream_records_video_and_json(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    monkeypatch.setattr(live_camera.cv2, "VideoCapture", FakeCamera)
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.5,
                           no_display=True, max_runtime=3)
    live_camera.run_stream(args)

    out = tmp_path / "results_stream"
    log = next(out.glob("webcam0_*.jsonl"))
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert len(entries) >= 2
    assert entries[0]["objects"] == ["cup"] and "elapsed_s" in entries[0]

    cap = RealCapture(str(next(out.glob("webcam0_*.mp4"))))
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert 2.5 < seconds < 3.5        # plays back at real speed despite the slow camera
