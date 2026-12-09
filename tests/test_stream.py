"""Stream mode with a fake webcam and a fake model: no camera, window or network."""

import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import live_camera
from qwen_client import Analysis
from talk import CameraState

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
                           no_display=True, max_runtime=3, voice=False, chat_frames=2)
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


class FakeTalk:
    """Stands in for the Pipecat conversation (talk.Talk): no microphone, network or Pipecat."""

    def __init__(self):
        self.camera = CameraState()
        self.closed = False
        self.seen = []

    def overlay(self):
        if self.camera.latest is not None:
            self.seen.append(self.camera.latest)
        return ["You: what is this?"], "mic on: just talk", (0, 255, 0)

    def toggle_mic(self):
        self.camera.mic_muted = not self.camera.mic_muted

    def close(self):
        self.closed = True


def test_stream_gives_the_conversation_clean_frames_and_the_latest_description(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    monkeypatch.setattr(live_camera.cv2, "VideoCapture", FakeCamera)
    talk = FakeTalk()
    started = []
    monkeypatch.setattr(live_camera, "start_talk", lambda args, log, t0: started.append(log) or talk)
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.5,
                           no_display=True, max_runtime=2, voice=True, chat_frames=2)
    live_camera.run_stream(args)

    assert started and started[0].endswith(".jsonl")     # questions go to the run's own log
    assert talk.seen and all((f == 200).all() for f in talk.seen)   # never the frame with the overlay
    assert talk.camera.latest_t is not None and talk.camera.latest_t > 0
    assert talk.camera.scene == "A cup."                 # the automatic description, for Qwen and the KB
    assert talk.closed


def test_stream_without_voice_never_starts_it(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    monkeypatch.setattr(live_camera.cv2, "VideoCapture", FakeCamera)
    monkeypatch.setattr(live_camera, "start_talk", lambda *a: pytest.fail("voice started"))
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.5,
                           no_display=True, max_runtime=0.5, voice=False, chat_frames=2)
    live_camera.run_stream(args)


def test_overlay_draws_the_conversation_and_voice_status():
    plain = np.zeros((240, 320, 3), np.uint8)
    live_camera.draw_overlay(plain, None, "status", (0, 255, 0))
    talking = np.zeros((240, 320, 3), np.uint8)
    live_camera.draw_overlay(talking, None, "status", (0, 255, 0),
                             ["You: what is that light?", "Bot: It is the LOS light."], "LISTENING 2s", (0, 0, 255))
    assert (talking != plain).any()
    assert talking[20:40, :60].any()                            # the second status line (under the first)
    assert talking[130:190].any() and not plain[130:190].any()  # the conversation panel above the description
