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

    def __init__(self, pause_on_question=False):
        self.camera = CameraState(pause_on_question)
        self.log = SimpleNamespace(question="")
        self.closed = False
        self.seen = []
        self.remembered = []         # the memory as it was during the run (it is cleared at the end)

    def busy(self):
        return self.camera.frozen or self.camera.bot_speaking

    def overlay(self):
        if self.camera.latest is not None:
            self.seen.append(self.camera.latest)
        self.remembered = list(self.camera.memory.entries)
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
    monkeypatch.setattr(live_camera, "start_talk", lambda args, log, t0, **kw: started.append(log) or talk)
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.5,
                           no_display=True, max_runtime=2, voice=True, chat_frames=2)
    live_camera.run_stream(args)

    assert started and started[0].endswith(".jsonl")     # questions go to the run's own log
    assert talk.seen and all((f == 200).all() for f in talk.seen)   # never the frame with the overlay
    assert talk.camera.latest_t is not None and talk.camera.latest_t > 0
    assert talk.camera.scene == "A cup."                 # the automatic description, for Qwen and the KB
    assert len(talk.remembered) >= 1                     # ...and kept with its frame for later questions
    t, description, url, _ = talk.remembered[0]
    assert description == "A cup." and t is not None and url.startswith("data:image/jpeg")
    assert len(talk.camera.memory) == 0                  # forgotten when the video ends
    assert talk.closed


def test_stream_with_memory_off_remembers_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    monkeypatch.setattr(live_camera.cv2, "VideoCapture", FakeCamera)
    talk = FakeTalk()
    monkeypatch.setattr(live_camera, "start_talk", lambda args, log, t0, **kw: talk)
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.5,
                           no_display=True, max_runtime=2, voice=True, chat_frames=2, memory=False)
    live_camera.run_stream(args)

    assert talk.camera.scene == "A cup."                 # the latest description is still used
    assert talk.remembered == []


def test_stream_without_voice_never_starts_it(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    monkeypatch.setattr(live_camera.cv2, "VideoCapture", FakeCamera)
    monkeypatch.setattr(live_camera, "start_talk", lambda *a: pytest.fail("voice started"))
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.5,
                           no_display=True, max_runtime=0.5, voice=False, chat_frames=2)
    live_camera.run_stream(args)


def make_video(path, seconds=3, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(seconds * fps):
        writer.write(np.full((48, 64, 3), i * 3, np.uint8))     # each frame a bit brighter
    writer.release()


def test_a_video_file_plays_like_a_camera_and_pauses_on_the_question(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    clip = tmp_path / "clip.mp4"
    make_video(clip, seconds=3)
    talk = FakeTalk(pause_on_question=True)
    options = {}

    def fake_start(args, log, t0, **kw):
        options.update(kw)
        return talk

    monkeypatch.setattr(live_camera, "start_talk", fake_start)
    asked = {}

    def overlay():
        t = talk.camera.latest_t
        if t is not None and t >= 1.0 and "frame" not in asked:     # you start talking at 1.0 s
            talk.camera.user_started()
            asked["frame"] = talk.camera.question_frame.copy()
            asked["at"] = time.monotonic()
        if talk.camera.frozen and time.monotonic() - asked["at"] > 0.5:
            asked.setdefault("held", talk.camera.latest_t)
            talk.camera.bot_stopped()                                # the answer has been spoken
        return None, "mic on: just talk", (0, 255, 0)

    talk.overlay = overlay
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0, no_display=True,
                           max_runtime=0, voice=True, chat_frames=2, stream_video=str(clip), pause_on_question=True)
    started = time.monotonic()
    live_camera.run_stream(args)
    took = time.monotonic() - started

    assert options == {"pause_on_question": True}
    assert asked["held"] == pytest.approx(1.0)       # the video stayed on the question's frame
    assert 3.3 < took < 5                              # real speed (3 s) plus the 0.5 s pause
    assert next((tmp_path / "results_stream").glob("clip_*.mp4"))   # named after the video


def test_overlay_draws_the_conversation_and_voice_status():
    plain = np.zeros((240, 320, 3), np.uint8)
    live_camera.draw_overlay(plain, None, "status", (0, 255, 0))
    talking = np.zeros((240, 320, 3), np.uint8)
    live_camera.draw_overlay(talking, None, "status", (0, 255, 0),
                             ["You: what is that light?", "Bot: It is the LOS light."], "LISTENING 2s", (0, 0, 255))
    assert (talking != plain).any()
    assert talking[20:40, :60].any()                            # the second status line (under the first)
    assert talking[130:190].any() and not plain[130:190].any()  # the conversation panel above the description
