"""Stream mode with a fake webcam and a fake model: no camera, window or network."""

import json
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np

import live_camera
from qwen_client import Analysis
from voice import VoiceChat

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


class FakeRecorder:
    seconds = 99.0                   # the on-screen loop stops listening as soon as it looks

    def start(self): pass
    def stop(self): return b"wav"


class FakeSTT:
    def transcribe(self, wav, language=None, keyterms=()):
        return "What is on the desk?"


class FakeSpeaker:
    def stop(self): pass

    def play(self, chunks, on_first_audio=None):
        list(chunks)


def test_stream_with_voice_logs_the_question_with_the_camera_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    monkeypatch.setattr(live_camera.cv2, "VideoCapture", FakeCamera)
    contexts = []

    def ask(question, history, context):
        contexts.append(context)
        return "A cup.", 0.1

    def fake_make_voice(args, client, on_turn):
        chat = VoiceChat(FakeSTT(), lambda text: iter([b"\x00\x00"]), ask, recorder=FakeRecorder(),
                         speaker=FakeSpeaker(), on_turn=on_turn)
        threading.Timer(0.5, chat.toggle).start()           # like pressing V once
        return chat

    monkeypatch.setattr(live_camera, "make_voice", fake_make_voice)
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.5,
                           no_display=True, max_runtime=3, voice=True, chat_frames=2, audio_direct=False)
    live_camera.run_stream(args)

    assert len(contexts) == 1
    frames = contexts[0]["frames"]
    assert 1 <= len(frames) <= 2 and frames[-1].shape == (120, 160, 3)
    assert contexts[0]["scene"] in (None, "A cup.")
    log = next((tmp_path / "results_stream").glob("webcam0_*.jsonl"))
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    turn = next(e for e in entries if e.get("type") == "voice")
    assert turn["question"] == "What is on the desk?" and turn["answer"] == "A cup." and "elapsed_s" in turn
    assert any(e.get("objects") == ["cup"] for e in entries)    # the automatic descriptions kept running


def test_overlay_draws_the_conversation_and_voice_status():
    plain = np.zeros((240, 320, 3), np.uint8)
    live_camera.draw_overlay(plain, None, "status", (0, 255, 0))
    talking = np.zeros((240, 320, 3), np.uint8)
    live_camera.draw_overlay(talking, None, "status", (0, 255, 0),
                             ["You: what is that light?", "Bot: It is the LOS light."], "LISTENING 2s", (0, 0, 255))
    assert (talking != plain).any()
    assert talking[20:40, :60].any()                            # the second status line (under the first)
    assert talking[130:190].any() and not plain[130:190].any()  # the conversation panel above the description


def test_stream_can_play_a_video_file_at_its_own_speed(tmp_path, monkeypatch):
    clip = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (160, 120))
    for i in range(15):                                   # 1.5 s at 10 fps
        writer.write(np.full((120, 160, 3), i * 10, np.uint8))
    writer.release()
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.3,
                           no_display=True, max_runtime=10, voice=False, chat_frames=2,
                           stream_video=str(clip))
    began = time.monotonic()
    live_camera.run_stream(args)
    took = time.monotonic() - began

    assert 1.2 <= took < 5                               # played in real time, stopped at the end
    out = tmp_path / "results_stream"
    assert next(out.glob("clip_*.mp4")) and next(out.glob("clip_*.jsonl"))
