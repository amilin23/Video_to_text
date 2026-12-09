"""Batch mode end to end on a tiny generated video, with a fake model client."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import live_camera
from qwen_client import Analysis, QwenError


class FakeClient:
    def __init__(self, fail_first=False):
        self.calls = []
        self.fail_first = fail_first

    def analyze(self, frames, span_s=0.0, previous=None, detector_labels=None):
        self.calls.append((len(frames), span_s, previous))
        if self.fail_first and len(self.calls) == 1:
            raise QwenError("Server returned 500: boom")
        return Analysis(objects=["ball"], description=f"call {len(self.calls)}",
                        latency_s=0.1, raw="")


def make_video(path, seconds=6, fps=10):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (64, 48))
    for i in range(seconds * fps):
        frame = np.full((48, 64, 3), 255, np.uint8)
        cv2.circle(frame, (5 + i % 50, 24), 5, (255, 0, 0), -1)
        w.write(frame)
    w.release()


ARGS = SimpleNamespace(frames=4, frame_gap=0.5, interval=2.0, model="m")


def run(tmp_path, monkeypatch, client, seconds=6):
    monkeypatch.setattr(live_camera, "BATCH_FOLDER", str(tmp_path / "results"))
    clip = tmp_path / "clip.mp4"
    make_video(clip, seconds=seconds)
    live_camera.run_batch_video(str(clip), client, ARGS)
    video = next((tmp_path / "results").glob("*.mp4"))
    log = next((tmp_path / "results").glob("*.jsonl"))
    assert video.stem == log.stem and video.stem.startswith("clip_")
    return video, [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]


def test_segments_cover_the_whole_video(tmp_path, monkeypatch):
    client = FakeClient()
    video, entries = run(tmp_path, monkeypatch, client, seconds=7)
    # 2 s segments back to back, plus the 1 s tail
    assert [(e["t_start"], e["t_end"]) for e in entries] == [(0, 2), (2, 4), (4, 6), (6, 7)]
    assert [c[0] for c in client.calls] == [4, 4, 4, 2]
    assert client.calls[0][2] is None and client.calls[1][2] == "call 1"
    assert entries[0]["video"] == "clip.mp4" and entries[0]["objects"] == ["ball"]
    cap = cv2.VideoCapture(str(video))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 70   # every input frame written
    cap.release()


def test_very_short_clip_is_still_analysed(tmp_path, monkeypatch):
    _, entries = run(tmp_path, monkeypatch, FakeClient(), seconds=1)
    assert len(entries) == 1


def test_each_answer_is_drawn_on_its_own_segment(tmp_path, monkeypatch):
    drawn = []
    monkeypatch.setattr(live_camera, "draw_overlay",
                        lambda frame, analysis, *rest: drawn.append(analysis.description))
    run(tmp_path, monkeypatch, FakeClient(), seconds=6)
    assert drawn == ["call 1"] * 20 + ["call 2"] * 20 + ["call 3"] * 20


def test_batch_keeps_going_after_a_model_error(tmp_path, monkeypatch):
    client = FakeClient(fail_first=True)
    _, entries = run(tmp_path, monkeypatch, client)
    assert len(client.calls) == 3
    assert "boom" in entries[0]["error"]
    assert entries[1]["description"] == "call 2"


def test_fmt_time():
    assert live_camera.fmt_time(12.3) == "0:12"
    assert live_camera.fmt_time(65) == "1:05"
    assert live_camera.fmt_time(3725) == "1:02:05"


class FakeWindow:
    """Stands in for OpenCV's window: records what is shown and can press q after a few frames."""

    def __init__(self, monkeypatch, press_q_after=None):
        self.shown, self.waits, self.destroyed = [], [], 0
        self.press_q_after = press_q_after
        monkeypatch.setattr(live_camera.cv2, "imshow", lambda name, frame: self.shown.append(name))
        monkeypatch.setattr(live_camera.cv2, "waitKey", self.wait_key)
        monkeypatch.setattr(live_camera.cv2, "destroyWindow", lambda name: self.destroy())
        monkeypatch.setattr(live_camera.cv2, "destroyAllWindows", lambda: self.destroy())

    def wait_key(self, ms):
        self.waits.append(ms)
        if self.press_q_after is not None and len(self.waits) == self.press_q_after:
            return ord("q")
        return -1

    def destroy(self):
        self.destroyed += 1


def test_display_shows_progress_then_plays_the_result_at_normal_speed(tmp_path, monkeypatch):
    window = FakeWindow(monkeypatch)
    args = SimpleNamespace(frames=4, frame_gap=0.5, interval=2.0, model="m", no_display=False)
    monkeypatch.setattr(live_camera, "BATCH_FOLDER", str(tmp_path / "results"))
    clip = tmp_path / "clip.mp4"
    make_video(clip, seconds=6)                                   # 60 frames at 10 fps, 3 pieces
    live_camera.run_batch_video(str(clip), FakeClient(), args)

    # pass 1: "Analysing ..." and "done" for each of the 3 pieces, without waiting
    # pass 2: all 60 frames shown, each waiting one frame's time (100 ms at 10 fps)
    assert len(window.shown) == 3 * 2 + 60
    assert window.waits[:6] == [1] * 6 and window.waits[6:] == [100] * 60
    assert window.destroyed == 1


def test_q_stops_watching_but_the_whole_video_is_still_saved(tmp_path, monkeypatch):
    window = FakeWindow(monkeypatch, press_q_after=6 + 10)        # q on the 10th played frame
    args = SimpleNamespace(frames=4, frame_gap=0.5, interval=2.0, model="m", no_display=False)
    monkeypatch.setattr(live_camera, "BATCH_FOLDER", str(tmp_path / "results"))
    clip = tmp_path / "clip.mp4"
    make_video(clip, seconds=6)
    live_camera.run_batch_video(str(clip), FakeClient(), args)

    assert len(window.shown) == 6 + 10                            # nothing shown after q
    video = next((tmp_path / "results").glob("*.mp4"))
    cap = cv2.VideoCapture(str(video))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60           # but every frame written
    cap.release()


def test_no_window_without_display(tmp_path, monkeypatch):
    window = FakeWindow(monkeypatch)
    run(tmp_path, monkeypatch, FakeClient(), seconds=4)           # ARGS has no DISPLAY setting
    assert window.shown == [] and window.waits == []


class PausingTalk:
    """A fake conversation: you start talking on the 10th played frame, the answer ends 5 frames later."""

    def __init__(self, window):
        from talk import CameraState
        self.camera = CameraState()
        self.camera.listening = False
        self.log = SimpleNamespace(path=None)
        self.window = window
        self.paused_frames = 0
        self.lines = None

    def overlay(self):
        return None, "mic on: just talk", (0, 255, 0)

    def toggle_mic(self):
        pass

    def busy(self):
        return self.camera.frozen or self.camera.bot_speaking

    def tick(self):
        played = len(self.window.shown) - 6
        if played == 10 and not self.camera.frozen and self.camera.question_frame is None:
            self.camera.user_started()
        elif self.camera.frozen:
            self.paused_frames += 1
            if self.paused_frames == 5:
                self.camera.bot_stopped()


def test_talking_pauses_the_video_on_the_question_frame_without_saving_the_pause(tmp_path, monkeypatch):
    window = FakeWindow(monkeypatch)
    talk = PausingTalk(window)
    original = window.wait_key
    window.wait_key = lambda ms: (talk.tick(), original(ms))[1]
    monkeypatch.setattr(live_camera.cv2, "waitKey", window.wait_key)
    args = SimpleNamespace(frames=4, frame_gap=0.5, interval=2.0, model="m", no_display=False,
                           pause_on_question=True)
    monkeypatch.setattr(live_camera, "BATCH_FOLDER", str(tmp_path / "results"))
    clip = tmp_path / "clip.mp4"
    make_video(clip, seconds=6)
    live_camera.run_batch_video(str(clip), FakeClient(), args, talk)

    frames, t = talk.camera.take_question_frames(1)
    assert t == pytest.approx(0.9) and len(frames) == 1           # the 10th frame: where you started talking
    assert talk.paused_frames == 5
    assert len(window.shown) == 6 + 60 + 5                        # the paused frame was shown 5 more times
    video = next((tmp_path / "results").glob("*.mp4"))
    cap = cv2.VideoCapture(str(video))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 60           # the pause is not saved
    cap.release()
    assert talk.camera.listening is False                         # the mic closes when the video ends
    assert talk.log.path.endswith(".jsonl")                       # questions go to this video's log
