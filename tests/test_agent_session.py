"""agent_session.py with a fake camera, a fake Qwen and a fake ElevenLabs conversation: no network."""

import json
import time
from types import SimpleNamespace

import cv2
import numpy as np

import agent_session
from qwen_client import Analysis

RealCapture = cv2.VideoCapture          # the tests replace cv2.VideoCapture with a fake camera


class FakeCamera:
    def __init__(self, index):
        assert index == 0

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0 if prop == cv2.CAP_PROP_FPS else 0

    def read(self):
        time.sleep(1 / 20)
        return True, np.full((120, 160, 3), 200, np.uint8)

    def release(self):
        pass


class FakeClient:
    timeout_s = 5

    def analyze(self, frames, span_s=0.0, previous=None, detector_labels=None):
        return Analysis(["router"], "A router with a red light.", 0.1, "")


class FakeConversation:
    """Records what the script sends; plays one exchange like the real agent would."""

    def __init__(self, log, audio):
        self.log, self.audio = log, audio
        self.updates, self.started, self.ended = [], False, False

    def start_session(self):
        self.started = True

    def send_contextual_update(self, text):
        self.updates.append(text)
        if len(self.updates) == 1:                 # the user asks something after the first update
            self.log.user("What is the red light?")
            self.log.agent("It means there is no fibre signal.")
            self.audio.output(b"\x00\x00" * 10)

    def end_session(self):
        self.ended = True

    def wait_for_session_end(self):
        return "conv_123"


def test_context_text_names_objects_and_description():
    text = agent_session.context_text(Analysis(["cup", "laptop"], "Someone types.", 1.0, ""), 65)
    assert "1:05" in text and "cup, laptop" in text and "Someone types." in text
    assert "nothing specific" in agent_session.context_text(Analysis([], "Empty desk.", 1.0, ""), 0)


def test_camera_descriptions_go_to_the_agent_and_everything_is_logged(tmp_path, monkeypatch):
    made = {}

    def fake_make_conversation(args, agent_id, audio, log):
        made["conv"] = FakeConversation(log, audio)
        made["agent_id"] = agent_id
        return made["conv"]

    monkeypatch.setattr(agent_session, "AGENT_FOLDER", str(tmp_path / "results_agent"))
    monkeypatch.setattr(agent_session, "make_client", lambda args: FakeClient())
    monkeypatch.setattr(agent_session, "make_conversation", fake_make_conversation)
    monkeypatch.setattr(agent_session.cv2, "VideoCapture", FakeCamera)
    args = SimpleNamespace(camera=0, stream_video=None, model="m", frames=2, frame_gap=0.1, interval=0.3,
                           no_display=True, max_runtime=2, extra_body=None)
    agent_session.run_agent(args, "agent_abc")

    conv = made["conv"]
    assert made["agent_id"] == "agent_abc" and conv.started and conv.ended
    assert conv.updates and "A router with a red light." in conv.updates[0]

    log = next((tmp_path / "results_agent").glob("webcam0_*.jsonl"))
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    types = [e["type"] for e in entries]
    assert {"context", "user", "agent", "first_audio", "conversation_id"} <= set(types)
    agent = next(e for e in entries if e["type"] == "agent")
    assert agent["text"] == "It means there is no fibre signal." and agent["response_s"] >= 0
    assert next(e for e in entries if e["type"] == "first_audio")["to_first_audio_s"] >= 0

    video = next((tmp_path / "results_agent").glob("webcam0_*.mp4"))      # the window was recorded
    cap = RealCapture(str(video))
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert 1.5 <= seconds <= 3                                           # real speed (about 2 s)


class FakeRawStream:
    def __init__(self, callback=None, **kw):
        self.callback, self.kw, self.written, self.closed = callback, kw, [], False

    def start(self):
        pass

    def write(self, data):
        self.written.append(data)

    def stop(self):
        pass

    def close(self):
        self.closed = True


def test_audio_interface_sends_the_mic_mutes_and_plays(monkeypatch):
    streams = []

    class FakeSD:
        @staticmethod
        def RawInputStream(**kw):
            streams.append(FakeRawStream(**kw))
            return streams[-1]

        @staticmethod
        def RawOutputStream(**kw):
            streams.append(FakeRawStream(**kw))
            return streams[-1]

    monkeypatch.setattr(agent_session, "_sounddevice", lambda: FakeSD)
    sent, heard = [], []
    audio = agent_session.SoundDeviceAudio(on_output=heard.append)
    audio.start(sent.append)
    mic, speaker = streams
    assert mic.kw["samplerate"] == 16000 and mic.kw["dtype"] == "int16"

    mic.callback(b"\x01\x02\x03\x04", 2, None, None)
    audio.muted = True
    mic.callback(b"\x01\x02\x03\x04", 2, None, None)
    assert sent == [b"\x01\x02\x03\x04", b"\x00\x00\x00\x00"]      # muted = silence, same length

    audio.output(b"ab")
    for _ in range(100):
        if speaker.written:
            break
        time.sleep(0.01)
    assert speaker.written == [b"ab"] and heard == [b"ab"]

    audio._queue.put(b"later")
    audio.interrupt()                                                # talking over the agent
    assert audio._queue.empty()
    audio.stop()
    assert mic.closed and speaker.closed
