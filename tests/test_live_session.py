"""live_session.py with a fake camera, fake audio and a fake Gemini Live connection: no network."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import cv2
import numpy as np
from google.genai import types

import live_session

RealCapture = cv2.VideoCapture          # the tests replace cv2.VideoCapture with a fake camera


def message(**content):
    return types.LiveServerMessage(server_content=types.LiveServerContent(**content))


def audio_message(data=b"\x01\x00" * 4):
    part = types.Part(inline_data=types.Blob(data=data, mime_type="audio/pcm;rate=24000"))
    return message(model_turn=types.Content(role="model", parts=[part]))


class FakeAudio:
    def __init__(self):
        self.muted, self.played, self.cleared, self.started, self.stopped = False, [], 0, False, False
        self.on_mic = None
        self.speaking = False

    def start(self, on_mic):
        self.started, self.on_mic = True, on_mic
        on_mic(b"\x00\x01" * 8)                 # the user says something

    def play(self, data):
        self.played.append(data)

    def clear(self):
        self.cleared += 1

    def stop(self):
        self.stopped = True


def test_a_turn_is_played_shown_and_logged(tmp_path):
    audio, turns = FakeAudio(), live_session.Turns(str(tmp_path / "log.jsonl"), time.monotonic())
    for msg in (message(input_transcription=types.Transcription(text="What is ")),
                message(input_transcription=types.Transcription(text="this light?")),
                audio_message(),
                message(output_transcription=types.Transcription(text="It is the LOS light.")),
                message(turn_complete=True)):
        live_session.handle_message(msg, audio, turns)
    assert audio.played == [b"\x01\x00" * 4]
    assert list(turns.lines) == ["You: What is this light?", "Gemini: It is the LOS light."]
    entry = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8"))
    assert entry["type"] == "turn" and entry["question"] == "What is this light?"
    assert entry["answer"] == "It is the LOS light." and entry["after_speech_s"] >= 0


def test_interruption_stops_playback_and_is_logged(tmp_path):
    audio, turns = FakeAudio(), live_session.Turns(str(tmp_path / "log.jsonl"), time.monotonic())
    live_session.handle_message(message(output_transcription=types.Transcription(text="The router")), audio, turns)
    live_session.handle_message(message(interrupted=True), audio, turns)
    assert audio.cleared == 1
    entries = [json.loads(line) for line in (tmp_path / "log.jsonl").read_text(encoding="utf-8").splitlines()]
    assert entries[0] == {**entries[0], "type": "interrupted", "partial": "The router"}


def test_config_asks_for_audio_transcripts_and_the_voice():
    args = SimpleNamespace(chat_prompt=None, language="ms", live_voice="Puck", live_interrupt=True)
    config = types.LiveConnectConfig(**live_session.live_config(args))     # valid for the SDK
    assert config.response_modalities == [types.Modality.AUDIO]
    assert "Bahasa Melayu" in str(config.system_instruction)
    assert config.speech_config.voice_config.prebuilt_voice_config.voice_name == "Puck"
    assert config.input_audio_transcription is not None and config.context_window_compression is not None
    assert config.realtime_input_config is None                          # talking over it interrupts


def test_without_interrupt_gemini_finishes_and_the_mic_waits():
    args = SimpleNamespace(chat_prompt=None, language="auto", live_voice=None, live_interrupt=False)
    config = types.LiveConnectConfig(**live_session.live_config(args))
    assert config.realtime_input_config.activity_handling == types.ActivityHandling.NO_INTERRUPTION

    audio = live_session.LiveAudio(hold_mic_while_speaking=True)
    assert not audio.speaking
    audio.play(b"\x00\x00" * 12000)                                     # 0.5 s of answer
    assert audio.speaking                                                # mic paused while it plays
    audio.clear()
    assert not audio.speaking
    assert not live_session.LiveAudio(hold_mic_while_speaking=False).speaking


class FakeSession:
    def __init__(self):
        self.audio, self.video = [], []
        self.replied = False

    async def send_realtime_input(self, audio=None, video=None):
        if audio is not None:
            self.audio.append(audio)
        if video is not None:
            self.video.append(video)

    async def receive(self):
        if self.replied or not self.audio:
            await asyncio.sleep(0.05)
            return
        self.replied = True
        for msg in (message(input_transcription=types.Transcription(text="Hello?")), audio_message(),
                    message(output_transcription=types.Transcription(text="Hi, I can see a desk.")),
                    message(turn_complete=True)):
            yield msg


class FakeClient:
    def __init__(self):
        self.session = FakeSession()
        self.model = self.config = None
        client = self

        class Live:
            @asynccontextmanager
            async def connect(self, model, config):
                client.model, client.config = model, config
                yield client.session

        self.aio = SimpleNamespace(live=Live())


class FakeCamera:
    def __init__(self, index):
        assert index == 0

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0

    def read(self):
        time.sleep(1 / 20)
        return True, np.full((480, 640, 3), 90, np.uint8)

    def release(self):
        pass


def test_live_session_streams_mic_and_frames_and_logs_the_turn(tmp_path, monkeypatch):
    monkeypatch.setattr(live_session, "LIVE_FOLDER", str(tmp_path / "results_live"))
    monkeypatch.setattr(live_session.cv2, "VideoCapture", FakeCamera)
    args = SimpleNamespace(camera=0, stream_video=None, live_model="gemini-3.8-live", live_fps=5.0,
                           live_voice=None, max_side=320, chat_prompt=None, language="auto",
                           no_display=True, max_runtime=1.5, live_interrupt=False)
    client, audio = FakeClient(), FakeAudio()
    live_session.run_live(args, "key", client=client, audio=audio)

    assert client.model == "gemini-3.8-live" and audio.started and audio.stopped
    assert client.session.audio[0].mime_type == "audio/pcm;rate=16000"
    assert client.session.video and client.session.video[0].mime_type == "image/jpeg"
    frame = cv2.imdecode(np.frombuffer(client.session.video[0].data, np.uint8), cv2.IMREAD_COLOR)
    assert max(frame.shape[:2]) == 320                                   # shrunk to MAX_SIDE
    assert audio.played

    log = next((tmp_path / "results_live").glob("webcam0_*.jsonl"))
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    turn = next(e for e in entries if e["type"] == "turn")
    assert turn["question"] == "Hello?" and turn["answer"] == "Hi, I can see a desk."
    assert entries[-1]["type"] == "end" and entries[-1]["frames_sent"] >= 1

    video = next((tmp_path / "results_live").glob("webcam0_*.mp4"))       # the window was recorded
    cap = RealCapture(str(video))
    seconds = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    assert 1.2 <= seconds <= 2.5                                         # real speed (about 1.5 s)
