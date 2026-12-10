"""The phone as the camera (phone.py): no phone, tunnel or network. The web server is tested
with FastAPI's test client; the voice pipeline with Pipecat when it is installed."""

import asyncio
import os
import stat
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import live_camera
import phone
from qwen_client import Analysis
from talk import CameraState


def jpeg(value=120, shape=(48, 64, 3)):
    ok, data = cv2.imencode(".jpg", np.full(shape, value, np.uint8))
    assert ok
    return data.tobytes()


class FakeLog:
    question = ""


class FakeVoice:
    """Stands in for PhoneTalk in the stream loop."""

    def __init__(self):
        self.camera = CameraState()
        self.log = FakeLog()
        self.closed = False
        self.remembered = []

    def overlay(self):
        self.remembered = list(self.camera.memory.entries)
        return None, "voice", (0, 255, 0)

    def phone_state(self):
        return {"state": "listening", "text": "Listening: just talk"}

    def busy(self):
        return False

    def toggle_mic(self):
        self.camera.mic_muted = not self.camera.mic_muted

    def close(self):
        self.closed = True


# ---------------------------------------------------------------- frames, keys, state

def test_frames_from_the_phone_are_read_like_a_webcam():
    link = phone.PhoneLink(fps=8)
    camera = phone.PhoneCamera(link)
    assert camera.get(cv2.CAP_PROP_FPS) == 8
    assert camera.read(timeout=0.05) == (False, None)          # nothing yet
    assert link.put_jpeg(jpeg(100)) and not link.put_jpeg(b"not a picture")
    ok, frame = camera.read(timeout=0.05)
    assert ok and frame.shape == (48, 64, 3) and abs(int(frame.mean()) - 100) < 3 and not camera.stale
    ok, again = camera.read(timeout=0.05)                         # no new frame: the last one again
    assert ok and again is frame and not camera.stale             # ...not stale yet
    link._frame_at -= phone.STALE_S + 1
    camera.read(timeout=0.01)
    assert camera.stale                                           # the phone stopped sending


def test_phone_buttons_become_the_window_keys():
    link = phone.PhoneLink()
    for text in ('{"type": "key", "key": "describe"}', '{"type": "key", "key": "auto"}',
                 '{"type": "key", "key": "mute"}', '{"type": "key", "key": "rm -rf"}', "not json"):
        link.command(text)
    assert link.take_keys() == [" ", "a", "m"]
    assert link.take_keys() == []
    link.command('{"type": "ask", "text": "What is this?"}')     # no voice: printed, nothing breaks


def test_typed_questions_from_the_phone_go_to_the_conversation():
    link = phone.PhoneLink()
    asked = []
    link.talk = SimpleNamespace(ask_text=lambda text: asked.append(text) or True)
    link.command('{"type": "ask", "text": "Is the LOS light red?"}')
    assert asked == ["Is the LOS light red?"]


def test_the_phone_gets_the_state_only_when_it_changes():
    link = phone.PhoneLink()
    voice = FakeVoice()
    analysis = Analysis(["router"], "A router on a shelf.", 1.234, "")
    assert link.publish(analysis, False, None, True, voice) is None   # no phone connected
    sent = []

    async def fake_send(ws, state):
        sent.append(state)

    link._send = fake_send
    loop = asyncio.new_event_loop()
    thread = __import__("threading").Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        link.loop, link.ctl = loop, object()
        state = link.publish(analysis, False, None, True, voice, min_gap_s=0)
        assert state["description"] == "A router on a shelf." and state["objects"] == ["router"]
        assert state["latency_s"] == 1.2 and state["voice"]["state"] == "listening" and state["auto"]
        assert link.publish(analysis, False, None, True, voice, min_gap_s=0) is None     # unchanged
        assert link.publish(analysis, True, None, True, voice, min_gap_s=10) is None     # too soon
        voice.camera.lines.append("You: hello")
        assert link.publish(analysis, True, None, False, voice, min_gap_s=0)["lines"] == ["You: hello"]
        assert link.publish(None, False, "boom", False, None, min_gap_s=0)["voice"]["state"] == "off"
        time.sleep(0.2)
        assert len(sent) == 3
    finally:
        loop.call_soon_threadsafe(loop.stop)


def test_the_voice_state_shown_on_the_phone():
    camera, log = CameraState(), FakeLog()
    talk = phone.PhoneTalk(SimpleNamespace(), camera, log, None, None, phone.PhoneLink())
    assert talk.phone_state()["state"] == "connecting"
    talk.worker = object()
    camera.connected = True
    assert talk.phone_state()["state"] == "listening"
    camera.set_latest(np.zeros((4, 4, 3), np.uint8))
    camera.user_started()
    assert talk.phone_state()["state"] == "hearing"
    log.question = "what is this"
    assert talk.phone_state()["state"] == "thinking"
    camera.bot_started()
    assert talk.phone_state()["state"] == "speaking"
    camera.mic_muted = True
    assert talk.phone_state()["state"] == "muted"
    camera.error = "quota"
    assert talk.phone_state() == {"state": "error", "text": "Voice error: quota"}
    assert not phone.PhoneTalk(SimpleNamespace(), CameraState(), FakeLog(), None, None,
                               phone.PhoneLink()).ask_text("hello")       # not connected yet


# ---------------------------------------------------------------- tunnel, QR, waiting screen

def test_the_tunnel_address_is_found_in_cloudflareds_output():
    line = "2026-12-10T03:00:00Z INF |  https://quiet-river-sample.trycloudflare.com  |"
    assert phone.TUNNEL_URL.search(line).group(0) == "https://quiet-river-sample.trycloudflare.com"
    assert phone.TUNNEL_URL.search("https://api.trycloudflare.com/tunnel") is None


@pytest.mark.skipif(sys.platform == "win32", reason="uses a shell script as a fake cloudflared")
def test_start_tunnel_returns_the_address(tmp_path):
    fake = tmp_path / "cloudflared"
    fake.write_text("#!/bin/sh\necho 'Requesting new quick Tunnel on trycloudflare.com...'\n"
                    "echo '|  https://test-words-here.trycloudflare.com  |'\nsleep 5\n")
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    proc, url = phone.start_tunnel(8765, wait_s=5, exe=str(fake))
    try:
        assert url == "https://test-words-here.trycloudflare.com"
    finally:
        proc.terminate()
    assert phone.start_tunnel(8765, exe=None)[0] is None or phone.find_cloudflared()


def test_links_and_the_waiting_screen():
    link = phone.PhoneLink(port=9999, key="abc")
    assert link.link() == "http://localhost:9999/?key=abc"
    link.public_url = "https://x.trycloudflare.com/"
    assert link.link() == "https://x.trycloudflare.com/?key=abc"
    screen = phone.waiting_screen(link.link(), size=360)
    assert screen.shape == (360, 630, 3)
    if phone.qr_matrix("x") is not None:                            # qrcode installed: a black code on white
        assert (screen[40:240, 40:240] == 0).any()


# ---------------------------------------------------------------- the web server

def client_for(link):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    return TestClient(link.app())


def test_the_page_and_connections_need_the_key():
    pytest.importorskip("fastapi")
    from starlette.websockets import WebSocketDisconnect

    link = phone.PhoneLink(key="secret")
    client = client_for(link)
    assert client.get("/").status_code == 403
    assert client.get("/?key=wrong").status_code == 403
    page = client.get("/?key=secret")
    assert page.status_code == 200 and "i-bot" in page.text and page.headers["cache-control"] == "no-store"
    for path in ("/ws/ctl?key=wrong", "/ws/audio"):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect(path) as ws:
                ws.receive_text()


def test_the_control_connection_takes_frames_and_buttons():
    link = phone.PhoneLink(key="k", fps=6, side=480)
    with client_for(link).websocket_connect("/ws/ctl?key=k") as ws:
        hello = ws.receive_json()
        assert hello == {"type": "hello", "fps": 6.0, "side": 480, "audio_in_rate": 16000, "audio_out_rate": 24000}
        assert link.connected and link.loop is not None
        ws.send_bytes(jpeg(90))
        ws.send_text('{"type": "key", "key": "auto"}')
        for _ in range(50):
            if link._frame_n:
                break
            time.sleep(0.02)
    n, frame = link.next_frame(0, 1)
    assert n == 1 and frame is not None
    assert link.take_keys() == ["a"]
    for _ in range(50):
        if not link.connected:
            break
        time.sleep(0.02)
    assert not link.connected


def test_the_microphone_is_refused_when_voice_is_off():
    pytest.importorskip("fastapi")
    from starlette.websockets import WebSocketDisconnect

    link = phone.PhoneLink(key="k")
    with client_for(link).websocket_connect("/ws/audio?key=k") as ws:
        with pytest.raises(WebSocketDisconnect) as gone:
            ws.receive_bytes()
    assert gone.value.code == 4000


def test_the_microphone_waits_while_voice_is_starting():
    pytest.importorskip("fastapi")
    from starlette.websockets import WebSocketDisconnect

    link = phone.PhoneLink(key="k")
    link.voice_pending = True
    connected = []

    async def run_connection(ws):
        connected.append(ws)
        await ws.close(code=1000)

    def voice_ready():
        time.sleep(0.3)
        link.talk = SimpleNamespace(run_connection=run_connection)
        link.voice_pending = False

    __import__("threading").Thread(target=voice_ready, daemon=True).start()
    with client_for(link).websocket_connect("/ws/audio?key=k") as ws:
        with pytest.raises(WebSocketDisconnect) as gone:
            ws.receive_bytes()
    assert connected and gone.value.code == 1000


# ---------------------------------------------------------------- the stream loop with a phone

class FakeLink:
    def __init__(self):
        self.states, self.keys = [], ["a"]

    def publish(self, analysis, analysing, error, auto, talk):
        self.states.append((analysis.description if analysis else None, auto))

    def take_keys(self):
        keys, self.keys = self.keys, []
        return keys


class FakePhoneCamera:
    def __init__(self):
        self.link = FakeLink()
        self.stale = False
        self.released = False

    def isOpened(self):
        return True

    def get(self, prop):
        return 8.0 if prop == cv2.CAP_PROP_FPS else 0

    def read(self):
        time.sleep(1 / 15)
        return True, np.full((120, 160, 3), 150, np.uint8)

    def release(self):
        self.released = True


class FakeClient:
    timeout_s = 5

    def __init__(self):
        self.calls = 0

    def analyze(self, frames, span_s=0.0, previous=None, detector_labels=None):
        self.calls += 1
        return Analysis(["router"], "A router.", 0.1, "")


def test_the_stream_loop_runs_on_the_phone(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    client = FakeClient()
    monkeypatch.setattr(live_camera, "make_client", lambda args: client)
    cam, voice = FakePhoneCamera(), FakeVoice()
    monkeypatch.setattr(phone, "open_phone", lambda args: cam)
    started = []
    monkeypatch.setattr(phone, "start_phone_talk", lambda args, log, t0, link: started.append(link) or voice)
    monkeypatch.setattr(live_camera, "start_talk", lambda *a, **k: pytest.fail("the computer's microphone"))
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.3,
                           no_display=True, max_runtime=2, voice=True, chat_frames=2, phone=True)
    live_camera.run_stream(args)

    assert started == [cam.link]                       # the phone's microphone, not the computer's
    assert next((tmp_path / "results_stream").glob("phone_*.mp4"))
    assert cam.link.states[-1] == (None, False) or cam.link.states[-1][1] is False   # 'a' from the phone
    assert client.calls == 0                           # automatic descriptions were switched off by it
    assert voice.closed and cam.released


def test_nothing_is_described_while_the_phone_sends_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    client = FakeClient()
    monkeypatch.setattr(live_camera, "make_client", lambda args: client)
    cam = FakePhoneCamera()
    cam.link.keys = []
    cam.stale = True
    monkeypatch.setattr(phone, "open_phone", lambda args: cam)
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.3,
                           no_display=True, max_runtime=1.5, voice=False, chat_frames=2, phone=True)
    live_camera.run_stream(args)
    assert client.calls == 0
    cam.stale = False
    live_camera.run_stream(args)
    assert client.calls >= 1


def test_the_phone_remembers_what_it_saw_until_it_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    cam, voice = FakePhoneCamera(), FakeVoice()
    cam.link.keys = []                                 # automatic descriptions stay on
    monkeypatch.setattr(phone, "open_phone", lambda args: cam)
    monkeypatch.setattr(phone, "start_phone_talk", lambda args, log, t0, link: voice)
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0.3,
                           no_display=True, max_runtime=2, voice=True, chat_frames=2, phone=True)
    live_camera.run_stream(args)

    assert voice.remembered and voice.remembered[0][1] == "A router."
    assert voice.remembered[0][0] > 0                  # seconds since the phone session started
    assert len(voice.camera.memory) == 0               # forgotten when it stops


# ---------------------------------------------------------------- Pipecat (when installed)

def test_the_wire_audio_format():
    pytest.importorskip("pipecat")
    from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame, TextFrame

    serializer = phone.phone_serializer()
    asyncio.run(serializer.setup(SimpleNamespace(audio_in_sample_rate=16000)))
    frame = asyncio.run(serializer.deserialize(b"\x01\x00" * 320 + b"\x07"))     # an odd byte is dropped
    assert isinstance(frame, InputAudioRawFrame) and frame.sample_rate == 16000 and len(frame.audio) == 640
    assert asyncio.run(serializer.deserialize("text")) is None
    assert asyncio.run(serializer.deserialize(b"")) is None
    out = asyncio.run(serializer.serialize(OutputAudioRawFrame(b"\x00\x10" * 2400, 24000, 1)))
    assert isinstance(out, bytes) and len(out) == 4800                             # 24 kHz on the wire
    assert asyncio.run(serializer.serialize(TextFrame("hi"))) is None


def test_the_same_pipeline_is_built_with_the_phone_connection():
    pytest.importorskip("pipecat")
    from pipecat.transports.websocket.fastapi import (
        FastAPIWebsocketParams,
        FastAPIWebsocketTransport,
    )

    import talk
    from tests.test_talk import make_args

    ws = SimpleNamespace(headers={}, client_state=None, application_state=None)
    transport = FastAPIWebsocketTransport(ws, FastAPIWebsocketParams(
        audio_in_enabled=True, audio_out_enabled=True, serializer=phone.phone_serializer(), allowed_origins=[]))
    camera = CameraState()
    usage = SimpleNamespace(remaining=lambda: 1000, add=lambda n: None)
    worker = talk.build_pipeline(make_args(), camera, talk.TurnLog(None, 0.0, camera), None, usage,
                                 transport=transport)
    assert worker is not None


def test_phone_camera_py_sets_the_phone_mode(monkeypatch):
    import phone_camera

    seen = {}
    monkeypatch.setattr(phone_camera, "load_env_files", lambda: None)
    monkeypatch.setattr(phone_camera, "parse_args", lambda: SimpleNamespace(stream_video="x.mp4"))
    monkeypatch.setattr(phone_camera, "run_stream", lambda args: seen.update(vars(args)))
    phone_camera.main()
    assert seen["phone"] is True


def test_the_page_file_is_next_to_phone_py():
    assert os.path.isfile(phone.PAGE)
