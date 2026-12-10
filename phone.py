"""Your phone as the camera, microphone and speaker (python phone_camera.py).

    phone browser ──camera frames──► this computer ──► Qwen automatic descriptions (as with a webcam)
                  ──microphone─────► Pipecat: Silero ► ElevenLabs speech-to-text ► Qwen ► ElevenLabs voice
                  ◄──answer voice──┘
                  ◄──descriptions, what was heard and answered, status (shown on the phone)

Everything runs on this computer exactly as with the webcam (live_camera.py, talk.py, the
knowledge base): the phone only sends its camera and microphone and plays the answers.

A small web server (FastAPI) runs here on PHONE_PORT, on this computer only (127.0.0.1). Phones
only allow the camera and microphone on an https page, so a Cloudflare quick tunnel
(cloudflared, free, no account) gives it a public https address. The link holds a random key
made at each start: without it the page and the connections are refused.

The phone page (phone_page.html) sends JPEG frames and commands over /ws/ctl, and 16 kHz
microphone sound over /ws/audio, which is the input and output of the same Pipecat pipeline
the webcam uses (talk.build_pipeline) with a websocket instead of the computer's sound card.
"""

import asyncio
import functools
import json
import os
import queue
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time

import cv2
import numpy as np

from talk import DEFAULT_VOICE_ID, Talk, TalkUnavailable, build_pipeline, talk_parts

HERE = os.path.dirname(os.path.abspath(__file__))
PAGE = os.path.join(HERE, "phone_page.html")
WIRE_IN_RATE = 16000              # microphone sound from the phone: 16-bit mono PCM
WIRE_OUT_RATE = 24000             # answer voice to the phone: 16-bit mono PCM
STALE_S = 3.0                     # no new frame for this long = the phone stopped sending
TUNNEL_URL = re.compile(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com")
COMMAND_KEYS = {"describe": " ", "auto": "a", "mute": "m"}     # phone buttons = the window's keys
CLOUDFLARED_PLACES = (r"C:\Program Files (x86)\cloudflared\cloudflared.exe",
                      r"C:\Program Files\cloudflared\cloudflared.exe")


class PhoneLink:
    """The web server the phone talks to. It runs in its own thread with its own event loop;
    the window loop reads frames from it and sends it what to show."""

    def __init__(self, port: int = 8765, fps: float = 4, side: int = 480, key: str | None = None) -> None:
        self.port, self.fps, self.side = int(port), float(fps), int(side)
        self.key = key or secrets.token_urlsafe(9)
        self.public_url: str | None = None
        self.talk: PhoneTalk | None = None
        self.voice_pending = False                       # voice is starting: the microphone waits for it
        self.loop: asyncio.AbstractEventLoop | None = None
        self.ctl = None                                  # the phone page's control websocket
        self.server = self.thread = self.tunnel = None
        self._frames = threading.Condition()
        self._jpeg = b""
        self._frame_n = 0
        self._frame_at = 0.0
        self._keys: queue.Queue[str] = queue.Queue()
        self._sent: dict | None = None
        self._sent_at = 0.0

    # ------------------------------------------------------------------ the web server
    def key_ok(self, key: str | None) -> bool:
        return bool(key) and secrets.compare_digest(str(key), self.key)

    def app(self):
        from fastapi import FastAPI, WebSocket
        from fastapi.responses import HTMLResponse

        app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
        with open(PAGE, encoding="utf-8") as f:
            page = f.read()

        @app.get("/")
        async def index(key: str = ""):
            if not self.key_ok(key):
                return HTMLResponse("<h1>Wrong or missing key</h1><p>Open the full link printed on the "
                                    "computer (it ends with ?key=...).</p>", status_code=403)
            return HTMLResponse(page, headers={"Cache-Control": "no-store"})

        @app.websocket("/ws/ctl")
        async def control(ws: WebSocket, key: str = ""):
            if not self.key_ok(key):
                await ws.close(code=4403)
                return
            await ws.accept()
            self.loop = asyncio.get_running_loop()
            old, self.ctl, self._sent = self.ctl, ws, None      # a reloaded page replaces the old one
            if old is not None:
                try:
                    await old.close()
                except Exception:
                    pass
            await ws.send_json({"type": "hello", "fps": self.fps, "side": self.side,
                                "audio_in_rate": WIRE_IN_RATE, "audio_out_rate": WIRE_OUT_RATE})
            print("Phone connected.", flush=True)
            try:
                while True:
                    message = await ws.receive()
                    if message.get("type") == "websocket.disconnect":
                        break
                    if message.get("bytes"):
                        self.put_jpeg(message["bytes"])
                    elif message.get("text"):
                        self.command(message["text"])
            except Exception:
                pass
            finally:
                if self.ctl is ws:
                    self.ctl = None
                    print("Phone disconnected (it can reconnect with the same link).", flush=True)

        @app.websocket("/ws/audio")
        async def audio(ws: WebSocket, key: str = ""):
            if not self.key_ok(key):
                await ws.close(code=4403)
                return
            await ws.accept()
            for _ in range(600):                     # the phone can connect before voice has started
                if self.talk is not None or not self.voice_pending:
                    break
                await asyncio.sleep(0.1)
            if self.talk is None:
                await ws.close(code=4000)            # voice is off: the page stops asking
                return
            await self.talk.run_connection(ws)

        return app

    def start(self, wait_s: float = 15) -> None:
        """Start the web server in a background thread (127.0.0.1 only: the tunnel reaches it)."""
        import uvicorn

        config = uvicorn.Config(self.app(), host="127.0.0.1", port=self.port, log_level="warning",
                                access_log=False, ws_max_size=4 * 1024 * 1024)
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.monotonic() + wait_s
        while not self.server.started:
            if not self.thread.is_alive() or time.monotonic() > deadline:
                sys.exit(f"The phone server could not start on port {self.port} (is another copy running? "
                         "Change PHONE_PORT in settings.py).")
            time.sleep(0.05)

    def link(self, base: str | None = None) -> str:
        return f"{(base or self.public_url or f'http://localhost:{self.port}').rstrip('/')}/?key={self.key}"

    def close(self) -> None:
        if self.tunnel is not None:
            self.tunnel.terminate()
        if self.server is not None:
            self.server.should_exit = True
        if self.thread is not None:
            self.thread.join(5)

    # ------------------------------------------------------------------ frames from the phone
    def put_jpeg(self, data: bytes) -> bool:
        """Keep the newest JPEG as it came. It is decoded by next_frame (the window loop's thread),
        not here: this runs on the server loop, which also carries the voice."""
        if not data.startswith(b"\xff\xd8"):
            return False
        with self._frames:
            self._jpeg, self._frame_at = data, time.monotonic()
            self._frame_n += 1
            self._frames.notify_all()
        return True

    def next_frame(self, after: int, timeout: float) -> tuple[int, np.ndarray | None]:
        """The newest frame if it is newer than number `after` (waits up to timeout), else None."""
        with self._frames:
            self._frames.wait_for(lambda: self._frame_n > after, timeout)
            if self._frame_n <= after:
                return after, None
            n, data = self._frame_n, self._jpeg
        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        return (n, frame) if frame is not None else (after, None)

    @property
    def connected(self) -> bool:
        return self.ctl is not None

    def fresh(self) -> bool:
        """The phone sent a frame in the last STALE_S seconds."""
        return self._frame_n > 0 and time.monotonic() - self._frame_at < STALE_S

    # ------------------------------------------------------------------ commands and state
    def command(self, text: str) -> None:
        try:
            message = json.loads(text)
        except ValueError:
            return
        kind = message.get("type")
        if kind == "key" and message.get("key") in COMMAND_KEYS:
            self._keys.put(COMMAND_KEYS[message["key"]])
        elif kind == "ask" and isinstance(message.get("text"), str):
            if self.talk is None or not self.talk.ask_text(message["text"][:500]):
                print("Typed question not sent: the phone's voice is not connected.", flush=True)

    def take_keys(self) -> list[str]:
        keys = []
        while True:
            try:
                keys.append(self._keys.get_nowait())
            except queue.Empty:
                return keys

    def publish(self, analysis=None, analysing: bool = False, error: str | None = None,
                auto: bool = True, talk=None, min_gap_s: float = 0.15) -> dict | None:
        """Send the phone what to show, when it changed (at most every min_gap_s).
        Returns what was sent, or None."""
        voice = talk.phone_state() if talk is not None and hasattr(talk, "phone_state") else \
            {"state": "off", "text": "Voice is off (see the computer)"}
        state = {"type": "state", "analysing": analysing, "auto": auto, "error": error,
                 "description": analysis.description if analysis is not None else "",
                 "objects": list(analysis.objects)[:12] if analysis is not None else [],
                 "latency_s": round(analysis.latency_s, 1) if analysis is not None and analysis.latency_s else None,
                 "voice": voice, "lines": list(talk.camera.lines) if talk is not None else []}
        now = time.monotonic()
        if self.ctl is None or self.loop is None or state == self._sent or now - self._sent_at < min_gap_s:
            return None
        self._sent, self._sent_at = state, now
        future = asyncio.run_coroutine_threadsafe(self._send(self.ctl, state), self.loop)
        future.add_done_callback(lambda f: f.exception())       # a closed page is not an error
        return state

    @staticmethod
    async def _send(ws, state: dict) -> None:
        await ws.send_json(state)


class PhoneCamera:
    """Reads the phone's frames like cv2.VideoCapture reads a webcam (read/get/release)."""

    def __init__(self, link: PhoneLink) -> None:
        self.link = link
        self._n = 0
        self._last: np.ndarray | None = None
        self.stale = False                    # True while the phone sends nothing (locked, closed)

    def isOpened(self) -> bool:
        return True

    def read(self, timeout: float = 1.0):
        n, frame = self.link.next_frame(self._n, timeout)
        if frame is not None:
            self._n, self._last, self.stale = n, frame, False
            return True, frame
        self.stale = not self.link.fresh()
        return (self._last is not None), self._last

    def get(self, prop) -> float:
        return self.link.fps if prop == cv2.CAP_PROP_FPS else 0.0

    def release(self) -> None:
        self.link.close()

    def wait_for_phone(self, show: bool) -> None:
        """Until the first frame arrives: the link (and QR code) in the terminal and, with DISPLAY on,
        in a window. q/Esc or Ctrl+C quits."""
        screen = waiting_screen(self.link.link()) if show else None
        while True:
            n, frame = self.link.next_frame(self._n, 0.1)
            if frame is not None:
                self._n, self._last = n, frame
                break
            if screen is not None:
                cv2.imshow("Qwen live camera", screen)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    self.link.close()
                    sys.exit("Stopped before the phone connected.")
        print("The phone camera is on.", flush=True)


class PhoneTalk(Talk):
    """The conversation, with the phone's microphone and speaker instead of the computer's.
    Each phone connection runs the same Pipecat pipeline as the webcam (talk.build_pipeline)."""

    def __init__(self, args, camera, log, kb, usage, link: PhoneLink, build=build_pipeline) -> None:
        super().__init__(camera, log, None, link.thread, [])
        self.args, self.kb, self.usage, self.link, self.build = args, kb, usage, link, build

    async def run_connection(self, ws) -> None:
        """Run the pipeline for one phone connection, until the phone disconnects."""
        from pipecat.transports.websocket.fastapi import (
            FastAPIWebsocketParams,
            FastAPIWebsocketTransport,
        )
        from pipecat.workers.runner import WorkerRunner

        if self.worker is not None:                      # a reloaded page replaces the old one
            await self.worker.cancel()
        transport = FastAPIWebsocketTransport(ws, FastAPIWebsocketParams(
            audio_in_enabled=True, audio_out_enabled=True, serializer=phone_serializer(),
            audio_out_10ms_chunks=8, allowed_origins=[], session_timeout=None))
        try:
            worker = self.build(self.args, self.camera, self.log, self.kb, self.usage, transport=transport)
        except TalkUnavailable as exc:
            self.camera.error = str(exc)
            print(f"Voice is off: {exc}", file=sys.stderr, flush=True)
            await ws.close(code=4000)
            return

        @transport.event_handler("on_client_disconnected")
        async def gone(_transport, _ws):
            await worker.cancel()

        self.worker, self._loop[:] = worker, [asyncio.get_running_loop()]
        self.camera.error = None
        print("Phone microphone connected: just talk.", flush=True)
        try:
            await WorkerRunner(handle_sigint=False).run(worker)
        except Exception as exc:
            self.camera.error = str(exc)
            print(f"Voice stopped: {exc}", file=sys.stderr, flush=True)
        finally:
            if self.worker is worker:
                self.worker = None
                self.camera.connected = False
                if self.camera.bot_speaking:
                    self.camera.bot_stopped()

    def ask_text(self, text: str) -> bool:
        return self.worker is not None and super().ask_text(text)

    def phone_state(self) -> dict:
        """What the phone shows about the voice."""
        c = self.camera
        if c.error:
            state, text = "error", f"Voice error: {c.error[:80]}"
        elif self.worker is None or not c.connected:
            state, text = "connecting", "Connecting the microphone..."
        elif c.mic_muted:
            state, text = "muted", "Mic muted"
        elif c.bot_speaking:
            state, text = "speaking", "i-bot is speaking"
        elif self.log.question:
            state, text = "thinking", "Thinking..."
        elif c.question_frame is not None:
            state, text = "hearing", "Listening to you..."
        else:
            state, text = "listening", "Listening: just talk"
        return {"state": state, "text": text}

    def overlay(self):
        lines, text, color = super().overlay()
        if self.worker is None and not self.camera.error:
            text = "voice: waiting for the phone"
        return lines, text, color

    def close(self, wait_s: float = 5) -> None:
        if self.worker is not None and self._loop:
            try:
                asyncio.run_coroutine_threadsafe(self.worker.cancel(), self._loop[0]).result(wait_s)
            except Exception:
                pass


@functools.cache
def _serializer_class():
    from pipecat.frames.frames import InputAudioRawFrame, OutputAudioRawFrame
    from pipecat.serializers.base_serializer import FrameSerializer

    class PhoneSerializer(FrameSerializer):
        """Plain 16-bit mono PCM both ways: 16 kHz from the phone, 24 kHz to it. Text is ignored."""

        def __init__(self) -> None:
            super().__init__(FrameSerializer.InputParams(audio_in_sample_rate=WIRE_IN_RATE,
                                                         audio_out_sample_rate=WIRE_OUT_RATE))

        async def serialize(self, frame):
            if isinstance(frame, OutputAudioRawFrame) and frame.audio:
                return await self._resample_audio_out(frame)
            return None

        async def deserialize(self, data):
            if not isinstance(data, (bytes, bytearray)) or len(data) < 2:
                return None
            audio = await self._resample_audio_in(bytes(data[:len(data) - len(data) % 2]))
            return InputAudioRawFrame(audio=audio, sample_rate=self._sample_rate or WIRE_IN_RATE, num_channels=1)

    return PhoneSerializer


def phone_serializer():
    return _serializer_class()()


# ============================ tunnel and QR code ======================================

def find_cloudflared() -> str | None:
    found = shutil.which("cloudflared")
    if found:
        return found
    return next((p for p in CLOUDFLARED_PLACES if os.path.isfile(p)), None)


def start_tunnel(port: int, wait_s: float = 45, exe: str | None = None) -> tuple[subprocess.Popen | None, str | None]:
    """A Cloudflare quick tunnel to 127.0.0.1:port. Returns (process, https address), or (None, None)
    when cloudflared is not installed, or (process, None) when no address came in time."""
    exe = exe or find_cloudflared()
    if not exe:
        return None, None
    proc = subprocess.Popen([exe, "tunnel", "--no-autoupdate", "--url", f"http://127.0.0.1:{port}"],
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                            encoding="utf-8", errors="replace")
    found: queue.Queue[str] = queue.Queue()

    def read() -> None:                       # keep reading, or cloudflared blocks on a full pipe
        for line in proc.stdout:
            match = TUNNEL_URL.search(line)
            if match:
                found.put(match.group(0))

    threading.Thread(target=read, daemon=True).start()
    try:
        return proc, found.get(timeout=wait_s)
    except queue.Empty:
        return proc, None


def qr_matrix(text: str) -> list[list[bool]] | None:
    try:
        import qrcode
    except ImportError:
        return None
    qr = qrcode.QRCode(border=2)
    qr.add_data(text)
    qr.make(fit=True)
    return qr.get_matrix()


def print_qr(text: str) -> None:
    """The link as a QR code in the terminal (needs the qrcode package and a terminal that can draw it)."""
    matrix = qr_matrix(text)
    if matrix is None:
        print("(pip install qrcode to get a QR code to scan)", flush=True)
        return
    rows = []
    for y in range(0, len(matrix), 2):                 # two rows of the code per line of text
        top, bottom = matrix[y], matrix[y + 1] if y + 1 < len(matrix) else [False] * len(matrix[y])
        rows.append("".join(" " if t and b else "▄" if t else "▀" if b else "█" for t, b in zip(top, bottom, strict=True)))
    try:
        print("\n".join(rows), flush=True)
    except UnicodeEncodeError:
        print("(the terminal cannot draw the QR code: open the link above on the phone instead)", flush=True)


def waiting_screen(link: str, size: int = 720) -> np.ndarray:
    """A window picture: the QR code of the link and what to do."""
    screen = np.full((size, int(size * 1.75), 3), 255, np.uint8)
    matrix = qr_matrix(link)
    if matrix is not None:
        code = np.where(np.array(matrix), 0, 255).astype(np.uint8)
        side = size - 160
        code = cv2.resize(code, (side, side), interpolation=cv2.INTER_NEAREST)
        screen[40:40 + side, 40:40 + side] = code[:, :, None]
    x = size - 80 if matrix is not None else 40
    text = ["Scan with the phone camera", "(or open the link printed", "in the terminal)", "",
            "Tap the orange button, allow", "the camera and microphone.", "", "Waiting for the phone...",
            "q = quit"]
    for i, line in enumerate(text):
        cv2.putText(screen, line, (x, 90 + 48 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (110, 58, 30), 2, cv2.LINE_AA)
    return screen


# ============================ start-up (used by live_camera.run_stream) ===============

def open_phone(args) -> PhoneCamera:
    """Start the server (and tunnel), print the link, and wait until the phone sends its camera."""
    try:
        import fastapi  # noqa: F401
        import uvicorn  # noqa: F401
    except ImportError:
        sys.exit("The phone mode needs FastAPI and uvicorn: pip install -r requirements.txt")
    link = PhoneLink(args.phone_port, args.phone_fps, args.phone_side)
    link.voice_pending = bool(args.voice)            # run_stream starts it once the camera is on
    link.start()
    if args.phone_tunnel == "cloudflared":
        print("Starting the Cloudflare tunnel (a few seconds)...", flush=True)
        link.tunnel, link.public_url = start_tunnel(link.port)
        if link.tunnel is None:
            print("cloudflared is not installed, so the phone cannot reach this computer yet.\n"
                  "Install it once (PowerShell):  winget install --id Cloudflare.cloudflared\n"
                  "then open a NEW terminal and run this again. Or start your own tunnel to "
                  f"http://localhost:{link.port} and set PHONE_TUNNEL = 'none'.", file=sys.stderr, flush=True)
        elif link.public_url is None:
            print("The tunnel gave no address in time. Check the internet connection, or start your own "
                  f"tunnel to http://localhost:{link.port} and set PHONE_TUNNEL = 'none'.", file=sys.stderr, flush=True)
    if link.public_url:
        print("\nOpen this link on your phone (Chrome on Android, Safari on iPhone):\n"
              f"    {link.link()}\n", flush=True)
        print_qr(link.link())
        print("A new tunnel address can take up to a minute to work. Keep the link private: it opens "
              "your camera session.", flush=True)
    else:
        print("\nWith your own https tunnel (e.g. ngrok http "
              f"{link.port}), open: <its https address>/?key={link.key}\n"
              f"On this computer only: {link.link()}", flush=True)
    camera = PhoneCamera(link)
    camera.wait_for_phone(show=not args.no_display)
    return camera


def start_phone_talk(args, log_path: str | None, started: float, link: PhoneLink,
                     build=build_pipeline) -> PhoneTalk | None:
    """The conversation for the phone, or None (reason printed) when voice cannot run."""
    parts = talk_parts(args, log_path, started, pause_on_question=False)
    if parts is None:
        link.voice_pending = False
        return None
    camera, log, kb, usage = parts
    talk = PhoneTalk(args, camera, log, kb, usage, link, build)
    link.talk, link.voice_pending = talk, False
    print(f"Voice: through the phone (headphones on the phone are best). Voice "
          f"{args.voice_id or DEFAULT_VOICE_ID + ' (default)'}, speech model {args.tts_model}.", flush=True)
    return talk
