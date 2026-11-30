"""Option C test: a live session with a Gemini realtime model (Gemini Live API).

    microphone (continuous)  ──┐
                               ├──► one open WebSocket to Gemini Live ──► spoken answer ──► speaker
    camera, ~1 frame a second ─┘

There is no V key and no separate speech-to-text or text-to-speech: Gemini hears the microphone,
sees the camera and answers out loud by itself, like a video call. You can talk over it to
interrupt. Qwen and ElevenLabs are not used here.

Usage:
    python live_session.py

Settings in settings.py: LIVE_MODEL, LIVE_VOICE, LIVE_FPS, plus CAMERA / STREAM_VIDEO, MAX_SIDE,
LANGUAGE, CHAT_PROMPT, DISPLAY, MAX_RUNTIME (the same as live_camera.py).
Needs GEMINI_API_KEY in .env.<KEYS> (a key from aistudio.google.com) and: pip install google-genai

LIVE_INTERRUPT = False (default): Gemini always finishes its answer, and your microphone is paused
while it speaks. True: you can talk over it to interrupt (use headphones, or it hears itself).

Keys in the window:
    m      mute / unmute your microphone
    q/Esc  end the session

Use headphones: through speakers Gemini hears its own voice and interrupts itself.
"""

from __future__ import annotations

import asyncio
import os
import queue
import sys
import threading
import time
from collections import deque

import cv2

from config import HERE, VIDEO_FOLDER, output_paths, parse_args
from live_camera import append_log, draw_overlay, fmt_time, open_writer
from qwen_client import LANGUAGE_HINTS, Analysis
from voice import VoiceError, _sounddevice

WINDOW = "Gemini Live"
LIVE_FOLDER = os.path.join(HERE, "results_live")
MIC_RATE = 16000             # Gemini Live input: 16 kHz, 16-bit mono PCM
SPEAKER_RATE = 24000         # Gemini Live output: 24 kHz, 16-bit mono PCM
MIC_BLOCK = 1600             # 100 ms of microphone audio per chunk sent

LIVE_PROMPT = (
    "You are a voice assistant for field technicians, in a live video call. You hear the user and "
    "see their camera. Answer out loud in one to three short sentences, in plain words. Use what the "
    "camera shows right now. If the camera does not show what is asked, or you are unsure, say so "
    "briefly instead of guessing. Never invent equipment models, settings or procedures."
)


def jpeg_bytes(frame, max_side: int = 640, quality: int = 80) -> bytes:
    """Shrink a frame so its longest side is at most max_side and encode it as JPEG."""
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode frame as JPEG")
    return buf.tobytes()


class LiveAudio:
    """Microphone in (16 kHz) and speaker out (24 kHz) with sounddevice. Muted = nothing is sent.

    hold_mic_while_speaking: the microphone is not sent while Gemini's answer plays (and for a moment
    after), so Gemini cannot hear its own voice from the speakers and cut itself off.
    """

    TAIL_S = 0.5                 # keep the microphone paused this long after the last sound

    def __init__(self, hold_mic_while_speaking: bool = True) -> None:
        self.muted = False
        self.hold = hold_mic_while_speaking
        self._audio_ends = 0.0       # when the queued answer audio will have finished playing
        self._play: queue.Queue[bytes] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._in = self._out = None

    def start(self, on_mic) -> None:
        sd = _sounddevice()

        def on_input(indata, frames, t, status) -> None:
            if not self.muted and not self.speaking:
                on_mic(bytes(indata))

        try:
            self._in = sd.RawInputStream(samplerate=MIC_RATE, channels=1, dtype="int16",
                                         blocksize=MIC_BLOCK, callback=on_input)
            self._out = sd.RawOutputStream(samplerate=SPEAKER_RATE, channels=1, dtype="int16")
            self._in.start()
            self._out.start()
        except Exception as exc:
            raise VoiceError(f"Could not open the microphone or speaker: {exc}") from exc
        self._stop.clear()
        self._thread = threading.Thread(target=self._player, daemon=True)
        self._thread.start()

    def _player(self) -> None:
        while not self._stop.is_set():
            try:
                chunk = self._play.get(timeout=0.25)
            except queue.Empty:
                continue
            self._out.write(chunk)

    @property
    def speaking(self) -> bool:
        """True while Gemini's answer is still playing (only when the microphone is held)."""
        return self.hold and time.monotonic() < self._audio_ends + self.TAIL_S

    def play(self, audio: bytes) -> None:
        seconds = len(audio) / (2 * SPEAKER_RATE)            # 16-bit mono
        self._audio_ends = max(time.monotonic(), self._audio_ends) + seconds   # plays after what is queued
        self._play.put(audio)

    def clear(self) -> None:
        """Gemini was interrupted: drop what it hasn't said yet."""
        try:
            while True:
                self._play.get_nowait()
        except queue.Empty:
            pass
        self._audio_ends = 0.0

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)
        for stream in (self._in, self._out):
            if stream is not None:
                stream.stop()
                stream.close()
        self._in = self._out = None


class Turns:
    """Collects what was said, for the screen and results_live/<source>_<time>.jsonl.

    after_speech_s: from the last word Gemini heard from you to the first sound of its answer
    (approximately the wait you notice; the words are timed as their transcript arrives).
    """

    def __init__(self, path: str | None, started: float) -> None:
        self.path, self.started = path, started
        self.lines: deque[str] = deque(maxlen=4)
        self.user = self.model = ""
        self._heard_at: float | None = None
        self._after_speech: float | None = None
        self.tokens = 0

    def write(self, entry: dict) -> None:
        if self.path:
            append_log(self.path, {"elapsed_s": round(time.monotonic() - self.started, 2), **entry})

    def heard(self, text: str) -> None:
        self.user += text
        self._heard_at, self._after_speech = time.monotonic(), None

    def said(self, text: str) -> None:
        self.model += text

    def audio(self) -> None:
        if self._heard_at is not None and self._after_speech is None:
            self._after_speech = time.monotonic() - self._heard_at

    def interrupted(self) -> None:
        self.write({"type": "interrupted", "partial": self.model.strip()})
        self.finish()

    def finish(self) -> None:
        user, model = self.user.strip(), self.model.strip()
        if user:
            self.lines.append(f"You: {user}")
            print(f"\nYou:    {user}", flush=True)
        if model:
            self.lines.append(f"Gemini: {model}")
            print(f"Gemini: {model}", flush=True)
        if user or model:
            entry = {"type": "turn", "question": user, "answer": model}
            if self._after_speech is not None:
                entry["after_speech_s"] = round(self._after_speech, 2)
            if self.tokens:
                entry["total_tokens"] = self.tokens
            self.write(entry)
        self.user = self.model = ""
        self._heard_at = self._after_speech = None


def handle_message(msg, audio: LiveAudio, turns: Turns) -> None:
    """One message from Gemini: audio to play, transcripts, interruptions, end of a turn."""
    if msg.usage_metadata and msg.usage_metadata.total_token_count:
        turns.tokens = msg.usage_metadata.total_token_count
    if msg.go_away is not None:
        print(f"Gemini will close the session soon (time left: {msg.go_away.time_left}).", flush=True)
        turns.write({"type": "go_away", "time_left": str(msg.go_away.time_left)})
    content = msg.server_content
    if content is None:
        return
    if content.model_turn and content.model_turn.parts:
        for part in content.model_turn.parts:
            if part.inline_data and part.inline_data.data:
                turns.audio()
                audio.play(part.inline_data.data)
    if content.input_transcription and content.input_transcription.text:
        turns.heard(content.input_transcription.text)
    if content.output_transcription and content.output_transcription.text:
        turns.said(content.output_transcription.text)
    if content.interrupted:
        audio.clear()
        turns.interrupted()
    if content.turn_complete:
        turns.finish()


def live_config(args):
    from google.genai import types

    prompt = (args.chat_prompt or LIVE_PROMPT) + " " + LANGUAGE_HINTS.get(args.language, LANGUAGE_HINTS["auto"])
    config = {
        "response_modalities": ["AUDIO"],
        "system_instruction": prompt,
        "input_audio_transcription": {},          # text of what you said, for the screen and the log
        "output_audio_transcription": {},         # text of what Gemini said
        "media_resolution": types.MediaResolution.MEDIA_RESOLUTION_LOW,   # fewer tokens per frame
        # Audio + video sessions are short without this; it keeps the session going by
        # dropping the oldest part of the conversation when it gets long.
        "context_window_compression": {"sliding_window": {}},
    }
    if not args.live_interrupt:
        # Gemini always finishes its answer: noise or its own voice from the speakers cannot cut it off.
        config["realtime_input_config"] = {"activity_handling": types.ActivityHandling.NO_INTERRUPTION}
    if args.live_voice:
        config["speech_config"] = {"voice_config": {"prebuilt_voice_config": {"voice_name": args.live_voice}}}
    return config


class LiveSession:
    """Runs the Gemini Live connection in a background thread with its own asyncio loop."""

    def __init__(self, args, api_key: str, audio: LiveAudio, turns: Turns, client=None) -> None:
        self.args, self.api_key, self.audio, self.turns = args, api_key, audio, turns
        self.client = client
        self.latest_jpeg: bytes | None = None      # set by the camera loop, sent about LIVE_FPS a second
        self.connected = threading.Event()
        self.stopping = threading.Event()
        self.error: str | None = None
        self.frames_sent = 0
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run_thread, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5) -> None:
        self.stopping.set()
        if self._thread is not None:
            self._thread.join(timeout)

    def _run_thread(self) -> None:
        try:
            asyncio.run(self.run())
        except Exception as exc:              # shown on screen and in the terminal
            self.error = str(exc)
            print(f"Live session error: {exc}", file=sys.stderr, flush=True)
            if "HTTP 404" in str(exc) or "HTTP 403" in str(exc):
                print("The Gemini Live address could not be opened. On a company network, WebSockets may be "
                      "blocked: try another network (e.g. a phone hotspot).", file=sys.stderr, flush=True)
            self.turns.write({"type": "error", "error": str(exc)})
        finally:
            self.stopping.set()

    async def run(self) -> None:
        from google import genai
        from google.genai import types

        # The Live API's WebSocket address includes the API version: pin it so a newer SDK
        # default cannot point at an address that does not exist (HTTP 404).
        client = self.client or genai.Client(api_key=self.api_key, http_options={"api_version": "v1beta"})
        loop = asyncio.get_running_loop()
        mic: asyncio.Queue[bytes] = asyncio.Queue(maxsize=50)

        def put(data: bytes) -> None:          # in the loop's thread; drop the oldest if it falls behind
            if mic.full():
                mic.get_nowait()
            mic.put_nowait(data)

        async with client.aio.live.connect(model=self.args.live_model, config=live_config(self.args)) as session:
            self.connected.set()
            self.turns.write({"type": "connected", "model": self.args.live_model})
            self.audio.start(lambda data: loop.call_soon_threadsafe(put, data))
            try:
                async def send_audio() -> None:
                    while True:
                        data = await mic.get()
                        await session.send_realtime_input(
                            audio=types.Blob(data=data, mime_type=f"audio/pcm;rate={MIC_RATE}"))

                async def send_video() -> None:
                    gap = 1 / max(self.args.live_fps, 0.1)
                    while True:
                        await asyncio.sleep(gap)
                        if self.latest_jpeg is not None:
                            await session.send_realtime_input(
                                video=types.Blob(data=self.latest_jpeg, mime_type="image/jpeg"))
                            self.frames_sent += 1

                async def receive() -> None:
                    while True:                        # receive() ends after each turn: start it again
                        async for msg in session.receive():
                            handle_message(msg, self.audio, self.turns)

                async def until_stopped() -> None:
                    while not self.stopping.is_set():
                        await asyncio.sleep(0.1)

                tasks = [asyncio.create_task(c()) for c in (send_audio, send_video, receive)]
                stopper = asyncio.create_task(until_stopped())
                done, _ = await asyncio.wait([*tasks, stopper], return_when=asyncio.FIRST_COMPLETED)
                for task in [*tasks, stopper]:
                    task.cancel()
                for task in done:
                    if task is not stopper and not task.cancelled() and task.exception():
                        raise task.exception()
            finally:
                self.audio.stop()


def open_source(args):
    """Webcam, or the STREAM_VIDEO file. Returns (capture, file path or None, playback fps or None)."""
    name = getattr(args, "stream_video", None)
    if name:
        path = name if os.path.isfile(name) else os.path.join(VIDEO_FOLDER, name)
        if not os.path.isfile(path):
            sys.exit(f"STREAM_VIDEO = {name!r} not found (looked in {VIDEO_FOLDER}).")
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            sys.exit(f"Could not open {path}.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        return cap, path, fps if 1 <= fps <= 240 else 25.0
    cap = cv2.VideoCapture(int(args.camera))
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. Check it is connected and not used by another app, "
                 "or set CAMERA = 1.")
    return cap, None, None


def run_live(args, api_key: str, client=None, audio: LiveAudio | None = None) -> None:
    cap, video_file, play_fps = open_source(args)
    source = os.path.splitext(os.path.basename(video_file))[0] if video_file else f"webcam{args.camera}"
    video_out, log_path = output_paths(LIVE_FOLDER, source)
    started = time.monotonic()
    # The window (camera + what was said) is recorded by the clock, like live_camera.py's stream mode,
    # so the saved video plays back at real speed. It has no sound.
    rec_fps = cap.get(cv2.CAP_PROP_FPS)
    rec_fps = rec_fps if 1 <= rec_fps <= 60 else 20.0
    writer = None
    written = 0
    rec_start = 0.0
    caption = Analysis([], "Live with Gemini: it hears you and sees this camera.", 0.0, "")
    turns = Turns(log_path, started)
    audio = audio or LiveAudio(hold_mic_while_speaking=not args.live_interrupt)
    live = LiveSession(args, api_key, audio, turns, client)

    shown = f"video {os.path.basename(video_file)}" if video_file else f"camera {args.camera}"
    print(f"Live session: {shown}, model {args.live_model}, about {args.live_fps:g} frame(s) a second.\n"
          f"Recording to {video_out}\nJust talk (use headphones). "
          + ("m = mute mic, q = quit." if not args.no_display else "Ctrl+C to stop."), flush=True)
    live.start()

    frames_read = 0
    last_jpeg = float("-inf")
    try:
        while not live.stopping.is_set():
            ok, frame = cap.read()
            if not ok:
                print("End of the video." if video_file else "Camera stopped sending frames.", file=sys.stderr)
                break
            if play_fps:                                # a file: play it at its real speed
                frames_read += 1
                delay = started + frames_read / play_fps - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            now = time.monotonic()
            if now - last_jpeg >= 1 / max(args.live_fps, 0.1):
                live.latest_jpeg = jpeg_bytes(frame, args.max_side)
                last_jpeg = now

            if live.error:
                status, color = f"Error: {live.error[:80]}", (0, 0, 255)
            elif live.connected.is_set():
                status, color = f"LIVE {fmt_time(now - started)}  {args.live_model}", (0, 255, 0)
            else:
                status, color = "Connecting to Gemini Live...", (0, 255, 255)
            mic = "mic MUTED (m)" if audio.muted else ("Gemini speaking" if audio.speaking else "mic on: just talk")
            display = frame.copy()
            draw_overlay(display, caption, status, color, list(turns.lines) or None, mic,
                         (0, 0, 255) if audio.muted else (0, 255, 0))

            # Record what is on screen
            if writer is None:
                writer = open_writer(video_out, rec_fps, display)
                rec_start = now
            due_frames = int((now - rec_start) * rec_fps) + 1
            while written < due_frames:
                writer.write(display)
                written += 1

            if not args.no_display:
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                char = chr(key).lower() if 0 < key < 128 else ""
                if char == "q" or key == 27:
                    break
                if char == "m":
                    audio.muted = not audio.muted
                    print("Microphone muted." if audio.muted else "Microphone on.", flush=True)

            if args.max_runtime and now - started >= args.max_runtime:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        live.stop()
        turns.finish()                                  # keep a half-finished turn
        turns.write({"type": "end", "frames_sent": live.frames_sent})
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    if live.error:
        print(f"Live session error: {live.error}", file=sys.stderr)
    print(f"Saved {video_out}\n      {log_path}", flush=True)


def main() -> None:
    args = parse_args()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        sys.exit(f"Set GEMINI_API_KEY in .env.{args.keys} (create a key at aistudio.google.com).")
    try:
        import google.genai  # noqa: F401
    except ImportError:
        sys.exit("live_session.py needs Google's package: pip install google-genai")
    run_live(args, api_key)


if __name__ == "__main__":
    main()
