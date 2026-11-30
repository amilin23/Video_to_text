"""Option A test: talk live to an ElevenLabs Agent that uses our Qwen as its brain.

    microphone ⇄ ElevenLabs Agent (speech-to-text -> Qwen as Custom LLM -> text-to-speech) ⇄ speaker
    camera -> Qwen description every few seconds -> sent into the conversation as context

There is no V key: the conversation is open the whole time, like a call. ElevenLabs hears you,
our Qwen answers (set up once as the agent's Custom LLM in the ElevenLabs dashboard), and the
answer is spoken with the agent's voice. Qwen cannot see the camera inside the agent, so this
script describes the camera with the normal Qwen vision call and sends each description to the
agent as a "contextual update" (text the agent knows about, without it being a question).

Usage:
    python agent_session.py

Settings: KEYS, CAMERA / STREAM_VIDEO, INTERVAL, FRAMES ... in settings.py (the same as live_camera.py).
Needs in .env.<KEYS>: ELEVENLABS_API_KEY and ELEVENLABS_AGENT_ID. Needs: pip install elevenlabs

Keys in the window:
    space  describe the camera now (and send it to the agent)
    a      automatic descriptions on/off
    m      mute / unmute your microphone
    q/Esc  end the conversation

Use headphones: through speakers the agent hears its own voice and interrupts itself.
"""

from __future__ import annotations

import os
import queue
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

from config import HERE, VIDEO_FOLDER, output_paths, parse_args
from live_camera import AnalysisWorker, append_log, draw_overlay, fmt_time, make_client, open_writer
from qwen_client import Analysis
from voice import VoiceError, _sounddevice

WINDOW = "ElevenLabs Agent + Qwen camera"
AGENT_FOLDER = os.path.join(HERE, "results_agent")
RATE = 16000                 # the agent's audio: 16 kHz, 16-bit mono PCM, both ways
INPUT_BLOCK = 4000           # 250 ms of microphone audio per chunk sent


def context_text(analysis: Analysis, seconds: float) -> str:
    """The text sent into the conversation for one camera description."""
    objects = ", ".join(analysis.objects) or "nothing specific"
    return (f"Camera update at {fmt_time(seconds)}: visible objects: {objects}. "
            f"What is happening: {analysis.description} "
            "(This is what the camera shows right now. Use it to answer questions about what you see.)")


class SoundDeviceAudio:
    """Microphone and speaker for the ElevenLabs Conversation, using sounddevice (no PyAudio).

    The SDK calls start(), output(), interrupt() and stop(). Audio is 16 kHz 16-bit mono both ways.
    """

    def __init__(self, on_output=None) -> None:
        self.muted = False
        self.on_output = on_output          # called with each chunk the agent speaks
        self._queue: queue.Queue[bytes] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._in = self._out = None

    def start(self, input_callback) -> None:
        sd = _sounddevice()

        def on_input(indata, frames, t, status) -> None:
            data = bytes(indata)
            input_callback(bytes(len(data)) if self.muted else data)   # muted = silence

        try:
            self._in = sd.RawInputStream(samplerate=RATE, channels=1, dtype="int16",
                                         blocksize=INPUT_BLOCK, callback=on_input)
            self._out = sd.RawOutputStream(samplerate=RATE, channels=1, dtype="int16")
            self._in.start()
            self._out.start()
        except Exception as exc:
            raise VoiceError(f"Could not open the microphone or speaker: {exc}") from exc
        self._stop.clear()
        self._thread = threading.Thread(target=self._play, daemon=True)
        self._thread.start()

    def _play(self) -> None:
        while not self._stop.is_set():
            try:
                chunk = self._queue.get(timeout=0.25)
            except queue.Empty:
                continue
            self._out.write(chunk)

    def output(self, audio: bytes) -> None:
        if self.on_output:
            self.on_output(audio)
        self._queue.put(audio)

    def interrupt(self) -> None:
        """You started talking over the agent: drop what it hasn't said yet."""
        try:
            while True:
                self._queue.get_nowait()
        except queue.Empty:
            pass

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(2)
        for stream in (self._in, self._out):
            if stream is not None:
                stream.stop()
                stream.close()
        self._in = self._out = None


class AgentLog:
    """Keeps the conversation for the screen and writes it to results_agent/<source>_<time>.jsonl.

    Timing: response_s = from your words being transcribed to the agent's text answer,
    to_first_audio_s = from your words being transcribed to the first sound of the answer.
    """

    def __init__(self, path: str | None, started: float) -> None:
        self.path, self.started = path, started
        self.lines: deque[str] = deque(maxlen=4)
        self._heard_at: float | None = None
        self._audio_pending = False
        self._lock = threading.Lock()

    def write(self, entry: dict) -> None:
        if self.path:
            with self._lock:
                append_log(self.path, {"elapsed_s": round(time.monotonic() - self.started, 2), **entry})

    def user(self, text: str) -> None:
        self._heard_at, self._audio_pending = time.monotonic(), True
        self.lines.append(f"You: {text}")
        print(f"\nYou:   {text}", flush=True)
        self.write({"type": "user", "text": text})

    def agent(self, text: str) -> None:
        self.lines.append(f"Agent: {text}")
        print(f"Agent: {text}", flush=True)
        entry = {"type": "agent", "text": text}
        if self._heard_at is not None:
            entry["response_s"] = round(time.monotonic() - self._heard_at, 2)
        self.write(entry)

    def audio(self, _chunk: bytes) -> None:
        if self._audio_pending and self._heard_at is not None:
            self._audio_pending = False
            self.write({"type": "first_audio", "to_first_audio_s": round(time.monotonic() - self._heard_at, 2)})

    def ended(self, details) -> None:
        reason = getattr(details, "reason", details)
        message = getattr(details, "message", None)
        print(f"Conversation ended: {reason}" + (f" ({message})" if message else ""), flush=True)
        self.write({"type": "end", "reason": str(reason), **({"message": str(message)} if message else {})})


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


def make_conversation(args, agent_id: str, audio: SoundDeviceAudio, log: AgentLog):
    """The live ElevenLabs Agent conversation (not started yet)."""
    try:
        from elevenlabs.client import ElevenLabs as ElevenLabsClient
        from elevenlabs.conversational_ai.conversation import Conversation, ConversationInitiationData
    except ImportError:
        sys.exit("agent_session.py needs the ElevenLabs package: pip install elevenlabs")
    client = ElevenLabsClient(api_key=args.elevenlabs_key)
    # Sent to our Qwen with every turn, if "Custom LLM extra body" is on in the agent's settings:
    # the same EXTRA_BODY as the app (by default: thinking off, for faster answers).
    config = ConversationInitiationData(extra_body=dict(args.extra_body or {}))
    return Conversation(client, agent_id, requires_auth=True, audio_interface=audio, config=config,
                        callback_user_transcript=log.user, callback_agent_response=log.agent,
                        callback_disconnect=log.ended)


def run_agent(args, agent_id: str) -> None:
    cap, video_file, play_fps = open_source(args)
    client = make_client(args)                   # Qwen, only for the camera descriptions
    worker = AnalysisWorker(client)
    source = os.path.splitext(os.path.basename(video_file))[0] if video_file else f"webcam{args.camera}"
    video_out, log_path = output_paths(AGENT_FOLDER, source)
    started = time.monotonic()
    log = AgentLog(log_path, started)
    # The window (video + camera description + conversation) is recorded by the clock, like
    # live_camera.py's stream mode, so the saved video plays back at real speed. It has no sound.
    rec_fps = cap.get(cv2.CAP_PROP_FPS)
    rec_fps = rec_fps if 1 <= rec_fps <= 60 else 20.0
    writer = None
    written = 0
    rec_start = 0.0
    audio = SoundDeviceAudio(on_output=log.audio)
    conversation = make_conversation(args, agent_id, audio, log)

    buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=args.frames)
    current: Analysis | None = None
    error: str | None = None
    auto = args.interval > 0
    manual = False
    last_sample = last_activity = float("-inf")
    frames_read = 0

    shown = f"video {os.path.basename(video_file)}" if video_file else f"camera {args.camera}"
    print(f"Agent session: {shown}, camera descriptions by {args.model}, agent {agent_id}.\n"
          f"Recording to {video_out}\nJust talk (use headphones). "
          + ("Space = describe now, a = auto, m = mute mic, q = quit." if not args.no_display else "Ctrl+C to stop."),
          flush=True)
    conversation.start_session()

    def send(analysis: Analysis) -> None:
        nonlocal current, error
        current, error = analysis, None
        text = context_text(analysis, time.monotonic() - started)
        try:
            conversation.send_contextual_update(text)
        except RuntimeError:                      # not connected yet: the next description will go
            log.write({"type": "context_skipped", "reason": "not connected yet"})
            return
        print(f"[camera] {analysis.description}", flush=True)
        log.write({"type": "context", "objects": analysis.objects, "description": analysis.description,
                   "latency_s": round(analysis.latency_s, 2)})

    try:
        while True:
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
            if now - last_sample >= args.frame_gap:
                buffer.append((now, frame.copy()))
                last_sample = now

            for item in worker.drain():
                last_activity = time.monotonic()
                if isinstance(item, Exception):
                    error = str(item)
                    print(f"Camera description failed: {error}", file=sys.stderr, flush=True)
                else:
                    send(item)

            due = auto and len(buffer) == buffer.maxlen and now - last_activity >= args.interval
            if (due or manual) and buffer and not worker.busy:
                worker.submit([f for _, f in buffer], buffer[-1][0] - buffer[0][0],
                              current.description if current else None, None)
                last_activity, manual = now, False

            if worker.busy:
                status, color = "Describing the camera...", (0, 255, 255)
            elif error:
                status, color = f"Error: {error[:80]}", (0, 0, 255)
            else:
                status, color = f"Agent live  {fmt_time(now - started)}", (0, 255, 0)
            mic = "mic MUTED (m)" if audio.muted else "mic on: just talk"
            display = frame.copy()
            draw_overlay(display, current, status, color, list(log.lines) or None, mic,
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
                if char == " ":
                    manual = True
                elif char == "a":
                    auto, last_activity = not auto, now
                elif char == "m":
                    audio.muted = not audio.muted
                    print("Microphone muted." if audio.muted else "Microphone on.", flush=True)

            if args.max_runtime and now - started >= args.max_runtime:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        conversation.end_session()
        conversation_id = conversation.wait_for_session_end()
        if conversation_id:
            log.write({"type": "conversation_id", "id": conversation_id})
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    print(f"Saved {video_out}\n      {log_path}", flush=True)


def main() -> None:
    args = parse_args()
    if not args.elevenlabs_key:
        sys.exit(f"Set ELEVENLABS_API_KEY in .env.{args.keys}.")
    agent_id = os.environ.get("ELEVENLABS_AGENT_ID")
    if not agent_id:
        sys.exit(f"Set ELEVENLABS_AGENT_ID in .env.{args.keys} (the agent's ID from the ElevenLabs dashboard).")
    run_agent(args, agent_id)


if __name__ == "__main__":
    main()
