"""Pipecat test: the normal Qwen + ElevenLabs method, rebuilt on the Pipecat framework.

    microphone ─► ElevenLabs realtime speech-to-text ─► Qwen (question + camera frame) ─► ElevenLabs voice ─► speaker
                  (Silero voice detection decides when you finished; every step streams into the next)

The same services as live_camera.py (your own Qwen provider and ElevenLabs), but connected by
Pipecat, a framework built for fast voice conversations: speech-to-text runs while you talk,
Qwen's answer is streamed into ElevenLabs' streaming text-to-speech over one open connection,
and Pipecat measures where the time goes. You just talk: no V key.

Usage:
    python pipecat_session.py

Settings: the same settings.py and .env.private (KEYS = 'private'). Used here: STREAM_VIDEO /
CAMERA, PAUSE_ON_QUESTION, CHAT_MAX_SIDE, CHAT_MAX_TOKENS, CHAT_PROMPT, LANGUAGE, EXTRA_BODY,
TEMPERATURE, VOICE_ID, TTS_MODEL, TTS_* voice settings, STT_KEYTERMS, LISTEN_SILENCE,
LISTEN_MIN_SPEECH_MS, LISTEN_FILTER_NOISE, MAX_RUNTIME, DISPLAY.
Needs: pip install -r requirements-pipecat.txt  (Pipecat with ElevenLabs, OpenAI, Silero, and PyAudio)

Keys in the window:
    m      mute / unmute your microphone
    q/Esc  end the session

Use headphones. Results: results_pipecat/<source>_<time>.mp4 (no sound) and .jsonl, where each turn has
after_speech_s (your last word -> first sound) and Pipecat's breakdown of where that time went.
"""

from __future__ import annotations

import asyncio
import functools
import os
import sys
import threading
import time
from collections import deque

import cv2
import numpy as np

from config import HERE, VIDEO_FOLDER, output_paths, parse_args
from live_camera import append_log, draw_overlay, fmt_time, open_writer
from qwen_client import CHAT_SYSTEM_PROMPT, LANGUAGE_HINTS, Analysis

WINDOW = "Pipecat: Qwen + ElevenLabs"
PIPECAT_FOLDER = os.path.join(HERE, "results_pipecat")
QUESTION_INTRO = "Here is the camera view at the moment the question was asked."
FREEZE_TIMEOUT_S = 15          # unpause the video if no answer started this long after you spoke


def jpeg_bytes(frame: np.ndarray, max_side: int = 448, quality: int = 80) -> tuple[bytes, tuple[int, int]]:
    """Shrink a frame (longest side = max_side) and JPEG it. Returns (bytes, (width, height))."""
    h, w = frame.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError("Could not encode frame as JPEG")
    return buf.tobytes(), (frame.shape[1], frame.shape[0])


class CameraState:
    """Shared between the camera window (main thread) and the Pipecat pipeline (its own thread)."""

    def __init__(self, pause_on_question: bool = False) -> None:
        self.lock = threading.Lock()
        self.latest: np.ndarray | None = None
        self.question_frame: np.ndarray | None = None
        self.pause_on_question = pause_on_question
        self.frozen = False
        self._freeze_deadline = 0.0
        self.lines: deque[str] = deque(maxlen=4)
        self.answer = ""
        self.bot_speaking = False
        self.connected = False
        self.mic_muted = False
        self.error: str | None = None

    def set_latest(self, frame: np.ndarray) -> None:
        with self.lock:
            self.latest = frame

    def user_started(self) -> None:
        """You started talking: keep this frame (and pause a video on it)."""
        with self.lock:
            if self.latest is not None and self.question_frame is None:
                self.question_frame = self.latest.copy()
            if self.pause_on_question:
                self.frozen = True
                self._freeze_deadline = time.monotonic() + FREEZE_TIMEOUT_S

    def take_question_frame(self) -> np.ndarray | None:
        """The frame from when you started asking (or the newest one), for Qwen."""
        with self.lock:
            frame = self.question_frame if self.question_frame is not None else self.latest
            self.question_frame = None
            return None if frame is None else frame.copy()

    def bot_started(self) -> None:
        with self.lock:
            self.bot_speaking = True
            self._freeze_deadline = float("inf")       # stay paused while it answers

    def bot_stopped(self) -> None:
        with self.lock:
            self.bot_speaking = False
            self.frozen = False

    def check_freeze(self) -> bool:
        """Called every frame: unpause if nothing was answered in time (e.g. it was only noise)."""
        with self.lock:
            if self.frozen and time.monotonic() > self._freeze_deadline:
                self.frozen = False
            return self.frozen


def strip_old_images(messages: list) -> list:
    """Drop earlier camera-frame messages, so each question carries one picture, not all of them."""
    def has_image(message) -> bool:
        content = message.get("content") if isinstance(message, dict) else None
        return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image_url"
                                                 for p in content)
    return [m for m in messages if not has_image(m)]


async def attach_question_frame(context, camera: CameraState, max_side: int) -> bool:
    """Add the question's camera frame to the context Qwen is about to read. False if no frame."""
    context.set_messages(strip_old_images(context.get_messages()))
    frame = camera.take_question_frame()
    if frame is None:
        return False
    jpeg, size = jpeg_bytes(frame, max_side)
    await context.add_image_frame_message(format="image/jpeg", size=size, image=jpeg, text=QUESTION_INTRO)
    return True


def system_prompt(args) -> str:
    return (args.chat_prompt or CHAT_SYSTEM_PROMPT) + " " + LANGUAGE_HINTS.get(args.language, LANGUAGE_HINTS["auto"])


def service_settings(args) -> dict:
    """The plain values each Pipecat service is configured with (separate so tests can check them)."""
    language = None if args.language == "auto" else args.language
    tts_language = getattr(args, "tts_language", None)
    if tts_language and args.tts_model == "eleven_multilingual_v2":
        tts_language = None                        # that model takes no language
    voice = {k: v for k, v in {"stability": getattr(args, "tts_stability", None),
                               "similarity_boost": getattr(args, "tts_similarity", None),
                               "style": getattr(args, "tts_style", None),
                               "use_speaker_boost": getattr(args, "tts_speaker_boost", None)}.items()
             if v is not None}
    min_speech = getattr(args, "listen_min_speech_ms", None)
    return {
        "stt": {"language": language,
                "keyterms": [t for t in (args.stt_keyterms or []) if t and len(t) <= 20][:50] or None,
                "filter_background_audio": bool(getattr(args, "listen_filter_noise", False)) or None},
        "vad": {"stop_secs": float(args.listen_silence),
                **({"start_secs": min_speech / 1000} if min_speech else {})},
        "llm": {"model": args.model, "temperature": args.temperature, "max_tokens": args.chat_max_tokens,
                "extra": {"extra_body": dict(args.extra_body)} if args.extra_body else {}},
        "tts": {"voice": args.voice_id or None, "model": args.tts_model,
                **({"language": tts_language} if tts_language else {}), **voice},
    }


def build_pipeline(args, camera: CameraState, log):
    """The Pipecat pipeline: mic -> STT -> context (+ camera frame) -> Qwen -> TTS -> speaker."""
    try:
        from pipecat.audio.vad.silero import SileroVADAnalyzer
        from pipecat.audio.vad.vad_analyzer import VADParams
        from pipecat.observers.user_bot_latency_observer import UserBotLatencyObserver
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.worker import PipelineParams, PipelineWorker
        from pipecat.processors.aggregators.llm_context import LLMContext
        from pipecat.processors.aggregators.llm_response_universal import (LLMContextAggregatorPair,
                                                                            LLMUserAggregatorParams)
        from pipecat.services.elevenlabs.stt import CommitStrategy, ElevenLabsRealtimeSTTService
        from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
        from pipecat.services.openai.llm import OpenAILLMService
        from pipecat.turns.user_mute.always_user_mute_strategy import AlwaysUserMuteStrategy
    except ImportError as exc:
        sys.exit(f"pipecat_session.py needs Pipecat: pip install -r requirements-pipecat.txt ({exc})")
    try:
        from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
    except Exception as exc:
        sys.exit(f"Pipecat's microphone/speaker needs PyAudio: pip install pyaudio ({exc})")

    values = service_settings(args)
    transport = LocalAudioTransport(LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True))
    stt = ElevenLabsRealtimeSTTService(
        api_key=args.elevenlabs_key, commit_strategy=CommitStrategy.MANUAL,     # Silero VAD decides the end
        settings=ElevenLabsRealtimeSTTService.Settings(**{k: v for k, v in values["stt"].items() if v is not None}))
    llm = OpenAILLMService(api_key=args.api_key, base_url=args.base_url,
                           settings=OpenAILLMService.Settings(**values["llm"]))
    tts = ElevenLabsTTSService(api_key=args.elevenlabs_key,
                               settings=ElevenLabsTTSService.Settings(**{k: v for k, v in values["tts"].items()
                                                                         if v is not None}))
    context = LLMContext(messages=[{"role": "system", "content": system_prompt(args)}])
    aggregators = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(params=VADParams(**values["vad"])),
        user_mute_strategies=[AlwaysUserMuteStrategy()]))       # never hears its own voice as a question

    pipeline = Pipeline([transport.input(), MicGate(camera), stt, aggregators.user(),
                         QuestionFrame(camera, args.chat_max_side), llm, tts, transport.output(),
                         aggregators.assistant()])

    latency = UserBotLatencyObserver()

    @latency.event_handler("on_latency_measured")
    async def on_latency(_observer, seconds):
        log.latency(seconds)

    @latency.event_handler("on_latency_breakdown")
    async def on_breakdown(_observer, breakdown):
        log.breakdown(list(breakdown.turn_contribution_lines()))

    worker = PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True),
                            observers=[ConversationObserver(camera, log), latency], idle_timeout_secs=None)
    return worker


@functools.lru_cache(maxsize=None)
def _processor_classes():
    """FrameProcessor subclasses, made only once Pipecat is importable."""
    from pipecat.frames.frames import InputAudioRawFrame, LLMContextFrame
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    class QuestionFrame(FrameProcessor):
        """Just before Qwen: put the camera frame from the start of the question into the context."""

        def __init__(self, camera: CameraState, max_side: int) -> None:
            super().__init__()
            self.camera, self.max_side = camera, max_side

        async def process_frame(self, frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
                await attach_question_frame(frame.context, self.camera, self.max_side)
            await self.push_frame(frame, direction)

    class MicGate(FrameProcessor):
        """The M key: while muted, microphone audio is replaced by silence."""

        def __init__(self, camera: CameraState) -> None:
            super().__init__()
            self.camera = camera

        async def process_frame(self, frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if self.camera.mic_muted and isinstance(frame, InputAudioRawFrame):
                frame = InputAudioRawFrame(audio=bytes(len(frame.audio)), sample_rate=frame.sample_rate,
                                           num_channels=frame.num_channels)
            await self.push_frame(frame, direction)

    return QuestionFrame, MicGate


@functools.lru_cache(maxsize=None)
def _observer_class():
    from pipecat.frames.frames import (BotStartedSpeakingFrame, BotStoppedSpeakingFrame, ErrorFrame,
                                       LLMFullResponseStartFrame, LLMTextFrame, StartFrame, TranscriptionFrame,
                                       UserStartedSpeakingFrame)
    from pipecat.observers.base_observer import BaseObserver

    class ConversationObserver(BaseObserver):
        """Watches the frames going through the pipeline: who speaks, what is said, errors."""

        def __init__(self, camera: CameraState, log) -> None:
            super().__init__()
            self.camera, self.log = camera, log

        async def on_push_frame(self, data) -> None:
            if not data.first_push:                # each frame passes many steps: handle it once
                return
            frame = data.frame
            if isinstance(frame, StartFrame):
                self.camera.connected = True
            elif isinstance(frame, UserStartedSpeakingFrame):
                self.camera.user_started()
            elif isinstance(frame, TranscriptionFrame) and frame.text.strip():
                self.log.heard(frame.text.strip())
            elif isinstance(frame, LLMFullResponseStartFrame):
                self.log.answer_started()
            elif isinstance(frame, LLMTextFrame):
                self.log.answer_piece(frame.text)
            elif isinstance(frame, BotStartedSpeakingFrame):
                self.camera.bot_started()
            elif isinstance(frame, BotStoppedSpeakingFrame):
                self.camera.bot_stopped()
                self.log.turn_done()
            elif isinstance(frame, ErrorFrame):
                self.camera.error = str(frame.error)
                self.log.write({"type": "error", "error": str(frame.error)})

    return ConversationObserver


# Pipecat is only imported when the pipeline is built, so this file loads without it
def QuestionFrame(camera, max_side):              # noqa: N802
    return _processor_classes()[0](camera, max_side)


def MicGate(camera):                              # noqa: N802
    return _processor_classes()[1](camera)


def ConversationObserver(camera, log):            # noqa: N802
    return _observer_class()(camera, log)


class TurnLog:
    """The conversation for the screen, and results_pipecat/<source>_<time>.jsonl."""

    def __init__(self, path: str | None, started: float, camera: CameraState) -> None:
        self.path, self.started, self.camera = path, started, camera
        self.question = ""
        self.answer = ""
        self.after_speech_s: float | None = None
        self.steps: list[str] = []
        self._lock = threading.Lock()

    def write(self, entry: dict) -> None:
        if self.path:
            with self._lock:
                append_log(self.path, {"elapsed_s": round(time.monotonic() - self.started, 2), **entry})

    def heard(self, text: str) -> None:
        self.question = (self.question + " " + text).strip()
        self.camera.lines.append(f"You: {self.question}")
        print(f"\nYou:    {text}", flush=True)

    def answer_started(self) -> None:
        self.answer = ""

    def answer_piece(self, text: str) -> None:
        self.answer += text
        line = f"Bot: {self.answer.strip()}"
        if self.camera.lines and self.camera.lines[-1].startswith("Bot: "):
            self.camera.lines[-1] = line
        else:
            self.camera.lines.append(line)

    def latency(self, seconds: float) -> None:
        self.after_speech_s = round(float(seconds), 2)

    def breakdown(self, lines: list[str]) -> None:
        self.steps = lines
        for line in lines:
            print(f"   {line}", flush=True)

    def turn_done(self) -> None:
        if not (self.question or self.answer):
            return
        print(f"Bot:    {self.answer.strip()}" + (f"   ({self.after_speech_s:.2f} s after you stopped)"
                                                    if self.after_speech_s is not None else ""), flush=True)
        entry = {"type": "turn", "question": self.question, "answer": self.answer.strip()}
        if self.after_speech_s is not None:
            entry["after_speech_s"] = self.after_speech_s
        if self.steps:
            entry["breakdown"] = self.steps
        self.write(entry)
        self.question, self.answer, self.after_speech_s, self.steps = "", "", None, []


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
        sys.exit(f"Could not open camera {args.camera}. Check it is connected and not used by another app.")
    return cap, None, None


def start_pipeline(worker, camera: CameraState) -> tuple[threading.Thread, list]:
    """Run the pipeline in a background thread (the camera window needs the main thread)."""
    holder: list = []

    def run() -> None:
        from pipecat.workers.runner import WorkerRunner

        async def main() -> None:
            holder.append(asyncio.get_running_loop())
            await WorkerRunner(handle_sigint=False).run(worker)
        try:
            asyncio.run(main())
        except Exception as exc:                   # shown on screen and in the terminal
            camera.error = str(exc)
            print(f"Pipecat stopped: {exc}", file=sys.stderr, flush=True)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, holder


def run_pipecat(args, worker_factory=build_pipeline, start=start_pipeline) -> None:
    cap, video_file, play_fps = open_source(args)
    source = os.path.splitext(os.path.basename(video_file))[0] if video_file else f"webcam{args.camera}"
    video_out, log_path = output_paths(PIPECAT_FOLDER, source)
    started = time.monotonic()
    camera = CameraState(pause_on_question=bool(play_fps) and getattr(args, "pause_on_question", False))
    log = TurnLog(log_path, started, camera)
    worker = worker_factory(args, camera, log)
    thread, loop_holder = start(worker, camera)

    rec_fps = cap.get(cv2.CAP_PROP_FPS)
    rec_fps = rec_fps if 1 <= rec_fps <= 60 else 20.0
    writer, written, rec_start = None, 0, 0.0
    frames_read, paused_for = 0, 0.0
    caption = Analysis([], "Pipecat: just talk. Qwen sees the frame from when you start asking.", 0.0, "")
    shown = f"video {os.path.basename(video_file)}" if video_file else f"camera {args.camera}"
    print(f"Pipecat session: {shown}, model {args.model}, voice {args.voice_id or 'default'}.\n"
          f"Recording to {video_out}\nJust talk (use headphones). "
          + ("m = mute mic, q = quit." if not args.no_display else "Ctrl+C to stop."), flush=True)
    try:
        while thread.is_alive():
            frozen = camera.check_freeze() and camera.latest is not None
            if frozen:                             # paused on the question's moment
                tick = time.monotonic()
                frame = camera.latest
                time.sleep(1 / play_fps)
                paused_for += time.monotonic() - tick
            else:
                ok, frame = cap.read()
                if not ok:
                    print("End of the video." if video_file else "Camera stopped sending frames.", file=sys.stderr)
                    break
                if play_fps:
                    frames_read += 1
                    delay = started + paused_for + frames_read / play_fps - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
                camera.set_latest(frame)
            now = time.monotonic()

            if camera.error:
                status, color = f"Error: {camera.error[:80]}", (0, 0, 255)
            else:
                status, color = f"PIPECAT {fmt_time(now - started)}  {args.model}", (0, 255, 0)
            if frozen:
                status += "  PAUSED for your question"
            mic = ("mic MUTED (m)" if camera.mic_muted else "Bot speaking" if camera.bot_speaking
                   else "mic on: just talk" if camera.connected else "Starting...")
            display = frame.copy()
            draw_overlay(display, caption, status, color, list(camera.lines) or None, mic,
                         (0, 0, 255) if camera.mic_muted else (0, 255, 0))
            if writer is None:
                writer = open_writer(video_out, rec_fps, display)
                rec_start = now
            due = int((now - rec_start) * rec_fps) + 1
            while written < due:
                writer.write(display)
                written += 1

            if not args.no_display:
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                char = chr(key).lower() if 0 < key < 128 else ""
                if char == "q" or key == 27:
                    break
                if char == "m":
                    camera.mic_muted = not camera.mic_muted
                    print("Microphone muted." if camera.mic_muted else "Microphone on.", flush=True)
            if args.max_runtime and now - started >= args.max_runtime:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if loop_holder:
            try:
                asyncio.run_coroutine_threadsafe(worker.cancel(), loop_holder[0]).result(10)
            except Exception:
                pass
        thread.join(10)
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()
    print(f"Saved {video_out}\n      {log_path}", flush=True)


def main() -> None:
    args = parse_args()
    if args.keys != "private":
        sys.exit("pipecat_session.py uses your own Qwen provider: set KEYS = 'private' "
                 "(APIGate's token login is not supported in this test).")
    if not args.elevenlabs_key:
        sys.exit("Set ELEVENLABS_API_KEY in .env.private.")
    run_pipecat(args)


if __name__ == "__main__":
    main()
