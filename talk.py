"""Hands-free voice questions, built on Pipecat: just talk, no V key.

    microphone ─► ElevenLabs realtime speech-to-text ─► Qwen ─► ElevenLabs voice ─► speakers
                  (Silero voice detection hears when you start and when you finish)

Every step streams into the next: the words are transcribed while you talk, Qwen's answer is
streamed, and the voice starts on the first sentence while Qwen is still writing the rest.

The right frame: the moment you START talking, the frame on screen is kept. A playing video
(batch mode) also pauses on it until the answer has been spoken. Qwen gets that frame (plus, on the
webcam, the frame from when you stopped talking), the latest automatic description, and the
knowledge-base notes and reference photos that match the question.

live_camera.py uses it through start_talk(): it runs in its own thread, and the camera/video
window gives it frames with talk.camera.set_latest(frame, t). Pipecat is only imported when the
conversation starts, so the rest of the program (and its tests) work without it.
"""

from __future__ import annotations

import asyncio
import functools
import os
import sys
import threading
import time
from collections import deque

import numpy as np

from config import STREAM_FOLDER, resolve_knowledge_dir
from qwen_client import (CHAT_SYSTEM_PROMPT, KNOWLEDGE_INTRO, LANGUAGE_HINTS, REFERENCE_INTRO, ApiGateAuth,
                         encode_frame)
from voice import DEFAULT_VOICE_ID

FREEZE_TIMEOUT_S = 15          # go on if no answer has started this long after you began talking
SENTENCE_ENDS = ".!?"
STATUS_COLORS = {"off": (255, 255, 255), "muted": (0, 0, 255), "starting": (0, 255, 255),
                 "listening": (0, 255, 0), "speaking": (0, 255, 0), "error": (0, 0, 255)}


class TalkUnavailable(RuntimeError):
    """Why voice questions cannot run (no key, Pipecat or PyAudio missing)."""


# ============================ shared with the window ================================

class CameraState:
    """What the camera/video window and the Pipecat thread share."""

    def __init__(self, pause_on_question: bool = False) -> None:
        self.lock = threading.Lock()
        self.latest: np.ndarray | None = None
        self.latest_t: float | None = None         # video time (batch) or seconds since start (stream)
        self.question_frame: np.ndarray | None = None
        self.question_t: float | None = None
        self._question_source: np.ndarray | None = None
        self.pause_on_question = pause_on_question
        self.frozen = False
        self._freeze_deadline = 0.0
        self.scene: str | None = None              # latest automatic description, for Qwen and the KB
        self.listening = True                      # False = the microphone is ignored (batch: analysing)
        self.mic_muted = False                     # the M key
        self.lines: deque[str] = deque(maxlen=4)   # the conversation shown on screen
        self.bot_speaking = False
        self.connected = False
        self.error: str | None = None

    def set_latest(self, frame: np.ndarray, t: float | None = None) -> None:
        """The frame now on screen. Pass a frame nothing will draw on afterwards."""
        with self.lock:
            self.latest, self.latest_t = frame, t

    def user_started(self) -> None:
        """You started talking: keep the frame on screen now (and pause a video on it)."""
        with self.lock:
            if self.latest is not None and self.question_frame is None:
                self.question_frame = self.latest.copy()
                self.question_t = self.latest_t
                self._question_source = self.latest
            if self.pause_on_question:
                self.frozen = True
                self._freeze_deadline = time.monotonic() + FREEZE_TIMEOUT_S

    def take_question_frames(self, count: int = 2) -> tuple[list[np.ndarray], float | None]:
        """The frame from when you started asking, plus (count >= 2) the newest one if the picture
        moved on meanwhile (webcam). Returns (frames, time of the first frame)."""
        with self.lock:
            start = self.question_frame
            t = self.question_t
            if start is None:                      # e.g. a typed question: the frame on screen now
                start, t = self.latest, self.latest_t
            frames = [] if start is None else [start.copy()]
            if (count >= 2 and self.question_frame is not None and self.latest is not None
                    and self.latest is not self._question_source):
                frames.append(self.latest.copy())
            self.question_frame = self._question_source = None
            self.question_t = None
            return frames, t

    def bot_started(self) -> None:
        with self.lock:
            self.bot_speaking = True
            self._freeze_deadline = float("inf")   # stay paused while it answers

    def bot_stopped(self) -> None:
        with self.lock:
            self.bot_speaking = False
            self.frozen = False

    def check_freeze(self) -> bool:
        """Called every frame: True while the video should stay paused on the question."""
        with self.lock:
            if self.frozen and time.monotonic() > self._freeze_deadline:
                self.frozen = False                # it was only noise, or nothing came back
            return self.frozen

    @property
    def mic_open(self) -> bool:
        return self.listening and not self.mic_muted


# ============================ what Qwen receives ====================================

def system_prompt(args, knowledge: str | None = None) -> str:
    text = (args.chat_prompt or CHAT_SYSTEM_PROMPT) + " " + LANGUAGE_HINTS.get(args.language, LANGUAGE_HINTS["auto"])
    if knowledge:
        text += f"\n\n{KNOWLEDGE_INTRO}\n\n{knowledge}"
    return text


def has_image(message) -> bool:
    content = message.get("content") if isinstance(message, dict) else None
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in content)


def strip_old_images(messages: list) -> list:
    """Drop the picture messages of earlier questions: each question carries only its own pictures."""
    return [m for m in messages if not has_image(m)]


def message_text(message) -> str:
    content = message.get("content") if isinstance(message, dict) else None
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return " ".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text").strip()
    return ""


def live_intro(count: int, scene: str | None) -> str:
    if count == 0:
        intro = "No camera image is available right now."
    elif count == 1:
        intro = "Here is the LIVE camera view at the moment the question was asked."
    else:
        intro = ("Here are two LIVE camera frames: when the question started and when it ended. "
                 "Answer about what the question points at; if they differ, the newer one is the current view.")
    if scene:
        intro += f" Automatic description of the video so far: {scene!r}."
    return intro


def pictures_message(frames: list[np.ndarray], scene: str | None, selection, max_side: int) -> dict:
    """One user message with the knowledge-base reference photos (if any), then the live frame(s)."""
    content: list[dict] = []
    intro = live_intro(len(frames), scene)
    if selection is not None and selection.images:
        content.append({"type": "text", "text": REFERENCE_INTRO})
        for caption, url in selection.images:
            content.append({"type": "text", "text": caption})
            content.append({"type": "image_url", "image_url": {"url": url}})
        intro = "Now the LIVE camera. " + intro
    content.append({"type": "text", "text": intro})
    for frame in frames:
        content.append({"type": "image_url", "image_url": {"url": encode_frame(frame, max_side)}})
    return {"role": "user", "content": content}


def prepare_messages(messages: list, camera: CameraState, kb, args):
    """The conversation as Qwen should get it for the question just asked.

    Old pictures are dropped, only the last HISTORY_TURNS exchanges are kept, the knowledge notes
    for this question go into the system message, and the pictures go in just before the question.
    Returns (messages, knowledge selection or None, time of the question frame).
    """
    body = [m for m in strip_old_images(messages) if not (isinstance(m, dict) and m.get("role") == "system")]
    body = body[-(max(0, args.history_turns) * 2 + 1):]
    asked = next((i for i in range(len(body) - 1, -1, -1) if body[i].get("role") == "user"), None)
    question = message_text(body[asked]) if asked is not None else ""
    selection = None
    if kb is not None and question:
        selection = kb.select(question, camera.scene, args.knowledge_max_chars, args.knowledge_top_k,
                              args.knowledge_max_images)
    frames, frame_t = camera.take_question_frames(args.chat_frames)
    pictures = pictures_message(frames, camera.scene, selection, args.chat_max_side)
    body.insert(asked if asked is not None else len(body), pictures)
    system = {"role": "system", "content": system_prompt(args, (selection.text if selection else None) or None)}
    return [system] + body, selection, frame_t


# ============================ the Pipecat pipeline ==================================

def service_settings(args) -> dict:
    """The plain values each Pipecat service gets (separate, so tests can check them)."""
    min_speech = getattr(args, "listen_min_speech_ms", None)
    return {
        "stt": {"language": None if args.language == "auto" else args.language,
                "keyterms": [t for t in (args.stt_keyterms or []) if t and len(t) <= 20][:50] or None},
        "vad": {"stop_secs": float(args.listen_silence),
                **({"start_secs": min_speech / 1000} if min_speech else {})},
        "llm": {"model": args.model, "temperature": args.temperature, "max_tokens": args.chat_max_tokens,
                "extra": {"extra_body": dict(args.extra_body)} if args.extra_body else {}},
        "tts": {"voice": args.voice_id or DEFAULT_VOICE_ID, "model": args.tts_model},   # Pipecat has no default
    }


def apigate_base_url(endpoint: str) -> str:
    """The OpenAI client adds /chat/completions itself, so give it the part before."""
    endpoint = endpoint.rstrip("/")
    return endpoint.removesuffix("/chat/completions")


def apigate_http_client(auth: ApiGateAuth, endpoint: str, timeout_s: float):
    """An httpx client for APIGate: a fresh token on every request, no certificate check
    (like QwenClient with KEYS=public), and requests go to exactly APIGATE_ENDPOINT."""
    import httpx

    target = httpx.URL(endpoint)

    async def add_token(request) -> None:
        token = await asyncio.to_thread(auth.get_token)
        request.headers["Authorization"] = f"Bearer {token}"
        if request.url.path.endswith("/chat/completions") and request.url != target:
            request.url = target

    async def refresh_after_401(response) -> None:
        if response.status_code == 401:            # revoked early: the next question gets a new one
            await asyncio.to_thread(auth.get_token, True)

    return httpx.AsyncClient(verify=False, timeout=httpx.Timeout(timeout_s, connect=10.0),
                             event_hooks={"request": [add_token], "response": [refresh_after_401]})


@functools.cache
def _apigate_llm_class():
    from openai import AsyncOpenAI
    from pipecat.services.openai.llm import OpenAILLMService

    class ApiGateLLMService(OpenAILLMService):
        """Pipecat's OpenAI-compatible LLM, logging in to TM APIGate with a token."""

        def __init__(self, auth: ApiGateAuth, endpoint: str, timeout_s: float, **kwargs) -> None:
            self._apigate = (auth, endpoint, timeout_s)        # create_client runs inside super().__init__
            super().__init__(**kwargs)

        def create_client(self, api_key=None, base_url=None, organization=None, project=None,
                          default_headers=None, **kwargs):
            auth, endpoint, timeout_s = self._apigate
            return AsyncOpenAI(api_key="apigate-token", base_url=base_url, default_headers=default_headers,
                               http_client=apigate_http_client(auth, endpoint, timeout_s))

    return ApiGateLLMService


def make_llm(args, settings: dict):
    """Qwen, the same model and keys as the automatic descriptions (KEYS in .env)."""
    from pipecat.services.openai.llm import OpenAILLMService

    llm_settings = OpenAILLMService.Settings(**settings)
    if args.keys == "public":
        auth = ApiGateAuth(args.token_url, args.basic_auth)
        return _apigate_llm_class()(auth, args.endpoint, args.timeout, api_key="apigate-token",
                                    base_url=apigate_base_url(args.endpoint), settings=llm_settings)
    return OpenAILLMService(api_key=args.api_key, base_url=args.base_url, settings=llm_settings)


def local_audio_transport():
    try:
        from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
    except Exception as exc:
        raise TalkUnavailable(f"the microphone/speaker needs PyAudio: pip install pyaudio ({exc})") from exc
    return LocalAudioTransport(LocalAudioTransportParams(audio_in_enabled=True, audio_out_enabled=True))


def build_pipeline(args, camera: CameraState, log, kb, usage, transport=None):
    """mic -> STT -> context (+ frames, knowledge) -> Qwen -> speech budget -> TTS -> speakers."""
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
        from pipecat.turns.user_mute.always_user_mute_strategy import AlwaysUserMuteStrategy
    except ImportError as exc:
        raise TalkUnavailable(f"Pipecat is not installed: pip install -r requirements.txt ({exc})") from exc

    values = service_settings(args)
    transport = transport or local_audio_transport()
    stt = ElevenLabsRealtimeSTTService(
        api_key=args.elevenlabs_key, commit_strategy=CommitStrategy.MANUAL,     # Silero decides the end
        settings=ElevenLabsRealtimeSTTService.Settings(**{k: v for k, v in values["stt"].items() if v is not None}))
    llm = make_llm(args, values["llm"])
    tts = ElevenLabsTTSService(api_key=args.elevenlabs_key, settings=ElevenLabsTTSService.Settings(
        **{k: v for k, v in values["tts"].items() if v is not None}))
    context = LLMContext(messages=[{"role": "system", "content": system_prompt(args)}])
    aggregators = LLMContextAggregatorPair(context, user_params=LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(params=VADParams(**values["vad"])),
        user_mute_strategies=[AlwaysUserMuteStrategy()]))       # never takes its own voice as a question

    pipeline = Pipeline([transport.input(), MicGate(camera), stt, aggregators.user(),
                         QuestionFrame(camera, kb, args, log), llm,
                         SpeechGate(camera, log, args, usage), tts, transport.output(),
                         aggregators.assistant()])

    latency = UserBotLatencyObserver()

    @latency.event_handler("on_latency_measured")
    async def on_latency(_observer, seconds):
        log.latency(seconds)

    @latency.event_handler("on_latency_breakdown")
    async def on_breakdown(_observer, breakdown):
        log.breakdown(list(breakdown.turn_contribution_lines()))

    return PipelineWorker(pipeline, params=PipelineParams(enable_metrics=True),
                          observers=[ConversationObserver(camera, log), latency], idle_timeout_secs=None)


@functools.cache
def _processor_classes():
    """The FrameProcessor subclasses, made only once Pipecat is importable."""
    from pipecat.frames.frames import (InputAudioRawFrame, LLMContextFrame, LLMFullResponseEndFrame,
                                       LLMFullResponseStartFrame, LLMTextFrame)
    from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

    class QuestionFrame(FrameProcessor):
        """Just before Qwen: add the question's frame(s), the knowledge notes and reference photos."""

        def __init__(self, camera: CameraState, kb, args, log) -> None:
            super().__init__()
            self.camera, self.kb, self.args, self.log = camera, kb, args, log

        async def process_frame(self, frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
                messages, selection, frame_t = await asyncio.to_thread(
                    prepare_messages, frame.context.get_messages(), self.camera, self.kb, self.args)
                frame.context.set_messages(messages)
                self.log.question_sent(selection, frame_t)
            await self.push_frame(frame, direction)

    class MicGate(FrameProcessor):
        """M key (and batch analysis): the microphone is replaced by silence."""

        def __init__(self, camera: CameraState) -> None:
            super().__init__()
            self.camera = camera

        async def process_frame(self, frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, InputAudioRawFrame) and not self.camera.mic_open:
                frame = InputAudioRawFrame(audio=bytes(len(frame.audio)), sample_rate=frame.sample_rate,
                                           num_channels=frame.num_channels)
            await self.push_frame(frame, direction)

    class SpeechGate(FrameProcessor):
        """Between Qwen and the voice: SPEAK, MAX_SPEECH_CHARS and DAILY_CHAR_LIMIT. Text that is not
        to be spoken is still shown and remembered, it just skips the voice."""

        def __init__(self, camera: CameraState, log, args, usage) -> None:
            super().__init__()
            self.camera, self.log, self.usage = camera, log, usage
            self.speak, self.max_chars = args.speak, args.max_speech_chars
            self.daily_limit = args.daily_char_limit
            self.spoken, self.cut, self.allowed = 0, False, True

        def _allowed(self) -> bool:
            if not self.speak:
                return False
            if self.daily_limit and self.usage.used_today() >= self.daily_limit:
                self.camera.lines.append("(speech off for today: DAILY_CHAR_LIMIT reached)")
                return False
            return True

        async def process_frame(self, frame, direction: FrameDirection) -> None:
            await super().process_frame(frame, direction)
            if isinstance(frame, LLMFullResponseStartFrame):
                self.spoken, self.cut, self.allowed = 0, False, self._allowed()
            elif isinstance(frame, LLMTextFrame):
                if not self.allowed or self.cut:
                    frame.skip_tts = True
                else:
                    self.spoken += len(frame.text)
                    if self.max_chars and self.spoken >= self.max_chars and any(c in frame.text for c in SENTENCE_ENDS):
                        self.cut = True            # finish the sentence, speak no more
            elif isinstance(frame, LLMFullResponseEndFrame):
                self.usage.add(self.spoken)
                self.log.spoken(self.spoken)
                if self.spoken == 0:               # nothing to say aloud: no "bot stopped" will come
                    self.camera.bot_stopped()
                    self.log.turn_done()
            await self.push_frame(frame, direction)

    return QuestionFrame, MicGate, SpeechGate


@functools.cache
def _observer_class():
    from pipecat.frames.frames import (BotStartedSpeakingFrame, BotStoppedSpeakingFrame, ErrorFrame,
                                       LLMFullResponseStartFrame, LLMTextFrame, StartFrame, TranscriptionFrame,
                                       UserStartedSpeakingFrame)
    from pipecat.observers.base_observer import BaseObserver

    class ConversationObserver(BaseObserver):
        """Watches the pipeline: who speaks, what is said, errors."""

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
                self.log.write({"type": "voice", "error": str(frame.error)})

    return ConversationObserver


# Pipecat is imported only when the pipeline is built, so this file loads without it
def QuestionFrame(camera, kb, args, log):
    return _processor_classes()[0](camera, kb, args, log)


def MicGate(camera):                     
    return _processor_classes()[1](camera)


def SpeechGate(camera, log, args, usage):
    return _processor_classes()[2](camera, log, args, usage)


def ConversationObserver(camera, log):   
    return _observer_class()(camera, log)


# ============================ log and session =======================================

class TurnLog:
    """The conversation on screen and in the run's .jsonl (one "type": "voice" line per question)."""

    def __init__(self, path: str | None, started: float, camera: CameraState, kb_on: bool = False) -> None:
        self.path, self.started, self.camera, self.kb_on = path, started, camera, kb_on
        self._lock = threading.Lock()
        self._reset()

    def _reset(self) -> None:
        self.question = self.answer = ""
        self.after_speech_s: float | None = None
        self.steps: list[str] = []
        self.selection = None
        self.frame_t: float | None = None
        self.spoken_chars = 0

    def write(self, entry: dict) -> None:
        if self.path:
            from live_camera import append_log
            with self._lock:
                append_log(self.path, {"elapsed_s": round(time.monotonic() - self.started, 2), **entry})

    def heard(self, text: str) -> None:
        self.question = (self.question + " " + text).strip()
        line = f"You: {self.question}"
        if self.camera.lines and self.camera.lines[-1].startswith("You: "):
            self.camera.lines[-1] = line
        else:
            self.camera.lines.append(line)
        print(f"\nYou:    {text}", flush=True)

    def question_sent(self, selection, frame_t: float | None) -> None:
        self.selection, self.frame_t = selection, frame_t

    def answer_started(self) -> None:
        self.answer = ""

    def answer_piece(self, text: str) -> None:
        self.answer += text
        line = f"Bot: {self.answer.strip()}"
        if self.camera.lines and self.camera.lines[-1].startswith("Bot: "):
            self.camera.lines[-1] = line
        else:
            self.camera.lines.append(line)

    def spoken(self, chars: int) -> None:
        self.spoken_chars = chars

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
        entry = {"type": "voice", "question": self.question, "answer": self.answer.strip(),
                 "spoken_chars": self.spoken_chars}
        if self.frame_t is not None:
            entry["frame_at_s"] = round(self.frame_t, 2)
        if self.after_speech_s is not None:
            entry["after_speech_s"] = self.after_speech_s
        if self.steps:
            entry["breakdown"] = self.steps
        if self.kb_on:
            entry["kb_sources"] = self.selection.refs if self.selection else []      # "file#n", never content
            entry["kb_images"] = self.selection.image_refs if self.selection else []
        self.write(entry)
        self._reset()


def start_pipeline(worker, camera: CameraState) -> tuple[threading.Thread, list]:
    """Run the pipeline in a background thread (the window needs the main thread)."""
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
            print(f"Voice stopped: {exc}", file=sys.stderr, flush=True)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, holder


class Talk:
    """A running conversation. The window calls set frames on .camera and draws .overlay()."""

    def __init__(self, camera: CameraState, log: TurnLog, worker, thread, loop_holder: list) -> None:
        self.camera, self.log, self.worker = camera, log, worker
        self.thread, self._loop = thread, loop_holder

    def overlay(self) -> tuple[list[str] | None, str, tuple[int, int, int]]:
        """(conversation lines, voice status, colour) for draw_overlay."""
        c = self.camera
        if c.error:
            state, text = "error", f"Voice error: {c.error[:60]}"
        elif not c.listening:
            state, text = "off", "voice: talk when the video plays"
        elif c.mic_muted:
            state, text = "muted", "mic MUTED (m)"
        elif c.bot_speaking:
            state, text = "speaking", "Bot speaking"
        elif c.connected:
            state, text = "listening", "mic on: just talk"
        else:
            state, text = "starting", "Starting voice..."
        return list(c.lines) or None, text, STATUS_COLORS[state]

    def toggle_mic(self) -> bool:
        self.camera.mic_muted = not self.camera.mic_muted
        print("Microphone muted." if self.camera.mic_muted else "Microphone on.", flush=True)
        return self.camera.mic_muted

    def ask_text(self, text: str) -> bool:
        """A typed question: same path as a spoken one (frame on screen now, knowledge, voice)."""
        text = text.strip()
        if not text or not self._loop:
            return False
        from pipecat.frames.frames import LLMMessagesAppendFrame

        self.camera.user_started()
        self.log.heard(text)
        frame = LLMMessagesAppendFrame(messages=[{"role": "user", "content": text}], run_llm=True)
        asyncio.run_coroutine_threadsafe(self.worker.queue_frame(frame), self._loop[0])
        return True

    def busy(self) -> bool:
        return self.camera.frozen or self.camera.bot_speaking

    def close(self, wait_s: float = 10) -> None:
        if self._loop:
            try:
                asyncio.run_coroutine_threadsafe(self.worker.cancel(), self._loop[0]).result(wait_s)
            except Exception:
                pass
        self.thread.join(wait_s)


def start_talk(args, log_path: str | None, started: float, pause_on_question: bool = False,
               build=build_pipeline, start=start_pipeline) -> Talk | None:
    """Start the hands-free conversation, or print why it cannot run and return None."""
    from knowledge import load_knowledge
    from voice import UsageTracker

    if not args.elevenlabs_key:
        print("Voice is off: put ELEVENLABS_API_KEY=... in your .env file.", file=sys.stderr, flush=True)
        return None
    kb = load_knowledge(resolve_knowledge_dir(args.knowledge_dir))
    print(kb.summary() if kb else "Knowledge: none (add .md/.txt/.csv files to the knowledge folder).", flush=True)
    camera = CameraState(pause_on_question)
    log = TurnLog(log_path, started, camera, kb_on=kb is not None)
    usage = UsageTracker(os.path.join(STREAM_FOLDER, "voice_usage.json"))
    try:
        worker = build(args, camera, log, kb, usage)
    except TalkUnavailable as exc:
        print(f"Voice is off: {exc}", file=sys.stderr, flush=True)
        return None
    thread, loop_holder = start(worker, camera)
    print(f"Voice: just talk (use headphones). Voice {args.voice_id or DEFAULT_VOICE_ID + ' (default)'}, "
          f"speech model {args.tts_model}.",
          flush=True)
    return Talk(camera, log, worker, thread, loop_holder)


def start_text_input(talk: Talk) -> None:
    """Questions typed in the terminal (when there is one) go the same way as spoken ones."""
    if not sys.stdin or not sys.stdin.isatty():
        return
    print("You can also type a question here and press Enter.", flush=True)

    def loop() -> None:
        for line in sys.stdin:
            talk.ask_text(line)

    threading.Thread(target=loop, daemon=True).start()
