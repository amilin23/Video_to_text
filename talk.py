"""Hands-free voice questions, built on Pipecat: just talk, no V key.

    microphone ─► Silero (this computer: is someone talking?) ─► ElevenLabs speech-to-text
               ─► Qwen ─► ElevenLabs voice ─► headphones

Only the sound while someone talks is sent to ElevenLabs (with a moment just before it).
STT_MODEL = 'realtime' (default, Scribe v2 realtime) transcribes while you talk, with a noise filter;
'accurate' (Scribe v2) uploads each question when you stop: a little slower, a little more accurate.
Qwen's answer is streamed, and the voice starts on the first sentence while Qwen is still writing.

The right frame: the moment you START talking, the frame on screen is kept. A video file
(STREAM_VIDEO) also pauses on it until the answer has been spoken; if no words were heard (noise),
it plays on after NO_WORDS_S. Qwen gets that frame (plus, on the webcam, the frame from when you
stopped talking), the latest automatic description, and the knowledge-base notes and reference
photos that match the question.

live_camera.py uses it through start_talk(): it runs in its own thread, and the camera/video
window gives it frames with talk.camera.set_latest(frame, t). Pipecat is only imported when the
conversation starts, so the rest of the program (and its tests) work without it.
"""

from __future__ import annotations

import asyncio
import functools
import math
import os
import re
import sys
import threading
import time
from collections import deque

import numpy as np

from config import STREAM_FOLDER, resolve_knowledge_dir
from knowledge import tokenize
from qwen_client import (
    CHAT_SYSTEM_PROMPT,
    KNOWLEDGE_INTRO,
    LANGUAGE_HINTS,
    REFERENCE_INTRO,
    ApiGateAuth,
    encode_frame,
)
from voice import DEFAULT_VOICE_ID

FREEZE_TIMEOUT_S = 30          # go on if no answer has started this long after you began talking
ANSWER_WAIT_S = 15             # after your words were heard: how long to wait for the answer to start
NO_WORDS_S = 2.0               # you stopped and no words came within this: it was noise, play on
NO_WORDS_S_ACCURATE = 3.0      # the same for STT_MODEL = 'accurate' (its words only come after you stop)
PREROLL_S = 1.0                # sound kept from just before talking was detected, so no word is cut
MAX_SEND_S = 60                # never send sound for longer than this in one go (if a stop is missed)
SENTENCE_ENDS = ".!?"
STATUS_COLORS = {"off": (255, 255, 255), "muted": (0, 0, 255), "starting": (0, 255, 255),
                 "listening": (0, 255, 0), "speaking": (0, 255, 0), "error": (0, 0, 255)}


class TalkUnavailable(RuntimeError):
    """Why voice questions cannot run (no key, Pipecat or PyAudio missing)."""


# ============================ memory of the video so far =============================

MEMORY_ENTRIES = 200            # automatic descriptions kept (older ones drop out)
# Words that show a question is about an earlier moment (English and Malay). Only then are
# earlier frames sent; the text timeline is sent with every question.
PAST_WORDS = set("""
earlier before previous previously ago already beginning started was were did had happened
tadi sebelum sebelumnya awal mula mulanya permulaan dulu td lepas tadinya
""".split())
_WORD = re.compile(r"[a-z]+")


def fmt_t(t: float | None) -> str:
    if t is None:
        return "?"
    minutes, seconds = divmod(int(t), 60)
    return f"{minutes}:{seconds:02d}"


def asks_about_the_past(question: str) -> bool:
    text = question.lower()
    return "just now" in text or "baru tadi" in text or bool(PAST_WORDS & set(_WORD.findall(text)))


# A moment named in the question: "0:21", "1 minute 5 seconds", "21 seconds", "saat 21", "10 seconds ago"
_SECONDS = r"(?:s|sec|secs|second|seconds|saat)"
_MINUTES = r"(?:min|mins|minute|minutes|minit)"
_CLOCK = re.compile(r"(?<![\d.:])(\d{1,2}):([0-5]\d)(?![\d:])")
_MIN_SEC = re.compile(rf"\b(\d+)\s*{_MINUTES}\b(?:\s*(?:and|dan)?\s*(\d+)\s*{_SECONDS}\b)?")
_SEC = re.compile(rf"\b(\d+)\s*{_SECONDS}\b")
_SAAT = re.compile(r"\b(?:saat|second)\s*(?:ke-?\s*)?(\d+)\b")
_AGO = re.compile(r"\s*(?:ago|lalu|yang lalu)\b")


def time_in_question(question: str, now: float | None = None) -> float | None:
    """The video time (seconds) a question names, or None. "10 seconds ago" counts back from now."""
    text = question.lower()
    m = _CLOCK.search(text)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    m = _MIN_SEC.search(text)
    if m:
        seconds = int(m.group(1)) * 60 + int(m.group(2) or 0)
    else:
        m = _SEC.search(text) or _SAAT.search(text)
        if not m:
            return None
        seconds = int(m.group(1))
    if _AGO.match(text, m.end()):
        return None if now is None else max(0.0, now - seconds)
    return float(seconds)


class SceneMemory:
    """What the automatic descriptions saw so far: (time, description, small frame), oldest first.
    Lets questions about earlier moments be answered after the video has moved on."""

    def __init__(self, max_side: int = 448, max_entries: int = MEMORY_ENTRIES) -> None:
        self.lock = threading.Lock()
        self.max_side = max_side
        self.entries: deque[tuple[float | None, str, str | None, set[str]]] = deque(maxlen=max_entries)
        self.last_recalled: list[float | None] = []     # times of the earlier frames sent with the last question

    def __len__(self) -> int:
        return len(self.entries)

    def add(self, t: float | None, description: str | None, frame: np.ndarray | None = None) -> None:
        description = (description or "").strip()
        if not description:
            return
        url = encode_frame(frame, self.max_side) if frame is not None else None   # encoded once
        with self.lock:
            self.entries.append((t, description, url, set(tokenize(description))))

    def clear(self) -> None:
        with self.lock:
            self.entries.clear()

    def at(self, t: float, before: float | None = None, within: float = 8.0):
        """The remembered frame nearest to video time t (if one is within `within` seconds), as
        (time, description, frame). None when the live frame already shows that moment."""
        if before is not None and abs(before - t) <= 1:
            return None
        with self.lock:
            entries = [e for e in self.entries if e[2] and e[0] is not None]
        if not entries:
            return None
        best = min(entries, key=lambda e: abs(e[0] - t))
        return (best[0], best[1], best[2]) if abs(best[0] - t) <= within else None

    def timeline(self, max_chars: int) -> str:
        """The descriptions, newest kept first when they do not all fit, printed oldest first."""
        with self.lock:
            entries = list(self.entries)
        lines: list[str] = []
        used = 0
        for t, description, _, _ in reversed(entries):
            line = f"[{fmt_t(t)}] {description}"
            if lines and used + len(line) + 1 > max_chars:
                break
            lines.append(line[:max(0, max_chars)])
            used += len(line) + 1
        if not lines or max_chars <= 0:
            return ""
        older = "(older descriptions left out)\n" if len(lines) < len(entries) else ""
        return older + "\n".join(reversed(lines))

    def recall(self, question: str, count: int, before: float | None = None) -> list[tuple[float | None, str, str]]:
        """Up to count earlier frames whose descriptions best match the question (rare words count
        more), oldest first. Frames from the last second before `before` are left out: the live
        frame already shows them."""
        words = set(tokenize(question))
        if count <= 0 or not words:
            return []
        with self.lock:
            entries = [e for e in self.entries
                       if e[2] and (before is None or e[0] is None or e[0] < before - 1)]
        if not entries:
            return []
        df = {w: sum(1 for e in entries if w in e[3]) for w in words}
        scored = []
        for i, (t, description, url, seen) in enumerate(entries):
            score = sum(math.log(1 + len(entries) / df[w]) for w in words & seen)
            if score > 0:
                scored.append((score, i, (t, description, url)))
        scored.sort(key=lambda s: (s[0], s[1]), reverse=True)        # best, then newest
        return [entry for _, _, entry in sorted(scored[:count], key=lambda s: s[1])]


# ============================ shared with the window ================================

class CameraState:
    """What the camera/video window and the Pipecat thread share."""

    def __init__(self, pause_on_question: bool = False, no_words_s: float = NO_WORDS_S) -> None:
        self.lock = threading.Lock()
        self.no_words_s = no_words_s
        self.latest: np.ndarray | None = None
        self.latest_t: float | None = None         # video time (batch) or seconds since start (stream)
        self.question_frame: np.ndarray | None = None
        self.question_t: float | None = None
        self._question_source: np.ndarray | None = None
        self._words = False                        # words heard since you started talking
        self._stopped_at: float | None = None      # when the voice detection heard you stop
        self.pause_on_question = pause_on_question
        self.frozen = False
        self._freeze_deadline = 0.0
        self.scene: str | None = None              # latest automatic description, for Qwen and the KB
        self.memory = SceneMemory()                # every automatic description so far, with a frame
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
            if self.question_frame is None:        # a new question (not a pause inside one)
                self._words = False
                if self.latest is not None:
                    self.question_frame = self.latest.copy()
                    self.question_t = self.latest_t
                    self._question_source = self.latest
            self._stopped_at = None
            if self.pause_on_question and not self.frozen:
                self.frozen = True
                self._freeze_deadline = time.monotonic() + FREEZE_TIMEOUT_S

    def words_heard(self) -> None:
        """Speech-to-text returned words: it is a real question, so wait for its answer."""
        with self.lock:
            self._words = True
            if self.frozen and self._freeze_deadline != float("inf"):
                self._freeze_deadline = max(self._freeze_deadline, time.monotonic() + ANSWER_WAIT_S)

    def speech_stopped(self) -> None:
        """The voice detection heard you stop. With no words so far, give it NO_WORDS_S more."""
        with self.lock:
            self._stopped_at = time.monotonic()
            if self.frozen and not self._words and self._freeze_deadline != float("inf"):
                self._freeze_deadline = self._stopped_at + self.no_words_s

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
            self.question_t = self._stopped_at = None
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
        """Called every frame: True while the video should stay paused on the question.
        Also forgets the kept frame when what was heard was only noise (no words)."""
        with self.lock:
            now = time.monotonic()
            if (self._stopped_at is not None and not self._words and now - self._stopped_at > self.no_words_s
                    and self.question_frame is not None):
                self.question_frame = self._question_source = None      # the next question keeps its own
                self.question_t = self._stopped_at = None
                self.frozen = False
            if self.frozen and now > self._freeze_deadline:
                self.frozen = False                # nothing came back in time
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


EARLIER_INTRO = ("Frames from EARLIER in the video (not the live view), each with its time "
                 "[minutes:seconds] and what the automatic description said then:")


def live_intro(count: int, scene: str | None, timeline: str = "") -> str:
    if count == 0:
        intro = "No camera image is available right now."
    elif count == 1:
        intro = "Here is the LIVE camera view at the moment the question was asked."
    else:
        intro = ("Here are two LIVE camera frames: when the question started and when it ended. "
                 "Answer about what the question points at; if they differ, the newer one is the current view.")
    if timeline:
        intro += ("\n\nWhat the video showed so far (automatic descriptions, [minutes:seconds], newest last). "
                  "Use them for questions about earlier moments, and say when it was:\n" + timeline)
    elif scene:
        intro += f" Automatic description of the video so far: {scene!r}."
    return intro


def pictures_message(frames: list[np.ndarray], scene: str | None, selection, max_side: int,
                     timeline: str = "", earlier=()) -> dict:
    """One user message with the knowledge-base reference photos (if any), earlier frames of the
    video (if the question is about the past), then the live frame(s)."""
    content: list[dict] = []
    intro = live_intro(len(frames), scene, timeline)
    if selection is not None and selection.images:
        content.append({"type": "text", "text": REFERENCE_INTRO})
        for caption, url in selection.images:
            content.append({"type": "text", "text": caption})
            content.append({"type": "image_url", "image_url": {"url": url}})
    if earlier:
        content.append({"type": "text", "text": EARLIER_INTRO})
        for t, description, url in earlier:
            content.append({"type": "text", "text": f"[{fmt_t(t)}] {description}"})
            content.append({"type": "image_url", "image_url": {"url": url}})
    if content:
        intro = "Now the LIVE camera. " + intro
    content.append({"type": "text", "text": intro})
    for frame in frames:
        content.append({"type": "image_url", "image_url": {"url": encode_frame(frame, max_side)}})
    return {"role": "user", "content": content}


def recall_earlier(memory: SceneMemory, question: str, count: int, now: float | None) -> list:
    """Earlier frames for a question: the one at a time it names ("at 0:21", "10 seconds ago"),
    then, for questions about the past, the ones whose descriptions match it. Oldest first."""
    if count <= 0 or not question:
        return []
    picked = []
    asked_t = time_in_question(question, now)
    if asked_t is not None:
        hit = memory.at(asked_t, before=now)
        if hit:
            picked.append(hit)
    if asked_t is not None or asks_about_the_past(question):
        for entry in memory.recall(question, count, before=now):
            if len(picked) >= count:
                break
            if all(entry[0] != p[0] for p in picked):
                picked.append(entry)
    return sorted(picked, key=lambda e: -1 if e[0] is None else e[0])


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
    timeline, earlier = "", []
    if getattr(args, "memory", True):              # MEMORY = False: only the latest description, as before
        timeline = camera.memory.timeline(getattr(args, "memory_max_chars", 3000))
        earlier = recall_earlier(camera.memory, question, getattr(args, "memory_frames", 2), frame_t)
    camera.memory.last_recalled = [t for t, _, _ in earlier]
    pictures = pictures_message(frames, camera.scene, selection, args.chat_max_side, timeline, earlier)
    body.insert(asked if asked is not None else len(body), pictures)
    system = {"role": "system", "content": system_prompt(args, (selection.text if selection else None) or None)}
    return [system] + body, selection, frame_t


# ============================ the Pipecat pipeline ==================================

def service_settings(args) -> dict:
    """The plain values each Pipecat service gets (separate, so tests can check them)."""
    min_speech = getattr(args, "listen_min_speech_ms", None)
    keyterms = [t for t in (args.stt_keyterms or []) if t and len(t) <= 20][:50] or None
    if getattr(args, "stt_model", "realtime") == "accurate":
        # Scribe v2 takes one language or detects it. 'en+ms' = detect each time (copes with mixing).
        # "language" is always passed: None must override Pipecat's default of English.
        stt = {"model": "scribe_v2", "language": None if args.language in ("auto", "en+ms") else args.language,
               "keyterms": keyterms, "tag_audio_events": False}          # no "(coughing)" in the text
    else:
        # Scribe v2 realtime: 'en+ms' = English first, Malay as the second language; noise filter
        stt = {"language": {"auto": None, "en+ms": "en"}.get(args.language, args.language),
               "secondary_languages": ["ms"] if args.language == "en+ms" else None,
               "keyterms": keyterms,
               "filter_background_audio": True if getattr(args, "listen_filter_noise", False) else None}
    return {
        "stt": stt,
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
        from pipecat.transports.local.audio import (
            LocalAudioTransport,
            LocalAudioTransportParams,
        )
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
        from pipecat.processors.aggregators.llm_response_universal import (
            LLMContextAggregatorPair,
            LLMUserAggregatorParams,
        )
        from pipecat.services.elevenlabs.stt import (
            CommitStrategy,
            ElevenLabsRealtimeSTTService,
        )
        from pipecat.services.elevenlabs.tts import ElevenLabsTTSService
        from pipecat.turns.user_mute.always_user_mute_strategy import (
            AlwaysUserMuteStrategy,
        )
    except ImportError as exc:
        raise TalkUnavailable(f"Pipecat is not installed: pip install -r requirements.txt ({exc})") from exc

    values = service_settings(args)
    transport = transport or local_audio_transport()
    stt_values = {k: v for k, v in values["stt"].items() if v is not None or k == "language"}
    if getattr(args, "stt_model", "realtime") == "accurate":
        # Scribe v2: Silero cuts out each stretch of talking and only that is uploaded
        stt = _accurate_stt_class()(api_key=args.elevenlabs_key,
                                    settings=_accurate_stt_class().Settings(**stt_values))
    else:
        stt = _speech_only_stt_class()(
            api_key=args.elevenlabs_key, commit_strategy=CommitStrategy.MANUAL,     # Silero decides the end
            settings=ElevenLabsRealtimeSTTService.Settings(**stt_values))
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


def audio_seconds(frame) -> float:
    return len(frame.audio) / max(1, frame.sample_rate * frame.num_channels * 2)      # 16-bit samples


@functools.cache
def _accurate_stt_class():
    import aiohttp
    from pipecat.services.elevenlabs.stt import ElevenLabsSTTService

    class AccurateSTT(ElevenLabsSTTService):
        """ElevenLabs' most accurate speech-to-text (Scribe v2). Pipecat keeps the sound from when
        Silero hears you start (plus a moment before) until you stop, and uploads only that piece,
        so silence and noise between questions are never sent. Its HTTP session is made inside the
        pipeline's own event loop."""

        def __init__(self, **kwargs) -> None:
            super().__init__(aiohttp_session=None, **kwargs)

        async def setup(self, setup) -> None:
            if self._session is None:
                self._session = aiohttp.ClientSession()
            await super().setup(setup)

        async def cleanup(self) -> None:
            await super().cleanup()
            if self._session is not None:
                await self._session.close()
                self._session = None

    return AccurateSTT


@functools.cache
def _speech_only_stt_class():
    from pipecat.frames.frames import (
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
    )
    from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService

    class SpeechOnlySTT(ElevenLabsRealtimeSTTService):
        """ElevenLabs realtime speech-to-text that only gets sound while someone is talking.

        Silero (on this computer) decides when talking starts and stops. Until then the sound only
        goes into a 1-second buffer here, so silence, room noise, a muted mic and the time between
        questions are never sent (and never billed). When talking starts, the buffer is sent first
        (so the first word is not cut), then the sound live, until talking stops. Pipecat keeps the
        connection open in between with a tiny bit of silence every few seconds.
        """

        def __init__(self, preroll_s: float = PREROLL_S, **kwargs) -> None:
            super().__init__(**kwargs)
            self._preroll: deque = deque()
            self._preroll_len = 0.0
            self._max_preroll = preroll_s
            self._open_since: float | None = None
            self.sent_s = 0.0                      # seconds of sound sent to ElevenLabs

        async def _send(self, frame, direction) -> None:
            self.sent_s += audio_seconds(frame)
            await super().process_audio_frame(frame, direction)

        async def process_audio_frame(self, frame, direction) -> None:
            if self._open_since is not None and time.monotonic() - self._open_since > MAX_SEND_S:
                self._open_since = None            # a missed "stopped talking": close it anyway
            if self._open_since is not None:
                await self._send(frame, direction)
                return
            self._preroll.append((frame, direction))
            self._preroll_len += audio_seconds(frame)
            while self._preroll and self._preroll_len - audio_seconds(self._preroll[0][0]) >= self._max_preroll:
                self._preroll_len -= audio_seconds(self._preroll.popleft()[0])

        async def process_frame(self, frame, direction) -> None:
            if isinstance(frame, VADUserStartedSpeakingFrame) and self._open_since is None:
                self._open_since = time.monotonic()
                buffered, self._preroll, self._preroll_len = list(self._preroll), deque(), 0.0
                for old, old_direction in buffered:
                    await self._send(old, old_direction)
            await super().process_frame(frame, direction)
            if isinstance(frame, VADUserStoppedSpeakingFrame):
                self._open_since = None            # (the parent has just asked for the transcript)

    return SpeechOnlySTT


@functools.cache
def _processor_classes():
    """The FrameProcessor subclasses, made only once Pipecat is importable."""
    from pipecat.frames.frames import (
        InputAudioRawFrame,
        LLMContextFrame,
        LLMFullResponseEndFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
    )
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
                self.log.question_sent(selection, frame_t, self.camera.memory.last_recalled
                                       if getattr(self.args, "memory", True) else None)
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
    from pipecat.frames.frames import (
        BotStartedSpeakingFrame,
        BotStoppedSpeakingFrame,
        ErrorFrame,
        InterimTranscriptionFrame,
        LLMFullResponseStartFrame,
        LLMTextFrame,
        StartFrame,
        TranscriptionFrame,
        UserStartedSpeakingFrame,
        VADUserStartedSpeakingFrame,
        VADUserStoppedSpeakingFrame,
    )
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
            elif isinstance(frame, (VADUserStartedSpeakingFrame, UserStartedSpeakingFrame)):
                self.camera.user_started()
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                self.camera.speech_stopped()
            elif isinstance(frame, InterimTranscriptionFrame) and frame.text.strip():
                self.camera.words_heard()
            elif isinstance(frame, TranscriptionFrame) and frame.text.strip():
                self.camera.words_heard()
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
        self.recalled: list | None = None          # None = MEMORY off; else times of the earlier frames sent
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

    def question_sent(self, selection, frame_t: float | None, recalled: list | None = None) -> None:
        self.selection, self.frame_t, self.recalled = selection, frame_t, recalled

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
        entry["memory"] = self.recalled is not None              # MEMORY on/off, to compare runs
        if self.recalled:
            entry["earlier_frames_at_s"] = [None if t is None else round(t, 2) for t in self.recalled]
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
            state, text = "off", "voice off"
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
        """A question is being answered (or its answer spoken)."""
        return self.camera.frozen or self.camera.bot_speaking or bool(self.log.question)

    def close(self, wait_s: float = 10) -> None:
        if self._loop:
            try:
                asyncio.run_coroutine_threadsafe(self.worker.cancel(), self._loop[0]).result(wait_s)
            except Exception:
                pass
        self.thread.join(wait_s)


def talk_parts(args, log_path: str | None, started: float, pause_on_question: bool = False):
    """What every conversation shares: (camera state, log, knowledge base, speech budget).
    None (with the reason printed) when voice cannot run."""
    from knowledge import load_knowledge
    from voice import UsageTracker

    if not args.elevenlabs_key:
        print("Voice is off: put ELEVENLABS_API_KEY=... in your .env file.", file=sys.stderr, flush=True)
        return None
    kb = load_knowledge(resolve_knowledge_dir(args.knowledge_dir))
    print(kb.summary() if kb else "Knowledge: none (add .md/.txt/.csv files to the knowledge folder).", flush=True)
    camera = CameraState(pause_on_question,
                         NO_WORDS_S_ACCURATE if getattr(args, "stt_model", "realtime") == "accurate" else NO_WORDS_S)
    camera.memory.max_side = args.chat_max_side
    print("Memory of the video: " + ("on (questions about earlier moments work)" if getattr(args, "memory", True)
                                      else "off (only the latest description)") + ".", flush=True)
    log = TurnLog(log_path, started, camera, kb_on=kb is not None)
    usage = UsageTracker(os.path.join(STREAM_FOLDER, "voice_usage.json"))
    return camera, log, kb, usage


def start_talk(args, log_path: str | None, started: float, pause_on_question: bool = False,
               build=build_pipeline, start=start_pipeline) -> Talk | None:
    """Start the hands-free conversation, or print why it cannot run and return None."""
    parts = talk_parts(args, log_path, started, pause_on_question)
    if parts is None:
        return None
    camera, log, kb, usage = parts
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
