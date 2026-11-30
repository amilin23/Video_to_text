"""Voice conversation: microphone -> speech-to-text -> Qwen -> text-to-speech -> speaker.

Speech-to-text and text-to-speech use ElevenLabs (ELEVENLABS_API_KEY in .env). The spoken answer
is streamed as raw 16-bit audio and played while it arrives, so FFmpeg is not needed. Needs the
sounddevice package for the microphone and speaker.

Cost control: only the answer is ever spoken (never the automatic descriptions), answers are cut
to MAX_SPEECH_CHARS, and a daily character limit switches speech off for the rest of the day.
"""

from __future__ import annotations

import io
import json
import os
import re
import threading
import time
import wave
from collections import deque
from datetime import date
from typing import Callable, Iterable, Iterator

import numpy as np
import requests

ELEVENLABS_URL = "https://api.elevenlabs.io"
DEFAULT_VOICE_ID = "21m00Tcm4TlvDq8ikWAM"     # ElevenLabs premade voice "Rachel"
PCM_RATE = 22050                              # output_format=pcm_22050: 16-bit mono
LANGUAGES = ("auto", "en", "ms")


class VoiceError(RuntimeError):
    pass


def wav_bytes(samples: np.ndarray, rate: int) -> bytes:
    """16-bit mono samples -> a WAV file in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.astype(np.int16).tobytes())
    return buf.getvalue()


def speech_text(text: str, max_chars: int) -> str:
    """Make an answer fit for reading aloud: no markdown, at most max_chars (cut at a sentence)."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    text = re.sub(r"```.*?```", " ", text, flags=re.S)
    text = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s+", "", text, flags=re.M)      # list bullets
    text = re.sub(r"[*_#`>~|]+", "", text)
    text = re.sub(r"[\U0001F300-\U0001FAFF☀-➿]", "", text)        # emoji
    text = re.sub(r"\s+", " ", text).strip()
    if max_chars and len(text) > max_chars:
        cut = text[:max_chars]
        ends = [m.end() for m in re.finditer(r"[.!?](?:\s|$)", cut)]
        text = cut[:ends[-1]] if ends else cut[:cut.rfind(" ")] if " " in cut else cut
        text = text.strip()
    return text


# ------------------------------------------------------------------ ElevenLabs

class ElevenLabs:
    """Speech-to-text (Scribe) and streaming text-to-speech over the ElevenLabs REST API."""

    def __init__(self, api_key: str | None, voice_id: str | None = None,
                 tts_model: str = "eleven_flash_v2_5", stt_model: str = "scribe_v2",
                 base_url: str | None = None, timeout_s: float = 60) -> None:
        if not api_key:
            raise VoiceError("No ElevenLabs key: put ELEVENLABS_API_KEY=... in your .env file.")
        self.base_url = (base_url or ELEVENLABS_URL).rstrip("/")
        self.voice_id = voice_id or DEFAULT_VOICE_ID
        self.tts_model, self.stt_model = tts_model, stt_model
        self.timeout_s = timeout_s
        # One Session keeps the connection open, so later requests skip the TLS handshake
        self.session = requests.Session()
        self.session.headers["xi-api-key"] = api_key

    @staticmethod
    def _detail(r: requests.Response) -> str:
        try:
            detail = r.json().get("detail")
            return str(detail.get("message") if isinstance(detail, dict) else detail)[:300]
        except (ValueError, AttributeError):
            return r.text[:300]

    def _check(self, r: requests.Response, what: str) -> None:
        if r.status_code == 200:
            return
        detail = self._detail(r)
        if r.status_code == 401 and "quota" in detail.lower():
            raise VoiceError(f"ElevenLabs credits are used up ({what}): {detail}")
        if r.status_code == 401:
            raise VoiceError(f"ElevenLabs refused the key ({what}): {detail}. Check ELEVENLABS_API_KEY "
                             "in .env, and that the key may use speech-to-text and text-to-speech.")
        if r.status_code == 429:
            raise VoiceError(f"ElevenLabs is busy or the plan's simultaneous-request limit is reached ({what}). "
                             "Try again in a moment.")
        raise VoiceError(f"ElevenLabs {what} failed ({r.status_code}): {detail}")

    def transcribe(self, wav: bytes, language: str | None = None, keyterms: Iterable[str] = ()) -> str:
        data: dict = {"model_id": self.stt_model}
        if language and language != "auto":
            data["language_code"] = language
        terms = [t for t in keyterms if t]
        if terms:
            data["keyterms"] = terms          # bias spelling towards these words (small extra cost)
        try:
            r = self.session.post(f"{self.base_url}/v1/speech-to-text", data=data,
                                  files={"file": ("question.wav", wav, "audio/wav")}, timeout=self.timeout_s)
        except requests.RequestException as exc:
            raise VoiceError(f"Could not reach ElevenLabs: {exc}") from exc
        self._check(r, "speech-to-text")
        return str(r.json().get("text", "")).strip()

    def speak_stream(self, text: str) -> Iterator[bytes]:
        """Start text-to-speech and return an iterator of 16-bit mono PCM chunks (22.05 kHz).

        The request is sent immediately, so errors are raised here, not on the first chunk.
        """
        try:
            r = self.session.post(f"{self.base_url}/v1/text-to-speech/{self.voice_id}/stream",
                                  params={"output_format": f"pcm_{PCM_RATE}"},
                                  json={"text": text, "model_id": self.tts_model},
                                  timeout=self.timeout_s, stream=True)
        except requests.RequestException as exc:
            raise VoiceError(f"Could not reach ElevenLabs: {exc}") from exc
        try:
            self._check(r, "text-to-speech")
        except VoiceError:
            r.close()
            raise

        def chunks() -> Iterator[bytes]:
            try:
                yield from r.iter_content(chunk_size=4096)
            except requests.RequestException as exc:
                raise VoiceError(f"The spoken answer was cut off: {exc}") from exc
            finally:
                r.close()                     # also runs when playback is interrupted
        return chunks()


class WhisperTranscriber:
    """Optional free, local speech-to-text with faster-whisper (pip install faster-whisper).

    The model must be on this computer: a name like 'small' is downloaded once from
    huggingface.co; or set WHISPER_MODEL to a folder that already holds the model files.
    """

    def __init__(self, model: str = "small", device: str = "auto") -> None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise VoiceError("STT_PROVIDER = 'whisper' needs: pip install faster-whisper") from exc
        try:
            self.model = WhisperModel(model, device=device, compute_type="int8")
        except Exception as exc:
            raise VoiceError(f"Could not load the Whisper model {model!r} ({exc}). A model name is downloaded "
                             "from huggingface.co; if that is blocked, copy the model folder here and set "
                             "WHISPER_MODEL to its path.") from exc

    def transcribe(self, wav: bytes, language: str | None = None, keyterms: Iterable[str] = ()) -> str:
        with wave.open(io.BytesIO(wav)) as w:
            samples = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
        segments, _ = self.model.transcribe(
            samples, language=None if language in (None, "auto") else language, beam_size=1,
            initial_prompt=", ".join(t for t in keyterms if t) or None)
        return " ".join(s.text.strip() for s in segments).strip()


# ---------------------------------------------------------------- audio devices

def _sounddevice():
    try:
        import sounddevice
    except (ImportError, OSError) as exc:
        raise VoiceError("Voice needs the sounddevice package: pip install sounddevice") from exc
    return sounddevice


def require_audio() -> None:
    """Raise VoiceError unless the audio package works (called at start-up)."""
    _sounddevice()


class Recorder:
    """Records the default microphone until stop() is called."""

    def __init__(self, rate: int = 16000) -> None:
        self.rate = rate
        self._chunks: list[np.ndarray] = []
        self._stream = None
        self.started = 0.0

    def start(self) -> None:
        sd = _sounddevice()
        self._chunks = []
        try:
            self._stream = sd.InputStream(samplerate=self.rate, channels=1, dtype="int16",
                                          callback=lambda data, frames, t, status: self._chunks.append(data.copy()))
            self._stream.start()
        except Exception as exc:
            self._stream = None
            raise VoiceError(f"Could not open the microphone: {exc}. Check Windows Settings > Privacy > "
                             "Microphone.") from exc
        self.started = time.monotonic()

    @property
    def seconds(self) -> float:
        return time.monotonic() - self.started if self._stream else 0.0

    def stop(self) -> bytes:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        samples = np.concatenate(self._chunks)[:, 0] if self._chunks else np.zeros(0, dtype=np.int16)
        return wav_bytes(samples, self.rate)


class Speaker:
    """Plays 16-bit mono PCM while it arrives. stop() cuts it off (from another thread)."""

    def __init__(self, rate: int = PCM_RATE) -> None:
        self.rate = rate
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def play(self, chunks: Iterable[bytes], on_first_audio: Callable[[], None] | None = None) -> None:
        sd = _sounddevice()
        self._stop.clear()
        leftover = b""
        try:
            stream = sd.RawOutputStream(samplerate=self.rate, channels=1, dtype="int16")
            stream.start()
        except Exception as exc:
            raise VoiceError(f"Could not open the speaker: {exc}") from exc
        first = True
        try:
            for chunk in chunks:
                if self._stop.is_set():
                    stream.abort()
                    return
                data = leftover + chunk
                usable = len(data) - len(data) % 2          # whole 16-bit samples only
                leftover = data[usable:]
                if usable:
                    if first and on_first_audio:
                        on_first_audio()
                    first = False
                    stream.write(data[:usable])
            stream.stop()                                   # lets the last audio finish
        finally:
            stream.close()
            close = getattr(chunks, "close", None)
            if close:
                close()


# ------------------------------------------------------------------ daily limit

class UsageTracker:
    """Counts the characters sent to text-to-speech today, kept in a small JSON file."""

    def __init__(self, path: str | None) -> None:
        self.path = path
        self._memory = 0                    # used when there is no file (path=None)
        self._lock = threading.Lock()

    def _load(self) -> dict:
        try:
            with open(self.path, encoding="utf-8") as f:
                data = json.load(f)
            if data.get("date") == date.today().isoformat() and isinstance(data.get("chars"), int):
                return data
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        return {"date": date.today().isoformat(), "chars": 0}

    def used_today(self) -> int:
        with self._lock:
            return self._load()["chars"] if self.path else self._memory

    def add(self, chars: int) -> None:
        with self._lock:
            if not self.path:
                self._memory += chars
                return
            data = self._load()
            data["chars"] += chars
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            with open(self.path, "w", encoding="utf-8") as f:
                json.dump(data, f)


# ----------------------------------------------------------------- conversation

class VoiceChat:
    """Push-to-talk conversation, run in background threads so the video never freezes.

    state: idle -> listening -> transcribing -> thinking -> speaking -> idle

    toggle() while idle starts listening, while listening stops and answers, and while the answer
    is being spoken cuts it off and starts listening again. ask_text() is the keyboard fallback.

    ask(question, history, context) -> (answer text, seconds) calls the language model.
    tts(text) -> iterator of PCM chunks. on_turn(entry) receives one log dict per finished turn.
    """

    def __init__(self, stt, tts: Callable[[str], Iterator[bytes]], ask: Callable, recorder=None, speaker=None,
                 usage: UsageTracker | None = None, *, language: str = "auto", keyterms: Iterable[str] = (),
                 speak: bool = True, daily_char_limit: int = 0, max_speech_chars: int = 300,
                 max_record_s: float = 15, history_turns: int = 4, on_turn: Callable[[dict], None] | None = None,
                 ask_audio: Callable | None = None) -> None:
        self.stt, self.tts, self.ask = stt, tts, ask
        self.recorder = recorder or Recorder()
        self.speaker = speaker or Speaker()
        self.usage = usage or UsageTracker(None)
        self.language, self.keyterms = language, list(keyterms)
        self.muted = not speak
        self.daily_char_limit, self.max_speech_chars = daily_char_limit, max_speech_chars
        self.max_record_s = max_record_s
        self.history: deque[tuple[str, str]] = deque(maxlen=max(history_turns, 0))
        self.on_turn = on_turn
        self.ask_audio = ask_audio        # Option 2: (wav, history, context) -> (question heard, answer, seconds)
        self.state = "idle"
        self.question = self.answer = self.error = self.notice = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._released = 0.0
        self._first_audio: float | None = None

    @property
    def busy(self) -> bool:
        return self.state != "idle"

    def status(self) -> str:
        """Short text for the on-screen status line."""
        if self.state == "listening":
            return f"LISTENING {self.recorder.seconds:.0f}s  [v] to send"
        return {"idle": "voice: [v] talk" + ("  (muted)" if self.muted else ""),
                "transcribing": "Transcribing...", "thinking": "Thinking...",
                "speaking": "Speaking  [v] to interrupt"}[self.state]

    def toggle_mute(self) -> bool:
        self.muted = not self.muted
        if self.muted:
            self.speaker.stop()
        return self.muted

    def interrupt(self) -> None:
        if self.state == "speaking":
            self.speaker.stop()

    def toggle(self, context=None) -> None:
        """The talk key: start listening / stop and answer / interrupt the answer and listen."""
        with self._lock:
            state = self.state
        if state == "speaking":
            self.speaker.stop()
            self.wait(2)                         # let the speaking thread finish
            state = "idle"
        if state == "idle":
            self.question = self.answer = self.error = self.notice = None
            try:
                self.recorder.start()
            except VoiceError as exc:
                self._fail(exc)
                return
            self.state = "listening"
        elif state == "listening":
            self._finish(context)
        # transcribing / thinking: a question is already being answered

    def tick(self, context=None) -> None:
        """Call every frame: stops listening after max_record_s."""
        if self.state == "listening" and self.recorder.seconds >= self.max_record_s:
            self._finish(context)

    def ask_text(self, question: str, context=None) -> bool:
        """Keyboard fallback: ask a typed question. Returns False if busy or empty."""
        question = question.strip()
        if not question or self.busy:
            return False
        self.question = self.answer = self.error = self.notice = None
        self._start(None, question, context)
        return True

    def wait(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def close(self) -> None:
        self.speaker.stop()
        if self.state == "listening":
            self.recorder.stop()
            self.state = "idle"

    # ---- internals

    def _fail(self, exc: Exception) -> None:
        self.error = str(exc)
        print(f"Voice error: {exc}", flush=True)

    def _finish(self, context) -> None:
        wav = self.recorder.stop()
        self._released = time.monotonic()
        self._start(wav, None, context)

    def _start(self, wav: bytes | None, question: str | None, context) -> None:
        self.state = "transcribing" if wav is not None else "thinking"
        if wav is None:
            self._released = time.monotonic()
        context = context() if callable(context) else context     # frames as they are right now
        self._thread = threading.Thread(target=self._run, args=(wav, question, context), daemon=True)
        self._thread.start()

    def _run(self, wav: bytes | None, question: str | None, context) -> None:
        entry: dict = {"type": "voice", "language": self.language}
        try:
            if wav is not None and self.ask_audio is not None:    # Option 2: no speech-to-text
                self.state = "thinking"
                question, answer, llm_s = self.ask_audio(wav, list(self.history), context)
                self.question = question
                print(f"\nYou asked: {question}", flush=True)
            else:                                                  # the normal way: speech-to-text first
                if wav is not None:
                    t = time.monotonic()
                    question = self.stt.transcribe(wav, self.language, self.keyterms)
                    entry["stt_s"] = round(time.monotonic() - t, 2)
                    if not question:
                        raise VoiceError("Didn't catch that: no speech was heard. Try again a bit closer or louder.")
                self.question = question
                print(f"\nYou asked: {question}", flush=True)
                self.state = "thinking"
                answer, llm_s = self.ask(question, list(self.history), context)
            entry["llm_s"] = round(llm_s, 2)
            self.answer = answer
            self.history.append((question, answer))
            print(f"Answer:    {answer}", flush=True)
            entry.update(question=question, answer=answer)
            self._speak(answer, entry)
        except Exception as exc:                     # shown on screen; the video keeps running
            entry["error"] = str(exc)
            self._fail(exc)
        finally:
            self.state = "idle"
            if self.on_turn and ("question" in entry or "error" in entry):
                self.on_turn(entry)

    def _speak(self, answer: str, entry: dict) -> None:
        text = speech_text(answer, self.max_speech_chars)
        entry["spoken_chars"] = 0
        if self.muted or not text:
            return
        limit = self.daily_char_limit
        if limit and self.usage.used_today() + len(text) > limit:
            self.notice = f"Daily speech limit reached ({limit} characters): answers are shown, not spoken."
            entry["skipped"] = "daily limit"
            print(self.notice, flush=True)
            return
        self.state = "speaking"
        self._first_audio = None
        try:
            chunks = self.tts(text)
            self.usage.add(len(text))               # billed when generated, even if cut off
            entry["spoken_chars"] = len(text)
            self.speaker.play(chunks, on_first_audio=self._mark_first_audio)
        except VoiceError as exc:                    # the answer is still on screen
            entry["error"] = f"speech failed: {exc}"
            self._fail(exc)
        if self._first_audio is not None:
            entry["to_first_audio_s"] = round(self._first_audio - self._released, 2)

    def _mark_first_audio(self) -> None:
        self._first_audio = time.monotonic()
