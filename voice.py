"""Voice conversation: microphone -> speech-to-text -> Qwen -> text-to-speech -> speaker.

Two ways to ask (LISTEN in settings.py):
    'always'  RealtimeListener streams the microphone to ElevenLabs realtime speech-to-text the whole
              time; when you stop talking the question is sent by itself (no key to press)
    'key'     press V, speak, press V (Recorder + one speech-to-text request per question)
With STREAM_ANSWER the answer is spoken sentence by sentence while Qwen is still writing it.

Speech-to-text and text-to-speech use ElevenLabs (ELEVENLABS_API_KEY in .env). The spoken answer
is streamed as raw 16-bit audio and played while it arrives, so FFmpeg is not needed. Needs the
sounddevice package for the microphone and speaker.

Cost control: only the answer is ever spoken (never the automatic descriptions), answers are cut
to MAX_SPEECH_CHARS, and a daily character limit switches speech off for the rest of the day.
"""

from __future__ import annotations

import base64
import io
import json
import os
import queue
import re
import threading
import time
import urllib.parse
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


_SENTENCE_END = re.compile(r"[.!?\u3002](?:[\"')\]]*)\s+|\n+")


_PHRASE_END = re.compile(r"[,;:\u2013\u2014](?:\s+)")


def split_sentences(text: str, min_chars: int = 12, first: bool = False) -> tuple[list[str], str]:
    """Split finished sentences off the front of text that is still being written.

    Returns (finished sentences, the unfinished rest). A sentence only counts as finished once a
    space or line break follows its full stop, so "3.5" or "e.g." mid-sentence is not cut. Very short
    pieces ("Yes.") are kept with the next one unless they are all there is.
    first=True (nothing spoken yet): a long first sentence may also be cut at a comma, after 25
    characters or more, so the first words are spoken sooner.
    """
    sentences: list[str] = []
    start = 0
    if first and not _SENTENCE_END.search(text):
        for m in _PHRASE_END.finditer(text):
            if len(text[:m.end()].strip()) >= 25:
                return [text[:m.end()].strip()], text[m.end():]
    for m in _SENTENCE_END.finditer(text):
        piece = text[start:m.end()].strip()
        if len(piece) >= min_chars or (piece and not sentences and m.end() == len(text)):
            sentences.append(piece)
            start = m.end()
    return sentences, text[start:]


# ------------------------------------------------------------------ ElevenLabs

class ElevenLabs:
    """Speech-to-text (Scribe) and streaming text-to-speech over the ElevenLabs REST API."""

    def __init__(self, api_key: str | None, voice_id: str | None = None,
                 tts_model: str = "eleven_flash_v2_5", stt_model: str = "scribe_v2",
                 base_url: str | None = None, timeout_s: float = 60,
                 voice_settings: dict | None = None, language_code: str | None = None) -> None:
        if not api_key:
            raise VoiceError("No ElevenLabs key: put ELEVENLABS_API_KEY=... in your .env file.")
        self.base_url = (base_url or ELEVENLABS_URL).rstrip("/")
        self.voice_id = voice_id or DEFAULT_VOICE_ID
        self.tts_model, self.stt_model = tts_model, stt_model
        self.timeout_s = timeout_s
        # stability / similarity_boost / style / use_speaker_boost: sent with every spoken answer so
        # the voice keeps its own character (None = the voice's saved defaults)
        self.voice_settings = voice_settings
        # e.g. 'ms': read the text with Malay pronunciation (Flash / Turbo v2.5 and v3 only)
        self.language_code = language_code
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

    def tts_body(self, text: str) -> dict:
        """The text-to-speech request: text, model, and the voice settings / language when set."""
        body: dict = {"text": text, "model_id": self.tts_model}
        if self.voice_settings:
            body["voice_settings"] = self.voice_settings
        if self.language_code:
            body["language_code"] = self.language_code
        return body

    def speak_stream(self, text: str) -> Iterator[bytes]:
        """Start text-to-speech and return an iterator of 16-bit mono PCM chunks (22.05 kHz).

        The request is sent immediately, so errors are raised here, not on the first chunk.
        """
        try:
            r = self.session.post(f"{self.base_url}/v1/text-to-speech/{self.voice_id}/stream",
                                  params={"output_format": f"pcm_{PCM_RATE}"},
                                  json=self.tts_body(text),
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
                 ask_stream: Callable | None = None) -> None:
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
        # ask_stream(question, history, context) -> iterator of text pieces: speak while it writes
        self.ask_stream = ask_stream
        self._cut_speech = threading.Event()
        self._spoke_until = 0.0
        self._speech_end: float | None = None
        self.state = "idle"
        self.question = self.answer = self.error = self.notice = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._released = 0.0
        self._first_audio: float | None = None

    @property
    def busy(self) -> bool:
        return self.state != "idle"

    @property
    def recently_spoke(self) -> bool:
        """True while an answer is playing and for half a second after (so the mic won't hear it)."""
        return self.state == "speaking" or time.monotonic() < self._spoke_until + 0.5

    def _stop_speech(self) -> None:
        self._cut_speech.set()
        self.speaker.stop()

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
            self._stop_speech()
        return self.muted

    def interrupt(self) -> None:
        if self.state == "speaking":
            self._stop_speech()

    def toggle(self, context=None) -> None:
        """The talk key: start listening / stop and answer / interrupt the answer and listen."""
        with self._lock:
            state = self.state
        if state == "speaking":
            self._stop_speech()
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

    def ask_text(self, question: str, context=None, speech_end: float | None = None) -> bool:
        """Ask a question as text (typed, or heard by the always-listening microphone).
        Returns False if busy or empty. speech_end = when you stopped talking (time.monotonic()),
        so the log can say how long you waited from your last word to the first sound."""
        question = question.strip()
        if not question or self.busy:
            return False
        self.question = self.answer = self.error = self.notice = None
        self._speech_end = speech_end
        self._start(None, question, context)
        return True

    def wait(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout)

    def close(self) -> None:
        self._stop_speech()
        if self.state == "listening":
            self.recorder.stop()
            self.state = "idle"

    # ---- internals

    def _fail(self, exc: Exception) -> None:
        self.error = str(exc)
        print(f"Voice error: {exc}", flush=True)

    def _finish(self, context) -> None:
        wav = self.recorder.stop()
        self._released = self._speech_end = time.monotonic()      # V pressed = you stopped talking
        self._start(wav, None, context)

    def _start(self, wav: bytes | None, question: str | None, context) -> None:
        self._cut_speech.clear()
        self.state = "transcribing" if wav is not None else "thinking"
        if wav is None:
            self._released = time.monotonic()
        context = context() if callable(context) else context     # frames as they are right now
        self._thread = threading.Thread(target=self._run, args=(wav, question, context), daemon=True)
        self._thread.start()

    def _run(self, wav: bytes | None, question: str | None, context) -> None:
        entry: dict = {"type": "voice", "language": self.language}
        try:
            if wav is not None:
                t = time.monotonic()
                question = self.stt.transcribe(wav, self.language, self.keyterms)
                entry["stt_s"] = round(time.monotonic() - t, 2)
                if not question:
                    raise VoiceError("Didn't catch that: no speech was heard. Try again a bit closer or louder.")
            self.question = question
            print(f"\nYou asked: {question}", flush=True)
            self.state = "thinking"
            if self.ask_stream is not None:              # speak sentence by sentence while it writes
                answer = self._answer_streaming(question, context, entry)
                self.history.append((question, answer))
                print(f"Answer:    {answer}", flush=True)
                entry.update(question=question, answer=answer)
            else:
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
            if self._speech_end is not None:          # from your last word, incl. speech-to-text
                entry["after_speech_s"] = round(self._first_audio - self._speech_end, 2)
        self._spoke_until = time.monotonic()

    def _mark_first_audio(self) -> None:
        self._first_audio = time.monotonic()
        self.state = "speaking"

    # ---- streamed answers: speak the first sentence while the model is still writing the rest

    def _answer_streaming(self, question: str, context, entry: dict) -> str:
        started = time.monotonic()
        pieces = self.ask_stream(question, list(self.history), context)   # raises if the request fails
        entry["spoken_chars"] = 0
        sentences: queue.Queue[str | None] = queue.Queue()
        player = None
        if not self.muted:
            self._first_audio = None
            player = threading.Thread(target=self._play_sentences, args=(sentences, entry), daemon=True)
            player.start()
        text = pending = ""
        more = player is not None                         # False once the spoken part is complete
        try:
            for piece in pieces:
                if not text:
                    entry["first_text_s"] = round(time.monotonic() - started, 2)
                text += piece
                self.answer = text.strip()                # the answer grows on screen
                if more:
                    pending += piece
                    ready, pending = split_sentences(pending, first=entry["spoken_chars"] == 0)
                    for sentence in ready:
                        if not self._queue_sentence(sentence, sentences, entry):
                            more = False
                            break
            entry["llm_s"] = round(time.monotonic() - started, 2)
            if more and pending.strip():
                self._queue_sentence(pending, sentences, entry)
        finally:
            if player is not None:
                sentences.put(None)
                player.join()
        answer = text.strip()
        if not answer:
            raise VoiceError("The model returned no answer (try a higher CHAT_MAX_TOKENS).")
        self.answer = answer
        return answer

    def _queue_sentence(self, sentence: str, sentences: queue.Queue, entry: dict) -> bool:
        """Hand one sentence to the speaker. Returns False when nothing more should be spoken."""
        if self._cut_speech.is_set():
            return False
        text = speech_text(sentence, 0)
        if not text:
            return True
        room = self.max_speech_chars - entry["spoken_chars"] if self.max_speech_chars else None
        if room is not None and len(text) > room:
            text = speech_text(text, room) if entry["spoken_chars"] == 0 else ""   # cut at a sentence
            if not text:
                return False
        limit = self.daily_char_limit
        if limit and self.usage.used_today() + len(text) > limit:
            self.notice = f"Daily speech limit reached ({limit} characters): answers are shown, not spoken."
            entry["skipped"] = "daily limit"
            print(self.notice, flush=True)
            return False
        self.usage.add(len(text))                         # billed when generated, even if cut off
        entry["spoken_chars"] += len(text)
        sentences.put(text)
        return room is None or len(text) < room

    def _play_sentences(self, sentences: queue.Queue, entry: dict) -> None:
        """Speaker side: turn each sentence into speech as it arrives and play it without gaps.

        A second thread fetches the audio of the next sentence while the current one plays.
        """
        audio: queue.Queue[bytes | None] = queue.Queue()

        def fetch() -> None:
            ended = False                                 # True once the writer's end mark was read
            try:
                while True:
                    sentence = sentences.get()
                    if sentence is None:
                        ended = True
                        break
                    if self._cut_speech.is_set():
                        break
                    for chunk in self.tts(sentence):
                        if self._cut_speech.is_set():
                            break
                        audio.put(chunk)
            except VoiceError as exc:                     # the answer is still on screen
                entry["error"] = f"speech failed: {exc}"
                self._fail(exc)
                self._cut_speech.set()
            finally:
                audio.put(None)
                while not ended and sentences.get() is not None:   # read up to the writer's end mark
                    pass

        fetcher = threading.Thread(target=fetch, daemon=True)
        fetcher.start()

        def chunks() -> Iterator[bytes]:
            while (chunk := audio.get()) is not None:
                yield chunk

        try:
            self.speaker.play(chunks(), on_first_audio=self._mark_first_audio)
        except VoiceError as exc:
            entry["error"] = f"speech failed: {exc}"
            self._fail(exc)
            self._cut_speech.set()
        fetcher.join(5)
        if self._first_audio is not None:
            entry["to_first_audio_s"] = round(self._first_audio - self._released, 2)
            if self._speech_end is not None:          # from your last word, incl. speech-to-text
                entry["after_speech_s"] = round(self._first_audio - self._speech_end, 2)
        self._spoke_until = time.monotonic()


# ------------------------------------------------------------------ always listening

REALTIME_STT_URL = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
REALTIME_STT_MODEL = "scribe_v2_realtime"
LISTEN_RATE = 16000                       # 16-bit mono PCM, 16 kHz
LISTEN_BLOCK = 1600                       # 100 ms of audio per message
REALTIME_ERRORS = {"error", "auth_error", "quota_exceeded", "rate_limited", "input_error",
                   "invalid_request", "transcriber_error", "resource_exhausted", "queue_overflow",
                   "session_time_limit_exceeded", "chunk_size_exceeded", "unaccepted_terms",
                   "commit_throttled", "insufficient_audio_activity"}
# Errors that reconnecting cannot fix: listening stops and says why. Any other error is printed,
# and if the server then closes the connection, the listener reconnects by itself.
REALTIME_FATAL = {"auth_error", "quota_exceeded", "unaccepted_terms", "invalid_request"}
RECONNECT_TRIES = 5


class RealtimeListener:
    """Always listening: the microphone streams to ElevenLabs realtime speech-to-text over one open
    connection (a WebSocket), and the words are transcribed while you speak. When you pause, the
    server decides the sentence is finished and on_question(text) is called. No key to press.

    hold() -> True while the answer is being worked on or spoken: silence is sent instead of the
    microphone then, so the speakers' sound is never taken for a new question but the connection
    stays busy (the server closes a connection that gets no audio). paused = the user paused it.
    If the server closes the connection anyway (a time limit, a network hiccup), it reconnects.
    """

    def __init__(self, api_key: str, on_question: Callable[[str], None], *,
                 on_speech_start: Callable[[], None] | None = None, hold: Callable[[], bool] | None = None,
                 language: str = "auto", keyterms: Iterable[str] = (), silence_s: float = 0.6,
                 filter_noise: bool = False, vad_threshold: float | None = None,
                 min_speech_ms: int | None = None,
                 model: str = REALTIME_STT_MODEL, connect=None, url: str = REALTIME_STT_URL) -> None:
        if not api_key:
            raise VoiceError("Always listening needs ELEVENLABS_API_KEY in .env.")
        self.api_key, self.on_question = api_key, on_question
        self.on_speech_start, self.hold = on_speech_start, hold
        self.language, self.model, self.base_url = language, model, url
        # Realtime keyterms: at most 50, each at most 20 characters
        self.keyterms = [t for t in keyterms if t and len(t) <= 20][:50]
        self.silence_s = min(max(silence_s, 0.3), 3.0)
        # Background noise: ElevenLabs removes background sound before transcribing (filter_noise);
        # vad_threshold 0.1-0.9 = how clearly someone must speak to count (higher ignores more);
        # min_speech_ms = sounds shorter than this (a cough, a click) are not speech
        self.filter_noise = filter_noise
        self.vad_threshold = None if vad_threshold is None else min(max(vad_threshold, 0.1), 0.9)
        self.min_speech_ms = min_speech_ms
        self.last_speech_at = 0.0          # when the words last changed: about when you stopped
        self._connect = connect
        self.paused = False
        self.ready = False
        self.partial = ""                  # what is being said right now
        self.error: str | None = None
        self._in_speech = False
        self._audio: queue.Queue[bytes] = queue.Queue(maxsize=100)
        self._stop = threading.Event()
        self._ws = None
        self._mic = None
        self._threads: list[threading.Thread] = []
        self.reconnects = 0

    def url(self) -> str:
        params = [("model_id", self.model), ("audio_format", f"pcm_{LISTEN_RATE}"),
                  ("commit_strategy", "vad"), ("vad_silence_threshold_secs", str(self.silence_s))]
        if self.vad_threshold is not None:
            params.append(("vad_threshold", str(self.vad_threshold)))
        if self.min_speech_ms:
            params.append(("min_speech_duration_ms", str(int(self.min_speech_ms))))
        if self.filter_noise:
            params.append(("filter_background_audio", "true"))
        if self.language and self.language != "auto":
            params.append(("language_code", self.language))
        params += [("keyterms", term) for term in self.keyterms]
        return f"{self.base_url}?{urllib.parse.urlencode(params)}"

    def _open(self):
        """Open one realtime speech-to-text connection (a WebSocket)."""
        connect = self._connect
        if connect is None:
            from websockets.sync.client import connect
        return connect(self.url(), additional_headers={"xi-api-key": self.api_key}, open_timeout=15)

    def start(self) -> None:
        if self._connect is None:
            try:
                import websockets.sync.client  # noqa: F401
            except ImportError as exc:
                raise VoiceError("Always listening needs the websockets package: pip install websockets") from exc
        try:
            self._ws = self._open()
        except Exception as exc:
            raise VoiceError(f"Could not open ElevenLabs realtime speech-to-text: {exc}") from exc
        sd = _sounddevice()
        try:
            self._mic = sd.RawInputStream(samplerate=LISTEN_RATE, channels=1, dtype="int16",
                                          blocksize=LISTEN_BLOCK, callback=self._on_audio)
            self._mic.start()
        except Exception as exc:
            self.stop()
            raise VoiceError(f"Could not open the microphone: {exc}. Check Windows Settings > Privacy > "
                             "Microphone.") from exc
        self._threads = [threading.Thread(target=self._send_loop, daemon=True),
                         threading.Thread(target=self._receive_loop, daemon=True)]
        for thread in self._threads:
            thread.start()

    @property
    def held(self) -> bool:
        return self.paused or bool(self.hold and self.hold())

    @property
    def in_speech(self) -> bool:
        """True from the first heard words until the question is complete."""
        return self._in_speech

    def status(self) -> str:
        if self.error:
            return f"Listening stopped: {self.error[:60]}"
        if self.paused:
            return "Listening paused  [v] to resume"
        if self.partial:
            return f"Hearing: {self.partial[-60:]}"
        if self.ready:
            return "LISTENING: just talk"
        return "Reconnecting the microphone..." if self.reconnects else "Connecting the microphone..."

    def _on_audio(self, indata, frames, t, status) -> None:
        if self._stop.is_set():
            return
        data = bytes(indata)
        if self.held:                      # keep the connection busy, but with silence
            data = bytes(len(data))
        try:
            self._audio.put_nowait(data)
        except queue.Full:                 # the connection fell behind: drop the oldest audio
            try:
                self._audio.get_nowait()
            except queue.Empty:
                pass
            self._audio.put_nowait(data)

    def _send_loop(self) -> None:
        while not self._stop.is_set():
            try:
                chunk = self._audio.get(timeout=0.25)
            except queue.Empty:
                continue
            message = {"message_type": "input_audio_chunk", "audio_base_64": base64.b64encode(chunk).decode("ascii"),
                       "commit": False, "sample_rate": LISTEN_RATE}
            try:
                self._ws.send(json.dumps(message))
            except Exception:
                continue                   # the connection is being reopened: this audio is dropped

    def _receive_loop(self) -> None:
        while not self._stop.is_set():
            try:
                raw = self._ws.recv(timeout=0.5)
            except TimeoutError:
                continue
            except Exception as exc:
                if self._stop.is_set() or not self._reconnect(exc):
                    return
                continue
            try:
                self.handle(json.loads(raw))
            except ValueError:
                continue

    def _reconnect(self, why: Exception) -> bool:
        """The server closed the connection: open a new one. False if that keeps failing."""
        self.ready, self.partial, self._in_speech = False, "", False
        print(f"Speech-to-text connection closed ({why}); reconnecting...", flush=True)
        try:
            self._ws.close()
        except Exception:
            pass
        last: Exception = why
        for attempt in range(RECONNECT_TRIES):
            if self._stop.wait(min(1 + attempt, 3)):
                return False
            try:
                self._ws = self._open()
            except Exception as exc:
                last = exc
                continue
            self.reconnects += 1
            print("Listening again.", flush=True)
            return True
        self._failed(f"could not reconnect ({last})")
        return False

    def handle(self, message: dict) -> None:
        """One message from the server."""
        kind = message.get("message_type")
        if kind == "session_started":
            self.ready = True
        elif kind == "partial_transcript":
            text = str(message.get("text") or "").strip()
            if text and not self._in_speech:
                self._in_speech = True
                if self.on_speech_start:
                    self.on_speech_start()
            if text != self.partial:
                self.last_speech_at = time.monotonic()
            self.partial = text
        elif kind == "committed_transcript":
            text = str(message.get("text") or "").strip()
            self._in_speech, self.partial = False, ""
            if text:
                self.on_question(text)
        elif kind in REALTIME_ERRORS:
            detail = message.get("error") or message.get("message") or kind
            if kind in REALTIME_FATAL:
                self._failed(str(detail))
            else:
                print(f"Speech-to-text: {detail}", flush=True)       # passing: keep listening

    def _failed(self, why: str) -> None:
        if self.error is None:
            self.error = why
            print(f"Always listening stopped: {why}", flush=True)
        self._stop.set()

    def stop(self) -> None:
        self._stop.set()
        if self._mic is not None:
            try:
                self._mic.stop()
                self._mic.close()
            except Exception:
                pass
            self._mic = None
        if self._ws is not None:
            try:
                self._ws.close()
            except Exception:
                pass
        for thread in self._threads:
            thread.join(2)
