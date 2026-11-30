"""Voice conversation: ElevenLabs calls (local fake server), audio playback and the turn logic (fakes)."""

import io
import json
import sys
import threading
import time
import types
import wave
from datetime import date, timedelta
from http.server import BaseHTTPRequestHandler, HTTPServer

import numpy as np
import pytest

import voice
from voice import (ElevenLabs, Speaker, UsageTracker, VoiceChat, VoiceError, WhisperTranscriber,
                   speech_text, wav_bytes)

seen = {}
PCM = bytes(range(256)) * 40 + b"\x01"          # odd length on purpose


class FakeElevenLabs(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        key = self.headers.get("xi-api-key")
        seen["key"] = key
        if key == "no-permission":
            return self.reply(401, json.dumps({"detail": {"status": "missing_permissions",
                              "message": "The API key you used is missing the permission speech_to_text."}}).encode())
        if key == "no-credits":
            return self.reply(401, json.dumps({"detail": {"status": "quota_exceeded",
                              "message": "This request exceeds your quota of 131000."}}).encode())
        if key == "busy":
            return self.reply(429, b"{}")
        if key != "good-key":
            return self.reply(401, b"{}")
        if self.path == "/v1/speech-to-text":
            seen["stt_body"] = body
            return self.reply(200, json.dumps({"text": " Apa yang ada di atas meja? "}).encode())
        seen["tts_path"], seen["tts_json"] = self.path, json.loads(body)
        self.reply(200, PCM, "audio/pcm")


@pytest.fixture(scope="module")
def server():
    httpd = HTTPServer(("127.0.0.1", 0), FakeElevenLabs)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()


# ---------------------------------------------------------------- ElevenLabs

def test_wav_bytes_is_a_valid_wav():
    with wave.open(io.BytesIO(wav_bytes(np.zeros(16000, dtype=np.int16), 16000))) as w:
        assert (w.getnchannels(), w.getframerate(), w.getnframes()) == (1, 16000, 16000)


def test_transcribe_sends_model_language_and_keyterms(server):
    eleven = ElevenLabs("good-key", "voice123", "flash", "scribe_v2", base_url=server)
    assert eleven.transcribe(b"RIFF....", "ms", ["ONU", "CPE"]) == "Apa yang ada di atas meja?"
    body = seen["stt_body"]
    assert b"scribe_v2" in body and b'name="language_code"' in body
    assert body.count(b'name="keyterms"') == 2 and b"ONU" in body and b"CPE" in body


def test_auto_language_sends_no_language_code(server):
    ElevenLabs("good-key", base_url=server).transcribe(b"x", "auto")
    assert b"language_code" not in seen["stt_body"] and b"keyterms" not in seen["stt_body"]


def test_speak_stream_requests_raw_pcm_from_the_flash_model(server):
    eleven = ElevenLabs("good-key", "voice123", "eleven_flash_v2_5", base_url=server)
    assert b"".join(eleven.speak_stream("Ada mug dan pen.")) == PCM
    assert seen["tts_path"] == "/v1/text-to-speech/voice123/stream?output_format=pcm_22050"
    assert seen["tts_json"] == {"text": "Ada mug dan pen.", "model_id": "eleven_flash_v2_5"}


def test_default_voice_is_used_when_none_given(server):
    list(ElevenLabs("good-key", None, base_url=server).speak_stream("hi"))
    assert voice.DEFAULT_VOICE_ID in seen["tts_path"]


@pytest.mark.parametrize("key, message", [
    ("wrong", "ELEVENLABS_API_KEY"),
    ("no-permission", "missing the permission speech_to_text"),
    ("no-credits", "credits are used up"),
    ("busy", "busy"),
])
def test_errors_are_explained(server, key, message):
    eleven = ElevenLabs(key, base_url=server)
    with pytest.raises(VoiceError, match=message):
        eleven.transcribe(b"x")
    with pytest.raises(VoiceError, match=message):         # raised at the call, not on the first chunk
        eleven.speak_stream("hi")


def test_missing_key():
    with pytest.raises(VoiceError, match="ELEVENLABS_API_KEY"):
        ElevenLabs(None)


def test_unreachable_server_is_a_voice_error():
    with pytest.raises(VoiceError, match="Could not reach"):
        ElevenLabs("k", base_url="http://127.0.0.1:9", timeout_s=2).transcribe(b"x")


# ------------------------------------------------------------------- text

@pytest.mark.parametrize("text, expected", [
    ("**Two** routers,\n- one blinking\n- one off.", "Two routers, one blinking one off."),
    ("<think>hmm</think>It is an ONT.", "It is an ONT."),
    ("Look 👀 at the `LOS` light # now", "Look at the LOS light now"),
    ("  spaced \n\n out  ", "spaced out"),
])
def test_speech_text_removes_markup(text, expected):
    assert speech_text(text, 300) == expected


def test_speech_text_cuts_at_a_sentence():
    text = "First sentence here. Second sentence here. Third sentence here."
    assert speech_text(text, 45) == "First sentence here. Second sentence here."
    assert speech_text("one two three four five six", 15) == "one two three"
    assert speech_text(text, 0) == text                       # 0 = no limit


# ------------------------------------------------------------------ usage

def test_usage_counts_and_persists(tmp_path):
    path = str(tmp_path / "sub" / "usage.json")
    a = UsageTracker(path)
    assert a.used_today() == 0
    a.add(120)
    a.add(30)
    assert UsageTracker(path).used_today() == 150             # a new run sees the same day's total


def test_usage_resets_on_a_new_day_and_survives_a_corrupt_file(tmp_path):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps({"date": (date.today() - timedelta(days=1)).isoformat(), "chars": 999}))
    assert UsageTracker(str(path)).used_today() == 0
    path.write_text("not json")
    tracker = UsageTracker(str(path))
    assert tracker.used_today() == 0
    tracker.add(5)
    assert tracker.used_today() == 5


def test_usage_in_memory():
    tracker = UsageTracker(None)
    tracker.add(7)
    assert tracker.used_today() == 7


# ---------------------------------------------------------------- speaker

class FakeStream:
    instances = []

    def __init__(self, **kwargs):
        self.kwargs, self.writes, self.state = kwargs, [], "new"
        FakeStream.instances.append(self)

    def start(self): self.state = "started"
    def stop(self): self.state = "stopped"
    def abort(self): self.state = "aborted"
    def close(self): self.state += "+closed"
    def write(self, data): self.writes.append(bytes(data))


@pytest.fixture
def fake_sd(monkeypatch):
    FakeStream.instances = []
    monkeypatch.setattr(voice, "_sounddevice", lambda: types.SimpleNamespace(RawOutputStream=FakeStream))
    return FakeStream


def test_speaker_plays_whole_samples_only(fake_sd):
    firsts = []
    Speaker().play(iter([b"\x01\x02\x03", b"\x04\x05\x06\x07", b"\x08"]), on_first_audio=lambda: firsts.append(1))
    stream = fake_sd.instances[0]
    assert b"".join(stream.writes) == bytes(range(1, 9))      # nothing lost
    assert all(len(w) % 2 == 0 for w in stream.writes)        # never half a sample
    assert stream.kwargs == {"samplerate": 22050, "channels": 1, "dtype": "int16"}
    assert stream.state == "stopped+closed" and firsts == [1]


def test_speaker_stop_cuts_playback_and_closes_the_download(fake_sd):
    speaker, closed = Speaker(), []

    def chunks():
        try:
            for _ in range(100):
                yield b"\x00\x00" * 100
                speaker.stop()
        finally:
            closed.append(True)

    gen = chunks()
    speaker.play(gen)
    stream = fake_sd.instances[0]
    assert stream.state == "aborted+closed" and len(stream.writes) == 1 and closed == [True]


def test_speaker_reports_a_missing_device(monkeypatch):
    class Broken:
        def __init__(self, **kw): raise OSError("no device")
    monkeypatch.setattr(voice, "_sounddevice", lambda: types.SimpleNamespace(RawOutputStream=Broken))
    with pytest.raises(VoiceError, match="Could not open the speaker"):
        Speaker().play(iter([b"\x00\x00"]))


# ------------------------------------------------------------ conversation

class FakeRecorder:
    def __init__(self):
        self.seconds, self.started, self.fail = 0.0, 0, False

    def start(self):
        if self.fail:
            raise VoiceError("Could not open the microphone: denied")
        self.started += 1

    def stop(self):
        return b"wav"


class FakeSTT:
    def __init__(self, *texts):
        self.texts, self.calls = list(texts), []

    def transcribe(self, wav, language=None, keyterms=()):
        self.calls.append((wav, language, list(keyterms)))
        return self.texts.pop(0) if self.texts else ""


class FakeSpeaker:
    def __init__(self, block=False):
        self.played, self.block, self.stopped = [], block, threading.Event()

    def stop(self):
        self.stopped.set()

    def play(self, chunks, on_first_audio=None):
        self.stopped.clear()
        data = b"".join(chunks)
        if on_first_audio:
            on_first_audio()
        self.played.append(data)
        if self.block:
            assert self.stopped.wait(5)


def make_chat(*questions, ask=None, tts=None, speaker=None, **kw):
    turns, asked, spoken = [], [], []

    def default_ask(question, history, context):
        asked.append((question, list(history), context))
        return f"Answer to {question}", 0.4

    def default_tts(text):
        spoken.append(text)
        return iter([b"\x01\x00", b"\x02\x00"])

    chat = VoiceChat(FakeSTT(*questions), tts or default_tts, ask or default_ask, recorder=FakeRecorder(),
                     speaker=speaker or FakeSpeaker(), on_turn=turns.append, **kw)
    chat.turns, chat.asked, chat.spoken = turns, asked, spoken
    return chat


def talk(chat, context="ctx"):
    chat.toggle(context)
    assert chat.state == "listening"
    chat.toggle(context)
    chat.wait(5)


def test_full_voice_turn():
    chat = make_chat("What is the red light?", language="ms", keyterms=["ONU"])
    talk(chat)
    assert chat.state == "idle" and chat.error is None
    assert chat.question == "What is the red light?" and chat.answer == "Answer to What is the red light?"
    assert chat.stt.calls == [(b"wav", "ms", ["ONU"])]
    assert chat.asked[0][0] == "What is the red light?" and chat.asked[0][2] == "ctx"   # the frames travel along
    assert chat.spoken == ["Answer to What is the red light?"]
    entry = chat.turns[0]
    assert entry["type"] == "voice" and entry["spoken_chars"] == len(chat.spoken[0])
    assert {"stt_s", "llm_s", "to_first_audio_s"} <= set(entry)
    assert chat.usage.used_today() == len(chat.spoken[0])


def test_conversation_remembers_earlier_turns_up_to_the_limit():
    chat = make_chat("one", "two", "three", history_turns=2)
    for _ in range(3):
        talk(chat)
    assert chat.asked[1][1] == [("one", "Answer to one")]
    assert chat.asked[2][1] == [("one", "Answer to one"), ("two", "Answer to two")]


def test_context_can_be_a_function_called_when_listening_stops():
    chat = make_chat("hi")
    chat.toggle(lambda: "fresh frames")
    chat.toggle(lambda: "fresh frames")
    chat.wait(5)
    assert chat.asked[0][2] == "fresh frames"


def test_silence_is_reported_and_nothing_is_asked():
    chat = make_chat("")
    talk(chat)
    assert "no speech was heard" in chat.error and chat.answer is None
    assert chat.asked == [] and chat.state == "idle"
    assert "no speech" in chat.turns[0]["error"]


def test_muted_answers_are_shown_but_not_spoken():
    chat = make_chat("hi", speak=False)
    talk(chat)
    assert chat.answer and chat.spoken == [] and chat.turns[0]["spoken_chars"] == 0
    assert chat.toggle_mute() is False and chat.muted is False


def test_daily_limit_switches_speech_off():
    chat = make_chat("one", "two", daily_char_limit=40)
    talk(chat)                                                  # "Answer to one" = 13 chars
    talk(chat)                                                  # 13 + 13 = 26 <= 40
    chat.stt.texts.append("three is a much longer question")
    talk(chat)                                                  # 26 + 31 > 40
    assert len(chat.spoken) == 2
    assert "Daily speech limit" in chat.notice and chat.turns[2]["skipped"] == "daily limit"
    assert chat.answer == "Answer to three is a much longer question"


def test_long_answers_are_cut_before_speaking():
    chat = make_chat("hi", ask=lambda q, h, c: ("One. " * 100, 0.1), max_speech_chars=20)
    talk(chat)
    assert chat.spoken == ["One. One. One. One."] and len(chat.spoken[0]) <= 20


def test_speech_failure_keeps_the_answer():
    def broken(text):
        raise VoiceError("ElevenLabs credits are used up")
    chat = make_chat("hi", tts=broken)
    talk(chat)
    assert chat.answer and "credits" in chat.error and chat.state == "idle"
    assert "speech failed" in chat.turns[0]["error"]
    assert chat.usage.used_today() == 0                         # nothing was generated, nothing counted


def test_model_failure_is_reported_and_the_chat_continues():
    def failing(q, h, c):
        raise RuntimeError("Server returned 500")
    chat = make_chat("hi", ask=failing)
    talk(chat)
    assert "500" in chat.error and chat.state == "idle" and chat.spoken == []


def test_microphone_failure_is_reported():
    chat = make_chat()
    chat.recorder.fail = True
    chat.toggle()
    assert chat.state == "idle" and "microphone" in chat.error


def test_listening_stops_by_itself_after_the_maximum():
    chat = make_chat("hi", max_record_s=15)
    chat.toggle("ctx")
    chat.recorder.seconds = 14
    chat.tick("ctx")
    assert chat.state == "listening"
    chat.recorder.seconds = 16
    chat.tick("ctx")
    chat.wait(5)
    assert chat.answer == "Answer to hi"


def test_typed_question_fallback():
    chat = make_chat()
    assert chat.ask_text("  ", "ctx") is False                  # blank is ignored
    assert chat.ask_text("what is this?", "ctx") is True
    chat.wait(5)
    assert chat.question == "what is this?" and chat.spoken == ["Answer to what is this?"]
    assert "stt_s" not in chat.turns[0]                         # no transcription happened


def test_talk_key_is_ignored_while_the_model_is_working():
    gate = threading.Event()

    def slow(q, h, c):
        assert gate.wait(5)
        return "ok", 0.1
    chat = make_chat("hi", ask=slow)
    chat.toggle()
    chat.toggle()
    time.sleep(0.1)
    assert chat.state in ("transcribing", "thinking")
    chat.toggle()                                               # must not start a second recording
    assert chat.recorder.started == 1
    gate.set()
    chat.wait(5)


def test_talk_key_interrupts_the_answer_and_listens_again():
    speaker = FakeSpeaker(block=True)
    chat = make_chat("hi", speaker=speaker)
    chat.toggle()
    chat.toggle()
    for _ in range(100):
        if chat.state == "speaking":
            break
        time.sleep(0.02)
    assert chat.state == "speaking" and "Speaking" in chat.status()
    chat.toggle()                                               # barge-in
    assert speaker.stopped.is_set() and chat.state == "listening" and chat.recorder.started == 2
    assert chat.question is None and chat.answer is None        # the screen is cleared for the new question


def test_interrupt_and_mute_stop_the_speaker():
    speaker = FakeSpeaker(block=True)
    chat = make_chat("hi", speaker=speaker)
    chat.toggle()
    chat.toggle()
    for _ in range(100):
        if chat.state == "speaking":
            break
        time.sleep(0.02)
    chat.interrupt()
    chat.wait(5)
    assert speaker.stopped.is_set() and chat.state == "idle"
    chat.toggle_mute()
    assert "muted" in chat.status()


def test_status_texts():
    chat = make_chat()
    assert "[v] talk" in chat.status()
    chat.toggle()
    assert chat.status().startswith("LISTENING")
    chat.close()
    assert chat.state == "idle"


# ---------------------------------------------------------------- whisper

def test_whisper_transcriber_with_a_fake_model(monkeypatch):
    calls = {}

    class FakeModel:
        def __init__(self, name, device, compute_type):
            calls["init"] = (name, device, compute_type)

        def transcribe(self, samples, language, beam_size, initial_prompt):
            calls["args"] = (samples.dtype, len(samples), language, initial_prompt)
            seg = types.SimpleNamespace
            return [seg(text=" Apa itu "), seg(text="ONU?")], None

    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    stt = WhisperTranscriber("small")
    wav = wav_bytes(np.zeros(8000, dtype=np.int16), 16000)
    assert stt.transcribe(wav, "auto", ["ONU", "CPE"]) == "Apa itu ONU?"
    assert calls["init"] == ("small", "auto", "int8")
    assert calls["args"] == (np.dtype("float32"), 8000, None, "ONU, CPE")
    stt.transcribe(wav, "ms")
    assert calls["args"][2:] == ("ms", None)


def test_whisper_errors_say_what_to_do(monkeypatch):
    monkeypatch.setitem(sys.modules, "faster_whisper", None)    # import fails
    with pytest.raises(VoiceError, match="pip install faster-whisper"):
        WhisperTranscriber()

    def blocked(*a, **k):
        raise OSError("getaddrinfo failed")
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=blocked))
    with pytest.raises(VoiceError, match="huggingface.co.*WHISPER_MODEL"):
        WhisperTranscriber("small")


def test_audio_direct_skips_speech_to_text():
    heard = []

    def ask_audio(wav, history, context):
        heard.append((wav, list(history), context))
        return "Is the ONT on?", "Yes.", 0.7

    chat = make_chat(ask_audio=ask_audio)
    talk(chat)
    assert chat.error is None and chat.stt.calls == []                  # no transcription at all
    assert heard == [(b"wav", [], "ctx")] and chat.asked == []
    assert (chat.question, chat.answer) == ("Is the ONT on?", "Yes.")
    assert chat.history[-1] == ("Is the ONT on?", "Yes.") and chat.spoken == ["Yes."]
    entry = chat.turns[0]
    assert "stt_s" not in entry and entry["llm_s"] == 0.7 and "to_first_audio_s" in entry


def test_typed_questions_still_use_the_text_path_with_audio_direct():
    chat = make_chat(ask_audio=lambda wav, history, context: ("x", "y", 0.1))
    assert chat.ask_text("What is this?", "ctx")
    chat.wait(5)
    assert chat.asked[0][0] == "What is this?" and chat.answer == "Answer to What is this?"
