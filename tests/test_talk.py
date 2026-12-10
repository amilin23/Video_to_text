"""talk.py: hands-free voice questions. No microphone, speakers or network.

The first tests need nothing extra. The ones marked `pipecat` use Pipecat's own test pipeline and
are skipped when Pipecat is not installed.
"""

import asyncio
import base64
import json
import time
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import talk
from knowledge import Selection
from qwen_client import KNOWLEDGE_INTRO, REFERENCE_INTRO


def frame_of(value, shape=(480, 640, 3)):
    return np.full(shape, value, np.uint8)


def decode(url):
    data = base64.b64decode(url.split(",", 1)[1])
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def make_args(**over):
    values = dict(chat_prompt=None, language="auto", history_turns=1, chat_frames=2, chat_max_side=320,
                  knowledge_max_chars=12000, knowledge_top_k=5, knowledge_max_images=2,
                  model="qwen-vl", temperature=0.2, chat_max_tokens=250, extra_body=None,
                  voice_id=None, tts_model="eleven_flash_v2_5", stt_keyterms=["ONU", "LOS"],
                  listen_silence=0.6, listen_min_speech_ms=300, keys="private", api_key="k",
                  base_url="https://qwen.example/v1", speak=True, max_speech_chars=0, daily_char_limit=0,
                  elevenlabs_key="el", timeout=30, stt_model="realtime", listen_filter_noise=True)
    values.update(over)
    return SimpleNamespace(**values)


# ---------------------------------------------------------------- the right frame

def test_the_frame_from_when_you_started_talking_is_kept():
    camera = talk.CameraState()
    camera.set_latest(frame_of(10), 1.0)
    camera.user_started()                           # you start asking here
    camera.set_latest(frame_of(200), 3.0)           # the camera moves on while you talk
    frames, t = camera.take_question_frames(1)
    assert t == 1.0 and len(frames) == 1 and frames[0].mean() == 10


def test_webcam_also_sends_the_frame_from_when_you_stopped():
    camera = talk.CameraState()
    camera.set_latest(frame_of(10), 1.0)
    camera.user_started()
    camera.set_latest(frame_of(200), 3.0)
    frames, t = camera.take_question_frames(2)
    assert t == 1.0 and [f.mean() for f in frames] == [10, 200]
    assert camera.question_frame is None            # used once


def test_a_paused_video_sends_one_frame():
    camera = talk.CameraState(pause_on_question=True)
    camera.set_latest(frame_of(10), 7.5)
    camera.user_started()
    assert camera.check_freeze()                    # the window stops reading new frames
    frames, t = camera.take_question_frames(2)
    assert len(frames) == 1 and t == 7.5
    camera.bot_started()
    camera.bot_stopped()
    assert not camera.check_freeze()                # the answer was spoken: play on


def test_the_pause_ends_by_itself_when_nothing_is_answered(monkeypatch):
    camera = talk.CameraState(pause_on_question=True)
    camera.set_latest(frame_of(1))
    camera.user_started()
    monkeypatch.setattr(talk.time, "monotonic", lambda: time.time() + 10_000)
    assert not camera.check_freeze()


def test_noise_without_words_does_not_keep_the_video_paused_or_the_frame(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(talk.time, "monotonic", lambda: clock[0])
    camera = talk.CameraState(pause_on_question=True)
    camera.set_latest(frame_of(10), 1.0)
    camera.user_started()                           # a cough: voice detection fires
    camera.speech_stopped()
    clock[0] += 1.0
    assert camera.check_freeze()                    # still waiting a moment for words
    clock[0] += talk.NO_WORDS_S
    assert not camera.check_freeze()                # no words: play on...
    camera.set_latest(frame_of(99), 9.0)
    camera.user_started()                           # ...and the real question keeps ITS frame
    frames, t = camera.take_question_frames(1)
    assert t == 9.0 and frames[0].mean() == 99


def test_words_keep_the_video_paused_until_the_answer(monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(talk.time, "monotonic", lambda: clock[0])
    camera = talk.CameraState(pause_on_question=True)
    camera.set_latest(frame_of(10), 1.0)
    camera.user_started()
    camera.words_heard()
    camera.speech_stopped()
    clock[0] += 5
    assert camera.check_freeze()                    # Qwen is still thinking
    camera.bot_started()
    clock[0] += 60
    assert camera.check_freeze()                    # paused for as long as it speaks
    camera.bot_stopped()
    assert not camera.check_freeze()


def test_a_typed_question_uses_the_frame_on_screen():
    camera = talk.CameraState()
    camera.set_latest(frame_of(42), 2.0)
    frames, t = camera.take_question_frames(2)
    assert len(frames) == 1 and frames[0].mean() == 42 and t == 2.0


# ---------------------------------------------------------------- what Qwen receives

class FakeKB:
    def __init__(self):
        self.calls = []

    def select(self, question, scene, max_chars, top_k, max_images):
        self.calls.append((question, scene))
        return Selection(text="[faq.md] LOS red = fibre cut.", refs=["faq.md#1"],
                         images=[("Example (bad): bent cable", "data:image/jpeg;base64,AAAA")],
                         image_refs=["cpe_kb.db#3"])


def test_messages_carry_knowledge_reference_photos_then_the_live_frame_before_the_question():
    camera = talk.CameraState()
    camera.scene = "A router on a shelf."
    camera.set_latest(frame_of(10), 4.0)
    camera.user_started()
    kb = FakeKB()
    old_picture = {"role": "user", "content": [{"type": "text", "text": "old"},
                                               {"type": "image_url", "image_url": {"url": "x"}}]}
    messages = [{"role": "system", "content": "base"},
                {"role": "user", "content": "first question"}, {"role": "assistant", "content": "first answer"},
                old_picture,
                {"role": "user", "content": "second question"}, {"role": "assistant", "content": "second answer"},
                {"role": "user", "content": "Is the LOS light red?"}]

    out, selection, t = talk.prepare_messages(messages, camera, kb, make_args(history_turns=1))

    assert kb.calls == [("Is the LOS light red?", "A router on a shelf.")]
    assert t == 4.0 and selection.refs == ["faq.md#1"]
    assert out[0]["role"] == "system" and KNOWLEDGE_INTRO in out[0]["content"] and "fibre cut" in out[0]["content"]
    texts = [m.get("content") for m in out[1:] if isinstance(m.get("content"), str)]
    assert texts == ["second question", "second answer", "Is the LOS light red?"]   # 1 earlier turn kept
    pictures = out[-2]
    parts = pictures["content"]
    assert parts[0]["text"] == REFERENCE_INTRO
    urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
    assert urls[0] == "data:image/jpeg;base64,AAAA"                 # the example first...
    live = decode(urls[1])                                         # ...then the live frame
    assert max(live.shape[:2]) == 320 and live.mean() < 20
    intro = next(p["text"] for p in parts if p["type"] == "text" and "LIVE" in p["text"])
    assert intro.startswith("Now the LIVE camera.") and "A router on a shelf." in intro
    assert sum(talk.has_image(m) for m in out) == 1                 # the old picture is gone


def test_without_a_knowledge_base_only_the_frame_is_added():
    camera = talk.CameraState()
    camera.set_latest(frame_of(10))
    out, selection, _ = talk.prepare_messages([{"role": "user", "content": "What is this?"}], camera, None,
                                              make_args())
    assert selection is None and KNOWLEDGE_INTRO not in out[0]["content"]
    assert talk.has_image(out[1]) and out[2]["content"] == "What is this?"
    assert REFERENCE_INTRO not in json.dumps(out)


def test_service_settings():
    values = talk.service_settings(make_args(language="ms", extra_body={"a": 1}))
    assert values["stt"] == {"language": "ms", "secondary_languages": None, "keyterms": ["ONU", "LOS"],
                             "filter_background_audio": True}           # realtime is the default
    accurate = talk.service_settings(make_args(language="ms", stt_model="accurate"))["stt"]
    assert accurate == {"model": "scribe_v2", "language": "ms", "keyterms": ["ONU", "LOS"], "tag_audio_events": False}
    assert values["vad"] == {"stop_secs": 0.6, "start_secs": 0.3}
    assert values["llm"]["extra"] == {"extra_body": {"a": 1}} and values["llm"]["max_tokens"] == 250
    assert values["tts"] == {"voice": "21m00Tcm4TlvDq8ikWAM", "model": "eleven_flash_v2_5"}  # VOICE_ID empty
    assert talk.service_settings(make_args(voice_id="abc"))["tts"]["voice"] == "abc"


def test_english_with_malay():
    accurate = talk.service_settings(make_args(language="en+ms", stt_model="accurate"))["stt"]
    assert accurate["language"] is None                 # Scribe v2 detects each time (copes with mixing)
    realtime = talk.service_settings(make_args(language="en+ms", stt_model="realtime",
                                               listen_filter_noise=True))["stt"]
    assert realtime["language"] == "en" and realtime["secondary_languages"] == ["ms"]
    assert realtime["filter_background_audio"] is True
    assert "Malay" in talk.system_prompt(make_args(language="en+ms"))



# ---------------------------------------------------------------- memory of the video so far

def remembering_camera():
    camera = talk.CameraState()
    camera.memory.max_side = 320
    camera.memory.add(5, "A router on a shelf; the LOS light is red.", frame_of(60))
    camera.memory.add(20, "A person ties the cables behind the router.", frame_of(120))
    camera.memory.add(35, "The router lights are green; the person walks away.", frame_of(180))
    camera.set_latest(frame_of(240), 40)
    return camera


def test_the_timeline_keeps_the_newest_descriptions_when_they_do_not_all_fit():
    camera = remembering_camera()
    full = camera.memory.timeline(3000)
    assert full.splitlines()[0] == "[0:05] A router on a shelf; the LOS light is red."
    assert full.splitlines()[-1].startswith("[0:35]")
    short = camera.memory.timeline(110)
    assert short.startswith("(older descriptions left out)") and "[0:35]" in short and "[0:05]" not in short
    camera.memory.add(50, "   ", frame_of(1))                         # empty descriptions are not kept
    assert len(camera.memory) == 3


def test_recall_picks_the_earlier_frames_that_match_the_question():
    memory = remembering_camera().memory
    picked = memory.recall("Was the LOS light red earlier?", 1)
    assert [t for t, _, _ in picked] == [5]                            # 'LOS' and 'red' only match 0:05
    assert decode(picked[0][2]).mean() == pytest.approx(60, abs=2)
    assert memory.recall("what was the weather", 2) == []              # nothing matches: no frames
    assert memory.recall("LOS red", 2, before=5.5) == []               # the live frame shows that moment
    both = memory.recall("router cables", 2)
    assert [t for t, _, _ in both] == [20, 35]       # 0:20 matches both words; a tie goes to the newer; oldest first


def test_questions_about_the_past_are_recognised():
    assert talk.asks_about_the_past("Was the LOS light red earlier?")
    assert talk.asks_about_the_past("lampu LOS tadi warna apa")
    assert talk.asks_about_the_past("what did he do just now")
    assert not talk.asks_about_the_past("Is the LOS light red?")


def test_a_question_about_the_past_gets_the_timeline_and_the_earlier_frame():
    camera = remembering_camera()
    camera.user_started()
    out, _, t = talk.prepare_messages([{"role": "user", "content": "Was the LOS light red earlier?"}],
                                      camera, None, make_args(memory_frames=2, memory_max_chars=3000))
    assert t == 40
    parts = out[1]["content"]
    texts = [p["text"] for p in parts if p["type"] == "text"]
    assert texts[0] == talk.EARLIER_INTRO and texts[1].startswith("[0:05]")
    intro = texts[-1]
    assert intro.startswith("Now the LIVE camera.") and "[0:20] A person ties the cables" in intro
    urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
    assert len(urls) == 2                                              # the earlier frame, then the live one
    assert decode(urls[0]).mean() == pytest.approx(60, abs=2) and decode(urls[1]).mean() == pytest.approx(240, abs=2)


def test_a_question_about_now_gets_the_timeline_but_no_earlier_frames():
    camera = remembering_camera()
    out, _, _ = talk.prepare_messages([{"role": "user", "content": "Is the LOS light red?"}],
                                      camera, None, make_args(memory_frames=2, memory_max_chars=3000))
    parts = out[1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 1
    assert "[0:05] A router on a shelf" in parts[0]["text"]
    out, _, _ = talk.prepare_messages([{"role": "user", "content": "Was the LOS light red earlier?"}],
                                      camera, None, make_args(memory_frames=0, memory_max_chars=3000))
    assert sum(p["type"] == "image_url" for p in out[1]["content"]) == 1   # MEMORY_FRAMES = 0: text only

def test_a_time_in_the_question_is_understood():
    t = talk.time_in_question
    assert t("what was on screen at 0:21?") == 21
    assert t("apa ada pada 1:05") == 65
    assert t("at 21 seconds") == 21 and t("pada saat 21") == 21 and t("saat ke-21") == 21
    assert t("after 1 minute 5 seconds") == 65 and t("2 minit") == 120
    assert t("what happened 10 seconds ago", now=40) == 30 and t("10 saat lalu", now=5) == 0
    assert t("10 seconds ago") is None                                  # no clock to count back from
    for question in ("Is LAN 2 on?", "Is the 5G light on?", "Is 2.4G on?", "how many plugs, 4?"):
        assert t(question) is None


def test_a_named_time_gets_the_frame_from_then():
    camera = remembering_camera()
    out, _, _ = talk.prepare_messages([{"role": "user", "content": "What was on screen at 0:19?"}],
                                      camera, None, make_args(memory_frames=1, memory_max_chars=3000))
    parts = out[1]["content"]
    assert [p["text"] for p in parts if p["type"] == "text"][1].startswith("[0:20]")   # nearest to 0:19
    urls = [p["image_url"]["url"] for p in parts if p["type"] == "image_url"]
    assert decode(urls[0]).mean() == pytest.approx(120, abs=2)
    assert camera.memory.last_recalled == [20]
    assert camera.memory.at(80) is None                                 # nothing remembered near 1:20
    assert camera.memory.at(40, before=40) is None                      # the live frame shows it


def test_memory_off_sends_only_the_latest_description():
    camera = remembering_camera()
    camera.scene = "The router lights are green."
    out, _, _ = talk.prepare_messages([{"role": "user", "content": "Was the LOS light red at 0:05?"}],
                                      camera, None, make_args(memory=False, memory_frames=2, memory_max_chars=3000))
    parts = out[1]["content"]
    assert sum(p["type"] == "image_url" for p in parts) == 1           # the live frame only
    assert "[0:05]" not in parts[-2]["text"] and "The router lights are green." in parts[-2]["text"]
    assert camera.memory.last_recalled == []


def test_the_log_says_whether_memory_was_on(tmp_path):
    camera = talk.CameraState()
    path = tmp_path / "run.jsonl"
    log = talk.TurnLog(str(path), 0.0, camera)
    for recalled in ([5.0, 20.0], None):
        log.heard("was it red earlier")
        log.question_sent(None, 40.0, recalled)
        log.answer_piece("Yes, at 0:05.")
        log.turn_done()
    on, off = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert on["memory"] is True and on["earlier_frames_at_s"] == [5.0, 20.0]
    assert off["memory"] is False and "earlier_frames_at_s" not in off


# ---------------------------------------------------------------- APIGate

def test_apigate_base_url():
    assert talk.apigate_base_url("https://gw.tm/qwen/v1/chat/completions") == "https://gw.tm/qwen/v1"
    assert talk.apigate_base_url("https://gw.tm/qwen/v1/") == "https://gw.tm/qwen/v1"


def test_apigate_requests_get_a_fresh_token_and_go_to_the_exact_endpoint():
    httpx = pytest.importorskip("httpx")

    class FakeAuth:
        def __init__(self):
            self.calls = []

        def get_token(self, force=False):
            self.calls.append(force)
            return "tok-2" if force else "tok-1"

    auth = FakeAuth()
    client = talk.apigate_http_client(auth, "https://gw.tm/qwen/chat/completions?x=1", 30)
    request = httpx.Request("POST", "https://gw.tm/qwen/chat/completions", headers={"Authorization": "Bearer apigate"})
    asyncio.run(client.event_hooks["request"][0](request))
    assert request.headers["Authorization"] == "Bearer tok-1"
    assert str(request.url) == "https://gw.tm/qwen/chat/completions?x=1"
    asyncio.run(client.event_hooks["response"][0](httpx.Response(401, request=request)))
    assert auth.calls == [False, True]                              # a 401 fetches a new token
    asyncio.run(client.aclose())


# ---------------------------------------------------------------- start-up

def test_no_elevenlabs_key_means_no_voice(capsys):
    assert talk.start_talk(make_args(elevenlabs_key=None), None, 0.0) is None
    assert "ELEVENLABS_API_KEY" in capsys.readouterr().err


def test_a_missing_package_turns_voice_off_with_the_reason(capsys, tmp_path):
    def build(*a):
        raise talk.TalkUnavailable("the microphone/speaker needs PyAudio")
    assert talk.start_talk(make_args(knowledge_dir=str(tmp_path)), None, 0.0, build=build) is None
    assert "PyAudio" in capsys.readouterr().err


def test_overlay_states():
    camera = talk.CameraState()
    session = talk.Talk(camera, None, None, None, [])
    assert session.overlay()[1] == "Starting voice..."
    camera.connected = True
    assert session.overlay()[1] == "mic on: just talk"
    session.toggle_mic()
    assert session.overlay()[1:] == ("mic MUTED (m)", (0, 0, 255))
    camera.listening = False
    assert session.overlay()[1] == "voice off"


# ---------------------------------------------------------------- with Pipecat

@pytest.fixture
def pc():
    return pytest.importorskip("pipecat.frames.frames")


def run(processor, frames, **kw):
    from pipecat.tests.utils import run_test
    return asyncio.run(run_test(processor, frames_to_send=frames, **kw))


class Usage:
    def __init__(self, used=0):
        self.used, self.added = used, []

    def used_today(self):
        return self.used

    def add(self, n):
        self.added.append(n)


def test_question_frame_processor_updates_the_context(pc, tmp_path):
    from pipecat.processors.aggregators.llm_context import LLMContext

    camera = talk.CameraState()
    camera.set_latest(frame_of(10), 3.0)
    camera.user_started()
    log = talk.TurnLog(None, time.monotonic(), camera, kb_on=True)
    context = LLMContext(messages=[{"role": "system", "content": "x"}, {"role": "user", "content": "LOS red?"}])
    run(talk.QuestionFrame(camera, FakeKB(), make_args(), log), [pc.LLMContextFrame(context=context)],
        expected_down_frames=[pc.LLMContextFrame])
    messages = context.get_messages()
    assert "fibre cut" in messages[0]["content"] and talk.has_image(messages[1])
    assert log.frame_t == 3.0 and log.selection.refs == ["faq.md#1"]


def test_mic_gate_silences_the_microphone_when_muted_or_not_listening(pc):
    camera = talk.CameraState()
    sound = pc.InputAudioRawFrame(audio=b"\x01\x02" * 4, sample_rate=16000, num_channels=1)
    camera.listening = False
    down, _ = run(talk.MicGate(camera), [sound])
    assert down[0].audio == bytes(8)
    camera.listening, camera.mic_muted = True, False
    down, _ = run(talk.MicGate(camera), [sound])
    assert down[0].audio == b"\x01\x02" * 4


def text_frames(*pieces):
    from pipecat.frames.frames import LLMFullResponseEndFrame, LLMFullResponseStartFrame, LLMTextFrame
    return [LLMFullResponseStartFrame(), *[LLMTextFrame(text=p) for p in pieces], LLMFullResponseEndFrame()]


def test_speech_gate_stops_speaking_after_max_speech_chars_at_a_sentence_end(pc):
    camera = talk.CameraState()
    log = talk.TurnLog(None, 0.0, camera)
    usage = Usage()
    down, _ = run(talk.SpeechGate(camera, log, make_args(max_speech_chars=10), usage),
                  text_frames("The light is ", "red. ", "Check the ", "fibre."))
    texts = [f for f in down if isinstance(f, pc.LLMTextFrame)]
    assert [bool(f.skip_tts) for f in texts] == [False, False, True, True]
    assert usage.added == [18] and log.spoken_chars == 18


def test_speech_off_still_shows_and_logs_the_answer(pc, tmp_path):
    camera = talk.CameraState(pause_on_question=True)
    camera.set_latest(frame_of(1))
    camera.user_started()
    path = tmp_path / "log.jsonl"
    log = talk.TurnLog(str(path), time.monotonic(), camera)
    log.heard("Is it on?")
    down, _ = run(talk.SpeechGate(camera, log, make_args(speak=False), Usage()), text_frames("Yes."))
    assert all(f.skip_tts for f in down if isinstance(f, pc.LLMTextFrame))
    assert not camera.frozen                         # nothing to speak, so the video plays on
    entry = json.loads(path.read_text().splitlines()[0])
    assert entry["question"] == "Is it on?" and entry["spoken_chars"] == 0


def test_daily_limit_turns_speech_off(pc):
    camera = talk.CameraState()
    down, _ = run(talk.SpeechGate(camera, talk.TurnLog(None, 0.0, camera), make_args(daily_char_limit=100),
                                  Usage(used=100)), text_frames("Yes."))
    assert all(f.skip_tts for f in down if isinstance(f, pc.LLMTextFrame))
    assert "DAILY_CHAR_LIMIT" in camera.lines[-1]


def test_the_observer_follows_the_conversation_and_logs_the_turn(pc, tmp_path):
    camera = talk.CameraState(pause_on_question=True)
    camera.set_latest(frame_of(5), 12.0)
    path = tmp_path / "log.jsonl"
    log = talk.TurnLog(str(path), time.monotonic(), camera, kb_on=True)
    observer = talk.ConversationObserver(camera, log)

    def push(frame, first=True):
        asyncio.run(observer.on_push_frame(SimpleNamespace(frame=frame, first_push=first)))

    push(pc.VADUserStartedSpeakingFrame())
    assert camera.frozen and camera.question_frame is not None
    push(pc.InterimTranscriptionFrame(text="Is the", user_id="", timestamp=""))
    push(pc.VADUserStoppedSpeakingFrame())
    push(pc.TranscriptionFrame(text="Is the ONU on?", user_id="", timestamp=""))
    push(pc.TranscriptionFrame(text="ignored second pass", user_id="", timestamp=""), first=False)
    log.question_sent(Selection(refs=["faq.md#2"]), camera.take_question_frames(1)[1])
    push(pc.LLMFullResponseStartFrame())
    push(pc.LLMTextFrame(text="Yes, "))
    push(pc.LLMTextFrame(text="its light is green."))
    push(pc.BotStartedSpeakingFrame())
    log.latency(1.234)
    push(pc.BotStoppedSpeakingFrame())
    assert not camera.frozen
    entry = json.loads(path.read_text().splitlines()[0])
    assert entry["type"] == "voice" and entry["question"] == "Is the ONU on?"
    assert entry["answer"] == "Yes, its light is green." and entry["after_speech_s"] == 1.23
    assert entry["frame_at_s"] == 12.0 and entry["kb_sources"] == ["faq.md#2"] and entry["kb_images"] == []
    assert list(camera.lines) == ["You: Is the ONU on?", "Bot: Yes, its light is green."]


def test_only_sound_while_talking_is_sent_to_elevenlabs(pc, monkeypatch):
    from pipecat.services.elevenlabs.stt import ElevenLabsRealtimeSTTService

    sent, passed = [], []

    async def parent_audio(self, frame, direction):
        sent.append(frame.audio[:1])

    async def parent_frame(self, frame, direction):
        passed.append(type(frame).__name__)

    monkeypatch.setattr(ElevenLabsRealtimeSTTService, "process_audio_frame", parent_audio)
    monkeypatch.setattr(ElevenLabsRealtimeSTTService, "process_frame", parent_frame)
    stt = talk._speech_only_stt_class()(api_key="x", preroll_s=0.3)

    def chunk(n):                                   # 0.1 s of 16 kHz mono, tagged with n
        return pc.InputAudioRawFrame(audio=bytes([n]) * 3200, sample_rate=16000, num_channels=1)

    async def scenario():
        for n in range(10):                          # 1 s of silence/room sound: kept, not sent
            await stt.process_audio_frame(chunk(n), None)
        assert sent == []
        await stt.process_frame(pc.VADUserStartedSpeakingFrame(), None)
        await stt.process_audio_frame(chunk(50), None)       # talking: sent live
        await stt.process_frame(pc.VADUserStoppedSpeakingFrame(), None)
        await stt.process_audio_frame(chunk(60), None)       # after: not sent

    asyncio.run(scenario())
    assert sent == [bytes([7]), bytes([8]), bytes([9]), bytes([50])]   # the 0.3 s just before, then live
    assert stt.sent_s == pytest.approx(0.4)
    assert "VADUserStoppedSpeakingFrame" in passed    # the parent still asks for the transcript


class FakeTransport:
    def input(self):
        from pipecat.processors.frame_processor import FrameProcessor
        return FrameProcessor()

    def output(self):
        from pipecat.processors.frame_processor import FrameProcessor
        return FrameProcessor()


@pytest.mark.parametrize("keys, stt_model", [("private", "accurate"), ("public", "realtime")])
def test_the_pipeline_builds_for_both_kinds_of_keys(pc, keys, stt_model):
    args = make_args(keys=keys, stt_model=stt_model, language="en+ms", token_url="https://gw.tm/token", basic_auth="abc",
                     endpoint="https://gw.tm/qwen/v1/chat/completions")
    camera = talk.CameraState()
    worker = talk.build_pipeline(args, camera, talk.TurnLog(None, 0.0, camera), None, Usage(),
                                 transport=FakeTransport())
    assert worker is not None


def test_apigate_llm_uses_the_token_client(pc):
    args = make_args(keys="public", token_url="https://gw.tm/token", basic_auth="abc",
                     endpoint="https://gw.tm/qwen/v1/chat/completions")
    llm = talk.make_llm(args, talk.service_settings(args)["llm"])
    assert str(llm._client.base_url).rstrip("/") == "https://gw.tm/qwen/v1"
    hooks = llm._client._client.event_hooks["request"]
    assert any(h.__name__ == "add_token" for h in hooks)
