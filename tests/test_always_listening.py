"""Always listening, streamed answers and the question-start frame. No network, microphone or speaker."""

import base64
import json
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import live_camera
import voice
from qwen_client import Analysis, QwenClient, QwenError
from voice import RealtimeListener, VoiceChat, split_sentences

FRAME = np.zeros((10, 10, 3), dtype=np.uint8)


# ------------------------------------------------------------ streamed answers from Qwen

class StreamResponse:
    def __init__(self, pieces, status_code=200):
        self.status_code = status_code
        self.text = "boom"
        self.closed = False
        self.lines = [f"data: {json.dumps({'choices': [{'delta': {'content': p}}]})}" for p in pieces]
        self.lines += ["", "data: [DONE]"]

    def iter_lines(self, decode_unicode=False):
        yield from self.lines

    def close(self):
        self.closed = True


class StreamSession:
    def __init__(self, response):
        self.response, self.calls = response, []

    def post(self, url, **kwargs):
        self.calls.append(kwargs)
        return self.response


def stream_client(response):
    client = QwenClient("https://p/v1/chat/completions", "qwen", api_key="k",
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    client.session = StreamSession(response)
    return client


def test_answer_stream_yields_pieces_and_asks_for_a_stream():
    response = StreamResponse(["It is ", "a router.", " The LOS light is red."])
    client = stream_client(response)
    pieces = list(client.answer_stream("What is it?", [FRAME], scene="A desk.", scene_age_s=6.2))
    assert "".join(pieces) == "It is a router. The LOS light is red."
    call = client.session.calls[0]
    assert call["stream"] is True and call["json"]["stream"] is True
    assert call["json"]["chat_template_kwargs"] == {"enable_thinking": False}
    intro = call["json"]["messages"][-1]["content"][0]["text"]
    assert "about 6 seconds ago" in intro and "trust the images" in intro
    assert response.closed


def test_answer_stream_drops_a_thinking_block():
    client = stream_client(StreamResponse(["<th", "ink>hmm, let me", " see</think>", "Two cups."]))
    assert "".join(client.answer_stream("How many?", [FRAME])) == "Two cups."


def test_answer_stream_reports_a_failed_request_before_any_piece():
    client = stream_client(StreamResponse([], status_code=500))
    with pytest.raises(QwenError, match="500"):
        client.answer_stream("q", [FRAME])


def test_split_sentences_waits_for_the_space_after_a_full_stop():
    assert split_sentences("It is a router. The light") == (["It is a router."], "The light")
    assert split_sentences("Version 3.5 is") == ([], "Version 3.5 is")
    assert split_sentences("Yes. It is the ONU. ") == (["Yes. It is the ONU."], "")


# ------------------------------------------------------------ speaking while it writes

class Speaker:
    def __init__(self):
        self.played = []

    def stop(self):
        pass

    def play(self, chunks, on_first_audio=None):
        for chunk in chunks:
            if on_first_audio and not self.played:
                on_first_audio()
            self.played.append(chunk)


def streaming_chat(pieces, **kw):
    spoken, turns = [], []

    def tts(text):
        spoken.append(text)
        return iter([text.encode()])

    def ask_stream(question, history, context):
        def gen():
            for p in pieces:
                time.sleep(0.01)
                yield p
        return gen()

    chat = VoiceChat(None, tts, lambda *a: ("unused", 0), speaker=Speaker(), on_turn=turns.append,
                     ask_stream=ask_stream, **kw)
    chat.spoken, chat.turns = spoken, turns
    return chat


def test_a_streamed_answer_is_spoken_sentence_by_sentence():
    chat = streaming_chat(["The red light ", "is LOS. It means ", "no fibre signal. Check the cable"])
    assert chat.ask_text("What is the red light?", "ctx")
    chat.wait(5)
    assert chat.error is None and chat.state == "idle"
    assert chat.spoken == ["The red light is LOS.", "It means no fibre signal.", "Check the cable"]
    assert chat.speaker.played == [s.encode() for s in chat.spoken]           # in order, nothing lost
    assert chat.answer == "The red light is LOS. It means no fibre signal. Check the cable"
    entry = chat.turns[0]
    assert {"first_text_s", "llm_s", "to_first_audio_s"} <= set(entry)
    assert entry["spoken_chars"] == sum(len(s) for s in chat.spoken)
    assert chat.history[-1] == ("What is the red light?", chat.answer)


def test_a_streamed_answer_stops_speaking_at_the_character_limit():
    chat = streaming_chat(["First sentence here. ", "Second sentence here. ", "Third one."], max_speech_chars=30)
    chat.ask_text("q", "ctx")
    chat.wait(5)
    assert chat.spoken == ["First sentence here."]
    assert chat.answer.endswith("Third one.")                                  # still shown in full


def test_a_muted_streamed_answer_is_shown_not_spoken():
    chat = streaming_chat(["Shown only. ", "Not spoken."], speak=False)
    chat.ask_text("q", "ctx")
    chat.wait(5)
    assert chat.spoken == [] and chat.answer == "Shown only. Not spoken."


# ------------------------------------------------------------ always listening

def test_listener_url_carries_the_settings():
    listener = RealtimeListener("key", print, language="ms", keyterms=["ONT", "x" * 25], silence_s=0.1)
    url = listener.url()
    assert url.startswith("wss://api.elevenlabs.io/v1/speech-to-text/realtime?")
    assert "commit_strategy=vad" in url and "audio_format=pcm_16000" in url
    assert "vad_silence_threshold_secs=0.3" in url                            # clamped to 0.3..3
    assert "language_code=ms" in url and "keyterms=ONT" in url and "x" * 25 not in url
    assert "language_code" not in RealtimeListener("key", print).url()        # auto = no code


def test_listener_turns_a_finished_sentence_into_a_question():
    asked, starts = [], []
    listener = RealtimeListener("key", asked.append, on_speech_start=lambda: starts.append(1))
    listener.handle({"message_type": "session_started"})
    listener.handle({"message_type": "partial_transcript", "text": "what is"})
    listener.handle({"message_type": "partial_transcript", "text": "what is that"})
    assert starts == [1] and listener.status() == "Hearing: what is that"
    listener.handle({"message_type": "committed_transcript", "text": "What is that light?"})
    listener.handle({"message_type": "committed_transcript", "text": "  "})    # silence: nothing asked
    assert asked == ["What is that light?"] and listener.status() == "LISTENING: just talk"
    listener.handle({"message_type": "auth_error", "error": "invalid api key"})
    assert listener.error == "invalid api key" and "invalid api key" in listener.status()


class FakeWebSocket:
    def __init__(self):
        self.sent, self.closed = [], False
        self.inbox = [json.dumps({"message_type": "session_started"}),
                      json.dumps({"message_type": "committed_transcript", "text": "Is the ONU on?"})]

    def send(self, data):
        self.sent.append(json.loads(data))

    def recv(self, timeout=None):
        if self.inbox:
            return self.inbox.pop(0)
        time.sleep(timeout or 0.01)
        raise TimeoutError

    def close(self):
        self.closed = True


class FakeMic:
    def __init__(self, callback, **kw):
        self.callback, self.kw = callback, kw

    def start(self):
        pass

    def stop(self):
        pass

    def close(self):
        pass


def test_listener_streams_the_microphone_and_holds_it_while_answering(monkeypatch):
    mics = []
    monkeypatch.setattr(voice, "_sounddevice",
                        lambda: SimpleNamespace(RawInputStream=lambda **kw: mics.append(FakeMic(**kw)) or mics[-1]))
    ws, asked, busy = FakeWebSocket(), [], [False]
    listener = RealtimeListener("secret", asked.append, hold=lambda: busy[0],
                                connect=lambda url, **kw: (ws.__setattr__("headers", kw["additional_headers"]), ws)[1])
    listener.start()
    mic = mics[0]
    assert mic.kw["samplerate"] == 16000 and ws.headers == {"xi-api-key": "secret"}
    mic.callback(b"\x01\x02" * 4, 4, None, None)
    busy[0] = True
    mic.callback(b"\x03\x04" * 4, 4, None, None)                              # held: sent as silence
    for _ in range(100):
        if len(ws.sent) == 2 and asked:
            break
        time.sleep(0.02)
    listener.stop()
    assert asked == ["Is the ONU on?"] and listener.ready and ws.closed
    first, second = ws.sent
    assert first["message_type"] == "input_audio_chunk" and first["sample_rate"] == 16000
    assert base64.b64decode(first["audio_base_64"]) == b"\x01\x02" * 4
    assert base64.b64decode(second["audio_base_64"]) == bytes(8)              # silence keeps it alive


class ClosingWebSocket(FakeWebSocket):
    """Answers one question, then the server closes the connection (code 1000)."""

    def recv(self, timeout=None):
        if self.inbox:
            return self.inbox.pop(0)
        raise ConnectionError("received 1000 (OK)")


def test_listener_reconnects_when_the_server_closes(monkeypatch):
    monkeypatch.setattr(voice, "_sounddevice",
                        lambda: SimpleNamespace(RawInputStream=lambda **kw: FakeMic(**kw)))
    second = FakeWebSocket()
    second.inbox = [json.dumps({"message_type": "session_started"}),
                    json.dumps({"message_type": "committed_transcript", "text": "And the OLT?"})]
    sockets, asked = [ClosingWebSocket(), second], []
    listener = RealtimeListener("k", asked.append, connect=lambda url, **kw: sockets.pop(0))
    listener._stop.wait = lambda seconds: listener._stop.is_set()               # no waiting in the test
    listener.start()
    for _ in range(100):
        if len(asked) == 2:
            break
        time.sleep(0.02)
    listener.stop()
    assert asked == ["Is the ONU on?", "And the OLT?"]                       # still listening after the close
    assert listener.reconnects == 1 and listener.error is None


def test_listener_stops_on_an_error_reconnecting_cannot_fix():
    listener = RealtimeListener("k", print)
    listener.handle({"message_type": "insufficient_audio_activity"})           # passing: keeps listening
    assert listener.error is None
    listener.handle({"message_type": "quota_exceeded", "error": "out of credits"})
    assert listener.error == "out of credits"


# ------------------------------------------------------------ the app, always listening

class FakeCamera:
    def __init__(self, index):
        self.n = 0

    def isOpened(self):
        return True

    def get(self, prop):
        return 30.0

    def read(self):
        time.sleep(1 / 20)
        self.n += 1
        return True, np.full((240, 320, 3), self.n % 256, np.uint8)           # every frame differs

    def release(self):
        pass


class FakeClient:
    timeout_s = 5

    def analyze(self, frames, span_s=0.0, previous=None, detector_labels=None):
        return Analysis(["cup"], "A cup.", 0.1, "")


def test_always_listening_asks_with_the_frame_from_when_you_started(tmp_path, monkeypatch):
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    monkeypatch.setattr(live_camera.cv2, "VideoCapture", FakeCamera)
    contexts, made = [], {}

    def ask(question, history, context):
        contexts.append(context)
        return "A cup.", 0.1

    def fake_make_voice(args, client, on_turn):
        made["chat"] = VoiceChat(None, lambda text: iter([b"\x00\x00"]), ask, speaker=Speaker(), on_turn=on_turn)
        return made["chat"]

    class Listener:
        paused, error = False, None

        def status(self):
            return "LISTENING: just talk"

        def stop(self):
            made["stopped"] = True

    def fake_make_listener(args, chat, context, on_speech_start):
        def talk():                                   # start talking, finish 0.6 s later
            on_speech_start()
            time.sleep(0.6)
            chat.ask_text("What is on the desk?", context)
        threading.Timer(0.5, talk).start()
        return Listener()

    monkeypatch.setattr(live_camera, "make_voice", fake_make_voice)
    monkeypatch.setattr(live_camera, "make_listener", fake_make_listener)
    args = SimpleNamespace(camera=0, model="m", yolo=None, frames=2, frame_gap=0.1, interval=0,
                           no_display=True, max_runtime=2.5, voice=True, chat_frames=2, listen="always")
    live_camera.run_stream(args)

    assert len(contexts) == 1 and made["stopped"]
    start, newest = contexts[0]["frames"]
    assert start.std() == 0 and newest.std() == 0    # clean camera frames: no on-screen text drawn on them
    assert start[0, 0, 0] < newest[0, 0, 0]          # the first frame is from when you started talking
    assert contexts[0]["scene"] is None              # INTERVAL = 0: no automatic description
    log = next((tmp_path / "results_stream").glob("webcam0_*.jsonl"))
    entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert [e.get("type") for e in entries] == ["voice"]                        # no descriptions at all


# ------------------------------------------------------------ small fixes: voice, noise, timing, pause

def test_tts_sends_voice_settings_and_language():
    eleven = voice.ElevenLabs("k", "malay-voice", "eleven_flash_v2_5",
                              voice_settings={"stability": 0.8, "similarity_boost": 0.9}, language_code="ms")
    body = eleven.tts_body("It is the ONU.")
    assert body == {"text": "It is the ONU.", "model_id": "eleven_flash_v2_5",
                    "voice_settings": {"stability": 0.8, "similarity_boost": 0.9}, "language_code": "ms"}
    assert voice.ElevenLabs("k").tts_body("Hi") == {"text": "Hi", "model_id": "eleven_flash_v2_5"}


def test_tts_settings_from_args_and_multilingual_v2_ignores_the_language(capsys):
    args = SimpleNamespace(tts_stability=0.8, tts_similarity=0.9, tts_style=0.0, tts_speaker_boost=True,
                           tts_language="ms", tts_model="eleven_multilingual_v2")
    assert live_camera.tts_voice_settings(args) == {"stability": 0.8, "similarity_boost": 0.9, "style": 0.0,
                                                    "use_speaker_boost": True}
    assert live_camera.tts_language(args) is None and "ignored" in capsys.readouterr().err
    args.tts_model = "eleven_flash_v2_5"
    assert live_camera.tts_language(args) == "ms"


def test_the_first_phrase_is_cut_at_a_comma_to_speak_sooner():
    text = "The red light on the left, which is the LOS light"
    assert split_sentences(text, first=True) == (["The red light on the left,"], "which is the LOS light")
    assert split_sentences(text) == ([], text)                            # later sentences wait for a full stop
    assert split_sentences("Yes, it is.", first=True) == ([], "Yes, it is.")   # too short to cut


def test_listener_noise_options_go_into_the_url():
    url = RealtimeListener("k", print, filter_noise=True, vad_threshold=0.95, min_speech_ms=300).url()
    assert "filter_background_audio=true" in url and "vad_threshold=0.9" in url   # clamped to 0.9
    assert "min_speech_duration_ms=300" in url
    plain = RealtimeListener("k", print).url()
    assert "filter_background_audio" not in plain and "vad_threshold" not in plain


def test_short_questions_are_ignored_and_the_end_of_speech_is_passed_on(monkeypatch):
    made = {}

    class FakeListener:
        def __init__(self, key, on_question, **kw):
            made["on_question"], made["kw"] = on_question, kw
            self.last_speech_at = 123.0

        def start(self):
            pass

    asked = []
    chat = SimpleNamespace(busy=False, recently_spoke=False,
                           ask_text=lambda text, context, speech_end=None: asked.append((text, speech_end)) or True)
    monkeypatch.setattr(live_camera, "RealtimeListener", FakeListener)
    args = SimpleNamespace(listen="always", elevenlabs_key="k", language="en", stt_keyterms=["ONT"],
                           listen_silence=0.6, listen_filter_noise=True, listen_vad_threshold=0.6,
                           listen_min_speech_ms=300, min_question_words=2)
    live_camera.make_listener(args, chat, "ctx", None)
    made["on_question"]("Uh")                                            # one word: ignored
    made["on_question"]("Is the ONT on?")
    assert asked == [("Is the ONT on?", 123.0)]
    assert made["kw"]["filter_noise"] is True and made["kw"]["min_speech_ms"] == 300


def test_the_wait_from_your_last_word_is_logged():
    chat = streaming_chat(["It is the ONU. ", "The light is green."])
    assert chat.ask_text("Which box is it?", "ctx", speech_end=time.monotonic() - 0.4)
    chat.wait(5)
    entry = chat.turns[0]
    assert entry["after_speech_s"] >= 0.4 and entry["after_speech_s"] >= entry["to_first_audio_s"]


def test_question_intro_and_frame_size_reach_qwen():
    response = StreamResponse(["Ok."])
    client = stream_client(response)
    big = np.zeros((720, 1280, 3), dtype=np.uint8)
    list(client.answer_stream("q", [big], intro="Here is the camera view at the moment the question was asked.",
                              max_side=320))
    content = client.session.calls[0]["json"]["messages"][-1]["content"]
    assert content[0]["text"] == "Here is the camera view at the moment the question was asked."
    import cv2
    jpeg = base64.b64decode(content[1]["image_url"]["url"].split(",", 1)[1])
    image = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert max(image.shape[:2]) == 320


def test_a_video_pauses_on_the_question_and_goes_on_after_the_answer(tmp_path, monkeypatch):
    import cv2
    clip = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 60))
    for i in range(20):                                                  # 2 s, every frame different
        writer.write(np.full((60, 80, 3), 10 * i, np.uint8))
    writer.release()
    monkeypatch.setattr(live_camera, "STREAM_FOLDER", str(tmp_path / "results_stream"))
    monkeypatch.setattr(live_camera, "make_client", lambda args: FakeClient())
    contexts = []

    def ask(question, history, context):
        contexts.append(context)
        time.sleep(1.0)                                                  # a slow answer
        return "A grey square.", 1.0

    def fake_make_voice(args, client, on_turn):
        return VoiceChat(None, lambda text: iter([b"\x00\x00"]), ask, speaker=Speaker(), on_turn=on_turn)

    class Listener:
        paused, error, in_speech = False, None, False

        def status(self):
            return "LISTENING: just talk"

        def stop(self):
            pass

    def fake_make_listener(args, chat, context, on_speech_start):
        listener = Listener()

        def talk():
            listener.in_speech = True
            on_speech_start()
            time.sleep(0.3)
            listener.in_speech = False
            chat.ask_text("What is this?", context)
        threading.Timer(0.5, talk).start()
        return listener

    monkeypatch.setattr(live_camera, "make_voice", fake_make_voice)
    monkeypatch.setattr(live_camera, "make_listener", fake_make_listener)
    args = SimpleNamespace(camera=0, stream_video=str(clip), model="m", yolo=None, frames=2, frame_gap=0.1,
                           interval=0, no_display=True, max_runtime=10, voice=True, chat_frames=2,
                           listen="always", pause_on_question=True)
    began = time.monotonic()
    live_camera.run_stream(args)
    took = time.monotonic() - began

    assert took >= 3.0                                     # 2 s of video + about 1.3 s paused for the question
    (context,) = contexts
    assert len(context["frames"]) == 1 and "moment the question was asked" in context["intro"]
