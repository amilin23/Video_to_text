"""APIGate token handling and request shape. No network: sessions are faked."""

import numpy as np
import pytest

import qwen_client
from qwen_client import ApiGateAuth, QwenClient, QwenError


class FakeResponse:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self._body = body if body is not None else {}
        self.text = str(self._body)

    def json(self):
        return self._body


class FakeSession:
    """Records every post() and returns queued responses in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def post(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return self.responses.pop(0)


def token(value, expires_in=3600):
    return FakeResponse(200, {"access_token": value, "expires_in": expires_in})


def answer(text='{"objects": ["mug"], "description": "A mug on a desk."}'):
    return FakeResponse(200, {"choices": [{"message": {"content": text}}]})


FRAME = np.zeros((10, 10, 3), dtype=np.uint8)


def test_token_request_uses_basic_auth_and_client_credentials():
    session = FakeSession(token("t1"))
    auth = ApiGateAuth("https://gw/token", "QkFTSUM=", session=session)
    assert auth.get_token() == "t1"
    url, kw = session.calls[0]
    assert url == "https://gw/token"
    assert kw["data"] == {"grant_type": "client_credentials"}
    assert kw["headers"]["Authorization"] == "Basic QkFTSUM="
    assert kw["verify"] is False


def test_token_is_cached_until_expiry(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(qwen_client.time, "monotonic", lambda: now[0])
    session = FakeSession(token("t1", expires_in=3600), token("t2"))
    auth = ApiGateAuth("u", "b", session=session)
    assert auth.get_token() == "t1"
    now[0] += 3000                       # still within 3600 - 60 s margin
    assert auth.get_token() == "t1"
    assert len(session.calls) == 1
    now[0] += 600                        # past expiry
    assert auth.get_token() == "t2"
    assert len(session.calls) == 2


def test_token_without_expires_in_uses_50_minutes(monkeypatch):
    now = [0.0]
    monkeypatch.setattr(qwen_client.time, "monotonic", lambda: now[0])
    session = FakeSession(FakeResponse(200, {"access_token": "t1"}), token("t2"))
    auth = ApiGateAuth("u", "b", session=session)
    auth.get_token()
    now[0] = 49 * 60
    assert auth.get_token() == "t1"
    now[0] = 51 * 60
    assert auth.get_token() == "t2"


def test_bad_credentials_raise_clear_error():
    auth = ApiGateAuth("u", "b", session=FakeSession(FakeResponse(401, {"error": "invalid_client"})))
    with pytest.raises(QwenError, match="401"):
        auth.get_token()


def make_client(api_responses, token_responses=(token("t1"),)):
    auth = ApiGateAuth("https://gw/token", "b", session=FakeSession(*token_responses))
    client = QwenClient("https://gw/v1/chat/completions", "Qwen/Qwen3-VL-4B-Instruct", auth=auth,
                        extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    client.session = FakeSession(*api_responses)
    return client, auth


def test_analyze_posts_to_endpoint_with_bearer_token():
    client, _ = make_client([answer()])
    result = client.analyze([FRAME, FRAME], span_s=1.0)
    assert result.objects == ["mug"]
    assert result.description == "A mug on a desk."

    url, kw = client.session.calls[0]
    assert url == "https://gw/v1/chat/completions"
    assert kw["headers"]["Authorization"] == "Bearer t1"
    assert kw["verify"] is False
    payload = kw["json"]
    assert payload["model"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}
    images = [c for c in payload["messages"][1]["content"] if c["type"] == "image_url"]
    assert len(images) == 2


def test_401_refreshes_token_and_retries_once():
    client, auth = make_client([FakeResponse(401), answer()],
                               token_responses=(token("old"), token("new")))
    result = client.analyze([FRAME])
    assert result.objects == ["mug"]
    headers = [kw["headers"]["Authorization"] for _, kw in client.session.calls]
    assert headers == ["Bearer old", "Bearer new"]


def test_second_401_is_reported_not_retried_forever():
    client, _ = make_client([FakeResponse(401), FakeResponse(401)],
                            token_responses=(token("a"), token("b")))
    with pytest.raises(QwenError, match="401"):
        client.analyze([FRAME])
    assert len(client.session.calls) == 2


def test_custom_system_prompt_is_sent():
    client, _ = make_client([answer()])
    client.system_prompt = "Be brief."
    client.analyze([FRAME])
    assert client.session.calls[0][1]["json"]["messages"][0]["content"] == "Be brief."


def test_check_server_reports_token_failure():
    client, _ = make_client([], token_responses=(FakeResponse(401),))
    assert "APIGATE" in client.check_server()


# ------------------------------------------------ answering spoken questions

def chat_payload(client):
    return client.session.calls[0][1]["json"]


def test_answer_sends_frames_history_and_question():
    client, _ = make_client([answer("The red LOS light means no fibre signal.")])
    text, latency = client.answer("What does the red light mean?", [FRAME, FRAME],
                                  history=[("Hi", "Hello."), ("Is it on?", "Yes.")],
                                  scene="A router on a desk.", language="ms", max_tokens=120)
    assert text == "The red LOS light means no fibre signal." and latency >= 0
    payload = chat_payload(client)
    roles = [m["role"] for m in payload["messages"]]
    assert roles == ["system", "user", "assistant", "user", "assistant", "user"]
    assert "Bahasa Melayu" in payload["messages"][0]["content"]
    assert payload["messages"][1]["content"] == "Hi" and payload["messages"][2]["content"] == "Hello."
    last = payload["messages"][-1]["content"]
    assert [part["type"] for part in last] == ["text", "image_url", "image_url", "text"]
    assert "A router on a desk." in last[0]["text"]
    assert last[-1]["text"] == "Question: What does the red light mean?"
    assert payload["max_tokens"] == 120
    assert payload["chat_template_kwargs"] == {"enable_thinking": False}     # thinking stays off


def test_answer_language_hints():
    for language, expected in (("en", "English"), ("auto", "same language")):
        client, _ = make_client([answer("ok")])
        client.answer("q", [FRAME], language=language)
        assert expected in chat_payload(client)["messages"][0]["content"]


def test_answer_without_a_camera_image_says_so():
    client, _ = make_client([answer("I cannot see anything.")])
    client.answer("What is that?", [])
    content = chat_payload(client)["messages"][-1]["content"]
    assert [p["type"] for p in content] == ["text", "text"] and "No camera image" in content[0]["text"]


def test_answer_uses_a_custom_prompt_and_strips_thinking():
    client, _ = make_client([answer("<think>hm</think> Two routers. ")])
    text, _ = client.answer("q", [FRAME], system_prompt="Be brief.")
    assert text == "Two routers."
    assert chat_payload(client)["messages"][0]["content"].startswith("Be brief.")


def test_empty_answer_is_an_error():
    client, _ = make_client([answer("   ")])
    with pytest.raises(QwenError, match="no answer"):
        client.answer("q", [FRAME])


def test_answer_refreshes_an_expired_token_too():
    client, _ = make_client([FakeResponse(401), answer("ok")], token_responses=(token("old"), token("new")))
    assert client.answer("q", [FRAME])[0] == "ok"
    assert [kw["headers"]["Authorization"] for _, kw in client.session.calls] == ["Bearer old", "Bearer new"]


# ------------------------------------------------ option 2: the question as audio

def test_answer_audio_sends_frames_audio_and_reads_the_heard_question():
    client, _ = make_client([answer('{"question": "Is the ONT on?", "answer": "Yes, its light is green."}')])
    question, text, latency = client.answer_audio(b"RIFFwav", [FRAME, FRAME], history=[("Hi", "Hello.")],
                                                  scene="A router.", keyterms=["ONT", "ONU"])
    assert (question, text) == ("Is the ONT on?", "Yes, its light is green.") and latency >= 0
    payload = chat_payload(client)
    last = payload["messages"][-1]["content"]
    assert [p["type"] for p in last] == ["text", "image_url", "image_url", "input_audio", "text"]
    assert last[3]["input_audio"] == {"data": "UklGRndhdg==", "format": "wav"}    # base64 of b"RIFFwav"
    assert "ONT, ONU" in last[-1]["text"] and '"question"' in last[-1]["text"]
    assert [m["role"] for m in payload["messages"]] == ["system", "user", "assistant", "user"]


def test_answer_audio_falls_back_to_the_whole_reply_without_json():
    client, _ = make_client([answer("<think>hm</think> It is a router. ")])
    assert client.answer_audio(b"wav", [FRAME])[:2] == ("(spoken question)", "It is a router.")


def test_answer_audio_empty_reply_is_an_error():
    client, _ = make_client([answer("  ")])
    with pytest.raises(QwenError, match="no answer"):
        client.answer_audio(b"wav", [FRAME])
