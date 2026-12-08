"""pipecat_session.py: the Pipecat pieces, with Pipecat's own test pipeline. No audio, camera or network.

Skipped when Pipecat is not installed (it is only needed for this test: requirements-pipecat.txt).
"""

import asyncio
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pipecat")

from pipecat.frames.frames import (BotStartedSpeakingFrame, BotStoppedSpeakingFrame,  # noqa: E402
                                   InputAudioRawFrame, LLMContextFrame, LLMFullResponseStartFrame,
                                   LLMTextFrame, TranscriptionFrame, UserStartedSpeakingFrame)
from pipecat.processors.aggregators.llm_context import LLMContext  # noqa: E402
from pipecat.tests.utils import run_test  # noqa: E402

import pipecat_session as ps  # noqa: E402


def frame_of(value, shape=(480, 640, 3)):
    return np.full(shape, value, np.uint8)


def test_the_question_frame_is_added_and_older_frames_are_dropped():
    camera = ps.CameraState()
    camera.set_latest(frame_of(10))
    camera.user_started()                        # you start asking here
    camera.set_latest(frame_of(200))             # the video moves on
    context = LLMContext(messages=[{"role": "system", "content": "be brief"},
                                   {"role": "user", "content": [{"type": "text", "text": "old"},
                                                                {"type": "image_url", "image_url": {"url": "x"}}]},
                                   {"role": "user", "content": "What is this?"}])

    asyncio.run(run_test(ps.QuestionFrame(camera, 320), frames_to_send=[LLMContextFrame(context=context)],
                         expected_down_frames=[LLMContextFrame]))

    messages = context.get_messages()
    images = [m for m in messages if isinstance(m.get("content"), list)]
    assert len(images) == 1                      # the old picture is gone, one new one added
    parts = images[0]["content"]
    assert any(p.get("text") == ps.QUESTION_INTRO for p in parts)
    url = next(p["image_url"]["url"] for p in parts if p.get("type") == "image_url")
    import base64
    import cv2
    image = cv2.imdecode(np.frombuffer(base64.b64decode(url.split(",", 1)[1]), np.uint8), cv2.IMREAD_COLOR)
    assert max(image.shape[:2]) == 320 and image.mean() < 50     # the frame from the start, made smaller
    assert camera.question_frame is None         # used once


def test_the_mute_key_turns_the_microphone_into_silence():
    camera = ps.CameraState()
    camera.mic_muted = True
    down, _ = asyncio.run(run_test(ps.MicGate(camera), frames_to_send=[
        InputAudioRawFrame(audio=b"\x01\x02" * 4, sample_rate=16000, num_channels=1)]))
    assert down[0].audio == bytes(8)


def test_the_observer_follows_the_conversation_and_logs_the_turn(tmp_path):
    camera = ps.CameraState(pause_on_question=True)
    camera.set_latest(frame_of(5))
    log = ps.TurnLog(str(tmp_path / "log.jsonl"), time.monotonic(), camera)
    observer = ps.ConversationObserver(camera, log)

    def push(frame, first=True):
        asyncio.run(observer.on_push_frame(SimpleNamespace(frame=frame, first_push=first)))

    push(UserStartedSpeakingFrame())
    assert camera.frozen and camera.question_frame is not None
    push(TranscriptionFrame(text="Is the ONU on?", user_id="", timestamp=""))
    push(TranscriptionFrame(text="ignored second pass", user_id="", timestamp=""), first=False)
    push(LLMFullResponseStartFrame())
    push(LLMTextFrame(text="Yes, "))
    push(LLMTextFrame(text="its light is green."))
    push(BotStartedSpeakingFrame())
    log.latency(1.234)
    log.breakdown(["0.600s  endpointing wait", "0.634s  LLM inference"])
    push(BotStoppedSpeakingFrame())

    assert not camera.frozen and list(camera.lines) == ["You: Is the ONU on?", "Bot: Yes, its light is green."]
    entry = json.loads((tmp_path / "log.jsonl").read_text(encoding="utf-8"))
    assert entry["question"] == "Is the ONU on?" and entry["answer"] == "Yes, its light is green."
    assert entry["after_speech_s"] == 1.23 and len(entry["breakdown"]) == 2


def test_a_paused_video_goes_on_if_no_answer_comes(monkeypatch):
    camera = ps.CameraState(pause_on_question=True)
    camera.set_latest(frame_of(1))
    camera.user_started()
    assert camera.check_freeze()
    camera._freeze_deadline = time.monotonic() - 1          # nothing answered in time (only noise)
    assert not camera.check_freeze()


def test_settings_map_to_the_pipecat_services():
    args = SimpleNamespace(language="auto", stt_keyterms=["ONT", "x" * 30], listen_filter_noise=False,
                           listen_silence=0.6, listen_min_speech_ms=None, model="qwen", temperature=0.2,
                           chat_max_tokens=250, extra_body=None, voice_id=None, tts_model="eleven_multilingual_v2",
                           tts_language="ms", tts_stability=0.8, tts_similarity=None, tts_style=None,
                           tts_speaker_boost=None)
    values = ps.service_settings(args)
    assert values["stt"] == {"language": None, "keyterms": ["ONT"], "filter_background_audio": None}
    assert values["vad"] == {"stop_secs": 0.6}
    assert values["llm"]["extra"] == {} and values["llm"]["max_tokens"] == 250
    assert values["tts"] == {"voice": None, "model": "eleven_multilingual_v2", "stability": 0.8}   # no language


def test_the_session_records_the_window_and_stops_cleanly(tmp_path, monkeypatch):
    import cv2
    clip = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10, (80, 60))
    for i in range(15):
        writer.write(np.full((60, 80, 3), 10 * i, np.uint8))
    writer.release()
    monkeypatch.setattr(ps, "PIPECAT_FOLDER", str(tmp_path / "results_pipecat"))
    made = {}

    class FakeWorker:
        async def cancel(self):
            made["cancelled"] = True

    def fake_start(worker, camera):
        import threading
        loop = asyncio.new_event_loop()
        thread = threading.Thread(target=loop.run_forever, daemon=True)
        thread.start()
        made["loop"] = loop
        camera.connected = True

        def stop_later():
            time.sleep(3)
            loop.call_soon_threadsafe(loop.stop)
        threading.Thread(target=stop_later, daemon=True).start()
        return thread, [loop]

    args = SimpleNamespace(camera=0, stream_video=str(clip), model="qwen", voice_id=None, no_display=True,
                           max_runtime=10, pause_on_question=True)
    ps.run_pipecat(args, worker_factory=lambda a, c, l: FakeWorker(), start=fake_start)
    assert made["cancelled"]
    out = tmp_path / "results_pipecat"
    assert next(out.glob("clip_*.mp4")).stat().st_size > 0
