# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Windows-targeted Python 3.10+ app that samples frames from a webcam or video file, sends them to a vision model behind **TM APIGate** (OpenAI-compatible chat completions, OAuth2 client-credentials token), and overlays/prints/logs the returned object list and description.

## Commands

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env          # fill MODE (batch|stream), APIGATE_TOKEN_URL, APIGATE_BASIC_AUTH, APIGATE_ENDPOINT, QWEN_MODEL
python live_camera.py           # first run copies settings.example.py -> settings.py
python phone_camera.py          # stream mode with a phone as camera+mic (cloudflared quick tunnel, QR code)
pytest                          # pytest.ini: pythonpath=., testpaths=tests (archive/ is not collected)
pytest tests/test_apigate.py::test_401_refreshes_token_and_retries_once
```

## Architecture

- [live_camera.py](live_camera.py) - entry point; `MODE` in `.env` picks the path.
  - Batch (`run_batch_video`): two passes. `analyse_segments` splits the video into back-to-back `INTERVAL`-second segments and analyses each synchronously; `render_segments` re-reads the file and draws each answer on its own segment. Two passes keep overlay and content aligned without holding frames in memory. `results` must stay one entry per segment.
  - Stream (`run_stream`): webcam loop with `AnalysisWorker` (background thread so the UI never blocks). Frames are written by the clock so the recording plays at real speed. Voice is `talk.start_talk` (no key: just talk; M mutes the mic; typed questions on stdin); each loop calls `talk.camera.set_latest(frame, t)` with the clean frame (the overlay is drawn on a copy), and each analysis sets `talk.camera.scene`.
  - Stream can also play a file (`STREAM_VIDEO`, `open_stream_source`) paced by its fps like a camera; with `PAUSE_ON_QUESTION` the loop shows the kept frame while `talk.camera.check_freeze()` (pause time is added to the pacing). Batch has no voice.
- [talk.py](talk.py) - hands-free voice questions on Pipecat (>= 1.18; imported lazily so everything else and the tests run without it). Pipeline: local audio -> `MicGate` (silence while muted/not listening) -> STT: `STT_MODEL='accurate'` = `AccurateSTT` (ElevenLabs Scribe v2 via Pipecat's segmented STT: only the VAD segment is uploaded; its aiohttp session is created in `setup()` inside the pipeline loop; `language` passed explicitly as None for auto/en+ms because Pipecat defaults to English), `'realtime'` = `SpeechOnlySTT` (ElevenLabs realtime STT, manual commit, `secondary_languages=['ms']` for en+ms, `filter_background_audio`; audio is only sent between the VAD start/stop frames broadcast upstream by the user aggregator, plus a 1 s pre-roll; Pipecat's keepalive covers the gaps) -> user aggregator (Silero VAD, `AlwaysUserMuteStrategy`) -> `QuestionFrame` (`prepare_messages`: strip old images, keep `HISTORY_TURNS`, KB notes into the system message, reference photos then the question-start frame(s) inserted before the question) -> Qwen via `OpenAILLMService` (KEYS=public: `ApiGateLLMService` whose httpx client adds a fresh APIGate token per request, verify=False) -> `SpeechGate` (SPEAK, MAX_SPEECH_CHARS, DAILY_CHAR_LIMIT via `skip_tts`) -> ElevenLabs TTS -> output -> assistant aggregator. `SceneMemory` (`camera.memory`, `MEMORY`): run_stream adds each automatic description with its video time and last frame (cleared when the run ends); `prepare_messages` sends the timeline text, and `recall_earlier` adds up to `MEMORY_FRAMES` earlier frames when the question names a time (`time_in_question`: 0:21, 21 seconds, saat 21, 10 seconds ago) or is about the past (`asks_about_the_past`); the log gets `memory` and `earlier_frames_at_s`. `CameraState` is shared with the window thread (noise = VAD start with no interim/final transcript within `NO_WORDS_S` of the VAD stop: the kept frame is dropped and the pause ends); `ConversationObserver` + `TurnLog` write `"type": "voice"` lines (`frame_at_s`, `after_speech_s`, `breakdown`, `kb_sources`).
- [phone.py](phone.py) - phone as the camera (`python phone_camera.py` sets `args.phone`; `open_stream_source` returns `open_phone(args)`). `PhoneLink` is a FastAPI/uvicorn server on 127.0.0.1 in a thread (random `?key=` checked on `/`, `/ws/ctl`, `/ws/audio`; access log off) exposed by a cloudflared quick tunnel (`start_tunnel`, URL parsed from its output; `PHONE_TUNNEL='none'` = bring your own). `/ws/ctl`: JPEG frames in (`PhoneCamera.read` mimics `cv2.VideoCapture`, `.stale` when no new frame, the loop then skips sampling), button commands mapped to the window keys (`take_keys`), typed questions, and `publish()` state JSON out (throttled, only on change). `/ws/audio`: `PhoneTalk(Talk).run_connection` builds the same `build_pipeline` with a `FastAPIWebsocketTransport` and `PhoneSerializer` (raw PCM16: 16 kHz in, 24 kHz out); waits while `voice_pending`. No `from __future__ import annotations` in phone.py: FastAPI then cannot resolve the locally imported `WebSocket`. [phone_page.html](phone_page.html) is the phone UI (AudioWorklet mic downsampling, sends silence while the answer plays, Wake Lock, reconnects; close 4403 = wrong key, 4000 = voice off).
- [voice.py](voice.py) - the older push-to-talk `VoiceChat` (no longer used by live_camera.py); `UsageTracker` (daily TTS character cap in `results_stream/voice_usage.json`) is still used by talk.py.
- [knowledge.py](knowledge.py) - knowledge base for spoken questions. `load_knowledge` chunks `knowledge/` (.md/.txt at headings, .csv per row, .pdf only with pypdf); `context_for` returns everything when under `KNOWLEDGE_MAX_CHARS`, else BM25 top-k on question + scene (pure Python: no embeddings because huggingface is blocked). `talk.prepare_messages` puts the notes in the system message and the reference photos before the live frame, and logs `kb_sources`.
- [config.py](config.py) - `parse_args()`: `DEFAULTS` <- uppercase constants in `settings.py`; `MODE`, `APIGATE_*`, `QWEN_MODEL` from env (`MODEL` in settings.py overrides). Unknown keys in settings.py are ignored silently. Output goes to `results/` (batch) or `results_stream/` (stream). Every key in `settings.example.py` must exist in `DEFAULTS` (enforced by tests).
- [qwen_client.py](qwen_client.py) — `ApiGateAuth` (Basic-Auth token fetch, cached until `expires_in - 60s` or 50 min, thread-locked), `QwenClient` (posts to the full endpoint URL with Bearer token; on 401 force-refreshes the token and retries once; `check_server` = token fetch; `analyze` for the JSON descriptions, `answer` for spoken questions with frames + history), `encode_frame`, tolerant `parse_response`.
- All HTTP to APIGate uses `verify=False` (deliberate, per the owner — TM network) and suppresses `InsecureRequestWarning`.

## Things to know

- The gateway returns `400 ... Response status 404 not defined for path '/v1/chat/completions'` when the requested model isn't deployed. Check `GET <endpoint base>/v1/models` with the token. Different API paths on the gateway serve different models.
- The check-and-push skill lives in `.github/skills/check-and-push` (shared with other assistants); `.claude/skills/check-and-push` only points to it. Keep gateway addresses and credentials in `.env` only; the skill blocks a push that contains a value from `.env`.
- The ElevenLabs key may be restricted: the one used in development can transcribe and speak but cannot list voices (no `voices_read`), so `VOICE_ID` is optional and defaults to a premade voice.
- Measured on the gateway/Creator plan: speech starts ~1.3-1.7 s after the question ends; Flash TTS ~0.5 credit per character; huggingface.co is unreachable from the TM network, so Whisper models cannot be downloaded there.
- `archive/` holds unused code (tests for never-implemented full mode / video picker / `evaluate.py`, old settings template). Don't import from it.
- `.gitignore` excludes `.env`, `settings.py`, `results/`, `results_stream/`, `*.jsonl`, `*.pt`, `videos/*`.
- `ultralytics` (YOLO) is optional and not in `requirements.txt` (AGPL-3.0).
