# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Windows-targeted Python 3.10+ app that samples frames from a webcam or video file, sends them to a vision model behind **TM APIGate** (OpenAI-compatible chat completions, OAuth2 client-credentials token), and overlays/prints/logs the returned object list and description.

## Commands

```powershell
python -m venv .venv; .venv\Scripts\Activate.ps1
pip install -r requirements.txt -r requirements-dev.txt
copy .env.example .env          # MODE (batch|stream), KEYS (private|public); private: QWEN_API_KEY, QWEN_BASE_URL, QWEN_MODEL; public: APIGATE_TOKEN_URL, APIGATE_BASIC_AUTH, APIGATE_ENDPOINT, APIGATE_MODEL
python live_camera.py           # first run copies settings.example.py -> settings.py
pytest                          # pytest.ini: pythonpath=., testpaths=tests (archive/ is not collected)
pytest tests/test_apigate.py::test_401_refreshes_token_and_retries_once
```

## Architecture

- [live_camera.py](live_camera.py) - entry point; `MODE` in `.env` picks the path.
  - Batch (`run_batch_video`): two passes. `analyse_segments` splits the video into back-to-back `INTERVAL`-second segments and analyses each synchronously; `render_segments` re-reads the file and draws each answer on its own segment. Two passes keep overlay and content aligned without holding frames in memory. `results` must stay one entry per segment.
  - Stream (`run_stream`): webcam loop with `AnalysisWorker` (background thread so the UI never blocks). Frames are written by the clock so the recording plays at real speed. Voice (`make_voice`, keys V/M/X, optional typed questions on stdin) plugs in here; `chat_context()` hands it the newest frames at the moment the question ends.
- [voice.py](voice.py) - push-to-talk conversation. `VoiceChat` is a thread-based state machine (idle -> listening -> transcribing -> thinking -> speaking) taking injected `stt`, `tts`, `ask`, recorder and speaker, so tests use fakes. `ElevenLabs` (Scribe STT, Flash TTS streamed as raw `pcm_22050`, so no FFmpeg), optional `WhisperTranscriber`, `Speaker` (stop() = interrupt), `UsageTracker` (daily TTS character cap in `results_stream/voice_usage.json`), `speech_text` (strip markdown, cut at a sentence). Only the answer to a question is spoken, never the automatic descriptions: TTS is the only real cost.
- [config.py](config.py) - `parse_args()`: `DEFAULTS` <- uppercase constants in `settings.py`; One `.env` (loaded by `live_camera.load_env_files`, existing env vars win) holds both credential sets; `KEYS` in it (default `private`) picks which is read: private = own provider (`QWEN_API_KEY`, `QWEN_BASE_URL` + `/chat/completions`, `QWEN_MODEL`, plain Bearer key, TLS verified), public = TM APIGate (`APIGATE_*` incl. `APIGATE_MODEL`, token login, `verify=False`). `MODE`, `ELEVENLABS_API_KEY`, `VOICE_ID`, `TTS_MODEL` also come from env only. Each setting has one home: `ENV_ONLY` keys (`KEYS`, `MODEL`, `BASE_URL`, `VOICE_ID`, `TTS_MODEL`) set in settings.py stop the app with a "move to .env" message. Other unknown keys in settings.py are ignored silently. Output goes to `results/` (batch) or `results_stream/` (stream). Every key in `settings.example.py` must exist in `DEFAULTS` (enforced by tests).
- [qwen_client.py](qwen_client.py) — `ApiGateAuth` (Basic-Auth token fetch, cached until `expires_in - 60s` or 50 min, thread-locked), `QwenClient` (posts to the full endpoint URL with Bearer token; on 401 force-refreshes the token and retries once; `check_server` = token fetch; `analyze` for the JSON descriptions, `answer` for spoken questions with frames + history), `encode_frame`, tolerant `parse_response`.
- All HTTP to APIGate (KEYS=public) uses `verify=False` (deliberate, per the owner — TM network) and suppresses `InsecureRequestWarning`.

## Things to know

- The gateway returns `400 ... Response status 404 not defined for path '/v1/chat/completions'` when the requested model isn't deployed. Check `GET <endpoint base>/v1/models` with the token. Different API paths on the gateway serve different models.
- The check-and-push skill lives in `.github/skills/check-and-push` (shared with other assistants); `.claude/skills/check-and-push` only points to it. Keep gateway addresses and credentials in `.env` only; the skill blocks a push that contains a value from `.env`.
- The ElevenLabs key may be restricted: the one used in development can transcribe and speak but cannot list voices (no `voices_read`), so `VOICE_ID` is optional and defaults to a premade voice.
- Measured on the gateway/Creator plan: speech starts ~1.3-1.7 s after the question ends; Flash TTS ~0.5 credit per character; huggingface.co is unreachable from the TM network, so Whisper models cannot be downloaded there.
- `archive/` holds unused code (tests for never-implemented full mode / video picker / `evaluate.py`, old settings template). Don't import from it.
- `.gitignore` excludes `.env`, `settings.py`, `results/`, `results_stream/`, `*.jsonl`, `*.pt`, `videos/*`.
- `ultralytics` (YOLO) is optional and not in `requirements.txt` (AGPL-3.0).
