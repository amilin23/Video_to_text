# Video to Text

Watches a webcam or a video file and uses a vision model served through
**TM APIGate** to **list the objects in view** and **describe what is happening**:
what people are doing and what happens to the objects. Results are shown on the
video, printed in the terminal and saved to files.

```
video ──► a few frames every few seconds ──► APIGate (token) ──► vision model ──► objects + description
```

## Requirements

- **Windows** with **Python 3.10 or newer** installed for your user (no administrator rights needed)
- APIGate credentials: the **token URL**, the **Basic Auth** value and the
  **chat-completions endpoint**, plus the **name of a vision model** the gateway serves

## Setup

Run the following commands in PowerShell. None of them need administrator rights.

**1. Get the project**

Clone into a new `i-bot` folder inside `Git_backup` (the folder must not already exist):

```powershell
cd D:\pythonproject\Git_backup
git clone https://github.com/D3vnadthan/i-bot.git
cd D:\pythonproject\Git_backup\i-bot
```

If Git asks you to sign in, use a GitHub personal access token as the password.

**2. Create a virtual environment**

```powershell
python -m venv .venv
```

**3. Install the packages**

Call the environment's Python directly. This avoids `Activate.ps1`, which Windows blocks
by default without administrator rights:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

To use `.venv\Scripts\Activate.ps1` instead, first allow local scripts for your user only
(no administrator rights needed): `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**4. Add the credentials**

```powershell
copy .env.example .env
```

Open `.env` in a text editor and fill in:

```
MODE=stream                  # batch or stream, see "Modes"
APIGATE_TOKEN_URL=https://gateway-address/token
APIGATE_BASIC_AUTH=base64-of-key:secret
APIGATE_ENDPOINT=https://gateway-address/v1/chat/completions
QWEN_MODEL=Qwen/Qwen3-VL-4B-Instruct
```

If you already have a `.env` with the gateway's `VLLM_*` settings (for example in
`NAAIS-_repo\Material_recycling\.env`), reuse those values:

| In `i-bot\.env` | Copy from |
|---|---|
| `APIGATE_TOKEN_URL` | `VLLM_TOKEN_URL` |
| `APIGATE_BASIC_AUTH` | `VLLM_AUTH_BASIC` |
| `APIGATE_ENDPOINT` | `VLLM_VISION_API_BASE` + `/chat/completions` |
| `QWEN_MODEL` | `VLLM_VISION_MODEL` |

Do not copy the other entries (database and other service URLs). Keep the file private.

The app fetches a Bearer token with the Basic Auth value, caches it for its lifetime
(50 minutes if the server does not say), and fetches a new one automatically on a `401`.
`.env` is excluded from git, so the credentials are never uploaded.

`QWEN_MODEL` must be a model the gateway actually serves; requesting any other name
fails with `Response status 404 not defined`. To see what is served, call
`GET <endpoint without /chat/completions>/models` with the token.

## Modes

Set `MODE` in `.env`, save, then run the app:

```powershell
.\.venv\Scripts\python.exe live_camera.py
```

| | `MODE=batch` | `MODE=stream` |
|---|---|---|
| Input | Every video in `videos/` (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.m4v`) | Your webcam |
| What happens | Each video is split into pieces of `INTERVAL` seconds; every piece is analysed, then the answer is drawn on the piece it describes. No window. | Live window with the model's latest answer, refreshed every few seconds |
| Output folder | `results/` | `results_stream/` |
| Video output | `<video>_<date-time>.mp4` | `webcam0_<date-time>.mp4` |
| JSON output | `<video>_<date-time>.jsonl` | `webcam0_<date-time>.jsonl` |
| To stop | Finishes by itself, or Ctrl+C (finished pieces are kept) | **Q** / **Esc** in the window |

To process only one video in batch mode, set `VIDEO = 'sample_office.mp4'` in `settings.py`.
To use a second webcam in stream mode, set `CAMERA = 1`.

Each run creates new files, so earlier results are never overwritten. The saved videos have no sound.

**Keys in the stream window** (click the window first):

| Key | Action |
|---|---|
| **Space** | Analyse now |
| **A** | Turn automatic analysis on or off |
| **Q** / **Esc** | Stop and save the recording |

### JSON output

The `.jsonl` files hold one JSON object per line, one per analysis:

| Field | Batch | Stream | Meaning |
|---|---|---|---|
| `time` | yes | yes | When the answer arrived |
| `video`, `t_start`, `t_end` | yes | | File name, and the seconds of video described |
| `elapsed_s` | | yes | Seconds since the stream started |
| `model`, `objects`, `description`, `latency_s` | yes | yes | The answer and how long it took |
| `error` | yes | | Instead of an answer, if that piece failed |

## Configuration

`MODE` is in `.env`. All other settings are in **`settings.py`** (created on the first run), each with a comment explaining it. The most useful:

| Setting | Description |
|---|---|
| `VIDEO` | Batch: `None` = every video in `videos/`, or one file name |
| `CAMERA` | Stream: webcam number (default 0) |
| `MODEL` | Override `QWEN_MODEL` from `.env` |
| `INTERVAL` | Batch: seconds per analysed piece. Stream: seconds between analyses, 0 = only on Space (default 3) |
| `FRAMES` | Frames sent per analysis (default 4) |
| `FRAME_GAP` | Stream: seconds between those frames (default 0.5) |
| `MAX_SIDE` | Size of the frames sent, in pixels (default 640) |
| `SYSTEM_PROMPT` | Instructions given to the model |
| `EXTRA_BODY` | Extra request fields; by default turns the model's thinking off |
| `MAX_TOKENS`, `TEMPERATURE`, `TIMEOUT` | Answer length, randomness, seconds to wait |
| `YOLO` | Stream: `'yolov8n.pt'` = also draw object boxes (requires `pip install ultralytics`) |
| `DISPLAY`, `MAX_RUNTIME` | Stream: show window, stop after N seconds |

`settings.py` is local and not tracked by git. New settings appear in `settings.example.py`.

## Tests

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
```

The tests fake the network, so they need no credentials.

## Check and push

`.github/skills/check-and-push` is a skill for AI coding assistants. It checks the code (syntax,
lint, tests, private files, secrets), reviews the changes, then commits and pushes to
`D3vnadthan/i-bot`. It stops without pushing if a check fails, and never force-pushes.

Type `/check-and-push`, optionally followed by a commit message or `check-only`.
In Claude Code the command comes from `.claude/skills`, which points to the same instructions.

The checks also run without an assistant:

```powershell
python .github/skills/check-and-push/check_and_push.py check
```

To push, you need write access to the repository and the packages in `requirements-dev.txt`.
To use the skill in another repository, change `REMOTE_URL` at the top of the script and the
address in `SKILL.md`.

## Archive

`archive/` holds code that is not used by the app: the ElevenLabs voice module, tests
for features that were never implemented here (full mode, video picker, evaluation),
and the older settings template that listed those features.

## Troubleshooting

| Problem | Solution |
|---|---|
| `Could not get an APIGate token` / `401` | Check `APIGATE_BASIC_AUTH` and `APIGATE_TOKEN_URL` in `.env` |
| `Token server returned 500` with `XMLFault` / `Could not create connection to database server` | The gateway's own database is down. Your `.env` is fine; try again later or ask the gateway team |
| `running scripts is disabled on this system` | Use `.\.venv\Scripts\python.exe` instead of `Activate.ps1`, or see step 3 of Setup |
| `Response status 404 not defined for path '/v1/chat/completions'` | `QWEN_MODEL` is not served by the gateway; check `/models` |
| `Server returned 400` after changing `EXTRA_BODY` | The server does not accept that option; remove it or set `EXTRA_BODY = None` |
| Empty answers | Increase `MAX_TOKENS`, or turn off thinking in `EXTRA_BODY` |
| Slow answers | Lower `FRAMES` or `MAX_SIDE` |
| `MODE in .env must be` | Use `batch` or `stream` |
| `No videos found` / `VIDEO = ... not found` | Put the file in `videos/` and check the name |
| Keys do not respond | Click the video window first, then press the key |
| Camera does not open | Close other apps using the camera, or set `CAMERA = 1` |

## Privacy

Frames from the video are sent to the model behind APIGate. Only use videos that
may be shared, stream mode records your webcam to disk, and ask for permission before filming other people.
