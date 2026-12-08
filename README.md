# Video to Text

Watches a webcam or a video file and uses a Qwen vision model to **list the objects in view**
and **describe what is happening**: what people are doing and what happens to the objects.
Results are shown on the video, printed in the terminal and saved to files.

The model can be reached in two ways (see [Choosing the credentials](#choosing-the-credentials)):
- **public**: through **TM APIGate** (token login, company credentials)
- **private**: through **your own Qwen provider** (plain API key)

In stream mode you can also **talk to the model**: ask a question out loud and it
answers from what the camera sees, in a spoken voice (ElevenLabs).

```
video ──► a few frames every few seconds ──► APIGate (token) ──► vision model ──► objects + description
```

## Requirements

- **Windows** with **Python 3.10 or newer**
- Credentials for **one** of the two ways to reach the model:
  - **public (TM APIGate):** the **token URL**, the **Basic Auth** value and the
    **chat-completions endpoint**, plus the **name of a vision model** the gateway serves
  - **private (own provider):** an **API key**, the **base URL** (ending in `/v1`)
    and the **name of a vision model**
- For voice (optional): an **ElevenLabs API key**, a **microphone** and **speakers**

## Setup

Run the following commands in PowerShell.

**1. Get the project**

```powershell
git clone https://github.com/D3vnadthan/i-bot.git
cd i-bot
```

**2. Create and activate a virtual environment**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

The prompt then starts with `(.venv)`. Activate the environment again in every new PowerShell window.

**3. Install the packages**

```powershell
pip install -r requirements.txt
```

**4. Add the credentials**

There are two credential files, one for each way to reach the model. Create the one
you have access to (or both):

| | **public** (TM APIGate) | **private** (own provider) |
|---|---|---|
| Template | `.env.public.example` | `.env.private.example` |
| Your file | `.env.public` | `.env.private` |
| Login | Token, fetched with Basic Auth | Plain API key |

**Public (TM APIGate):**

```powershell
copy .env.public.example .env.public
```

Open `.env.public` and fill in:

```
MODE=stream
APIGATE_TOKEN_URL=https://gateway-address/token
APIGATE_BASIC_AUTH=base64-of-key:secret
APIGATE_ENDPOINT=https://gateway-address/v1/chat/completions
QWEN_MODEL=Qwen/Qwen3-VL-4B-Instruct
ELEVENLABS_API_KEY=
VOICE_ID=
```

The app fetches a Bearer token with the Basic Auth value, caches it for its lifetime
(50 minutes if the server does not say), and fetches a new one automatically on a `401`.

**Private (own provider):**

```powershell
copy .env.private.example .env.private
```

Open `.env.private` and fill in:

```
MODE=stream
QWEN_API_KEY=your-provider-key
QWEN_BASE_URL=https://provider-address/v1
QWEN_MODEL=your-vision-model-name
ELEVENLABS_API_KEY=
VOICE_ID=
```

`QWEN_BASE_URL` is the address **without** `/chat/completions`; the app adds it.

Both files are excluded from git, so the credentials are never uploaded.
`ELEVENLABS_API_KEY` and `VOICE_ID` are optional (only for voice); put them in each file you use.

The app fetches a Bearer token with the Basic Auth value, caches it for its lifetime
(50 minutes if the server does not say), and fetches a new one automatically on a `401`.
`.env` is excluded from git, so the credentials are never uploaded.

`QWEN_MODEL` must be a model the gateway actually serves; requesting any other name
fails with `Response status 404 not defined`. To see what is served, call
`GET <endpoint without /chat/completions>/models` with the token.

For voice, create the key at elevenlabs.io under **Developers > API Keys** and allow
**Speech to Text** and **Text to Speech** (nothing else is needed). Without a key,
voice is simply off and everything else works. FFmpeg is not needed.

**5. Choose which credentials to use**

Run the app once (`python live_camera.py`) so it creates `settings.py`, then set `KEYS` in `settings.py`:

```python
KEYS = 'private'    # own provider, reads .env.private
KEYS = 'public'     # TM APIGate,   reads .env.public
```

The first line the app prints confirms the choice, for example:

```
Using keys: private (.env.private)
```

## Choosing the credentials

| | `KEYS = 'public'` | `KEYS = 'private'` |
|---|---|---|
| Reaches the model through | TM APIGate | Your own Qwen provider |
| Credentials file | `.env.public` | `.env.private` |
| Login | Token (Basic Auth → Bearer token, renewed automatically) | Plain API key (`Authorization: Bearer <key>`) |
| Certificate check | Off (agreed for the TM network) | On |
| Network | May require the TM network / VPN | Normal internet |

To switch, change `KEYS` in `settings.py`, save, and run the app again.
Everything else (modes, voice, results) works the same with either.

## Modes

Set `MODE` in the credentials file you use (`.env.public` or `.env.private`), save, then run the app:

```powershell
python live_camera.py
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
To ask questions with **V** about a recorded video, use stream mode with `STREAM_VIDEO = 'sample_office.mp4'`:
the video plays in the window at normal speed instead of the webcam (batch mode has no window, so no V).

Each run creates new files, so earlier results are never overwritten. The saved videos have no sound.

**Keys in the stream window** (click the window first):

| Key | Action |
|---|---|
| **Space** | Analyse now |
| **A** | Turn automatic analysis on or off |
| **V** | Talk: press, speak, press again to send. Pressing it while an answer is playing interrupts it |
| **M** | Mute or unmute spoken answers (they stay on screen) |
| **X** | Stop the spoken answer |
| **Q** / **Esc** | Stop and save the recording |

## Ask any time (this branch: `new-ori`)

By default you **just talk**: there is no V key and no automatic description running in the background.

```
microphone ─► ElevenLabs realtime speech-to-text (while you speak) ─► one Qwen call ─► spoken sentence by sentence
```

What changed, and why it is faster and better in step with the video:

| Change | Setting | Effect |
|---|---|---|
| Always listening | `LISTEN = 'always'` | Your voice is transcribed **while you speak**; when you pause for `LISTEN_SILENCE` seconds (0.6) the question is sent by itself. No upload or transcription wait at the end. `V` now pauses/resumes listening |
| No continuous analysis | `INTERVAL = 0` | Nothing competes with your question for Qwen, and no old description goes into the question. Press **Space** for a description |
| Streamed answer | `STREAM_ANSWER = True` | Qwen's answer arrives in pieces; the first sentence is spoken while the rest is still being written |
| Frame from when you started asking | (always) | Qwen gets the frame from the moment you **started** talking plus the newest one, so the answer is about what you were looking at |
| Older description is labelled | (when `INTERVAL` > 0) | The question says how old the description is and to trust the newer images |
| Clean frames | (always) | The on-screen text is no longer drawn into the frames sent to Qwen |

More fixes, each a setting in `settings.py`:

| Problem | Setting | What it does |
|---|---|---|
| Answer about a later moment than the question | `PAUSE_ON_QUESTION = True` | Video files pause on the frame where you start asking and go on after the answer; Qwen gets that frame, labelled as the question's moment |
| Slow first words | `CHAT_MAX_SIDE = 448` | Smaller frame with questions, so Qwen starts answering sooner (descriptions keep `MAX_SIDE`) |
| Slow first words | (always) | Qwen is told to start with the direct answer, and the first phrase is spoken at its first comma |
| Background noise | `LISTEN_FILTER_NOISE`, `LISTEN_VAD_THRESHOLD`, `LISTEN_MIN_SPEECH_MS`, `MIN_QUESTION_WORDS` | ElevenLabs filters background sound, needs clear speech, ignores short sounds; one-word "questions" are ignored |
| Voice sounds like a different accent | `TTS_STABILITY`, `TTS_SIMILARITY`, `TTS_STYLE`, `TTS_SPEAKER_BOOST`, `TTS_LANGUAGE` | Sent with every spoken answer. `TTS_LANGUAGE = 'ms'` reads English with Malay pronunciation (Flash/Turbo v2.5 and v3, not Multilingual v2) |

The log also has `after_speech_s`: from your last word to the first sound of the answer.

The microphone is not sent while an answer is being worked on or spoken (and half a second after),
so the answer coming out of the speakers is never taken as a new question. Use headphones anyway.
To go back to the older way: `LISTEN = 'key'`, `INTERVAL = 3`, `STREAM_ANSWER = False`.

Needs `pip install -r requirements.txt` (adds `websockets`) and an ElevenLabs key that may use
**Speech to Text**. The log has `first_text_s` (until Qwen's first words), `llm_s` (whole answer) and
`to_first_audio_s` (from the end of your question to the first sound).

## Pipecat test (`pipecat_session.py`, branch `pipecat-test`)

The same Qwen + ElevenLabs method, rebuilt on **Pipecat**, an open-source framework for fast voice
conversations, to see how much the "plumbing" alone can speed it up:

```
microphone ─► ElevenLabs realtime speech-to-text ─► Qwen (question + the frame from when you started asking)
           ─► ElevenLabs streaming text-to-speech ─► speakers        (Silero voice detection ends your turn)
```

Every step streams into the next, ElevenLabs speaks over one open connection, and Pipecat measures
where the time goes. You just talk; the bot's own voice is never taken as a question.

**Setup**

```powershell
pip install -r requirements.txt -r requirements-pipecat.txt
```

`pyaudio` is Pipecat's microphone and speaker; on Windows `pip install pyaudio` installs a ready-made
build. Use `KEYS = 'private'` (APIGate's token login is not supported in this test). The same
`settings.py` applies: `STREAM_VIDEO`, `PAUSE_ON_QUESTION`, `CHAT_MAX_SIDE`, `CHAT_MAX_TOKENS`, `EXTRA_BODY`,
`LANGUAGE`, `VOICE_ID`, `TTS_MODEL`, the `TTS_*` voice settings, `STT_KEYTERMS`, `LISTEN_SILENCE`,
`LISTEN_MIN_SPEECH_MS`, `LISTEN_FILTER_NOISE`.

**Run**

```powershell
python pipecat_session.py
```

Keys: **M** mute your microphone, **Q** / **Esc** end. Results: `results_pipecat/<source>_<time>.mp4`
(no sound) and `.jsonl`; each turn has `after_speech_s` (your last word to the first sound) and
`breakdown`, Pipecat's split of that time (waiting for the end of speech, transcription, Qwen, speech).

## Talking to the model

Stream mode only. Press **V**, ask a question, press **V** again. The window shows what
you asked and the answer, and the answer is spoken a moment later. The model sees the
newest camera frames, remembers the last few questions (so "which one is the biggest?"
works), and answers in the language you used: English, Malay or a mix.

```
you speak ──► ElevenLabs speech-to-text ──► Qwen + camera frames ──► ElevenLabs voice ──► speakers
```

What to expect (measured on this setup): the spoken answer starts **1.3 to 1.7 seconds** after
you press V the second time, plus however long you spoke.

If the microphone is not usable, type the question in the terminal where the app runs and press
Enter; the answer appears and is spoken the same way.

**Credits.** Only the model's answer to your question is ever spoken, never the automatic
descriptions, and the settings below keep the cost down:

| Setting | Default | Effect |
|---|---|---|
| `MAX_SPEECH_CHARS` | 300 | An answer is cut at a sentence end before it is spoken |
| `DAILY_CHAR_LIMIT` | 4000 | After this many spoken characters in a day, answers are shown but not spoken (0 = no limit) |
| `TTS_MODEL` | `eleven_flash_v2_5` | The cheapest and fastest voice; speaks English and Malay |
| `SPEAK` / key **M** | on | Turn spoken answers off, keeping the text |

The speech-to-text of a question costs far less than speaking the answer (about $0.20 per hour of
audio, so a 6-second question is a fraction of a cent). Spoken characters used about 0.5 credit
each in our measurements on the Creator plan (131,000 credits per month). The count of
characters spoken today is kept in `results_stream/voice_usage.json`.

**Free speech-to-text.** Set `STT_PROVIDER = 'whisper'` to transcribe on your own computer with
faster-whisper instead (`pip install faster-whisper`). It costs nothing, but the model files must
be on the computer: a name such as `'small'` is downloaded once from huggingface.co, which some
company networks block (it was blocked when this was tested). In that case download the model on
another computer and set `WHISPER_MODEL` to the folder. ElevenLabs Scribe was used for all the
testing; Whisper's accuracy for Malay and for equipment names has not been measured here.

**Equipment names.** Speech recognition can mishear short technical words (for example "ONU" came
back as "ONYOO"). `STT_KEYTERMS` lists words to favour; it ships with ONT, ONU, OLT, CPE, LOS, PON
and SSID. Add more as needed.

### JSON output

The `.jsonl` files hold one JSON object per line, one per analysis. In stream mode, each
voice question adds one line with `"type": "voice"`:

| Field | Batch | Stream | Meaning |
|---|---|---|---|
| `time` | yes | yes | When the answer arrived |
| `video`, `t_start`, `t_end` | yes | | File name, and the seconds of video described |
| `elapsed_s` | | yes | Seconds since the stream started |
| `model`, `objects`, `description`, `latency_s` | yes | yes | The answer and how long it took |
| `error` | yes | yes | Instead of an answer, if that piece failed (voice: what went wrong) |
| `type`, `question`, `answer` | | voice | The spoken exchange |
| `stt_s`, `llm_s` | | voice | Seconds to transcribe the question and for the model to answer |
| `to_first_audio_s` | | voice | Seconds from the end of the question until speech began |
| `spoken_chars` | | voice | Characters sent to text-to-speech (0 if muted or over the daily limit) |

## Configuration

`MODE` and the credentials are in `.env.public` / `.env.private`. All other settings are in
**`settings.py`** (created on the first run), each with a comment explaining it. The most useful:

| Setting | Description |
|---|---|
| `KEYS` | `'private'` = own provider (`.env.private`), `'public'` = TM APIGate (`.env.public`) |
| `VIDEO` | Batch: `None` = every video in `videos/`, or one file name |
| `CAMERA` | Stream: webcam number (default 0) |
| `STREAM_VIDEO` | Stream: `None` = webcam, or a video in `videos/` to play instead (V works on it) |
| `MODEL` | Override `QWEN_MODEL` from the credentials file |
| `INTERVAL` | Batch: seconds per analysed piece. Stream: seconds between analyses, 0 = only on Space (default 3) |
| `FRAMES` | Frames sent per analysis (default 4) |
| `FRAME_GAP` | Stream: seconds between those frames (default 0.5) |
| `MAX_SIDE` | Size of the frames sent, in pixels (default 640) |
| `SYSTEM_PROMPT` | Instructions given to the model |
| `EXTRA_BODY` | Extra request fields; by default turns the model's thinking off |
| `MAX_TOKENS`, `TEMPERATURE`, `TIMEOUT` | Answer length, randomness, seconds to wait |
| `YOLO` | Stream: `'yolov8n.pt'` = also draw object boxes (requires `pip install ultralytics`) |
| `DISPLAY`, `MAX_RUNTIME` | Stream: show window, stop after N seconds |
| `VOICE`, `SPEAK`, `LANGUAGE` | Voice on/off, spoken answers on/off, `'auto'` / `'en'` / `'ms'` |
| `STT_KEYTERMS`, `STT_PROVIDER` | Words to favour when transcribing; `'elevenlabs'` or `'whisper'` |
| `MAX_SPEECH_CHARS`, `DAILY_CHAR_LIMIT` | Credit limits, see above |
| `CHAT_FRAMES`, `HISTORY_TURNS`, `CHAT_PROMPT` | Frames sent with a question, turns remembered, instructions for answers |

`settings.py` is local and not tracked by git. New settings appear in `settings.example.py`.

## Tests

```powershell
pip install -r requirements-dev.txt
pytest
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

`archive/` holds code that is not used by the app: tests for features that were never
implemented here (full mode, video picker, evaluation) and the older settings template
that listed those features.

## Troubleshooting

| Problem | Solution |
|---|---|
| `Could not get an APIGate token` / `401` | Check `APIGATE_BASIC_AUTH` and `APIGATE_TOKEN_URL` in `.env` |
| `Response status 404 not defined for path '/v1/chat/completions'` | `QWEN_MODEL` is not served by the gateway; check `/models` |
| `Server returned 400` after changing `EXTRA_BODY` | The server does not accept that option; remove it or set `EXTRA_BODY = None` |
| Empty answers | Increase `MAX_TOKENS`, or turn off thinking in `EXTRA_BODY` |
| Slow answers | Lower `FRAMES` or `MAX_SIDE` |
| `MODE in .env must be` | Use `batch` or `stream` |
| `No videos found` / `VIDEO = ... not found` | Put the file in `videos/` and check the name |
| Keys do not respond | Click the video window first, then press the key |
| `Voice is off: No ElevenLabs key` | Add `ELEVENLABS_API_KEY` to `.env` |
| `missing the permission speech_to_text` (or `text_to_speech`) | Edit the key on elevenlabs.io and allow that permission |
| `Could not open the microphone` | Windows Settings > Privacy > Microphone: allow desktop apps |
| `Didn't catch that` | Speak closer to the microphone, or press V again and repeat the question |
| `Daily speech limit reached` | Answers are still shown; raise `DAILY_CHAR_LIMIT` or wait until tomorrow |
| `credits are used up` | The ElevenLabs plan has run out; answers are still shown as text |
| Malay words transcribed wrongly | Set `LANGUAGE = 'ms'` (or `'en'`) instead of `'auto'`, and add the words to `STT_KEYTERMS` |
| Camera does not open | Close other apps using the camera, or set `CAMERA = 1` |
| `.env.public not found` / `.env.private not found` | Copy the matching `.example` file and fill it in (Setup step 4), or switch `KEYS` |
| `Set ... in .env.public` / `Set ... in .env.private` | Fill in the listed fields in that file |
| `KEYS in settings.py must be 'private' or 'public'` | Check the spelling of `KEYS` in `settings.py` |
| Private: `Server returned 401` | Check `QWEN_API_KEY` in `.env.private` (no spaces or quotes around it) |
| Private: `Server returned 404` | Check `QWEN_BASE_URL` ends in `/v1` (without `/chat/completions`) and `QWEN_MODEL` is correct |

## Privacy

Frames from the video are sent to the model behind APIGate. Only use videos that
may be shared, stream mode records your webcam to disk, and ask for permission before filming other people.
Voice questions are sent to ElevenLabs as audio, and the answers as text, so do not use voice with
anything confidential until that is approved. Nothing is recorded from the microphone except while
you are listening (after pressing V), and the audio is not saved.
