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
- For voice (optional): an **ElevenLabs API key**, a **microphone** and **headphones** (with speakers
  the bot can hear itself)
- For the phone camera (optional): a phone with Chrome or Safari, and **cloudflared** on the laptop
  (`winget install --id Cloudflare.cloudflared`), see [Phone as the camera](#phone-as-the-camera)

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

All credentials go in **one file, `.env`**. It has a section for each way to reach the model;
fill in the one you have access to (or both):

```powershell
copy .env.example .env
```

Open `.env` and fill in:

```
MODE=stream
KEYS=private                                 # private or public: which section below is used

# PRIVATE (KEYS=private): your own Qwen provider
QWEN_API_KEY=your-provider-key
QWEN_BASE_URL=https://provider-address/v1     # without /chat/completions; the app adds it
QWEN_MODEL=your-vision-model-name

# PUBLIC (KEYS=public): TM APIGate
APIGATE_TOKEN_URL=https://gateway-address/token
APIGATE_BASIC_AUTH=base64-of-key:secret
APIGATE_ENDPOINT=https://gateway-address/v1/chat/completions
APIGATE_MODEL=Qwen/Qwen3-VL-4B-Instruct

# Voice (optional, used with either)
ELEVENLABS_API_KEY=your-elevenlabs-key
VOICE_ID=                                    # empty = built-in voice
TTS_MODEL=eleven_flash_v2_5                  # speech model
```

Only the section chosen by `KEYS` is read, so the other one can stay empty. Each side has its
own model name, so switching needs no other edits. `.env` is excluded from git, so the
credentials are never uploaded.

Each setting lives in exactly one place: credentials, URLs, `KEYS` and the model and voice names
in `.env`; everything else in `settings.py`. Putting `KEYS`, `MODEL`, `BASE_URL`, `VOICE_ID` or
`TTS_MODEL` in `settings.py` stops the app with a message saying to move it to `.env`.

The app fetches the APIGate Bearer token with the Basic Auth value, caches it for its lifetime
(50 minutes if the server does not say), and fetches a new one automatically on a `401`.

`APIGATE_MODEL` must be a model the gateway actually serves; requesting any other name
fails with `Response status 404 not defined`. To see what is served, call
`GET <endpoint without /chat/completions>/models` with the token.

For voice, create the key at elevenlabs.io under **Developers > API Keys** and allow
**Speech to Text** and **Text to Speech** (nothing else is needed). Without a key,
voice is simply off and everything else works. FFmpeg is not needed.

## Choosing the credentials

Set `KEYS` in `.env` (default `private`):

| | `KEYS=private` | `KEYS=public` |
|---|---|---|
| Reaches the model through | Your own Qwen provider | TM APIGate |
| Fields used | `QWEN_API_KEY`, `QWEN_BASE_URL`, `QWEN_MODEL` | `APIGATE_TOKEN_URL`, `APIGATE_BASIC_AUTH`, `APIGATE_ENDPOINT`, `APIGATE_MODEL` |
| Login | Plain API key (`Authorization: Bearer <key>`) | Token (Basic Auth → Bearer token, renewed automatically) |
| Certificate check | On | Off (agreed for the TM network) |
| Network | Normal internet | May require the TM network / VPN |

To switch, change `KEYS` in `.env`, save, and run the app again. The first line the app prints
confirms the choice, for example `Using keys: private`. Everything else (modes, voice, results)
works the same with either.

## Modes

Set `MODE` in `.env`, save, then run the app:

```powershell
python live_camera.py
```

| | `MODE=batch` | `MODE=stream` |
|---|---|---|
| Input | Every video in `videos/` (`.mp4`, `.mov`, `.avi`, `.mkv`, `.webm`, `.m4v`) | Your webcam, or one video file (`STREAM_VIDEO`) played like a live camera |
| What happens | Offline: each video is split into pieces of `INTERVAL` seconds; every piece is analysed, then the answer is drawn on the piece it describes. With `DISPLAY = True` a window shows each piece as it is analysed, then plays the result at normal speed while it is saved (**q** / **Esc** stops watching, the video is still saved). | Live window with the model's latest answer, refreshed every few seconds. **Voice questions: just talk** |
| Voice questions | No | Yes |
| Output folder | `results/` | `results_stream/` |
| Video output | `<video>_<date-time>.mp4` | `webcam0_<date-time>.mp4` (or `<video>_...`) |
| JSON output | `<video>_<date-time>.jsonl` | `webcam0_<date-time>.jsonl` (or `<video>_...`) |
| To stop | Finishes by itself, or Ctrl+C (finished pieces are kept) | **Q** / **Esc** in the window |

To process only one video in batch mode, set `VIDEO = 'sample_office.mp4'` in `settings.py`.
To use a second webcam in stream mode, set `CAMERA = 1`.
To talk about a video file, use `MODE=stream` and set `STREAM_VIDEO = 'sample_cpe1.mp4'`: it starts
playing at normal speed straight away, is described in the background like the webcam, and you can
ask questions at any time.

Each run creates new files, so earlier results are never overwritten. The saved videos have no sound.

**Keys in the stream window** (click the window first):

| Key | Action |
|---|---|
| **Space** | Analyse now |
| **A** | Turn automatic analysis on or off |
| **M** | Mute or unmute your microphone |
| **Q** / **Esc** | Stop and save the recording (batch window: stop watching, the video is still saved) |

There is no key for talking: just talk (see below).

## Phone as the camera

Use a phone instead of the webcam: the phone sends its camera and microphone to the laptop, and
gets the descriptions, answers and the ElevenLabs voice back. Everything else (model, knowledge
base, prompts, voice settings, recording) is the same as `MODE=stream`.

1. Once: `pip install -r requirements.txt` and `winget install --id Cloudflare.cloudflared`
   (open a new terminal afterwards).
2. Run:

   ```powershell
   python phone_camera.py
   ```

3. A window shows a QR code (the link is also printed). Scan it with the phone, or open the
   `https://...trycloudflare.com/?key=...` link in Chrome (Android) or Safari (iPhone).
4. Tap the orange button and allow the camera and microphone. Use earphones on the phone if you can.

The phone then shows only the camera picture, with what i-bot sees written at the bottom and a
status line (listening, hearing you, thinking, speaking). There are no buttons: just talk, as often
as you like. It uses the back camera, and automatic descriptions are on.

The laptop window shows the same picture and answers, and its keys still work (Space describes now,
**A** turns automatic descriptions on or off, **M** mutes the phone's microphone, typed questions go
in the laptop's terminal). **Q** / **Esc** in the window stops and saves
`results_stream/phone_<date-time>.mp4` and `.jsonl`.

The phone is a **live** camera only. To ask about a recorded video, use the laptop with
`STREAM_VIDEO` (see [Modes](#modes)).

The memory of the video (`MEMORY`) works here too: times are seconds since the phone connected,
so "what did you see 20 seconds ago?" works, and it is forgotten when the app stops.

The link contains a new random key on every run: anyone with the link can see the camera session,
so do not share it. The tunnel ends when the app stops. `STREAM_VIDEO` and `CAMERA` are ignored in
this mode. Settings: `PHONE_FPS` (frames per second sent, default 4), `PHONE_SIDE` (frame size, default
480), `PHONE_PORT` (default 8765), `PHONE_TUNNEL = 'none'` to use your own tunnel (for example
`ngrok http 8765`, then open its https address with `/?key=...` from the printed link).

## Talking to the model

Stream mode (webcam or `STREAM_VIDEO`). **No key to press: just talk.** The window shows what you asked and the answer, and the
answer is spoken. The model remembers the last few questions (so "which one is the biggest?" works)
and answers in the language you used: English, Malay or a mix.

```
you talk ──► Silero (on this computer: is someone talking?) ──► ElevenLabs speech-to-text
         ──► Qwen (question + frame + knowledge) ──► ElevenLabs voice ──► headphones
                                                     every step streams into the next
```

It is built on [Pipecat](https://github.com/pipecat-ai/pipecat), a framework for fast voice
conversations (installed by `requirements.txt`). The question ends when you pause for
`LISTEN_SILENCE` seconds, Qwen's answer is streamed, and the voice starts on the first sentence
while Qwen is still writing the rest.

| `STT_MODEL` | How | Use when |
|---|---|---|
| `'realtime'` (default) | ElevenLabs Scribe v2 realtime: transcribes while you talk, with ElevenLabs' background-noise filter (`LISTEN_FILTER_NOISE`) | Speed matters most; noisy places |
| `'accurate'` | Scribe v2, the most accurate. Each question is uploaded when you stop talking | Accuracy matters most (about 0.3 to 0.5 s slower) |

`LANGUAGE = 'en+ms'` (default): English first, Malay understood too. Answers are in English, or in
Malay when the whole question is Malay. With `'accurate'` the language is detected for each question
(Scribe v2 takes no second language, and its detection copes with mixing); with `'realtime'`
English is the main language and Malay the second. Use `'en'` or `'ms'` if you only speak one.

**Only talking is sent to ElevenLabs.** Silero, a small free model running on your computer,
listens all the time and decides when someone is talking. Only then is the sound sent to ElevenLabs
(together with the second just before, so the first word is not cut). Silence, room noise, a muted
mic and the time between questions are never sent, so they cost no credits. Everything you say is
sent and transcribed: every question counts.

**The right frame.** The moment you *start* talking, the frame on screen is kept, and that is the
frame Qwen answers about (not whatever is on screen by the time the answer comes back):

- **Video file (`STREAM_VIDEO`):** the video pauses on the frame where you started talking
  (`PAUSE_ON_QUESTION`), stays paused while the answer is spoken, then plays on. If what was heard
  was only noise (no words came back within 2 seconds), it plays on straight away.
- **Webcam:** Qwen gets the frame from when you started talking and, with `CHAT_FRAMES = 2`,
  also the frame from when you stopped (in case you moved the camera onto the thing meanwhile).

Qwen also gets the latest automatic description, and the knowledge-base notes and reference photos
that match the question (see `knowledge/README.md`). Each question is logged with `frame_at_s`: the
video time (video file) or seconds since the start (webcam) of the frame that was used.

**Memory of the video (`MEMORY`).** With `MEMORY = True` (default) every automatic description is
kept with its time and a small frame while the video (or camera session) runs, so you can ask about
something that has already gone off screen: "were the lights normal earlier?", "what was at 0:21?",
"apa ada 10 saat lalu?". Each question gets the list of descriptions so far, and when it names a
time or is about the past (earlier, before, just now, tadi, sebelum, ...) up to `MEMORY_FRAMES`
earlier frames are sent too: the one nearest the time named, then the ones whose descriptions match
the question. The memory is not saved: it starts empty and is forgotten when the video ends or you
press **Q**. It only holds what the automatic descriptions saw (every `INTERVAL` seconds), so it is
empty with automatic descriptions off. `MEMORY = False` gives the earlier behaviour (only the latest
description and the live frame), to compare: each question's line in the `.jsonl` shows
`"memory": true/false` and `earlier_frames_at_s`, the times of the earlier frames that were sent.

Use **headphones**: the microphone is ignored while the bot speaks, but with speakers it can still
pick up the end of its own answer. If someone else is talking nearby, press **M** to mute the mic.

If the microphone is not usable, type the question in the terminal where the app runs and press
Enter; it goes the same way (using the frame on screen when you press Enter).

Pipecat prints where the time went after each answer (speech-to-text, Qwen, voice), and the total
is saved as `after_speech_s`: seconds from the end of your question to the first sound.

**Credits.** Only the model's answer to your question is ever spoken, never the automatic
descriptions, and the settings below keep the cost down:

| Setting | Default | Effect |
|---|---|---|
| `MAX_SPEECH_CHARS` | 300 | An answer is cut at a sentence end before it is spoken |
| `DAILY_CHAR_LIMIT` | 4000 | After this many spoken characters in a day, answers are shown but not spoken (0 = no limit) |
| `TTS_MODEL` (`.env`) | `eleven_flash_v2_5` | The cheaper, faster model. `eleven_multilingual_v2` costs twice the credits, and the same voice can sound different |
| `SPEAK` | on | Turn spoken answers off, keeping the text |

The speech-to-text of a question costs far less than speaking the answer (about $0.20 per hour of
audio, so a 6-second question is a fraction of a cent). Spoken characters used about 0.5 credit
each in our measurements on the Creator plan (131,000 credits per month). The count of
characters spoken today is kept in `results_stream/voice_usage.json`.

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
| `frame_at_s` | | voice | Which frame Qwen got: video time (video file) or seconds since the start (webcam) |
| `after_speech_s` | | voice | Seconds from the end of the question until speech began |
| `breakdown` | | voice | Pipecat's split of that time (speech-to-text, Qwen, voice) |
| `spoken_chars` | | voice | Characters sent to text-to-speech (0 if muted or over the daily limit) |
| `kb_sources`, `kb_images` | | voice | Which knowledge notes and reference photos were sent (names only) |

## Configuration

`MODE`, `KEYS` and the credentials are in `.env`. All other settings are in
**`settings.py`** (created on the first run), each with a comment explaining it. The most useful:

| Setting | Description |
|---|---|
| `VIDEO` | Batch: `None` = every video in `videos/`, or one file name |
| `CAMERA` | Stream: webcam number (default 0) |
| `INTERVAL` | Batch: seconds per analysed piece. Stream: seconds between analyses, 0 = only on Space (default 3) |
| `FRAMES` | Frames sent per analysis (default 4) |
| `FRAME_GAP` | Stream: seconds between those frames (default 0.5) |
| `MAX_SIDE` | Size of the frames sent, in pixels (default 640) |
| `SYSTEM_PROMPT` | Instructions given to the model |
| `EXTRA_BODY` | Extra request fields; by default turns the model's thinking off |
| `MAX_TOKENS`, `TEMPERATURE`, `TIMEOUT` | Answer length, randomness, seconds to wait |
| `YOLO` | Stream: `'yolov8n.pt'` = also draw object boxes (requires `pip install ultralytics`) |
| `DISPLAY`, `MAX_RUNTIME` | Show the window (stream, and batch progress + playback; `False` = no window), stop after N seconds (stream) |
| `VOICE`, `SPEAK`, `LANGUAGE` | Voice on/off, spoken answers on/off, `'auto'` / `'en'` / `'ms'` |
| `STT_KEYTERMS`, `STT_PROVIDER` | Words to favour when transcribing; `'elevenlabs'` or `'whisper'` |
| `MAX_SPEECH_CHARS`, `DAILY_CHAR_LIMIT` | Credit limits, see above |
| `CHAT_FRAMES`, `HISTORY_TURNS`, `CHAT_PROMPT` | Frames sent with a question, turns remembered, instructions for answers |
| `MEMORY`, `MEMORY_FRAMES`, `MEMORY_MAX_CHARS` | Memory of the video so far on/off, earlier frames per question, characters of descriptions sent |
| `PHONE_FPS`, `PHONE_SIDE`, `PHONE_PORT`, `PHONE_TUNNEL` | Phone camera: frames per second, frame size, local port, `'cloudflared'` or `'none'` |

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
| `Response status 404 not defined for path '/v1/chat/completions'` | `APIGATE_MODEL` is not served by the gateway; check `/models` |
| `Server returned 400` after changing `EXTRA_BODY` | The server does not accept that option; remove it or set `EXTRA_BODY = None` |
| Empty answers | Increase `MAX_TOKENS`, or turn off thinking in `EXTRA_BODY` |
| Slow answers | Lower `FRAMES` or `MAX_SIDE` |
| `MODE in .env must be` | Use `batch` or `stream` |
| `No videos found` / `VIDEO = ... not found` | Put the file in `videos/` and check the name |
| Keys do not respond | Click the video window first, then press the key |
| `Voice is off: No ElevenLabs key` | Add `ELEVENLABS_API_KEY` to `.env` |
| `missing the permission speech_to_text` (or `text_to_speech`) | Edit the key on elevenlabs.io and allow that permission |
| `Could not open the microphone` / no reaction when you talk | Windows Settings > Privacy > Microphone: allow desktop apps; check the mic is not muted (**M**) |
| `Voice is off: Pipecat is not installed` / `needs PyAudio` | `pip install -r requirements.txt` (Python 3.10 or newer) |
| It cannot answer about something shown earlier | `MEMORY = True`, automatic descriptions on (`INTERVAL` > 0, not **A**); name the time ("at 0:21") or say "earlier"/"tadi" |
| Half a question is sent | Raise `LISTEN_SILENCE` (e.g. 1.0) |
| It heard different words | Headset mic close to the mouth; add the words to `STT_KEYTERMS`; `STT_MODEL = 'accurate'`; `LANGUAGE = 'en'` if you only speak English |
| It answers its own voice or background talk | Use headphones; press **M** while others talk; raise `LISTEN_MIN_SPEECH_MS` |
| `Daily speech limit reached` | Answers are still shown; raise `DAILY_CHAR_LIMIT` or wait until tomorrow |
| `credits are used up` | The ElevenLabs plan has run out; answers are still shown as text |
| Malay words transcribed wrongly | Set `LANGUAGE = 'ms'` (or `'en'`) instead of `'auto'`, and add the words to `STT_KEYTERMS` |
| Camera does not open | Close other apps using the camera, or set `CAMERA = 1` |
| `KEYS=private: set ...` / `KEYS=public: set ...` | Fill in the listed fields in `.env`, or switch `KEYS` |
| `KEYS in .env must be 'private' or 'public'` | Check the spelling of `KEYS` in `.env` |
| `These settings live only in .env` | Remove the listed lines from `settings.py` and set them in `.env` |
| Private: `Server returned 401` | Check `QWEN_API_KEY` in `.env` (no spaces or quotes around it) |
| Phone: `cloudflared is not installed, so the phone cannot reach this computer yet` | `winget install --id Cloudflare.cloudflared`, open a new terminal, run again |
| Phone: page says `Wrong or missing key` | Open the newest link from this run (the key changes every run) |
| Phone: link does not open at first | A new tunnel can take up to a minute; wait and reload |
| Phone: camera or mic not allowed | Use the https link (not http), allow both in the browser's site settings, tap Start again |
| Phone: `voice: waiting for the phone` stays | Reload the page on the phone; check the phone has signal or Wi-Fi |
| Phone: the voice lags or the answer stutters | Wi-Fi rather than mobile data; lower `PHONE_FPS` (e.g. 2) or `PHONE_SIDE` (e.g. 360) so the picture leaves room for the voice |
| Private: `Server returned 404` | Check `QWEN_BASE_URL` ends in `/v1` (without `/chat/completions`) and `QWEN_MODEL` is correct |

## Privacy

Frames from the video are sent to the model behind APIGate. Only use videos that
may be shared, stream mode records your webcam to disk, and ask for permission before filming other people.
Voice questions are sent to ElevenLabs as audio, and the answers as text, so do not use voice with
anything confidential until that is approved. Nothing is recorded from the microphone except while
you are listening (after pressing V), and the audio is not saved.
