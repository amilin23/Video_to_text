# Settings for live_camera.py
#
# This is the TEMPLATE. The app copies it to settings.py the first time it runs.
# Edit settings.py (it is gitignored), save, and run:  python live_camera.py
#
# Rules:
#   - Text goes in quotes:          VIDEO = 'clip.mp4'
#   - Yes/no is True or False:      DISPLAY = False
#   - None means "use the default"
#   - Windows paths: use forward slashes, e.g. 'C:/videos/clip.mp4'
#   - Credentials do NOT go here. They stay in .env (APIGATE_*).
#
# (The older template with unimplemented options is in archive/settings.full.example.py.)

# ------------------- keys (.env) ---------------------------------
# Which keys to use: 'private' = .env.private (non-TM API key), 'public' = .env.public (TM Gateway)
KEYS = 'private'

# --------------------- input ------------------------------------
# The mode (batch or stream) is chosen with MODE in .env.

# Stream mode: which webcam. 0 = default webcam, 1 = second camera
CAMERA = 0

# Stream mode: play a video file instead of the webcam, so you can ask about it with V.
# None = webcam, or a file name in videos/, e.g. 'sample_office.mp4' (or a full path)
STREAM_VIDEO = None

# Batch mode: None = every video in the videos/ folder,
# or one file name in videos/, e.g. 'sample_office.mp4' (or a full path)
VIDEO = None


# -------------------- model -----------------------------------

# Model name as the server knows it. None = use QWEN_MODEL from .env
MODEL = None

# Extra fields sent with every request. This turns Qwen's thinking off, so
# answers come back faster. Set to None to send nothing extra.
EXTRA_BODY = {
    'chat_template_kwargs': {'enable_thinking': False},
}

# Longest answer allowed, in tokens. If answers come back empty, raise it.
MAX_TOKENS = 800

# 0 = most consistent answers, higher (e.g. 0.7) = more varied wording
TEMPERATURE = 0.2

# Seconds to wait for an answer before giving up
TIMEOUT = 120

# Instructions given to the model. The app still asks for the answer as JSON
# with "objects" and "description", so keep it about describing frames.
SYSTEM_PROMPT = (
    "You describe short clips of video. You receive a few frames from the clip, oldest first: "
    "compare them to see what changes. "
    "Rules: "
    "1. If there are people, start with them: say what each person is doing with specific actions "
    "(for example picks up, pours, types, opens, walks towards) and what they are holding or using. "
    "2. Then describe the main objects and what happens to them between the frames: moved, picked up, "
    "opened, filled, switched on, appearing or leaving the view. Mention colour, count or position "
    "when it helps to tell objects apart. "
    "3. Mention camera movement only briefly, and only when it matters. Never make camera movement the "
    "whole description when there are people or objects to describe. "
    "4. Describe only what you can see. Never say what is absent or not happening, such as 'no people' "
    "or 'nothing moves'. If you are unsure what something is, say what it looks like. "
    "5. Objects are things you could point at or pick up, such as a mug, a laptop or a person. Do not "
    "list surfaces, walls, floors, shadows, light, the camera or the scene itself. Use simple, common, "
    "singular names, and keep using the same name for the same object. "
    "6. The description is 2 to 3 sentences, at most 60 words."
)


# --------------------------- frames sent ----------------------------------------------

# Frames sent per analysis. Fewer = faster, more = better at seeing motion
FRAMES = 4

# Frames are shrunk so their longest side is at most this many pixels.
# Smaller = faster, larger = can read smaller text
MAX_SIDE = 640

# Seconds between analyses. 0 = no automatic descriptions in stream mode (faster, fresher answers:
# nothing competes with your question; press Space for a description). Set 3 to see them again.
#   Stream: seconds to wait after each answer. 0 = only when you press space
#   Batch:  length of each analysed piece of video (0 = 3 seconds)
INTERVAL = 0

# Stream: seconds between the frames in each burst (4 frames x 0.5 s = about 1.5 s of video)
FRAME_GAP = 0.5


# ------------------------------- voice (stream mode) ---------------------------------
# Press V in the video window, ask a question, press V again: the model answers from what the
# camera sees and speaks the answer. Needs ELEVENLABS_API_KEY in .env and a microphone.
# Only the answer is spoken (never the automatic descriptions). Text-to-speech is the only part
# that uses up ElevenLabs credits in any quantity, so the settings below limit it.

# False = no voice at all
VOICE = True

# False = answers are shown on screen but not spoken (also toggled with M while running)
SPEAK = True

# Language you speak and the answer comes back in: 'auto', 'en' (English) or 'ms' (Malay).
# 'auto' detects it each time, which also copes with mixed Malay and English.
LANGUAGE = 'auto'

# Words that are often misheard. They bias the transcription towards these spellings
# (ElevenLabs charges a small extra for this). Add your own equipment names.
STT_KEYTERMS = ['ONT', 'ONU', 'OLT', 'CPE', 'LOS', 'PON', 'SSID']

# Speech-to-text: 'elevenlabs' (best accuracy, about $0.20 per hour of speech) or 'whisper'
# (free, runs on this computer: pip install faster-whisper, and the model must be on the computer)
STT_PROVIDER = 'elevenlabs'
STT_MODEL = 'scribe_v2'

# Whisper only: 'tiny', 'base', 'small' (downloaded once from huggingface.co) or the path
# of a folder that already holds a faster-whisper model
WHISPER_MODEL = 'small'

# Text-to-speech model. Flash costs half as much per character as the 'eleven_multilingual_v2'
# model and answers faster; both speak English and Malay.
TTS_MODEL = 'eleven_flash_v2_5'

# ElevenLabs voice. None = VOICE_ID from .env, or a built-in default voice
VOICE_ID = None

# Voice settings sent with every spoken answer. Higher stability keeps the voice (and its accent)
# steady; higher similarity stays closer to the original voice. None = the voice's own defaults.
TTS_STABILITY = 0.8
TTS_SIMILARITY = 0.9
TTS_STYLE = 0.0
TTS_SPEAKER_BOOST = True

# Pronunciation language for the spoken answer, e.g. 'ms' = English read with Malay pronunciation
# (helps a Malay voice keep a Malaysian accent). Works with eleven_flash_v2_5, eleven_turbo_v2_5 and
# eleven_v3, not eleven_multilingual_v2. None = the model decides.
TTS_LANGUAGE = None

# Credit limits: an answer is cut to this many characters (at a sentence end) before it is spoken,
# and speech switches off for the rest of the day after this many characters. 0 = no daily limit.
# Creator plan: about 131,000 characters per month = about 4,000 per working day.
MAX_SPEECH_CHARS = 300
DAILY_CHAR_LIMIT = 4000

# How you ask:
#   'always' = just talk, any time: the microphone streams to ElevenLabs realtime speech-to-text and the
#              question is sent by itself when you pause (V then pauses/resumes listening)
#   'key'    = press V, speak, press V again (the older way)
LISTEN = 'always'

# Always listening: seconds of silence that end a question (0.3 to 3). Lower = faster, but a pause
# in the middle of a sentence may send half a question.
LISTEN_SILENCE = 0.6

# True = Qwen's answer is streamed and spoken sentence by sentence while it is still being written,
# so you hear the first sentence sooner. False = wait for the whole answer, then speak it.
STREAM_ANSWER = True

# Video files (STREAM_VIDEO): the video pauses on the moment you start asking and goes on after the
# answer, so the answer is always about the picture on screen. No effect on the webcam.
PAUSE_ON_QUESTION = True

# Size of the frame(s) sent with a question, in pixels (longest side). Smaller = Qwen starts
# answering sooner; larger = reads smaller details. Automatic descriptions still use MAX_SIDE.
CHAT_MAX_SIDE = 448

# --- background noise (always listening)
# True = ElevenLabs removes background sound before transcribing. If listening stops with an error
# about it, set False.
LISTEN_FILTER_NOISE = True
# 0.1 to 0.9: how clearly someone must speak to count as speech. Higher ignores more background
# (and far-away voices) but needs you to speak clearly.
LISTEN_VAD_THRESHOLD = 0.6
# Sounds shorter than this many milliseconds (a cough, a click) are not taken as speech.
LISTEN_MIN_SPEECH_MS = 300
# "Questions" with fewer words than this are ignored ("uh", "okay", a word from the background).
MIN_QUESTION_WORDS = 2

# V-key mode: stop listening after this many seconds
MAX_RECORD_SECONDS = 15

# Earlier questions and answers the model remembers during the conversation
HISTORY_TURNS = 4

# Camera frames sent with each question (the newest one, plus older ones to show movement)
CHAT_FRAMES = 2

# Longest spoken answer the model may write, in tokens (short answers are cheaper to speak)
CHAT_MAX_TOKENS = 250

# Instructions for answering spoken questions. None = the built-in prompt (short, plain,
# no lists, says so when unsure).
CHAT_PROMPT = None

# ------------------------------- stream mode only -----------------------------------

# Draw YOLO boxes and pass the labels to Qwen. None = off, 'yolov8n.pt' = on
# (needs: pip install ultralytics)
YOLO = None

# Show the live window. False = just print the results (Ctrl+C to stop)
DISPLAY = True

# Stop after this many seconds. 0 = run until you press q
MAX_RUNTIME = 0


# Output is always saved:
#   batch  -> results/<video>_<date-time>.mp4 (annotated video) and .jsonl
#   stream -> results_stream/webcam<N>_<date-time>.mp4 (recording) and .jsonl
