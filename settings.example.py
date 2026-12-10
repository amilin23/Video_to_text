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
#   - Credentials, URLs and the model/voice names do NOT go here. They live only in .env:
#     KEYS (private/public), QWEN_*, APIGATE_*, ELEVENLABS_API_KEY, VOICE_ID, TTS_MODEL.
#
# (The older template with unimplemented options is in archive/settings.full.example.py.)

# Which credentials to use (private = own provider, public = TM APIGate) is KEYS in .env.

# --------------------- input ------------------------------------
# The mode (batch or stream) is chosen with MODE in .env.

# Stream mode: which webcam. 0 = default webcam, 1 = second camera
CAMERA = 0

# Stream mode with a video file instead of the webcam: it plays at normal speed like a live
# camera, with descriptions and voice questions, e.g. 'sample_cpe1.mp4' (in videos/ or a full path).
# None = use the webcam.
STREAM_VIDEO = None

# Batch mode: None = every video in the videos/ folder,
# or one file name in videos/, e.g. 'sample_office.mp4' (or a full path)
VIDEO = None


# -------------------- model -----------------------------------
# The model name is QWEN_MODEL (private) or APIGATE_MODEL (public) in .env.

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

# Seconds between analyses.
#   Stream: seconds to wait after each answer. 0 = only when you press space
#   Batch:  length of each analysed piece of video (0 = 3 seconds)
INTERVAL = 3

# Stream: seconds between the frames in each burst (4 frames x 0.5 s = about 1.5 s of video)
FRAME_GAP = 0.5


# ------------------------------- voice (stream mode) --------------------------------
# No key to press: just talk. When you start talking, the frame on screen is kept and Qwen answers
# about THAT frame (a STREAM_VIDEO file also pauses on it until the answer has been spoken).
# This computer (Silero) hears when someone talks, and only then is the sound sent to ElevenLabs,
# which transcribes it while you talk; the question is sent when you pause, and the voice starts on
# Qwen's first sentence. Built on Pipecat (pip install -r requirements.txt).
# Needs ELEVENLABS_API_KEY in .env, a microphone and HEADPHONES (so it does not hear itself).
# Batch mode has no voice: use MODE=stream with STREAM_VIDEO to talk about a video file.
# Only answers are spoken (never the automatic descriptions). Text-to-speech is the only part
# that uses up ElevenLabs credits in any quantity, so the settings below limit it.

# False = no voice at all
VOICE = True

# False = answers are shown on screen but not spoken
SPEAK = True

# Language you speak and the answer comes back in:
#   'en+ms' = English first, with Malay words or questions understood too (answers in English,
#             or in Malay when the whole question is Malay)
#   'en' (English only), 'ms' (Malay only), 'auto' (detect, answer in the question's language)
LANGUAGE = 'en+ms'

# Speech-to-text model:
#   'realtime' = ElevenLabs Scribe v2 realtime: transcribes while you talk (fastest), with the
#                background-noise filter below. With 'en+ms' it uses English with Malay as the
#                second language.
#   'accurate' = Scribe v2, the most accurate: each question is uploaded when you stop talking
#                (about 0.3-0.5 s slower). It detects the language each time, which handles
#                English mixed with Malay; it has no background-noise filter.
STT_MODEL = 'realtime'

# Realtime only: ElevenLabs removes background sound before transcribing.
LISTEN_FILTER_NOISE = True

# Words that are often misheard. They bias the transcription towards these spellings.
# Add your own equipment names (at most 20 characters each).
STT_KEYTERMS = ['ONT', 'ONU', 'OLT', 'CPE', 'LOS', 'PON', 'SSID']

# Seconds of silence that end a question. Lower = faster answers, but a pause in the middle of a
# sentence may send half a question. 0.4 to 1.0 works for most people.
LISTEN_SILENCE = 0.6

# Sounds shorter than this many milliseconds (a cough, a click) are not taken as speech.
LISTEN_MIN_SPEECH_MS = 300

# STREAM_VIDEO: pause the video on the moment you start asking, go on after the answer.
# False = the video keeps playing (Qwen still gets the frame from when you started asking).
# If what you said was only noise (no words), the video goes on after about a second.
PAUSE_ON_QUESTION = True

# The voice (VOICE_ID) and speech model (TTS_MODEL) are set in .env.

# Credit limits: an answer is cut to this many characters (at a sentence end) before it is spoken,
# and speech switches off for the rest of the day after this many characters. 0 = no daily limit.
# Creator plan: about 131,000 characters per month = about 4,000 per working day.
MAX_SPEECH_CHARS = 300
DAILY_CHAR_LIMIT = 4000

# Earlier questions and answers the model remembers during the conversation
HISTORY_TURNS = 4

# Camera frames sent with each question: 1 = the frame from when you started talking,
# 2 = also the frame from when you stopped (webcam only: the camera may have moved meanwhile)
CHAT_FRAMES = 2

# Memory of the video so far: every automatic description is kept with its time and frame, so
# you can ask about a moment that has already played ("was the LOS light red earlier?").
# It is kept only while this video (or camera session) runs: it starts empty and is gone at the end.
# MEMORY = True: all descriptions (newest first, up to MEMORY_MAX_CHARS characters) go with every
#   question. Up to MEMORY_FRAMES earlier frames are sent too when the question names a time
#   ("at 0:21", "21 seconds", "saat 21", "10 seconds ago") or is about the past (earlier, before,
#   tadi, sebelum, ...): the frame at that time, then the ones whose descriptions match it.
#   MEMORY_FRAMES = 0 = descriptions only.
# MEMORY = False: only the latest description and the live frame, as before (to compare).
# The .jsonl shows "memory": true/false and "earlier_frames_at_s" for each question.
# Needs automatic descriptions (INTERVAL > 0): with them off, nothing is remembered.
MEMORY = True
MEMORY_FRAMES = 2
MEMORY_MAX_CHARS = 3000

# Size of the frame(s) sent with a question, in pixels (longest side). Smaller = Qwen starts
# answering sooner; larger = reads smaller details. Automatic descriptions still use MAX_SIDE.
CHAT_MAX_SIDE = 448

# Longest spoken answer the model may write, in tokens (short answers are cheaper to speak)
CHAT_MAX_TOKENS = 250

# Instructions for answering spoken questions. None = the built-in prompt (short, plain,
# no lists, says so when unsure).
CHAT_PROMPT = None

# Knowledge base: your manuals, procedures and FAQ, used when answering questions.
# Put .md, .txt or .csv (question,answer) files in this folder; see knowledge/README.md.
# '' = off. If all of it fits in KNOWLEDGE_MAX_CHARS it is sent with every question, otherwise
# only the KNOWLEDGE_TOP_K best-matching pieces are sent. 12000 characters is about 3000 tokens.
KNOWLEDGE_DIR = 'knowledge'
KNOWLEDGE_MAX_CHARS = 12000
KNOWLEDGE_TOP_K = 5

# Reference photos from the image table (build_kb.py) sent with each question, best match first.
# When the best match is a good or bad example, the other kind is added so the model can compare.
# Each photo adds about 0.2 s. 0 = no photos.
KNOWLEDGE_MAX_IMAGES = 2

# ------------------------------- stream mode only -----------------------------------

# Draw YOLO boxes and pass the labels to Qwen. None = off, 'yolov8n.pt' = on
# (needs: pip install ultralytics)
YOLO = None

# Show the live window. False = just print the results (Ctrl+C to stop)
DISPLAY = True

# Stop after this many seconds. 0 = run until you press q
MAX_RUNTIME = 0


# ------------------------------- phone as the camera ---------------------------------
# python phone_camera.py: the phone's camera, microphone and speaker instead of the webcam.
# Everything else (descriptions, voice, knowledge base) works exactly as with the webcam.

# Port of the small web server on this computer (only reachable through the tunnel)
PHONE_PORT = 8765

# 'cloudflared' = start a free Cloudflare quick tunnel and print an https link (install once:
# winget install --id Cloudflare.cloudflared). 'none' = start your own https tunnel to
# http://localhost:PHONE_PORT (e.g. ngrok) and add /?key=... to its address.
PHONE_TUNNEL = 'cloudflared'

# Frames per second the phone sends, and their size in pixels (longest side). More = a smoother
# picture on the computer, but the upload competes with the phone's microphone: too much and the
# voice lags. Descriptions sample a frame every FRAME_GAP seconds, so 4 is plenty. Qwen gets
# at most MAX_SIDE / CHAT_MAX_SIDE anyway.
PHONE_FPS = 4
PHONE_SIDE = 480


# Output is always saved:
#   batch  -> results/<video>_<date-time>.mp4 (annotated video) and .jsonl
#   stream -> results_stream/webcam<N>_<date-time>.mp4 (recording) and .jsonl
#   phone  -> results_stream/phone_<date-time>.mp4 and .jsonl
