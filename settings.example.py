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


# ------------------------------------------------------------ input
# The mode (batch or stream) is chosen with MODE in .env.

# Stream mode: which webcam. 0 = default webcam, 1 = second camera
CAMERA = 0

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

# Seconds between analyses.
#   Stream: seconds to wait after each answer. 0 = only when you press space
#   Batch:  length of each analysed piece of video (0 = 3 seconds)
INTERVAL = 3

# Stream: seconds between the frames in each burst (4 frames x 0.5 s = about 1.5 s of video)
FRAME_GAP = 0.5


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
