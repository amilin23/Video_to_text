"""Settings for live_camera.py: read from .env (credentials, KEYS picks private/public) and settings.py."""

import importlib.util
import os
import shutil
import sys
from datetime import datetime
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_FOLDER = os.path.join(HERE, "videos")
BATCH_FOLDER = os.path.join(HERE, "results")
STREAM_FOLDER = os.path.join(HERE, "results_stream")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
MODES = ("batch", "stream")
LANGUAGES = ("auto", "en", "ms", "en+ms")
STT_MODELS = ("realtime", "accurate")
PHONE_TUNNELS = ("cloudflared", "none")

DEFAULTS = {
    "camera": 0,
    "stream_video": None,
    "video": None,
    "frames": 4,
    "frame_gap": 0.5,
    "interval": 3.0,
    "max_side": 640,
    "max_tokens": 800,
    "temperature": 0.2,
    "timeout": 120,
    "system_prompt": None,
    "extra_body": None,
    "yolo": None,
    "display": True,
    "max_runtime": 0,
    # voice questions, stream mode (talk.py): just talk, no key
    "voice": True,
    "speak": True,
    "language": "en+ms",
    "stt_model": "realtime",
    "listen_filter_noise": True,
    "stt_keyterms": ["ONT", "ONU", "OLT", "CPE", "LOS", "PON", "SSID"],
    "listen_silence": 0.6,
    "listen_min_speech_ms": 300,
    "pause_on_question": True,
    "daily_char_limit": 4000,
    "max_speech_chars": 300,
    "history_turns": 4,
    "chat_frames": 2,
    "memory": True,
    "memory_frames": 2,
    "memory_max_chars": 3000,
    "chat_max_side": 448,
    "chat_max_tokens": 250,
    "chat_prompt": None,
    # knowledge base for spoken questions (knowledge.py)
    "knowledge_dir": "knowledge",
    "knowledge_max_chars": 12000,
    "knowledge_top_k": 5,
    "knowledge_max_images": 2,
    # phone as the camera (phone_camera.py, phone.py)
    "phone_port": 8765,
    "phone_tunnel": "cloudflared",
    "phone_fps": 8,
    "phone_side": 640,
}

# Settings that live only in .env. Each setting has exactly one home, so a value in settings.py
# can never silently override (or be overridden by) .env.
ENV_ONLY = {"KEYS": "KEYS", "MODEL": "QWEN_MODEL or APIGATE_MODEL", "BASE_URL": "QWEN_BASE_URL",
            "VOICE_ID": "VOICE_ID", "TTS_MODEL": "TTS_MODEL"}
KEYS = ("private", "public")    # KEYS in .env: own provider or TM APIGate
DEFAULT_TTS_MODEL = "eleven_flash_v2_5"


def resolve_knowledge_dir(folder: str | None) -> str | None:
    """KNOWLEDGE_DIR as a path: relative names are inside the project folder. None/'' = off."""
    if not folder:
        return None
    return folder if os.path.isabs(folder) else os.path.join(HERE, folder)


def list_videos(folder: str) -> list[str]:
    """Video files in folder, sorted by name (hidden files skipped)."""
    if not os.path.isdir(folder):
        return []
    return sorted(
        os.path.join(folder, name) for name in os.listdir(folder)
        if name.lower().endswith(VIDEO_EXTENSIONS) and not name.startswith(".")
    )


def output_paths(folder: str, name: str) -> tuple[str, str]:
    """(<folder>/<name>_<date-time>.mp4, same .jsonl), creating the folder."""
    os.makedirs(folder, exist_ok=True)
    base = os.path.join(folder, f"{name}_{datetime.now():%Y%m%d-%H%M%S}")
    return base + ".mp4", base + ".jsonl"


def find_video(name: str) -> str:
    """A video file by full path or by name in videos/ (exits with a message if missing)."""
    path = name if os.path.isfile(name) else os.path.join(VIDEO_FOLDER, name)
    if not os.path.isfile(path):
        sys.exit(f"{name!r} not found (looked in {VIDEO_FOLDER}).")
    return path


def batch_inputs(video: str | None) -> list[str]:
    """Videos to process in batch mode: one named file, or everything in videos/."""
    if video:
        path = video if os.path.isfile(video) else os.path.join(VIDEO_FOLDER, video)
        if not os.path.isfile(path):
            sys.exit(f"VIDEO = {video!r} not found (looked in {VIDEO_FOLDER}).")
        return [path]
    videos = list_videos(VIDEO_FOLDER)
    if not videos:
        sys.exit(f"No videos found in {VIDEO_FOLDER}. Add .mp4/.mov/.avi/.mkv/.webm files there.")
    return videos


def parse_args() -> SimpleNamespace:
    path = os.path.join(HERE, "settings.py")
    template = os.path.join(HERE, "settings.example.py")
    if not os.path.isfile(path) and os.path.isfile(template):
        shutil.copyfile(template, path)
        print("Created settings.py from settings.example.py.")

    values = dict(DEFAULTS)
    user = None
    if os.path.isfile(path):
        spec = importlib.util.spec_from_file_location("user_settings", path)
        user = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(user)
        for key in DEFAULTS:
            value = getattr(user, key.upper(), None)
            if value is not None:
                values[key] = value
        moved = [f"{name} -> {env}" for name, env in ENV_ONLY.items() if getattr(user, name, None) is not None]
        if moved:
            sys.exit("These settings live only in .env. Remove them from settings.py and set them "
                     f"in .env instead: {', '.join(moved)}")

    keys = (os.environ.get("KEYS") or "private").strip().lower()
    if keys not in KEYS:
        sys.exit(f"KEYS in .env must be 'private' or 'public', not {keys!r}.")
    print(f"Using keys: {keys}")

    args = SimpleNamespace(**values)
    args.no_display = not args.display
    args.keys = keys

    args.mode = (os.environ.get("MODE") or "stream").strip().lower()
    if args.mode not in MODES:
        sys.exit(f"MODE in .env must be 'batch' or 'stream', not {args.mode!r}.")

    if args.language not in LANGUAGES:
        sys.exit(f"LANGUAGE in settings.py must be one of {', '.join(map(repr, LANGUAGES))}, not {args.language!r}.")
    if args.stt_model not in STT_MODELS:
        sys.exit(f"STT_MODEL in settings.py must be 'realtime' or 'accurate', not {args.stt_model!r}.")
    if args.phone_tunnel not in PHONE_TUNNELS:
        sys.exit(f"PHONE_TUNNEL in settings.py must be 'cloudflared' or 'none', not {args.phone_tunnel!r}.")
    if not 1 <= float(args.phone_fps) <= 30:
        sys.exit(f"PHONE_FPS in settings.py must be between 1 and 30, not {args.phone_fps!r}.")
    if not 0.1 <= float(args.listen_silence) <= 5:
        sys.exit(f"LISTEN_SILENCE in settings.py must be between 0.1 and 5 seconds, not {args.listen_silence!r}.")
    args.elevenlabs_key = os.environ.get("ELEVENLABS_API_KEY") or None
    args.voice_id = os.environ.get("VOICE_ID") or None              # None = built-in default voice
    args.tts_model = os.environ.get("TTS_MODEL") or DEFAULT_TTS_MODEL

    # Both sets of credentials can sit in .env; only the chosen one is read.
    args.token_url = args.basic_auth = args.endpoint = None
    args.api_key = args.base_url = None
    if keys == "public":        # TM's API gateway: token login
        args.token_url = os.environ.get("APIGATE_TOKEN_URL")
        args.basic_auth = os.environ.get("APIGATE_BASIC_AUTH")
        args.endpoint = os.environ.get("APIGATE_ENDPOINT")
        args.model = os.environ.get("APIGATE_MODEL")
        required = (("APIGATE_TOKEN_URL", args.token_url),
                    ("APIGATE_BASIC_AUTH", args.basic_auth),
                    ("APIGATE_ENDPOINT", args.endpoint),
                    ("APIGATE_MODEL", args.model))
    else:                       # Own Qwen provider: plain API key
        args.api_key = os.environ.get("QWEN_API_KEY")
        args.base_url = os.environ.get("QWEN_BASE_URL")
        args.model = os.environ.get("QWEN_MODEL")
        required = (("QWEN_API_KEY", args.api_key),
                    ("QWEN_BASE_URL", args.base_url),
                    ("QWEN_MODEL", args.model))
        if args.base_url:
            args.endpoint = args.base_url.rstrip("/") + "/chat/completions"

    missing = [name for name, value in required if not value]
    if missing:
        sys.exit(f"KEYS={keys}: set {', '.join(missing)} in your .env file (see .env.example).")
    return args
