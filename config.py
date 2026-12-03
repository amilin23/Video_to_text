"""Settings for live_camera.py: read from .env and settings.py."""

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
STT_PROVIDERS = ("elevenlabs", "whisper")
LANGUAGES = ("auto", "en", "ms")

DEFAULTS = {
    "camera": 0,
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
    # voice conversation (stream mode)
    "voice": True,
    "speak": True,
    "language": "auto",
    "stt_provider": "elevenlabs",
    "stt_model": "scribe_v2",
    "whisper_model": "small",
    "stt_keyterms": ["ONT", "ONU", "OLT", "CPE", "LOS", "PON", "SSID"],
    "tts_model": "eleven_flash_v2_5",
    "voice_id": None,
    "daily_char_limit": 4000,
    "max_speech_chars": 300,
    "max_record_seconds": 15,
    "history_turns": 4,
    "chat_frames": 2,
    "chat_max_tokens": 250,
    "chat_prompt": None,
    # knowledge base for spoken questions (knowledge.py)
    "knowledge_dir": "knowledge",
    "knowledge_max_chars": 12000,
    "knowledge_top_k": 5,
    "knowledge_max_images": 2,
}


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

    args = SimpleNamespace(**values)
    args.no_display = not args.display

    args.mode = (os.environ.get("MODE") or "stream").strip().lower()
    if args.mode not in MODES:
        sys.exit(f"MODE in .env must be 'batch' or 'stream', not {args.mode!r}.")

    if args.language not in LANGUAGES:
        sys.exit(f"LANGUAGE in settings.py must be one of {', '.join(map(repr, LANGUAGES))}, not {args.language!r}.")
    if args.stt_provider not in STT_PROVIDERS:
        sys.exit(f"STT_PROVIDER in settings.py must be 'elevenlabs' or 'whisper', not {args.stt_provider!r}.")
    args.elevenlabs_key = os.environ.get("ELEVENLABS_API_KEY") or None
    args.voice_id = args.voice_id or os.environ.get("VOICE_ID") or None   # None = built-in default voice

    args.token_url = os.environ.get("APIGATE_TOKEN_URL")
    args.basic_auth = os.environ.get("APIGATE_BASIC_AUTH")
    args.endpoint = os.environ.get("APIGATE_ENDPOINT")
    args.model = getattr(user, "MODEL", None) or os.environ.get("QWEN_MODEL")

    missing = [name for name, value in (("APIGATE_TOKEN_URL", args.token_url),
                                        ("APIGATE_BASIC_AUTH", args.basic_auth),
                                        ("APIGATE_ENDPOINT", args.endpoint),
                                        ("QWEN_MODEL", args.model)) if not value]
    if missing:
        sys.exit(f"Set {', '.join(missing)} in your .env file (see .env.example).")
    return args
