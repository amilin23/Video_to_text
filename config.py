"""Settings for live_camera.py: read from .env and settings.py."""

import importlib.util
import os
import shutil
import sys
import json
from datetime import datetime
from types import SimpleNamespace
from dotenv import load_dotenv 

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_FOLDER = os.path.join(HERE, "videos")
BATCH_FOLDER = os.path.join(HERE, "results")
STREAM_FOLDER = os.path.join(HERE, "results_stream")
VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v")
MODES = ("batch", "stream")
STT_PROVIDERS = ("elevenlabs", "whisper")
LANGUAGES = ("auto", "en", "ms")
LISTEN_MODES = ("always", "key")

DEFAULTS = {
    "camera": 0,
    "video": None,
    "stream_video": None,
    "frames": 4,
    "frame_gap": 0.5,
    "interval": 0.0,          # 0 = no automatic descriptions (ask any time; Space still analyses)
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
    "language": "en",
    "stt_provider": "elevenlabs",
    "stt_model": "scribe_v2",
    "whisper_model": "small",
    "stt_keyterms": ["ONT", "ONU", "OLT", "CPE", "LOS", "PON", "SSID"],
    "tts_model": "eleven_multilingual_v2",
    "voice_id": None,
    "daily_char_limit": 4000,
    "max_speech_chars": 300,
    "max_record_seconds": 15,
    "history_turns": 4,
    "chat_frames": 2,
    "chat_max_tokens": 250,
    "chat_prompt": None,
    "listen": "always",       # 'always' = just talk (realtime speech-to-text), 'key' = press V
    "listen_silence": 0.6,    # seconds of silence that end a question (always listening)
    "stream_answer": True,    # speak the first sentence while Qwen is still writing the rest
    "pause_on_question": True,  # video files: pause on the moment you ask, go on after the answer
    "chat_max_side": 448,     # frame size sent with a question (smaller = faster answer)
    "listen_filter_noise": True,     # ElevenLabs removes background sound before transcribing
    "listen_vad_threshold": 0.6,     # 0.1-0.9: how clearly someone must speak to count as speech
    "listen_min_speech_ms": 300,     # shorter sounds (a cough, a click) are not speech
    "min_question_words": 2,         # ignore "questions" of fewer words
    "tts_stability": 0.8,     # voice settings sent with every spoken answer (None = voice default)
    "tts_similarity": 0.9,
    "tts_style": 0.0,
    "tts_speaker_boost": True,
    "tts_language": None,     # e.g. 'ms': read English with Malay pronunciation (not Multilingual v2)
}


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

    keys = (getattr(user, "KEYS", None) or "private").strip().lower()
    if keys not in ("private", "public"):
        sys.exit(f"KEYS in settings.py must be 'private' or 'public', not {keys!r}.")
    env_file = os.path.join(HERE, f".env.{keys}")
    if not os.path.isfile(env_file):
        sys.exit(f"{env_file} not found. Copy .env.{keys}.example to .env.{keys} and fill it in.")
    load_dotenv(env_file, override=True)
    print(f"Using keys: {keys} (.env.{keys})")
    
    args = SimpleNamespace(**values)
    args.no_display = not args.display
    args.keys = keys 

    args.mode = (os.environ.get("MODE") or "stream").strip().lower()
    if args.mode not in MODES:
        sys.exit(f"MODE in .env must be 'batch' or 'stream', not {args.mode!r}.")

    if args.language not in LANGUAGES:
        sys.exit(f"LANGUAGE in settings.py must be one of {', '.join(map(repr, LANGUAGES))}, not {args.language!r}.")
    if args.listen not in LISTEN_MODES:
        sys.exit(f"LISTEN in settings.py must be 'always' or 'key', not {args.listen!r}.")
    if args.stt_provider not in STT_PROVIDERS:
        sys.exit(f"STT_PROVIDER in settings.py must be 'elevenlabs' or 'whisper', not {args.stt_provider!r}.")
    args.elevenlabs_key = os.environ.get("ELEVENLABS_API_KEY") or None
    args.voice_id = args.voice_id or os.environ.get("VOICE_ID") or None   # None = built-in default voice

    args.model = getattr(user, "MODEL", None) or os.environ.get("QWEN_MODEL")
    args.token_url = args.basic_auth = args.endpoint = None
    args.api_key = args.base_url = None

    if keys == "public":        # TM's API gateway: token login
        args.token_url = os.environ.get("APIGATE_TOKEN_URL")
        args.basic_auth = os.environ.get("APIGATE_BASIC_AUTH")
        args.endpoint = os.environ.get("APIGATE_ENDPOINT")
        required = (("APIGATE_TOKEN_URL", args.token_url),
                    ("APIGATE_BASIC_AUTH", args.basic_auth),
                    ("APIGATE_ENDPOINT", args.endpoint),
                    ("QWEN_MODEL", args.model))
    else:                       # Own Qwen provider: plain API key
        args.api_key = os.environ.get("QWEN_API_KEY")
        args.base_url = getattr(user, "BASE_URL", None) or os.environ.get("QWEN_BASE_URL")
        required = (("QWEN_API_KEY", args.api_key),
                    ("QWEN_BASE_URL", args.base_url),
                    ("QWEN_MODEL", args.model))
        
    if keys == "private" and args.base_url:
        args.endpoint = args.base_url.rstrip("/") + "/chat/completions"

    missing = [name for name, value in required if not value]
    if missing:
        sys.exit(f"Set {', '.join(missing)} in .env.{keys} (see .env.{keys}.example).")
    return args
