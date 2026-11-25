import importlib.util
import os

import pytest

import config

ENV = {
    "APIGATE_TOKEN_URL": "https://gw/token",
    "APIGATE_BASIC_AUTH": "b",
    "APIGATE_ENDPOINT": "https://gw/v1/chat/completions",
    "QWEN_MODEL": "Qwen/Qwen3-VL-4B-Instruct",
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point config at an empty temp project folder with the env vars set."""
    (tmp_path / "videos").mkdir()
    monkeypatch.setattr(config, "HERE", str(tmp_path))
    monkeypatch.setattr(config, "VIDEO_FOLDER", str(tmp_path / "videos"))
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    for name in ("MODE", "ELEVENLABS_API_KEY", "VOICE_ID"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_reads_apigate_settings_from_env(project):
    args = config.parse_args()
    assert args.token_url == ENV["APIGATE_TOKEN_URL"]
    assert args.basic_auth == ENV["APIGATE_BASIC_AUTH"]
    assert args.endpoint == ENV["APIGATE_ENDPOINT"]
    assert args.model == ENV["QWEN_MODEL"]


def test_missing_env_names_what_is_missing(project, monkeypatch):
    monkeypatch.delenv("APIGATE_BASIC_AUTH")
    with pytest.raises(SystemExit, match="APIGATE_BASIC_AUTH"):
        config.parse_args()


@pytest.mark.parametrize("value, mode", [(None, "stream"), ("batch", "batch"),
                                         (" Stream ", "stream"), ("BATCH", "batch")])
def test_mode_from_env(project, monkeypatch, value, mode):
    if value is not None:
        monkeypatch.setenv("MODE", value)
    assert config.parse_args().mode == mode


def test_bad_mode_is_rejected(project, monkeypatch):
    monkeypatch.setenv("MODE", "live")
    with pytest.raises(SystemExit, match="batch' or 'stream"):
        config.parse_args()


def test_settings_override_defaults_and_model(project):
    (project / "settings.py").write_text("FRAMES = 2\nMODEL = 'other'\nCAMERA = 1\n")
    args = config.parse_args()
    assert args.frames == 2
    assert args.model == "other"
    assert args.camera == 1


def test_batch_inputs_all_videos_or_one(project):
    videos = project / "videos"
    for name in ("b.MP4", "a.mov", "notes.txt", ".hidden.mp4"):
        (videos / name).write_bytes(b"")
    assert [os.path.basename(p) for p in config.batch_inputs(None)] == ["a.mov", "b.MP4"]
    assert config.batch_inputs("b.MP4") == [str(videos / "b.MP4")]
    with pytest.raises(SystemExit, match="not found"):
        config.batch_inputs("missing.mp4")


def test_batch_with_empty_folder_says_where_to_put_videos(project):
    with pytest.raises(SystemExit, match="No videos found"):
        config.batch_inputs(None)


def test_output_paths_share_a_name_and_create_the_folder(tmp_path):
    folder = tmp_path / "results_stream"
    video, log = config.output_paths(str(folder), "webcam0")
    assert folder.is_dir()
    assert video.endswith(".mp4") and log.endswith(".jsonl")
    assert video[:-4] == log[:-6]
    assert os.path.basename(video).startswith("webcam0_")


def test_shipped_template_loads(project):
    """settings.example.py must only use settings config.py understands."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "settings.example.py")
    spec = importlib.util.spec_from_file_location("tmpl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    names = {n.lower() for n in dir(mod) if n.isupper()}
    assert names - set(config.DEFAULTS) <= {"model"}


def test_voice_defaults(project):
    args = config.parse_args()
    assert args.voice is True and args.speak is True and args.language == "auto"
    assert args.stt_provider == "elevenlabs" and args.stt_model == "scribe_v2"
    assert args.tts_model == "eleven_flash_v2_5"
    assert args.elevenlabs_key is None and args.voice_id is None
    assert args.daily_char_limit == 4000 and args.max_speech_chars == 300
    assert "ONU" in args.stt_keyterms


def test_voice_settings_come_from_env_and_settings(project, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key123")
    monkeypatch.setenv("VOICE_ID", "from-env")
    assert config.parse_args().voice_id == "from-env"
    (project / "settings.py").write_text("VOICE_ID = 'from-settings'\nSPEAK = False\nLANGUAGE = 'ms'\n"
                                         "DAILY_CHAR_LIMIT = 0\nSTT_PROVIDER = 'whisper'\n")
    args = config.parse_args()
    assert (args.elevenlabs_key, args.voice_id) == ("key123", "from-settings")
    assert args.speak is False and args.language == "ms" and args.stt_provider == "whisper"
    assert args.daily_char_limit == 0                            # 0 is kept, not treated as "unset"


@pytest.mark.parametrize("line, message", [
    ("LANGUAGE = 'fr'", "LANGUAGE"),
    ("STT_PROVIDER = 'google'", "STT_PROVIDER"),
])
def test_bad_voice_settings_are_explained(project, line, message):
    (project / "settings.py").write_text(line + "\n")
    with pytest.raises(SystemExit, match=message):
        config.parse_args()


def test_template_voice_settings_match_the_built_in_defaults(project):
    """A settings.py made from an older template must behave like the new template."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "settings.example.py")
    spec = importlib.util.spec_from_file_location("tmpl2", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in ("VOICE", "SPEAK", "LANGUAGE", "STT_KEYTERMS", "STT_PROVIDER", "STT_MODEL", "WHISPER_MODEL",
                 "TTS_MODEL", "VOICE_ID", "MAX_SPEECH_CHARS", "DAILY_CHAR_LIMIT", "MAX_RECORD_SECONDS",
                 "HISTORY_TURNS", "CHAT_FRAMES", "CHAT_MAX_TOKENS", "CHAT_PROMPT"):
        assert getattr(mod, name) == config.DEFAULTS[name.lower()], name
