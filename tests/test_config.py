import importlib.util
import os

import pytest

import config

ENV = {
    "APIGATE_TOKEN_URL": "https://gw/token",
    "APIGATE_BASIC_AUTH": "b",
    "APIGATE_ENDPOINT": "https://gw/v1/chat/completions",
    "APIGATE_MODEL": "Qwen/Qwen3-VL-4B-Instruct",
    "QWEN_API_KEY": "provider-key",
    "QWEN_BASE_URL": "https://provider/v1/",
    "QWEN_MODEL": "provider-vl-model",
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point config at an empty temp project folder with both sets of credentials in the env."""
    (tmp_path / "videos").mkdir()
    monkeypatch.setattr(config, "HERE", str(tmp_path))
    monkeypatch.setattr(config, "VIDEO_FOLDER", str(tmp_path / "videos"))
    for key, value in ENV.items():
        monkeypatch.setenv(key, value)
    for name in ("MODE", "KEYS", "ELEVENLABS_API_KEY", "VOICE_ID", "TTS_MODEL"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def test_public_keys_read_only_the_apigate_settings(project, monkeypatch):
    monkeypatch.setenv("KEYS", "public")
    args = config.parse_args()
    assert args.keys == "public"
    assert args.token_url == ENV["APIGATE_TOKEN_URL"]
    assert args.basic_auth == ENV["APIGATE_BASIC_AUTH"]
    assert args.endpoint == ENV["APIGATE_ENDPOINT"]
    assert args.model == ENV["APIGATE_MODEL"]
    assert args.api_key is None


def test_private_keys_are_the_default_and_read_only_the_provider_settings(project):
    args = config.parse_args()
    assert args.keys == "private"
    assert args.api_key == ENV["QWEN_API_KEY"]
    assert args.endpoint == "https://provider/v1/chat/completions"
    assert args.model == ENV["QWEN_MODEL"]
    assert args.token_url is None and args.basic_auth is None


def test_keys_value_is_case_and_space_tolerant(project, monkeypatch):
    monkeypatch.setenv("KEYS", " Public ")
    assert config.parse_args().keys == "public"


def test_bad_keys_value_is_rejected(project, monkeypatch):
    monkeypatch.setenv("KEYS", "shared")
    with pytest.raises(SystemExit, match="KEYS in .env must be 'private' or 'public'"):
        config.parse_args()


@pytest.mark.parametrize("keys, name", [("public", "APIGATE_BASIC_AUTH"), ("public", "APIGATE_MODEL"),
                                        ("private", "QWEN_API_KEY"), ("private", "QWEN_MODEL")])
def test_missing_env_names_what_is_missing(project, monkeypatch, keys, name):
    monkeypatch.setenv("KEYS", keys)
    monkeypatch.delenv(name)
    with pytest.raises(SystemExit, match=f"KEYS={keys}: set {name}"):
        config.parse_args()


def test_the_unused_side_may_be_empty(project, monkeypatch):
    for name in ("APIGATE_TOKEN_URL", "APIGATE_BASIC_AUTH", "APIGATE_ENDPOINT", "APIGATE_MODEL"):
        monkeypatch.delenv(name)
    assert config.parse_args().keys == "private"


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


def test_settings_override_defaults(project):
    (project / "settings.py").write_text("FRAMES = 2\nCAMERA = 1\nMODEL = None\n")   # None = not set
    args = config.parse_args()
    assert args.frames == 2
    assert args.camera == 1
    assert args.model == ENV["QWEN_MODEL"]


@pytest.mark.parametrize("line, env_name", [("KEYS = 'public'", "KEYS"),
                                            ("MODEL = 'other'", "QWEN_MODEL or APIGATE_MODEL"),
                                            ("BASE_URL = 'https://x'", "QWEN_BASE_URL"),
                                            ("VOICE_ID = 'abc'", "VOICE_ID"),
                                            ("TTS_MODEL = 'eleven_v3'", "TTS_MODEL")])
def test_env_only_settings_in_settings_py_are_refused(project, line, env_name):
    (project / "settings.py").write_text(line + "\n")
    with pytest.raises(SystemExit, match=f"-> {env_name}"):
        config.parse_args()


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
    assert names <= set(config.DEFAULTS)
    assert not names & {n.lower() for n in config.ENV_ONLY}


def test_voice_defaults(project):
    args = config.parse_args()
    assert args.voice is True and args.speak is True and args.language == "en+ms"
    assert args.stt_model == "accurate" and args.listen_filter_noise is True
    assert args.listen_silence == 0.6 and args.pause_on_question is True and args.chat_max_side == 448
    assert args.tts_model == "eleven_flash_v2_5"
    assert args.elevenlabs_key is None and args.voice_id is None
    assert args.daily_char_limit == 4000 and args.max_speech_chars == 300
    assert "ONU" in args.stt_keyterms


def test_voice_settings_come_from_env_and_settings(project, monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "key123")
    monkeypatch.setenv("VOICE_ID", "from-env")
    (project / "settings.py").write_text("SPEAK = False\nLANGUAGE = 'ms'\n"
                                         "DAILY_CHAR_LIMIT = 0\nLISTEN_SILENCE = 1.2\n")
    args = config.parse_args()
    assert (args.elevenlabs_key, args.voice_id) == ("key123", "from-env")
    assert args.speak is False and args.language == "ms" and args.listen_silence == 1.2
    assert args.daily_char_limit == 0                            # 0 is kept, not treated as "unset"


def test_tts_model_comes_from_env(project, monkeypatch):
    assert config.parse_args().tts_model == "eleven_flash_v2_5"
    monkeypatch.setenv("TTS_MODEL", "eleven_multilingual_v2")
    assert config.parse_args().tts_model == "eleven_multilingual_v2"


@pytest.mark.parametrize("line, message", [
    ("LANGUAGE = 'fr'", "LANGUAGE"),
    ("LISTEN_SILENCE = 0", "LISTEN_SILENCE"),
    ("STT_MODEL = 'fast'", "STT_MODEL"),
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
    for name in ("VOICE", "SPEAK", "LANGUAGE", "STT_KEYTERMS", "LISTEN_SILENCE", "LISTEN_MIN_SPEECH_MS",
                 "PAUSE_ON_QUESTION", "STT_MODEL", "LISTEN_FILTER_NOISE", "MAX_SPEECH_CHARS", "DAILY_CHAR_LIMIT",
                 "HISTORY_TURNS", "CHAT_FRAMES", "CHAT_MAX_SIDE", "CHAT_MAX_TOKENS", "CHAT_PROMPT"):
        assert getattr(mod, name) == config.DEFAULTS[name.lower()], name
