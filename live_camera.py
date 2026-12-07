"""Video -> Qwen vision model (via TM APIGate): detect objects and explain what is happening.

Usage (credentials and MODE in .env):
    python live_camera.py

KEYS in settings.py: 'private' = own API key (.env.private), 'public' = TM APIGate (.env.public).

MODE=batch   every video in videos/ (or VIDEO in settings.py) is analysed along its own
             timeline; saves results/<video>_<time>.mp4 (annotated) and .jsonl
MODE=stream  webcam (CAMERA in settings.py) with a live window; saves
             results_stream/webcam_<time>.mp4 (recording with overlay) and .jsonl.
             Talk to the model with the V key (ElevenLabs speech-to-text and text-to-speech).

Keys in the stream window:
    space  analyse now
    a      toggle automatic analysis
    v      talk: press to start listening, press again to send (also interrupts an answer)
    m      mute / unmute spoken answers
    x      stop the spoken answer
    q/Esc  quit
"""

from __future__ import annotations

import json
import os
import queue
import sys
import textwrap
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from qwen_client import Analysis, ApiGateAuth, QwenClient, QwenError
from config import BATCH_FOLDER, STREAM_FOLDER, VIDEO_FOLDER, batch_inputs, output_paths, parse_args
from voice import (ElevenLabs, RealtimeListener, UsageTracker, VoiceChat, VoiceError, WhisperTranscriber,
                   require_audio)

WINDOW = "Qwen live camera"


def load_env_files() -> None:
    """Load settings from a .env file in the current folder or next to this script.
    Variables already set in the environment win over the file.
    """
    # Look in two places: the folder run the command from, and this script's folder
    candidates = [os.path.join(os.getcwd(), ".env"),
                  os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")]
    # dict.fromkeys removes duplicates (both places can be the same folder)
    found = [p for p in dict.fromkeys(candidates) if os.path.isfile(p)]
    if not found:
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        # Don't crash: just warn that the .env file could not be read
        print(f"Warning: found {found[0]} but python-dotenv is not installed, so it was ignored. "
              "Run: pip install python-dotenv", file=sys.stderr)
        return
    for path in found:
        load_dotenv(path, override=False)   # override=False: keep values that are already set


class AnalysisWorker:
    """Runs one Qwen request at a time in a background thread.

    Why: Qwen can take several seconds to answer. If the main loop waited for it,
    the video window would freeze. Instead, the request runs in a separate thread
    and the main loop keeps showing the video.

    How the main loop uses it:
        worker.submit(...)   start a request (refused if one is already running)
        worker.busy          True while a request is running
        worker.drain()       collect any answers that have arrived
    
    """

    def __init__(self, client: QwenClient) -> None:
        self.client = client
        # Finished answers (or errors) are put here by the thread and read by the main loop
        self.results: queue.Queue[Analysis | Exception] = queue.Queue()
        self._thread: threading.Thread | None = None     # the running request, if any

    @property
    def busy(self) -> bool:
        """True while a request is still waiting for Qwen's answer."""
        return self._thread is not None and self._thread.is_alive()

    def submit(self, frames, span_s, previous, labels) -> bool:
        """Start analysing frames in the background.
        Returns False (and does nothing) if a request is already running,
        so only one request goes to Qwen at a time.
        """
        if self.busy:
            return False
        # daemon=True: the thread won't stop the program from quitting
        self._thread = threading.Thread(
            target=self._run, args=(frames, span_s, previous, labels), daemon=True
        )
        self._thread.start()
        return True

    def _run(self, frames, span_s, previous, labels) -> None:
        """Runs inside the background thread: call Qwen and store the result."""
        try:
            self.results.put(self.client.analyze(frames, span_s, previous, labels))
        except Exception as exc:  # report any failure to the main loop
            self.results.put(exc) # errors are passed on, not raised, so the thread never crashes silently

    def wait(self, timeout: float) -> None:
        """Wait (up to timeout seconds) for the running request to finish. Used when quitting."""
        if self._thread is not None:
            self._thread.join(timeout)

    def drain(self) -> list[Analysis | Exception]:
        """Take all answers that have arrived so far, without waiting.
        Returns an empty list if nothing new has arrived.
        """
        items = []
        while True:
            try:
                items.append(self.results.get_nowait())  # get_nowait: don't block if empty
            except queue.Empty:
                return items


def load_yolo(weights: str):
    """Load a YOLO object detector, e.g. 'yolov8n.pt'.
    YOLO is optional: it draws boxes around objects and its labels are passed
    to Qwen as hints. The ultralytics package is only imported when needed.
    """
    try:
        from ultralytics import YOLO
    except ImportError:
        sys.exit("--yolo needs the ultralytics package: pip install ultralytics")
    return YOLO(weights)


def ascii_text(text: str) -> str:
    """Replace characters OpenCV can't draw (e.g. é, emoji) with '?'."""
    # OpenCV's built-in fonts only draw ASCII.
    return text.encode("ascii", "replace").decode("ascii")


def draw_overlay(frame: np.ndarray, analysis: Analysis | None, status: str,
                 status_color: tuple[int, int, int], chat_lines: list[str] | None = None,
                 voice_status: str | None = None,
                 voice_color: tuple[int, int, int] = (255, 255, 255)) -> None:
    """Draw the results on top of the video frame (changes the frame in place).

    chat_lines: the voice conversation (question, answer), shown in a panel above the description.
    voice_status: a second status line under the first one.
    """
    h, w = frame.shape[:2]
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1
    line_h = 22                    # pixels per line of text
    wrap_at = max(20, w // 9)      # roughly how many characters fit on one line 

    # --- Build the lines of text to show ---
    if analysis is None:
        lines = ["Waiting for the first analysis..."]
    else:
        lines = []
        if analysis.objects:
            lines += textwrap.wrap("Objects: " + ", ".join(analysis.objects), wrap_at)
        lines += textwrap.wrap(analysis.description, wrap_at) or [""]
    lines = [ascii_text(line) for line in lines]

    # Translucent panel at the bottom for the description.
    panel_h = line_h * len(lines) + 16
    panel = frame.copy()
    cv2.rectangle(panel, (0, h - panel_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(panel, 0.6, frame, 0.4, 0, dst=frame)
    for i, line in enumerate(lines):
        y = h - panel_h + 8 + line_h * (i + 1) - 6
        cv2.putText(frame, line, (10, y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

    # Voice conversation: a bluish panel just above the description panel.
    if chat_lines:
        wrapped = [ascii_text(part) for line in chat_lines for part in textwrap.wrap(line, wrap_at)][-8:]
        chat_h = line_h * len(wrapped) + 16
        top = max(h - panel_h - chat_h, 0)
        panel = frame.copy()
        cv2.rectangle(panel, (0, top), (w, h - panel_h), (80, 40, 0), -1)
        cv2.addWeighted(panel, 0.7, frame, 0.3, 0, dst=frame)
        for i, line in enumerate(wrapped):
            y = top + 8 + line_h * (i + 1) - 6
            cv2.putText(frame, line, (10, y), font, scale, (255, 255, 190), thickness, cv2.LINE_AA)

    # Status line at the top (and the voice status under it).
    y0 = 0
    for text, color in ((status, status_color), (voice_status, voice_color)):
        if not text:
            continue
        text = ascii_text(text)
        (tw, th), _ = cv2.getTextSize(text, font, 0.5, 1)
        cv2.rectangle(frame, (0, y0), (tw + 16, y0 + th + 14), (0, 0, 0), -1)
        cv2.putText(frame, text, (8, y0 + th + 6), font, 0.5, color, 1, cv2.LINE_AA)
        y0 += th + 14


def fmt_time(seconds: float) -> str:
    """12.3 -> '0:12', 3725 -> '1:02:05'."""
    s = int(seconds)
    h, m = divmod(s // 60, 60)
    return f"{h}:{m:02d}:{s % 60:02d}" if h else f"{m}:{s % 60:02d}"


def append_log(log_path: str, entry: dict) -> None:
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": datetime.now().isoformat(timespec="seconds"), **entry}) + "\n")


def report(result: Analysis, model: str, log_path: str | None, label: str = "",
           **extra) -> None:
    """Print one answer in the terminal and add it to the JSONL log (one JSON object per line).
    label: shown in brackets (video time in batch mode, clock time in stream mode).
    extra: additional fields for the log entry (e.g. video timestamps).
    """
    label = label or datetime.now().strftime("%H:%M:%S")
    objects = ", ".join(result.objects) or "-"
    print(f"[{label}] ({result.latency_s:.1f}s) Objects: {objects}\n           {result.description}",
          flush=True)
    if log_path:
        append_log(log_path, {
            **extra,
            "model": model,
            "objects": result.objects,
            "description": result.description,
            "latency_s": round(result.latency_s, 2),
        })


def open_writer(path: str, fps: float, frame: np.ndarray) -> cv2.VideoWriter:
    h, w = frame.shape[:2]
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not writer.isOpened():
        sys.exit(f"Could not create video file {path}.")
    return writer


def make_client(args) -> QwenClient:
    """Connect to Qwen via APIGate and warn early if the credentials don't work.
    
    KEYS = 'public'  -> TM APIGate: token login (APIGATE_* in .env.public)
    KEYS = 'private' -> own provider: plain API key (QWEN_* in .env.private)
    """
    common = dict(max_side=args.max_side, max_tokens=args.max_tokens, temperature=args.temperature,
                  timeout_s=args.timeout, extra_body=args.extra_body, system_prompt=args.system_prompt)
    if args.keys == "public":                                    # >>> CHANGED
        auth = ApiGateAuth(args.token_url, args.basic_auth)
        client = QwenClient(args.endpoint, args.model, auth=auth, verify=False, **common)
    else:                                                        # >>> NEW
        client = QwenClient(args.endpoint, args.model, api_key=args.api_key, verify=True, **common)
    warning = client.check_server()
    if warning:
        print(f"Warning: {warning}", file=sys.stderr)
    return client


def append_log_entry(path: str, started: float, entry: dict) -> None:
    append_log(path, {"elapsed_s": round(time.monotonic() - started, 2), **entry})


def tts_voice_settings(args) -> dict | None:
    """TTS_STABILITY / TTS_SIMILARITY / TTS_STYLE / TTS_SPEAKER_BOOST -> ElevenLabs voice_settings."""
    settings = {"stability": getattr(args, "tts_stability", None),
                "similarity_boost": getattr(args, "tts_similarity", None),
                "style": getattr(args, "tts_style", None),
                "use_speaker_boost": getattr(args, "tts_speaker_boost", None)}
    settings = {k: v for k, v in settings.items() if v is not None}
    return settings or None


def tts_language(args) -> str | None:
    """TTS_LANGUAGE, if the TTS model can use it (Multilingual v2 cannot)."""
    code = getattr(args, "tts_language", None)
    if code and args.tts_model == "eleven_multilingual_v2":
        print(f"TTS_LANGUAGE = {code!r} is ignored: eleven_multilingual_v2 does not take a language. "
              "Use eleven_flash_v2_5, eleven_turbo_v2_5 or eleven_v3 for it.", file=sys.stderr, flush=True)
        return None
    return code


def make_voice(args, client: QwenClient, on_turn) -> VoiceChat | None:
    """Build the voice conversation, or print why it cannot run and return None."""
    try:
        require_audio()
        eleven = (ElevenLabs(args.elevenlabs_key, args.voice_id, args.tts_model, args.stt_model,
                             voice_settings=tts_voice_settings(args), language_code=tts_language(args))
                  if args.elevenlabs_key else None)
        if args.stt_provider == "whisper":
            stt = WhisperTranscriber(args.whisper_model)
        elif eleven is None:
            raise VoiceError("No ElevenLabs key: put ELEVENLABS_API_KEY=... in your .env{args.keys}.")
        else:
            stt = eleven
    except VoiceError as exc:
        print(f"Voice is off: {exc}", file=sys.stderr, flush=True)
        return None

    chat_side = getattr(args, "chat_max_side", None)

    def ask(question, history, context):
        return client.answer(question, context["frames"], history, context["scene"], args.language,
                             args.chat_prompt, args.chat_max_tokens, context.get("scene_age_s"),
                             context.get("intro"), chat_side)

    def ask_stream(question, history, context):     # STREAM_ANSWER: the answer arrives in pieces
        return client.answer_stream(question, context["frames"], history, context["scene"], args.language,
                                    args.chat_prompt, args.chat_max_tokens, context.get("scene_age_s"),
                                    context.get("intro"), chat_side)

    def speak(text):
        if eleven is None:
            raise VoiceError("No ElevenLabs key, so answers cannot be spoken.")
        return eleven.speak_stream(text)

    if eleven is None:
        print("No ELEVENLABS_API_KEY: answers will be shown but not spoken.", file=sys.stderr, flush=True)
    return VoiceChat(stt, speak, ask, usage=UsageTracker(os.path.join(STREAM_FOLDER, "voice_usage.json")),
                     language=args.language, keyterms=args.stt_keyterms, speak=args.speak and eleven is not None,
                     daily_char_limit=args.daily_char_limit, max_speech_chars=args.max_speech_chars,
                     max_record_s=args.max_record_seconds, history_turns=args.history_turns, on_turn=on_turn,
                     ask_stream=ask_stream if getattr(args, "stream_answer", False) else None)


def make_listener(args, voice: VoiceChat, context, on_speech_start) -> RealtimeListener | None:
    """LISTEN = 'always': open the always-listening microphone, or say why not (then V is used)."""
    if getattr(args, "listen", "key") != "always":
        return None
    try:
        held: list[RealtimeListener] = []
        min_words = getattr(args, "min_question_words", 0) or 0

        def on_question(text: str) -> None:
            if len(text.split()) < min_words:          # a cough, "uh", a word from the background
                print(f"(too short to be a question, ignored: {text})", flush=True)
                return
            speech_end = held[0].last_speech_at if held and held[0].last_speech_at else None
            if not voice.ask_text(text, context, speech_end=speech_end):
                print(f"(still answering, not asked: {text})", flush=True)

        listener = RealtimeListener(args.elevenlabs_key, on_question, on_speech_start=on_speech_start,
                                    hold=lambda: voice.busy or voice.recently_spoke, language=args.language,
                                    keyterms=args.stt_keyterms, silence_s=args.listen_silence,
                                    filter_noise=getattr(args, "listen_filter_noise", False),
                                    vad_threshold=getattr(args, "listen_vad_threshold", None),
                                    min_speech_ms=getattr(args, "listen_min_speech_ms", None))
        held.append(listener)
        listener.start()
        return listener
    except VoiceError as exc:
        print(f"Always listening is off ({exc}). Press V to ask instead.", file=sys.stderr, flush=True)
        return None


def start_text_input(voice: VoiceChat, context) -> None:
    """Keyboard fallback: questions typed in the terminal (when there is one) go to the model too."""
    if not sys.stdin or not sys.stdin.isatty():
        return

    def loop() -> None:
        for line in sys.stdin:
            if line.strip() and not voice.ask_text(line, context):
                print("(busy: wait for the current answer)", flush=True)

    threading.Thread(target=loop, daemon=True).start()


VOICE_COLORS = {"listening": (0, 0, 255), "transcribing": (0, 255, 255), "thinking": (0, 255, 255),
                "speaking": (0, 255, 0), "idle": (255, 255, 255)}


# =============================== batch mode ===================================

def segment_seconds(args) -> float:
    return args.interval if args.interval > 0 else 3.0


def analyse_segments(path: str, fps: float, client: QwenClient, args, log_out: str,
                     results: list) -> None:
    """Pass 1: split the video into back-to-back segments of INTERVAL seconds and analyse each.

    FRAMES frames, spread evenly over the segment, are sent per request, so no part of the
    video is skipped (including a short last segment). Appends (Analysis | None, error | None)
    to results, one per segment; the list is passed in so Ctrl+C keeps what is already done.
    """
    segment = segment_seconds(args)
    name = os.path.basename(path)
    previous: str | None = None
    picked: list[tuple[float, np.ndarray]] = []
    last_bin = -1
    current_segment = 0

    def flush(end: float) -> None:
        nonlocal previous
        if not picked:
            # Keep results lined up with segments even if nothing could be decoded
            results.append((None, "no readable frames"))
            return
        times = {"video": name, "t_start": round(current_segment * segment, 2), "t_end": round(end, 2)}
        label = f"{fmt_time(times['t_start'])}-{fmt_time(end)}"
        try:
            result = client.analyze([f for _, f in picked], picked[-1][0] - picked[0][0], previous)
        except QwenError as exc:
            results.append((None, str(exc)))
            print(f"[{label}] Error: {exc}", file=sys.stderr, flush=True)
            append_log(log_out, {**times, "model": args.model, "error": str(exc)})
        else:
            results.append((result, None))
            previous = result.description
            report(result, args.model, log_out, label=label, **times)

    cap = cv2.VideoCapture(path)
    try:
        index = 0
        while cap.grab():                      # grab skips decoding frames that aren't sent
            t = index / fps
            index += 1
            seg = int((t + 1e-6) / segment)
            if seg != current_segment:
                flush(seg * segment)
                picked, last_bin, current_segment = [], -1, seg
            position = int((t + 1e-6 - seg * segment) / (segment / args.frames))
            if position != last_bin:
                ok, frame = cap.retrieve()
                if ok:
                    picked.append((t, frame))
                    last_bin = position
        if index:
            flush(index / fps)
    finally:
        cap.release()


def render_segments(path: str, fps: float, video_out: str, results: list, args) -> None:
    """Pass 2: write the video again with each answer drawn on the segment it describes."""
    segment = segment_seconds(args)
    name = os.path.splitext(os.path.basename(path))[0]
    cap = cv2.VideoCapture(path)
    writer = None
    index = 0
    try:
        while True:
            ok, frame = cap.read()
            t = index / fps
            seg = int((t + 1e-6) / segment)
            if not ok or seg >= len(results):  # end of video, or stopped early
                break
            index += 1
            analysis, error = results[seg]
            if error:
                status, color = f"Error: {error[:80]}", (0, 0, 255)
                analysis = Analysis([], "(no description for this part)", 0.0, "")
            else:
                status, color = f"{name}  {fmt_time(t)}  {args.model}", (0, 255, 0)
            draw_overlay(frame, analysis, status, color)
            if writer is None:
                writer = open_writer(video_out, fps, frame)
            writer.write(frame)
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def run_batch_video(path: str, client: QwenClient, args) -> None:
    """Analyse one video file and save the annotated video + JSONL."""
    name = os.path.splitext(os.path.basename(path))[0]
    cap = cv2.VideoCapture(path)
    opened, fps = cap.isOpened(), cap.get(cv2.CAP_PROP_FPS)
    total = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    if not opened:
        print(f"Skipping {path}: could not open it.", file=sys.stderr)
        return
    fps = fps if 0 < fps <= 240 else 25.0
    video_out, log_out = output_paths(BATCH_FOLDER, name)
    print(f"\n=== {os.path.basename(path)}  ({fmt_time(max(total, 0) / fps)} at {fps:.0f} fps)", flush=True)

    results: list = []
    try:
        analyse_segments(path, fps, client, args, log_out, results)
    finally:                                   # also after Ctrl+C: keep what is done
        if results:
            render_segments(path, fps, video_out, results, args)
            print(f"Saved {video_out}\n      {log_out}", flush=True)
        else:
            print(f"Nothing analysed in {path}.", file=sys.stderr)


def run_batch(args) -> None:
    videos = batch_inputs(args.video)
    client = make_client(args)
    print(f"Batch mode: {len(videos)} video(s), model {args.model}. Ctrl+C to stop.", flush=True)
    try:
        for path in videos:
            run_batch_video(path, client, args)
    except KeyboardInterrupt:
        print("Stopped. The video being processed was saved up to this point.", file=sys.stderr)


# =============================== stream mode ==================================

def run_stream(args) -> None:
    """Webcam (or a video file, STREAM_VIDEO) with a live window; records the annotated video and the answers."""
    video_file = None
    if getattr(args, "stream_video", None):         # play a file instead of the webcam, so V works on it
        name = args.stream_video
        video_file = name if os.path.isfile(name) else os.path.join(VIDEO_FOLDER, name)
        if not os.path.isfile(video_file):
            sys.exit(f"STREAM_VIDEO = {name!r} not found (looked in {VIDEO_FOLDER}).")
        cap = cv2.VideoCapture(video_file)
        if not cap.isOpened():
            sys.exit(f"Could not open {video_file}.")
    else:
        cap = cv2.VideoCapture(int(args.camera))
        if not cap.isOpened():
            sys.exit(f"Could not open camera {args.camera}. "
                     "Check it is connected and not used by another app, or set CAMERA = 1.")
    client = make_client(args)
    yolo = load_yolo(args.yolo) if args.yolo else None
    worker = AnalysisWorker(client)
    source = os.path.splitext(os.path.basename(video_file))[0] if video_file else f"webcam{args.camera}"
    video_out, log_out = output_paths(STREAM_FOLDER, source)

    # Webcams often deliver fewer frames than they claim. Frames are written by the clock
    # (repeated or skipped as needed) so the recording plays back at real speed.
    rec_fps = cap.get(cv2.CAP_PROP_FPS)
    # A file would be read as fast as the disk allows, so it is slowed down to its own speed.
    play_fps = rec_fps if video_file and 1 <= rec_fps <= 240 else None
    frames_read = 0
    # PAUSE_ON_QUESTION (video files): the video stops on the moment you start asking and goes on
    # after the answer, so the answer always matches the picture on screen
    pause_on_question = bool(play_fps) and getattr(args, "pause_on_question", False)
    frozen = False
    paused_for = 0.0
    rec_fps = rec_fps if 1 <= rec_fps <= 60 else 20.0
    writer = None
    written = 0
    rec_start = 0.0

    # Holds the last few sampled frames with their time; when full, the oldest drops
    buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=args.frames)
    recent: list[np.ndarray] = []                 # the same frames, for voice questions
    latest: np.ndarray | None = None
    current: Analysis | None = None
    current_at = 0.0                                # when the latest description arrived
    question_start: list[np.ndarray] = []           # the frame from when the question began
    error: str | None = None
    yolo_labels: list[str] = []
    auto = args.interval > 0
    manual_requested = False
    last_sample = last_activity = float("-inf")
    started = time.monotonic()

    def mark_question_start() -> None:
        """You started asking: keep this frame, so the answer is about what you were looking at."""
        if latest is not None:
            question_start[:] = [latest.copy()]

    def chat_context() -> dict:
        """What the model sees when a question is asked: the frame from when you started asking (if
        any), the newest frames, and the latest description with its age."""
        newest = [latest.copy()] if latest is not None else []
        intro = None
        if frozen:                                   # the video is paused on the question's moment
            frames = question_start[:1] or newest
            intro = "Here is the camera view at the moment the question was asked."
        elif question_start and args.chat_frames > 1:
            middle = recent[-(args.chat_frames - 2):] if args.chat_frames > 2 else []
            frames = question_start[:1] + list(middle) + newest
            intro = (f"Here are {len(frames)} camera frames, oldest first: the first is from the moment the "
                     "question started, the last is from now. Answer about the moment the question started, "
                     "unless the question asks about now.")
        else:
            older = recent[-(args.chat_frames - 1):] if args.chat_frames > 1 else []
            frames = list(older) + newest
        question_start.clear()
        return {"frames": frames, "scene": current.description if current else None, "intro": intro,
                "scene_age_s": round(time.monotonic() - current_at, 1) if current else None}

    voice = (make_voice(args, client, lambda entry: append_log_entry(log_out, started, entry))
             if args.voice else None)
    listener = make_listener(args, voice, chat_context, mark_question_start) if voice else None

    shown = f"video {os.path.basename(video_file)}" if video_file else f"camera {args.camera}"
    talk = ("just talk (v = pause listening), m to mute, " if listener
            else "v to talk, m to mute, " if voice else "")
    print(f"Stream mode: {shown}, model {args.model}. Recording to {video_out}\n"
          + ("Press space to analyse, a for auto, " + talk + "q to quit."
             if not args.no_display else "Ctrl+C to stop."),
          flush=True)
    if voice and sys.stdin and sys.stdin.isatty():
        print("You can also type a question here and press Enter.", flush=True)
        start_text_input(voice, chat_context)

    def handle(item) -> None:
        nonlocal current, error, current_at
        if isinstance(item, Exception):
            error = str(item)
            print(f"Error: {error}", file=sys.stderr, flush=True)
        else:
            current, error, current_at = item, None, time.monotonic()
            report(item, args.model, log_out, elapsed_s=round(time.monotonic() - started, 2))

    try:
        while True:
            frozen = bool(pause_on_question and voice and latest is not None and (
                voice.busy or voice.recently_spoke or (listener is not None and listener.in_speech)))
            if frozen:                                 # show the same frame while you ask and it answers
                tick = time.monotonic()
                frame = latest
                time.sleep(1 / play_fps)
                paused_for += time.monotonic() - tick
            else:
                ok, frame = cap.read()
                if not ok:
                    print("End of the video." if video_file else "Camera stopped sending frames.",
                          file=sys.stderr)
                    break
                if play_fps:                           # a file: wait so it plays at its real speed
                    frames_read += 1
                    delay = started + paused_for + frames_read / play_fps - time.monotonic()
                    if delay > 0:
                        time.sleep(delay)
            now = time.monotonic()
            latest = frame

            # Keep a copy of a frame every FRAME_GAP seconds (not every frame)
            if now - last_sample >= args.frame_gap:
                buffer.append((now, frame.copy()))     # copy: OpenCV may reuse the frame's memory
                recent = [f for _, f in buffer]
                last_sample = now

            # Optional: YOLO draws boxes and collects object names
            # Draw on a copy: `latest` (sent to Qwen with a question) must stay free of on-screen text
            display = frame.copy()
            if yolo is not None:
                res = yolo(frame, verbose=False)[0]
                display = res.plot()
                yolo_labels = sorted({res.names[int(c)] for c in res.boxes.cls})

            # Pick up any answers that have arrived
            for item in worker.drain():
                last_activity = time.monotonic()      # the interval countdown starts after each answer
                handle(item)

            # Automatic runs wait for a full burst of frames; a key press uses what's there.
            due = auto and len(buffer) == buffer.maxlen and now - last_activity >= args.interval
            if (due or manual_requested) and buffer and not worker.busy:
                frames = [f for _, f in buffer]
                span = buffer[-1][0] - buffer[0][0]
                previous = current.description if current else None
                worker.submit(frames, span, previous, yolo_labels or None)
                last_activity = now
                manual_requested = False

            # Status text and colour (BGR): yellow = busy, red = error, green = done, white = idle
            if worker.busy:
                status, color = "Analysing...", (0, 255, 255)
            elif error:
                status, color = f"Error: {error[:80]}", (0, 0, 255)
            elif current:
                status, color = f"{args.model}  {current.latency_s:.1f}s", (0, 255, 0)
            else:
                status, color = args.model, (255, 255, 255)
            status = f"REC {fmt_time(now - started)}  " + ("PAUSED for your question  " if frozen else "") + status
            chat_lines = voice_status = None
            voice_color = (255, 255, 255)
            if voice:
                voice.tick(chat_context)
                chat_lines = ([f"You: {voice.question}"] if voice.question else []) \
                    + ([f"Bot: {voice.answer}"] if voice.answer else []) \
                    + ([f"! {voice.error}"] if voice.error else []) + ([voice.notice] if voice.notice else [])
                if listener and voice.state == "idle":
                    voice_status = listener.status()
                    voice_color = (0, 165, 255) if listener.paused or listener.error else (0, 255, 0)
                else:
                    voice_status, voice_color = voice.status(), VOICE_COLORS[voice.state]
            draw_overlay(display, current, status, color, chat_lines or None, voice_status, voice_color)

            # Record what is on screen
            if writer is None:
                writer = open_writer(video_out, rec_fps, display)
                rec_start = now
            due_frames = int((now - rec_start) * rec_fps) + 1
            while written < due_frames:
                writer.write(display)
                written += 1

            if not args.no_display:
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                char = chr(key).lower() if 0 < key < 128 else ""
                if char == "q" or key == 27:
                    break
                if char == " ":
                    manual_requested = True
                elif char == "a":
                    auto = not auto
                    last_activity = now
                elif char in ("v", "m", "x"):
                    if voice is None:
                        print("Voice is off (see the message at start-up, or VOICE in settings.py).", flush=True)
                    elif char == "v" and listener:          # always listening: V pauses it
                        if voice.state == "speaking":
                            voice.interrupt()
                        else:
                            listener.paused = not listener.paused
                            print("Listening paused." if listener.paused else "Listening.", flush=True)
                    elif char == "v":
                        if voice.state == "idle":
                            mark_question_start()
                        voice.toggle(chat_context)
                    elif char == "m":
                        print("Speech muted." if voice.toggle_mute() else "Speech on.", flush=True)
                    else:
                        voice.interrupt()

            if args.max_runtime and now - started >= args.max_runtime:
                break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if listener:
            listener.stop()
        if voice:
            voice.close()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    # Let an in-flight answer finish so it isn't lost (it is logged when it completes).
    if voice and voice.busy:
        print("Waiting for the last answer to finish...", flush=True)
        voice.wait(timeout=client.timeout_s)
    # Let an in-flight analysis finish so its answer isn't lost.
    if worker.busy:
        print("Waiting for the last analysis to finish...", flush=True)
        worker.wait(timeout=client.timeout_s)
    for item in worker.drain():
        handle(item)
    print(f"Saved {video_out}\n      {log_out}", flush=True)


def main() -> None:
    args = parse_args()         
    if args.mode == "batch":
        run_batch(args)
    else:
        run_stream(args)


if __name__ == "__main__":
    main()
