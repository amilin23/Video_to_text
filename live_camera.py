"""Video -> Qwen vision model (via TM APIGate): detect objects and explain what is happening.

Usage (credentials, KEYS and MODE in .env):
    python live_camera.py

KEYS in .env: 'private' = own provider (QWEN_* in .env), 'public' = TM APIGate (APIGATE_* in .env).

MODE=batch   every video in videos/ (or VIDEO in settings.py) is analysed along its own
             timeline; saves results/<video>_<time>.mp4 (annotated) and .jsonl
MODE=stream  webcam (CAMERA in settings.py), or a video file (STREAM_VIDEO) played at normal
             speed like a live camera, with a live window; saves
             results_stream/<webcam0 or video>_<time>.mp4 (recording with overlay) and .jsonl.
Phone:       python phone_camera.py  (the phone's camera, microphone and speaker; see phone.py)

Voice questions (stream mode, talk.py): no key to press, just talk. Qwen answers about the frame
that was on screen when you started talking; a video file pauses on it until the answer has been
spoken. Needs ELEVENLABS_API_KEY in .env, a microphone and headphones. Batch mode has no voice.

Keys in the stream window:
    space  analyse now
    a      toggle automatic analysis
    m      mute / unmute your microphone
    q/Esc  quit
(batch window: q/Esc stops watching; the video is still saved)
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

from config import (
    BATCH_FOLDER,
    STREAM_FOLDER,
    batch_inputs,
    find_video,
    output_paths,
    parse_args,
)
from qwen_client import Analysis, ApiGateAuth, QwenClient, QwenError
from talk import start_talk, start_text_input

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
    
    KEYS=public  -> TM APIGate: token login (APIGATE_* in .env)
    KEYS=private -> own provider: plain API key (QWEN_* in .env)
    """
    common = dict(max_side=args.max_side, max_tokens=args.max_tokens, temperature=args.temperature,
                  timeout_s=args.timeout, extra_body=args.extra_body, system_prompt=args.system_prompt)
    if args.keys == "public":
        auth = ApiGateAuth(args.token_url, args.basic_auth)
        client = QwenClient(args.endpoint, args.model, auth=auth, verify=False, **common)
    else:
        client = QwenClient(args.endpoint, args.model, api_key=args.api_key, verify=True, **common)
    warning = client.check_server()
    if warning:
        print(f"Warning: {warning}", file=sys.stderr)
    return client


# =============================== batch mode ===================================

def segment_seconds(args) -> float:
    return args.interval if args.interval > 0 else 3.0


def analyse_segments(path: str, fps: float, client: QwenClient, args, log_out: str,
                     results: list) -> None:
    """Pass 1: split the video into back-to-back segments of INTERVAL seconds and analyse each.

    FRAMES frames, spread evenly over the segment, are sent per request, so no part of the
    video is skipped (including a short last segment). Appends (Analysis | None, error | None)
    to results, one per segment; the list is passed in so Ctrl+C keeps what is already done.
    With DISPLAY = True a window shows which piece is being analysed and then its answer.
    """
    segment = segment_seconds(args)
    show = not getattr(args, "no_display", True)

    def preview(frame: np.ndarray, analysis: Analysis | None, status: str, color: tuple[int, int, int]) -> None:
        """One still frame per piece: the analysis waits for Qwen, so this is progress, not video."""
        if show:
            shown = frame.copy()
            draw_overlay(shown, analysis, status, color)
            cv2.imshow(WINDOW, shown)
            cv2.waitKey(1)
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
        preview(picked[-1][1], None, f"Analysing {label} ...", (0, 255, 255))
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
            preview(picked[-1][1], result, f"{label}  done ({result.latency_s:.1f}s)", (0, 255, 0))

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
    """Pass 2: write the video again with each answer drawn on the segment it describes.
    With DISPLAY = True it also plays in a window at normal speed (q / Esc stops watching; the
    video is still saved)."""
    segment = segment_seconds(args)
    name = os.path.splitext(os.path.basename(path))[0]
    cap = cv2.VideoCapture(path)
    writer = None
    index = 0
    show = not getattr(args, "no_display", True)
    delay_ms = max(1, round(1000 / fps))       # one frame's time, so it plays at normal speed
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
            if show:
                cv2.imshow(WINDOW, frame)
                key = cv2.waitKey(delay_ms) & 0xFF
                if key in (ord("q"), 27):      # q / Esc: stop watching, keep saving
                    show = False
                    cv2.destroyWindow(WINDOW)
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()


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

def open_stream_source(args):
    """The webcam, the phone (phone_camera.py), or the STREAM_VIDEO file played like a live camera.
    Returns (capture, name for the output files, the file's fps or None for a live camera)."""
    if getattr(args, "phone", False):
        from phone import open_phone  # web server + tunnel; waits for the phone

        return open_phone(args), "phone", None
    if getattr(args, "stream_video", None):
        path = find_video(args.stream_video)
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            sys.exit(f"Could not open {path}.")
        fps = cap.get(cv2.CAP_PROP_FPS)
        return cap, os.path.splitext(os.path.basename(path))[0], fps if 1 <= fps <= 240 else 25.0
    cap = cv2.VideoCapture(int(args.camera))
    if not cap.isOpened():
        sys.exit(f"Could not open camera {args.camera}. "
                 "Check it is connected and not used by another app, or set CAMERA = 1.")
    return cap, f"webcam{args.camera}", None


def run_stream(args) -> None:
    """Webcam (or STREAM_VIDEO played at normal speed) with a live window; records the
    annotated video and the answers. Voice questions: just talk."""
    cap, source, play_fps = open_stream_source(args)
    client = make_client(args)
    yolo = load_yolo(args.yolo) if args.yolo else None
    worker = AnalysisWorker(client)
    video_out, log_out = output_paths(STREAM_FOLDER, source)

    # Webcams often deliver fewer frames than they claim. Frames are written by the clock
    # (repeated or skipped as needed) so the recording plays back at real speed.
    rec_fps = cap.get(cv2.CAP_PROP_FPS)
    rec_fps = rec_fps if 1 <= rec_fps <= 60 else 20.0
    writer = None
    written = 0
    rec_start = 0.0

    # Holds the last few sampled frames with their time; when full, the oldest drops
    buffer: deque[tuple[float, np.ndarray]] = deque(maxlen=args.frames)
    current: Analysis | None = None
    error: str | None = None
    yolo_labels: list[str] = []
    auto = args.interval > 0
    manual_requested = False
    last_sample = last_activity = float("-inf")
    started = time.monotonic()

    # Voice: just talk. Qwen gets the frame from when you started (and the one when you stopped).
    # A video file pauses on that frame until the answer has been spoken (PAUSE_ON_QUESTION).
    phone = getattr(cap, "link", None)        # the phone's web server (phone_camera.py), else None
    if not args.voice:
        talk = None
    elif phone is not None:
        from phone import start_phone_talk

        talk = start_phone_talk(args, log_out, started, phone)
    else:
        talk = start_talk(args, log_out, started, pause_on_question=bool(play_fps) and args.pause_on_question)
    frames_read, paused_for = 0, 0.0
    ended_at = 0.0
    raw: np.ndarray | None = None              # the last frame read, without the overlay

    shown = f"video {source}" if play_fps else "phone camera" if phone else f"camera {args.camera}"
    print(f"Stream mode: {shown}, model {args.model}. Recording to {video_out}\n"
          + ("Press space to analyse, a for auto, " + ("m to mute the mic, " if talk else "") + "q to quit."
             if not args.no_display else "Ctrl+C to stop."),
          flush=True)
    if talk:
        start_text_input(talk)

    remembered: tuple[float | None, np.ndarray] | None = None     # the analysis waiting for its answer

    def handle(item) -> None:
        nonlocal current, error
        if isinstance(item, Exception):
            error = str(item)
            print(f"Error: {error}", file=sys.stderr, flush=True)
        else:
            current, error = item, None
            report(item, args.model, log_out, elapsed_s=round(time.monotonic() - started, 2))
            if talk:
                talk.camera.scene = item.description
                if remembered:              # the time and frame of this analysis, for later questions
                    talk.camera.memory.add(remembered[0], item.description, remembered[1])

    try:
        while True:
            frozen = talk is not None and raw is not None and talk.camera.check_freeze()
            if frozen:
                # A video paused on your question: show the same frame until the answer is spoken
                tick = time.monotonic()
                time.sleep(1 / play_fps)
                paused_for += time.monotonic() - tick
                frame = raw
            else:
                ok, frame = cap.read()
                if not ok:
                    ended_at = ended_at or time.monotonic()
                    if talk is not None and raw is not None and talk.busy() and time.monotonic() - ended_at < 30:
                        frame = raw                    # ended during a question: let the answer finish
                        time.sleep(0.05)
                    else:
                        print("End of the video." if play_fps else "Camera stopped sending frames.",
                              file=sys.stderr)
                        break
                else:
                    raw = frame
                    if play_fps:                       # a file plays at its own speed, like a camera
                        frames_read += 1
                        delay = started + paused_for + frames_read / play_fps - time.monotonic()
                        if delay > 0:
                            time.sleep(delay)
                    if talk:                           # video time (file) or seconds since start (webcam)
                        talk.camera.set_latest(frame, (frames_read - 1) / play_fps if play_fps
                                               else time.monotonic() - started)
            now = time.monotonic()
            stale = getattr(cap, "stale", False)       # the phone stopped sending: nothing new to describe

            # Keep a copy of a frame every FRAME_GAP seconds (not every frame, and not while paused)
            if not frozen and not stale and now - last_sample >= args.frame_gap:
                buffer.append((now, frame.copy()))     # copy: OpenCV may reuse the frame's memory
                last_sample = now

            # Optional: YOLO draws boxes and collects object names
            display = frame.copy()                     # never draw on the frame Qwen may be sent
            if yolo is not None:
                res = yolo(frame, verbose=False)[0]
                display = res.plot()
                yolo_labels = sorted({res.names[int(c)] for c in res.boxes.cls})

            # Pick up any answers that have arrived
            for item in worker.drain():
                last_activity = time.monotonic()      # the interval countdown starts after each answer
                handle(item)

            # Automatic runs wait for a full burst of frames; a key press uses what's there.
            due = auto and not stale and len(buffer) == buffer.maxlen and now - last_activity >= args.interval
            if (due or manual_requested) and buffer and not worker.busy:
                frames = [f for _, f in buffer]
                span = buffer[-1][0] - buffer[0][0]
                previous = current.description if current else None
                worker.submit(frames, span, previous, yolo_labels or None)
                if talk and getattr(args, "memory", True):             # MEMORY: keep this analysis with its time and frame
                    remembered = (talk.camera.latest_t, frames[-1])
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
            status = f"REC {fmt_time(now - started)}  " + status + ("  PAUSED for your question" if frozen else "")
            chat_lines, voice_status, voice_color = talk.overlay() if talk else (None, None, (255, 255, 255))
            shown_analysis = current
            if current is None and not auto and not worker.busy:
                shown_analysis = Analysis([], "Automatic descriptions are off (INTERVAL = 0, or A pressed). "
                                          "Press space to describe now. Questions work anyway.", 0.0, "")
            draw_overlay(display, shown_analysis, status, color, chat_lines or None, voice_status, voice_color)
            if phone is not None:                      # the phone shows the same, in its own page
                phone.publish(current, worker.busy, error, auto, talk)

            # Record what is on screen
            if writer is None:
                writer = open_writer(video_out, rec_fps, display)
                rec_start = now
            due_frames = int((now - rec_start) * rec_fps) + 1
            while written < due_frames:
                writer.write(display)
                written += 1

            pressed = phone.take_keys() if phone is not None else []    # the phone's buttons
            if not args.no_display:
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                pressed.append("q" if key == 27 else chr(key).lower() if 0 < key < 128 else "")
            if "q" in pressed:
                break
            for char in pressed:
                if char == " ":
                    manual_requested = True
                elif char == "a":
                    auto = not auto
                    last_activity = now
                elif char == "m":
                    if talk is None:
                        print("Voice is off (see the message at start-up, or VOICE in settings.py).", flush=True)
                    else:
                        talk.toggle_mic()

            if args.max_runtime and now - started >= args.max_runtime:
                break
    except KeyboardInterrupt:
        pass
    finally:
        if talk:
            talk.close()
        cap.release()                                  # the phone: also stops its web server and tunnel
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()

    # Let an in-flight analysis finish so its answer isn't lost.
    if worker.busy:
        print("Waiting for the last analysis to finish...", flush=True)
        worker.wait(timeout=client.timeout_s)
    for item in worker.drain():
        handle(item)
    if talk:
        talk.camera.memory.clear()             # the memory belongs to this video only
    print(f"Saved {video_out}\n      {log_out}", flush=True)


def main() -> None:
    load_env_files()  # before parse_args, which reads KEYS, MODE and the credentials from the environment
    args = parse_args()
    if args.mode == "batch":
        run_batch(args)
    else:
        run_stream(args)


if __name__ == "__main__":
    main()
