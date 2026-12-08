"""Client for a Qwen vision-language model served through TM APIGate (OpenAI-compatible).

What it does :
    camera frames (pictures) -> sent to Qwen -> Qwen replies with
    a list of objects + a short description of what is happening.

Main pieces:
    encode_frame()    shrink a frame and turn it into text so it can be sent over the internet
    parse_response()  read Qwen's reply and pull out the objects and the description
    ApiGateAuth       gets a Bearer token from APIGate (Basic Auth) and caches it until it expires
    QwenClient        sends frames to the chat-completions endpoint and gets answers

"""

from __future__ import annotations

import base64
import json
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

import cv2
import numpy as np
import requests
import urllib3

# APIGate is called with verify=False (certificate checks off), as agreed for the TM network.
# Silence the warning urllib3 would otherwise print on every single request.
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
VERIFY_SSL = False

# Instructions given to the model on every request. Will be override by system prompt in settings. Edit there to change.
SYSTEM_PROMPT = (
    "You are a live camera assistant. You receive consecutive frames from a "
    "camera, oldest first. Identify the main objects that are visible and "
    "explain what is happening, including any movement or change between "
    "frames. Be concise and only describe what you can actually see."
)

# Added at the end of every request so the model answers in a fixed JSON shape. 
# Object also listed to make sure it detects the correct object.
# Make the description short and simple to prevent too long of answer. 

RESPONSE_FORMAT = (
    "Reply with JSON only, no other text, in exactly this shape: "
    '{"objects": ["short object names"], '
    '"description": "1-2 sentences on what is happening"}'
)

# Instructions for spoken conversations. The answer is read aloud by a text-to-speech
# voice (billed per character), so it must be short, plain text. Override in settings (CHAT_PROMPT).
CHAT_SYSTEM_PROMPT = (
    "You are a voice assistant for field technicians. You can see a live camera and you answer "
    "spoken questions about what is in view. Your answer is read aloud, so: reply in one to three "
    "short sentences, plain words only, no lists, no markdown, no emoji. Use the camera image to "
    "answer. If the image does not show what is asked, or you are unsure, say so briefly instead "
    "of guessing. Never invent equipment models, settings or procedures. Start with the direct "
    "answer in a few words (for example: 'It is the ONU.'), then add a detail only if it helps."
)

LANGUAGE_HINTS = {
    "en": "Always answer in English.",
    "ms": "Sentiasa jawab dalam Bahasa Melayu.",
    "auto": "Answer in the same language as the question.",
}


@dataclass
class Analysis:
    objects: list[str]
    description: str
    latency_s: float
    raw: str


class QwenError(RuntimeError):
    pass


def encode_frame(frame: np.ndarray, max_side: int = 640, jpeg_quality: int = 80) -> str:
    """Downscale a BGR frame and return it as a base64 JPEG data URL."""
    h, w = frame.shape[:2]         # height and width in pixels 
    scale = max_side / max(h, w)   # how much to shrink so the longest side fits
    if scale < 1:                  # only shrink, never enlarge small frames 
        frame = cv2.resize(
            frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
        )
    # Compress the picture to JPEG bytes 
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
    if not ok:
        raise ValueError("Could not encode frame as JPEG")
    # Turn bytes into base64 text
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def parse_response(text: str) -> tuple[list[str], str]:
    """Pull objects and a description out of the model's reply.

    Handles <think>...</think> blocks, code fences and extra prose around the
    JSON. If no JSON is found, the whole reply is used as the description.
    """
    # Qwen's thinking mode writes reasoning first, keep only what comes after it
    # Preferably off reasoning for better latency 
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    cleaned = text.strip()

    # Find JSON part: from the first "{" to the last "}"
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError:         # looked like JSON but wasn't valid 
            data = None
        if isinstance(data, dict):
            objects = data.get("objects") or []
            if isinstance(objects, str):     # model gave one string instead of a list
                objects = [objects]
            # Tidy the names and drop empty ones 
            objects = [str(o).strip() for o in objects if str(o).strip()]
            description = str(data.get("description") or "").strip()
            return objects, description

    # Fallback: no usable JSON, so treat the whole reply (minus code fences) as the description
    return [], cleaned.removeprefix("```json").removeprefix("```").removesuffix("```").strip()


def _sse_text(r: requests.Response) -> Iterator[str]:
    """The text pieces of a streamed (server-sent events) OpenAI-style chat reply."""
    try:
        for line in r.iter_lines(decode_unicode=True):
            if not line or not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                choices = json.loads(data).get("choices") or []
            except (ValueError, AttributeError):
                continue
            piece = (choices[0].get("delta") or {}).get("content") if choices else None
            if piece:
                yield piece
    except requests.RequestException as exc:
        raise QwenError(f"The answer was cut off: {exc}") from exc
    finally:
        r.close()


def _without_thinking(pieces: Iterator[str]) -> Iterator[str]:
    """Drop a leading <think>...</think> block (thinking mode) from a stream of text pieces."""
    head = ""
    pieces = iter(pieces)
    for piece in pieces:
        head += piece
        stripped = head.lstrip()
        if "<think>".startswith(stripped[:7]) and len(stripped) < 7:
            continue                              # too short to tell yet
        if stripped.startswith("<think>"):
            if "</think>" not in head:
                continue
            head = head.split("</think>", 1)[1]
        if head:
            yield head
        break
    else:
        if head and not head.lstrip().startswith("<think>"):
            yield head
        return
    yield from pieces


class ApiGateAuth:
    """Fetches a Bearer token from APIGate with Basic Auth and caches it.

    The token is reused until shortly before it expires. If the server says
    "expires_in", that is used (minus a safety margin); otherwise 50 minutes.
    Thread-safe: the analysis runs in a background thread.
    """

    DEFAULT_TTL_S = 50 * 60      # tokens are usually valid for 1 hour; refresh early
    MARGIN_S = 60                # refresh this long before the server's expiry

    def __init__(self, token_url: str, basic_auth: str,
                 session: requests.Session | None = None, timeout_s: float = 30) -> None:
        self.token_url = token_url
        self.basic_auth = basic_auth
        self.timeout_s = timeout_s
        self.session = session or requests.Session()
        self._token: str | None = None
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def get_token(self, force: bool = False) -> str:
        """Return a valid token, fetching a new one if missing, expired or force=True."""
        with self._lock:
            if not force and self._token and time.monotonic() < self._expires_at:
                return self._token
            try:
                r = self.session.post(
                    self.token_url,
                    data={"grant_type": "client_credentials"},
                    headers={"Authorization": f"Basic {self.basic_auth}"},
                    timeout=self.timeout_s,
                    verify=VERIFY_SSL,
                )
            except requests.RequestException as exc:
                raise QwenError(f"Token request to {self.token_url} failed: {exc}") from exc
            if r.status_code != 200:
                raise QwenError(f"Token server returned {r.status_code}: {r.text[:300]}")
            try:
                body = r.json()
                token = body["access_token"]
            except (ValueError, KeyError) as exc:
                raise QwenError(f"Unexpected token response: {r.text[:300]}") from exc
            expires_in = body.get("expires_in")
            ttl = (float(expires_in) - self.MARGIN_S
                   if isinstance(expires_in, (int, float)) and expires_in > self.MARGIN_S
                   else self.DEFAULT_TTL_S)
            self._token, self._expires_at = token, time.monotonic() + ttl
            return token


class QwenClient:
    """Talks to a Qwen vision model through an OpenAI-compatible chat-completions endpoint.
       Save the params in settings and open a connection to reuse for every request.
    """
    def __init__(
        self,
        endpoint: str,
        model: str,
        auth: ApiGateAuth | None = None,
        api_key: str | None = None,
        verify: bool = VERIFY_SSL, 
        max_side: int = 640,
        max_tokens: int = 800,
        temperature: float = 0.2,
        timeout_s: float = 120,
        extra_body: dict[str, Any] | None = None,
        system_prompt: str | None = None,
    ) -> None:
        self.endpoint = endpoint      # full URL, ending in /chat/completions
        self.model = model
        self.auth = auth
        self.api_key = api_key
        self.verify = verify 
        self.max_side = max_side
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.timeout_s = timeout_s
        self.extra_body = extra_body or {}
        self.system_prompt = system_prompt or SYSTEM_PROMPT
        # A Session keeps the connection open between requests, which is faster
        self.session = requests.Session()

    def check_server(self) -> str | None:
        """Return a warning message if the credentials don't work (fetches a token)."""
        if self.auth is None:
            return None
        try:
            self.auth.get_token()
        except QwenError as exc:
            return f"Could not get an APIGate token ({exc}). Check APIGATE_* in .env."
        return None

    def _post(self, payload: dict[str, Any], retry_on_401: bool = True, stream: bool = False) -> requests.Response:
        headers = {}
        if self.auth is not None:
            headers["Authorization"] = f"Bearer {self.auth.get_token()}"
        elif self.api_key:                                         
            headers["Authorization"] = f"Bearer {self.api_key}"   
        r = self.session.post(self.endpoint, json=payload, headers=headers,
                              timeout=self.timeout_s, verify=self.verify, stream=stream)
        if r.status_code == 401 and retry_on_401 and self.auth is not None:
            # Token was revoked or expired early: get a fresh one and try once more
            if stream:
                r.close()                     # free the streamed connection before retrying
            self.auth.get_token(force=True)
            return self._post(payload, retry_on_401=False, stream=stream)
        return r

    def _complete(self, payload: dict[str, Any]) -> tuple[str, float]:
        """Send one chat request. Returns (answer text, seconds taken)."""
        started = time.monotonic()
        try:
            r = self._post(payload)
        except requests.RequestException as exc:  # no connection, timeout, etc.
            raise QwenError(f"Request to {self.endpoint} failed: {exc}") from exc
        latency = time.monotonic() - started
        if r.status_code != 200:                  # 401 wrong key, 400 bad option
            raise QwenError(f"Server returned {r.status_code}: {r.text[:300]}")
        try:
            # OpenAI format: the answer is in choices[0].message.content
            text = r.json()["choices"][0]["message"].get("content") or ""
        except (ValueError, KeyError, IndexError) as exc:
            raise QwenError(f"Unexpected response: {r.text[:300]}") from exc
        return text, latency

    def _answer_payload(
        self,
        question: str,
        frames: Sequence[np.ndarray],
        history: Sequence[tuple[str, str]],
        scene: str | None,
        language: str,
        system_prompt: str | None,
        max_tokens: int | None,
        scene_age_s: float | None,
        intro: str | None = None,
        max_side: int | None = None,
    ) -> dict[str, Any]:
        """The chat request for a spoken question (shared by answer() and answer_stream()).

        intro     replaces the default sentence that introduces the frames (e.g. which frame is
                  from the moment the question was asked)
        max_side  frame size for this question (smaller = Qwen starts answering sooner)
        """
        system = (system_prompt or CHAT_SYSTEM_PROMPT) + " " + LANGUAGE_HINTS.get(language, LANGUAGE_HINTS["auto"])
        messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        for past_question, past_answer in history:
            messages += [{"role": "user", "content": past_question},
                         {"role": "assistant", "content": past_answer}]

        if not frames:
            intro = "No camera image is available right now."
        elif not intro:
            intro = ("Here is the current view from the camera." if len(frames) == 1 else
                     f"Here are the {len(frames)} most recent camera frames, oldest first.")
        if scene:
            if scene_age_s is not None:
                # The description can be several seconds older than the frames: say so, so the
                # answer follows the pictures (what is on screen now), not the older text.
                intro += (f" An automatic description written about {scene_age_s:.0f} seconds ago: {scene!r}."
                          " The images are newer: if they differ, trust the images.")
            else:
                intro += f" Automatic description of the video so far: {scene!r}."
        content: list[dict[str, Any]] = [{"type": "text", "text": intro}]
        for frame in frames:
            content.append({"type": "image_url", "image_url": {"url": encode_frame(frame, max_side or self.max_side)}})
        content.append({"type": "text", "text": f"Question: {question}"})
        messages.append({"role": "user", "content": content})

        return {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.max_tokens,
            "temperature": self.temperature,
            **self.extra_body,
        }

    def answer(
        self,
        question: str,
        frames: Sequence[np.ndarray],
        history: Sequence[tuple[str, str]] = (),
        scene: str | None = None,
        language: str = "auto",
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        scene_age_s: float | None = None,
        intro: str | None = None,
        max_side: int | None = None,
    ) -> tuple[str, float]:
        """Answer a (spoken) question about what the camera sees. Returns (text, seconds).

        frames       the most recent camera frames, oldest first (may be empty)
        history      earlier (question, answer) pairs of this conversation, oldest first
        scene        the latest automatic description of the video, as extra context
        scene_age_s  how old that description is (the prompt then says to trust the newer images)
        """
        payload = self._answer_payload(question, frames, history, scene, language, system_prompt,
                                       max_tokens, scene_age_s, intro, max_side)
        text, latency = self._complete(payload)
        if "</think>" in text:                    # thinking mode: keep only what follows it
            text = text.rsplit("</think>", 1)[1]
        text = text.strip()
        if not text:
            raise QwenError("The model returned no answer (try a higher CHAT_MAX_TOKENS).")
        return text, latency

    def answer_stream(
        self,
        question: str,
        frames: Sequence[np.ndarray],
        history: Sequence[tuple[str, str]] = (),
        scene: str | None = None,
        language: str = "auto",
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        scene_age_s: float | None = None,
        intro: str | None = None,
        max_side: int | None = None,
    ) -> Iterator[str]:
        """Like answer(), but yields the answer in pieces while the model writes it.

        The request is sent immediately, so a failed request raises here, before the first piece.
        The first sentence can then be spoken while the rest is still being written.
        """
        payload = {**self._answer_payload(question, frames, history, scene, language, system_prompt,
                                          max_tokens, scene_age_s, intro, max_side), "stream": True}
        try:
            r = self._post(payload, stream=True)
        except requests.RequestException as exc:
            raise QwenError(f"Request to {self.endpoint} failed: {exc}") from exc
        if r.status_code != 200:
            text = r.text[:300]
            r.close()
            raise QwenError(f"Server returned {r.status_code}: {text}")
        return _without_thinking(_sse_text(r))

    def analyze(
        self,
        frames: Sequence[np.ndarray],
        span_s: float = 0.0,
        previous: str | None = None,
        detector_labels: Sequence[str] | None = None,
    ) -> Analysis:
        """Send frames to the model and get back the objects and a description.

        """
        if not frames:
            raise ValueError("No frames to analyse")

        # --- 1. Write the text that goes before the pictures ---
        if len(frames) == 1:
            intro = "Here is the current frame from a live camera."
        else:
            intro = (
                f"Here are {len(frames)} frames from a live camera covering the "
                f"last {span_s:.1f} seconds, oldest first."
            )
        if previous:
            # Gives the model memory of the last answer so it can describe changes
            intro += f" Your previous description was: {previous!r}. Mention what has changed, if anything."
        if detector_labels:
            # YOLO's guesses help, but the model should trust its own eyes
            intro += (
                " An object detector also reported: "
                f"{', '.join(detector_labels)}. Use this as a hint, but trust what you see."
            )
        
        # --- 2. Build the message: intro text, then each picture, then the JSON format rule ---
        content: list[dict[str, Any]] = [{"type": "text", "text": intro}]
        for frame in frames:
            content.append(
                {"type": "image_url", "image_url": {"url": encode_frame(frame, self.max_side)}}
            )
        content.append({"type": "text", "text": RESPONSE_FORMAT})

        # --- 3. The full request, in the OpenAI chat format ---
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": self.system_prompt},  # the instructions
                {"role": "user", "content": content},          # the text + pictures
            ],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            **self.extra_body,
        }

        # --- 4. Send it, time it, and take the answer text out of the reply ---
        text, latency = self._complete(payload)

        # --- 5. Turn the answer text into objects + description ---
        objects, description = parse_response(text)
        if not description and not objects:
             # Usually happens when thinking mode used up all the tokens before answering
            description = (
                "(model returned no answer - try a higher --max-tokens or turn off thinking)"
            )
        return Analysis(objects=objects, description=description, latency_s=latency, raw=text)
