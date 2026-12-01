"""Knowledge base for spoken questions: your manuals, SOPs and FAQ, searched offline.

Files in the knowledge/ folder:
    .md / .txt   split at headings (#) and blank lines into chunks of about 800 characters
    .csv         FAQ with "question" and "answer" columns, one chunk per row
    .pdf         only if the pypdf package is installed (converting to .md gives better results)
README.md and files starting with "example" or "_" are skipped.

If everything fits in the budget (KNOWLEDGE_MAX_CHARS) all of it is sent with every question.
Otherwise the chunks that best match the question (and the latest camera description) are picked
with BM25 keyword scoring: pure Python, no downloads, no extra server.
"""

from __future__ import annotations

import csv
import math
import os
import re
import sys
from collections import Counter
from dataclasses import dataclass, field

CHUNK_CHARS = 800
TEXT_EXTENSIONS = (".md", ".txt")
SCENE_WEIGHT = 0.5          # words from the camera description count half as much as the question

# Common English and Malay words that say nothing about the topic
STOPWORDS = set("""
a an and are as at be but by can do does for from has have how i if in is it its me my of on or
please so that the this these those to was what when where which who why will with you your
there their they them then than also any some just not no yes
ini itu dan atau yang di ke dari untuk dengan apa apakah bagaimana kenapa mengapa macam mana
saya awak anda kita kami ada tak tidak ya boleh nak hendak pada dalam juga lagi sudah dah ke
""".split())

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*\S)\s*$")
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words, without stopwords and single letters (single digits are kept)."""
    return [t for t in _TOKEN.findall(text.lower()) if (t not in STOPWORDS and len(t) > 1) or t.isdigit()]


@dataclass
class Chunk:
    source: str          # "file.md > Heading" or "faq.csv row 3"
    text: str
    tokens: Counter = field(default_factory=Counter, repr=False)


# ------------------------------------------------------------------ reading files

def _pack(paragraphs: list[str], limit: int = CHUNK_CHARS) -> list[str]:
    """Join paragraphs into pieces of at most about `limit` characters."""
    pieces, current = [], ""
    for para in paragraphs:
        if current and len(current) + len(para) + 2 > limit:
            pieces.append(current)
            current = para
        else:
            current = f"{current}\n\n{para}" if current else para
    if current:
        pieces.append(current)
    return pieces


def chunk_text(text: str, name: str) -> list[Chunk]:
    """Split markdown or plain text at headings, then at blank lines."""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        m = _HEADING.match(line)
        if m:
            sections.append((m.group(2), []))
        else:
            sections[-1][1].append(line)

    chunks = []
    for heading, lines in sections:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", "\n".join(lines)) if p.strip()]
        if not paragraphs:
            continue
        source = f"{name} > {heading}" if heading else name
        for piece in _pack(paragraphs):
            chunks.append(Chunk(source, f"{heading}\n{piece}" if heading else piece))
    return chunks


def chunk_csv(path: str, name: str) -> list[Chunk]:
    """One chunk per row. Uses question/answer columns when present, otherwise every column."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    chunks = []
    for i, row in enumerate(rows, start=2):           # row 1 is the header
        lower = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        if lower.get("question") or lower.get("answer"):
            text = f"Q: {lower.get('question', '')}\nA: {lower.get('answer', '')}"
        else:
            text = "\n".join(f"{k}: {v}" for k, v in lower.items() if k and v)
        if text.strip():
            chunks.append(Chunk(f"{name} row {i}", text))
    return chunks


def chunk_pdf(path: str, name: str) -> list[Chunk]:
    try:
        from pypdf import PdfReader
    except ImportError:
        print(f"Knowledge: skipped {name} (pip install pypdf to read PDFs, or convert it to .md).",
              file=sys.stderr, flush=True)
        return []
    chunks = []
    for number, page in enumerate(PdfReader(path).pages, start=1):
        chunks += chunk_text(page.extract_text() or "", f"{name} p.{number}")
    return chunks


def _skipped(name: str) -> bool:
    lower = name.lower()
    return lower == "readme.md" or lower.startswith(("example", "_", "."))


# ------------------------------------------------------------------ the knowledge base

class KnowledgeBase:
    def __init__(self, chunks: list[Chunk], files: list[str] | None = None) -> None:
        self.chunks = chunks
        self.files = files or sorted({self._file_of(c) for c in chunks})
        # Logged reference for each piece: file name + number only. Headings and CSV text can hold
        # personal data, so they are sent to the model but never written to the logs.
        self.refs: list[str] = []
        per_file: Counter = Counter()
        for c in chunks:
            c.tokens = Counter(tokenize(c.text))
            name = self._file_of(c)
            per_file[name] += 1
            self.refs.append(f"{name}#{per_file[name]}")
        self.total_chars = sum(len(self._format(c)) for c in chunks)
        lengths = [sum(c.tokens.values()) for c in chunks]
        self.avg_len = (sum(lengths) / len(lengths)) if lengths else 0.0
        df = Counter(t for c in chunks for t in c.tokens)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def __len__(self) -> int:
        return len(self.chunks)

    def summary(self) -> str:
        return f"Knowledge: {len(self.files)} files, {len(self.chunks)} chunks, {self.total_chars} characters."

    @staticmethod
    def _file_of(chunk: Chunk) -> str:
        return chunk.source.split(" > ")[0].split(" row ")[0].split(" p.")[0]

    @staticmethod
    def _format(chunk: Chunk) -> str:
        return f"[{chunk.source}]\n{chunk.text}"

    def _score(self, chunk: Chunk, query: dict[str, float], k1: float = 1.5, b: float = 0.75) -> float:
        length = sum(chunk.tokens.values())
        score = 0.0
        for term, weight in query.items():
            tf = chunk.tokens.get(term, 0)
            if tf:
                norm = tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / (self.avg_len or 1)))
                score += weight * self.idf.get(term, 0.0) * norm
        return score

    def context_for(self, question: str, scene: str | None = None, max_chars: int = 12000,
                    top_k: int = 5) -> tuple[str, list[str]]:
        """Notes to send with a question, and references safe to log ("file#n", no content).
        ("", []) if nothing matches."""
        if not self.chunks:
            return "", []
        if self.total_chars <= max_chars:                  # small: everything, in file order
            return "\n\n".join(self._format(c) for c in self.chunks), list(self.files)

        query: dict[str, float] = {}
        for term in tokenize(scene or ""):
            query[term] = SCENE_WEIGHT
        for term in tokenize(question):
            query[term] = 1.0
        scored = [(self._score(c, query), i) for i, c in enumerate(self.chunks)]
        ranked = sorted((s, i) for s, i in scored if s > 0)[::-1]

        picked, used = [], 0
        for _, i in ranked:
            size = len(self._format(self.chunks[i])) + 2
            if used + size > max_chars:
                continue
            picked.append(i)
            used += size
            if len(picked) >= top_k:
                break
        picked.sort()                                      # keep document order for readability
        return ("\n\n".join(self._format(self.chunks[i]) for i in picked),
                [self.refs[i] for i in picked])


def load_knowledge(folder: str | None) -> KnowledgeBase | None:
    """Read every supported file in folder (and its subfolders). None if the folder is missing or empty."""
    if not folder or not os.path.isdir(folder):
        return None
    chunks: list[Chunk] = []
    files: list[str] = []
    for root, dirs, names in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith((".", "_")))
        for name in sorted(names):
            if _skipped(name):
                continue
            path = os.path.join(root, name)
            label = os.path.relpath(path, folder).replace(os.sep, "/")
            ext = os.path.splitext(name)[1].lower()
            try:
                if ext in TEXT_EXTENSIONS:
                    with open(path, encoding="utf-8-sig", errors="replace") as f:
                        new = chunk_text(f.read(), label)
                elif ext == ".csv":
                    new = chunk_csv(path, label)
                elif ext == ".pdf":
                    new = chunk_pdf(path, label)
                else:
                    continue
            except Exception as exc:                       # one bad file must not stop the app
                print(f"Knowledge: could not read {label}: {exc}", file=sys.stderr, flush=True)
                continue
            if new:
                chunks += new
                files.append(label)
    return KnowledgeBase(chunks, files) if chunks else None
