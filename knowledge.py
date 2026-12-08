"""Knowledge base for spoken questions: your manuals, SOPs, FAQ and reference photos, searched offline.

Files in the knowledge/ folder:
    .md / .txt   split at headings (#) and blank lines into chunks of about 800 characters
    .csv         FAQ with "question" and "answer" columns, one chunk per row
    .db          image table built by build_kb.py from a CSV with keywords, answer and image columns:
                 each row holds the keywords, the answer, the image (base64) and a description of it
    .pdf         only if the pypdf package is installed (converting to .md gives better results)
README.md and files starting with "example" or "_" are skipped.

Search is BM25 keyword scoring in pure Python (no downloads, no extra server) over the text, the
keywords (counted twice) and the image descriptions. If everything fits in the budget
(KNOWLEDGE_MAX_CHARS) all text is sent with every question; otherwise the best-matching chunks.
The best-matching photos are sent as well, paired good + bad when the rows are labelled that way,
so the model can compare the live camera with both.
"""

from __future__ import annotations

import csv
import math
import os
import re
import sqlite3
import sys
from collections import Counter
from dataclasses import dataclass, field

CHUNK_CHARS = 800
TEXT_EXTENSIONS = (".md", ".txt")
SCENE_WEIGHT = 0.5          # words from the camera description count half as much as the question

# Image table: columns of the CSV you edit (build_kb.py turns it into a .db with the images inside)
KB_COLUMNS = ("category", "label", "keywords", "answer", "image", "image_desc")
LABELS = ("good", "bad", "info")
CATEGORY_NAMES = {
    "status": "CPE status",
    "condition": "CPE condition",
    "installation": "CPE and wiring installation",
}
DB_SCHEMA = """
CREATE TABLE kb (
    id         INTEGER PRIMARY KEY,
    category   TEXT NOT NULL DEFAULT '',
    label      TEXT NOT NULL DEFAULT '',
    keywords   TEXT NOT NULL DEFAULT '',
    answer     TEXT NOT NULL DEFAULT '',
    image_name TEXT NOT NULL DEFAULT '',
    image_b64  TEXT,                       -- JPEG as base64, NULL when the row has no photo
    image_desc TEXT NOT NULL DEFAULT ''
)"""

# Common English and Malay words that say nothing about the topic
STOPWORDS = set("""
a an and are as at be but by can do does for from has have how i if in is it its me my of on or
please so that the this these those to was what when where which who why will with you your
there their they them then than also any some just not no yes
ini itu dan atau yang di ke dari untuk dengan apa apakah bagaimana kenapa mengapa macam mana
saya awak anda kita kami ada tak tidak ya boleh nak hendak pada dalam juga lagi sudah dah
""".split())

_HEADING = re.compile(r"^\s{0,3}(#{1,6})\s+(.*\S)\s*$")
_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase words, without stopwords and single letters (single digits are kept)."""
    return [t for t in _TOKEN.findall(text.lower()) if (t not in STOPWORDS and len(t) > 1) or t.isdigit()]


@dataclass
class Chunk:
    source: str          # "file.md > Heading", "faq.csv row 3" or "cpe_kb.db row 3"
    text: str
    keywords: str = ""   # counted twice by the search
    image: str | None = None     # data URL (base64 JPEG) of a reference photo
    caption: str = ""    # what the photo shows
    label: str = ""      # good / bad / info
    category: str = ""   # status / condition / installation
    gate: str | None = None    # text a question must share words with before the photo is sent
    tokens: Counter = field(default_factory=Counter, repr=False)
    gate_tokens: set = field(default_factory=set, repr=False)


@dataclass
class Selection:
    """What goes with one question. refs/image_refs are safe to log: "file#n" only, no content."""
    text: str = ""
    refs: list[str] = field(default_factory=list)
    images: list[tuple[str, str]] = field(default_factory=list)    # (caption for the model, data URL)
    image_refs: list[str] = field(default_factory=list)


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


def _read_csv(path: str) -> list[dict[str, str]]:
    """Rows with lowercase, trimmed column names and values."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [{(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
                for row in csv.DictReader(f)]


def is_kb_table(path: str) -> bool:
    """A CSV for the image table (has keywords or image columns) rather than a plain FAQ."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        header = {h.strip().lower() for h in next(csv.reader(f), [])}
    return bool(header & {"keywords", "image"})


def read_kb_csv(path: str) -> list[dict[str, str]]:
    """Rows of an image-table CSV with every column of KB_COLUMNS present (blank if missing)."""
    rows = []
    for row in _read_csv(path):
        row = {col: row.get(col, "") for col in KB_COLUMNS}
        row["label"] = row["label"].lower()
        row["category"] = row["category"].lower()
        if row["keywords"] or row["answer"] or row["image"]:
            rows.append(row)
    return rows


def kb_row_text(row: dict) -> str:
    """The text the model reads (and the search scores) for one image-table row."""
    head = CATEGORY_NAMES.get(row.get("category", ""), row.get("category", "")) or "Reference"
    label = row.get("label", "")
    if label in ("good", "bad"):
        head += f", {label.upper()} example"
    lines = [head]
    if row.get("keywords"):
        lines.append(f"Keywords: {row['keywords']}")
    if row.get("answer"):
        lines.append(f"Answer: {row['answer']}")
    if row.get("image_desc"):
        lines.append(f"Photo shows: {row['image_desc']}")
    return "\n".join(lines)


def _kb_chunk(row: dict, source: str, image_b64: str | None) -> Chunk:
    # The photo description is written by the model, so it helps ranking but does not decide alone
    # whether a photo is sent: the question must share a word with the keywords or answer you wrote.
    category = row.get("category", "")
    gate = " ".join((row.get("keywords", ""), row.get("answer", ""), category, CATEGORY_NAMES.get(category, "")))
    return Chunk(source, kb_row_text(row), keywords=row.get("keywords", ""),
                 image=f"data:image/jpeg;base64,{image_b64}" if image_b64 else None,
                 caption=row.get("image_desc", ""), label=row.get("label", ""),
                 category=category, gate=gate)


def chunk_csv(path: str, name: str) -> list[Chunk]:
    """One chunk per row. Uses question/answer columns when present, otherwise every column."""
    chunks = []
    for i, lower in enumerate(_read_csv(path), start=2):           # row 1 is the header
        if lower.get("question") or lower.get("answer"):
            text = f"Q: {lower.get('question', '')}\nA: {lower.get('answer', '')}"
        else:
            text = "\n".join(f"{k}: {v}" for k, v in lower.items() if k and v)
        if text.strip():
            chunks.append(Chunk(f"{name} row {i}", text))
    return chunks


def chunk_kb_csv(path: str, name: str) -> list[Chunk]:
    """Image-table CSV that has not been built into a .db yet: text only, no photos."""
    return [_kb_chunk(row, f"{name} row {i}", None) for i, row in enumerate(read_kb_csv(path), start=2)]


def chunk_db(path: str, name: str) -> list[Chunk]:
    """Rows of an image table built by build_kb.py."""
    with sqlite3.connect(f"file:{path}?mode=ro", uri=True) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute("SELECT * FROM kb ORDER BY id").fetchall()
    return [_kb_chunk(dict(r), f"{name} row {r['id']}", r["image_b64"]) for r in rows]


def write_kb_db(path: str, rows: list[dict]) -> None:
    """Write the image table (replacing the file only when complete). rows: KB_COLUMNS + image_b64."""
    tmp = path + ".tmp"
    if os.path.exists(tmp):
        os.remove(tmp)
    conn = sqlite3.connect(tmp)
    try:
        conn.execute(DB_SCHEMA)
        conn.executemany(
            "INSERT INTO kb (category, label, keywords, answer, image_name, image_b64, image_desc) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(r.get("category", ""), r.get("label", ""), r.get("keywords", ""), r.get("answer", ""),
              r.get("image", ""), r.get("image_b64"), r.get("image_desc", "")) for r in rows])
        conn.commit()
    finally:
        conn.close()
    os.replace(tmp, path)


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
        # Logged reference for each piece: file name + number only. Headings, answers and photos can
        # hold personal data, so they are sent to the model but never written to the logs.
        self.refs: list[str] = []
        per_file: Counter = Counter()
        for c in chunks:
            c.tokens = Counter(tokenize(c.text)) + Counter(tokenize(c.keywords))   # keywords count twice
            c.gate_tokens = set(tokenize(c.gate)) if c.gate is not None else set(c.tokens)
            name = self._file_of(c)
            per_file[name] += 1
            self.refs.append(f"{name}#{per_file[name]}")
        self.total_chars = sum(len(self._format(c)) for c in chunks)
        self.image_count = sum(1 for c in chunks if c.image)
        lengths = [sum(c.tokens.values()) for c in chunks]
        self.avg_len = (sum(lengths) / len(lengths)) if lengths else 0.0
        df = Counter(t for c in chunks for t in c.tokens)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def __len__(self) -> int:
        return len(self.chunks)

    def summary(self) -> str:
        return (f"Knowledge: {len(self.files)} files, {len(self.chunks)} chunks, "
                f"{self.image_count} photos, {self.total_chars} characters.")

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

    def _query(self, question: str, scene: str | None) -> dict[str, float]:
        query: dict[str, float] = {}
        for term in tokenize(scene or ""):
            query[term] = SCENE_WEIGHT
        for term in tokenize(question):
            query[term] = 1.0
        return query

    def _pick_images(self, scores: list[float], query: dict[str, float], max_images: int) -> list[int]:
        """Best-matching photo; if it is a good or bad example, the best example of the other kind
        in the same category too, so the model can compare the camera with both. A photo is only a
        candidate when the question shares a word with the row's own keywords or answer."""
        terms = set(query)
        candidates = sorted((i for i, c in enumerate(self.chunks)
                             if c.image and scores[i] > 0 and terms & c.gate_tokens),
                            key=lambda i: -scores[i])
        if not candidates or max_images <= 0:
            return []
        picked = [candidates[0]]
        top = self.chunks[candidates[0]]
        if top.label in ("good", "bad") and max_images > 1:
            other = "bad" if top.label == "good" else "good"
            pairs = [i for i, c in enumerate(self.chunks)
                     if c.image and c.label == other and c.category == top.category]
            if pairs:
                picked.append(max(pairs, key=lambda i: scores[i]))
        for i in candidates[1:]:
            if len(picked) >= max_images:
                break
            if i not in picked:
                picked.append(i)
        return picked

    def select(self, question: str, scene: str | None = None, max_chars: int = 12000,
               top_k: int = 5, max_images: int = 2) -> Selection:
        """Notes and reference photos to send with a question."""
        if not self.chunks:
            return Selection()
        query = self._query(question, scene)
        scores = [self._score(c, query) for c in self.chunks]
        image_ids = self._pick_images(scores, query, max_images)
        photo_no = {i: n for n, i in enumerate(image_ids, start=1)}

        if self.total_chars <= max_chars:                  # small: all text, in file order
            text_ids, refs = list(range(len(self.chunks))), list(self.files)
        else:
            ranked = sorted((i for i in range(len(self.chunks)) if scores[i] > 0), key=lambda i: -scores[i])
            text_ids, used = [], 0
            for i in ranked:
                size = len(self._format(self.chunks[i])) + 2
                if used + size > max_chars:
                    continue
                text_ids.append(i)
                used += size
                if len(text_ids) >= top_k:
                    break
            text_ids.sort()                                # keep document order for readability
            refs = [self.refs[i] for i in text_ids]

        def fmt(i: int) -> str:
            note = self._format(self.chunks[i])
            return note.replace("]\n", f"] (reference photo R{photo_no[i]})\n", 1) if i in photo_no else note

        images = []
        for i in image_ids:
            c = self.chunks[i]
            kind = f"{c.label.upper()} example" if c.label in ("good", "bad") else "Reference"
            topic = CATEGORY_NAMES.get(c.category, c.category)
            caption = f"R{photo_no[i]}: {kind}" + (f" of {topic}" if topic else "") + (f". {c.caption}" if c.caption else "")
            images.append((caption, c.image))
        return Selection("\n\n".join(fmt(i) for i in text_ids), refs, images, [self.refs[i] for i in image_ids])

    def context_for(self, question: str, scene: str | None = None, max_chars: int = 12000,
                    top_k: int = 5) -> tuple[str, list[str]]:
        """Notes only (no photos), and references safe to log ("file#n", no content)."""
        sel = self.select(question, scene, max_chars, top_k, max_images=0)
        return sel.text, sel.refs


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
                elif ext == ".csv" and is_kb_table(path):
                    if os.path.exists(os.path.splitext(path)[0] + ".db"):
                        continue                           # the built .db is used instead (with photos)
                    print(f"Knowledge: {label} is read without photos. Run: python build_kb.py {label}",
                          file=sys.stderr, flush=True)
                    new = chunk_kb_csv(path, label)
                elif ext == ".csv":
                    new = chunk_csv(path, label)
                elif ext == ".db":
                    new = chunk_db(path, label)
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
