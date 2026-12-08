"""Build the image table of the knowledge base: CSV + photos -> SQLite (.db) with base64 and descriptions.

    python build_kb.py                     knowledge/cpe_kb.csv -> knowledge/cpe_kb.db
    python build_kb.py my_table.csv        another table in the knowledge folder (or a full path)
    python build_kb.py --refresh           write every image description again
    python build_kb.py --no-describe       build without calling the model (descriptions stay as they are)

The CSV you edit has these columns (see knowledge/example_cpe_kb.csv):
    category    status | condition | installation
    label       good | bad | info
    keywords    words people would say, English and Malay, comma separated
    answer      the checked answer the bot should give
    image       photo file, relative to the CSV (e.g. images/cpe_messy_cables.jpg); may be empty
    image_desc  what the photo shows. Empty = written by the vision model (IMAGE_DESC_PROMPT below)
                and saved back into the CSV, so you can check and correct it, then build again.

Photos are shrunk to IMAGE_SIDE pixels and stored inside the .db as base64 JPEG. The .db and the
photos stay on this computer (git-ignored). Each photo without a description is sent once to the
model through APIGate to write one; nothing goes anywhere else.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

from config import resolve_knowledge_dir
from knowledge import KB_COLUMNS, read_kb_csv, write_kb_db
from qwen_client import QwenError, encode_frame

IMAGE_SIDE = 768        # pixels on the longest side, for the stored photo and for describing it

# System prompt for writing the description of each reference photo. The text it produces is what
# the keyword search (BM25) finds, so it names lights, colours and faults with plain, common words.
IMAGE_DESC_PROMPT = (
    "You describe reference photos of customer premises equipment (CPE: ONT, router, modem, mesh "
    "unit, set-top box) and its wiring, for a knowledge base that field technicians search by keyword. "
    "Write plain text, no markdown, 3 to 5 short sentences, then one line starting with 'Keywords:'. "
    "Describe only what is visible: "
    "1. STATUS: the device type, the brand and model only if readable, and each indicator light by its "
    "printed label (for example POWER, PON, LOS, LAN, WLAN, INTERNET) with its colour and whether it is "
    "on, off or blinking. "
    "2. CONDITION: good or bad, with the evidence, such as cracks, burn or scorch marks, dust, water "
    "stains, a missing cover, bent or loose ports, damaged connectors. "
    "3. INSTALLATION: tidy or messy, with the evidence, such as how the device is mounted or placed, "
    "ventilation, cable routing, tangled or loose hanging cables, sharp bends in the fibre cable, "
    "cable ties, labels, the power adapter and the wall socket. "
    "End the sentences with 'Overall:' and the verdicts that apply, for example 'good condition, messy "
    "installation'. Leave out what cannot be seen and never guess a model number. "
    "The Keywords line lists 5 to 12 search words in English and Malay, for example: LOS merah, "
    "kabel bersepah, pemasangan kemas."
)


def read_image(path: str) -> np.ndarray | None:
    """cv2.imread that also works with non-English characters in Windows paths."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


MAX_KEYWORDS = 15
MAX_DESC_CHARS = 900


def clean_description(text: str) -> str:
    """Tidy a model-written description: keywords without repeats (models sometimes loop), capped length."""
    body, sep, keywords = text.partition("Keywords:")
    body = body.strip()
    if len(body) > MAX_DESC_CHARS:
        cut = body[:MAX_DESC_CHARS]
        body = cut[:cut.rfind(". ") + 1] or cut
    if not sep:
        return body
    seen, unique = set(), []
    for word in keywords.replace(";", ",").split(","):
        word = word.strip().strip(".")
        if word and word.lower() not in seen:
            seen.add(word.lower())
            unique.append(word)
    return f"{body} Keywords: {', '.join(unique[:MAX_KEYWORDS])}" if unique else body


def instruction_for(row: dict) -> str:
    parts = []
    if row.get("category"):
        parts.append(f"Category: {row['category']}.")
    if row.get("label") in ("good", "bad"):
        topic = row.get("category") or "this photo"
        parts.append(f"The person who added this photo labelled it a {row['label'].upper()} example of "
                     f"{topic} only; judge the other aspects from what you see.")
    if row.get("keywords"):
        parts.append(f"Their keywords: {row['keywords']}.")
    parts.append("Describe the photo.")
    return " ".join(parts)


def save_descriptions(csv_path: str, rows: list[dict]) -> None:
    """Write image_desc back into the CSV, keeping every other column and the row order."""
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        raw = list(reader)
    desc_col = next((n for n in fieldnames if n.strip().lower() == "image_desc"), None)
    if desc_col is None:
        desc_col = "image_desc"
        fieldnames.append(desc_col)
    built = iter(rows)
    for row in raw:                      # read_kb_csv skips rows with no keywords, answer or image
        lower = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items()}
        if lower.get("keywords") or lower.get("answer") or lower.get("image"):
            row[desc_col] = next(built)["image_desc"]
    tmp = csv_path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(raw)
    os.replace(tmp, csv_path)


def build(csv_path: str, describe=None, refresh: bool = False) -> tuple[str, int, int]:
    """Build <csv>.db. describe(image, row) -> text writes missing descriptions (None = never).
    Returns (db path, rows, photos)."""
    rows = read_kb_csv(csv_path)
    if not rows:
        sys.exit(f"No rows in {csv_path}. Columns: {', '.join(KB_COLUMNS)}")
    folder = os.path.dirname(os.path.abspath(csv_path))
    photos = written = 0
    for n, row in enumerate(rows, start=2):
        row["image_b64"] = None
        if not row["image"]:
            continue
        image = read_image(os.path.join(folder, row["image"]))
        if image is None:
            print(f"  row {n}: photo {row['image']!r} not found or not readable, the row is kept without it.",
                  file=sys.stderr)
            continue
        row["image_b64"] = encode_frame(image, IMAGE_SIDE).split(",", 1)[1]
        photos += 1
        if describe and (refresh or not row["image_desc"]):
            try:
                row["image_desc"] = clean_description(describe(image, row))
                written += 1
                print(f"  row {n} ({row['image']}): {row['image_desc']}")
            except QwenError as exc:
                print(f"  row {n}: could not describe {row['image']}: {exc}", file=sys.stderr)
    db_path = os.path.splitext(csv_path)[0] + ".db"
    write_kb_db(db_path, rows)
    if written:
        save_descriptions(csv_path, rows)
        print(f"Wrote {written} descriptions into {csv_path}: check them, correct any mistakes, "
              "and run build_kb.py again.")
    return db_path, len(rows), photos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="?", default="cpe_kb.csv", help="table to build (default cpe_kb.csv)")
    parser.add_argument("--refresh", action="store_true", help="describe every photo again")
    parser.add_argument("--no-describe", action="store_true", help="do not call the model")
    opts = parser.parse_args()

    from live_camera import load_env_files, make_client
    from config import parse_args
    load_env_files()

    csv_path = opts.csv
    if not os.path.isfile(csv_path):
        try:
            settings = parse_args()
            folder = resolve_knowledge_dir(settings.knowledge_dir) or "knowledge"
        except SystemExit:
            folder = resolve_knowledge_dir("knowledge")
        csv_path = os.path.join(folder, opts.csv)
    if not os.path.isfile(csv_path):
        sys.exit(f"{opts.csv} not found. Copy knowledge/example_cpe_kb.csv to knowledge/cpe_kb.csv to start.")

    describe = None
    if not opts.no_describe:
        client = make_client(parse_args())          # exits with a message if .env is incomplete
        client.max_side = IMAGE_SIDE

        def describe(image, row):
            return client.describe_image(image, IMAGE_DESC_PROMPT, instruction_for(row))

    db_path, n_rows, n_photos = build(csv_path, describe, opts.refresh)
    print(f"Built {db_path}: {n_rows} rows, {n_photos} photos. Restart live_camera.py to use it.")


if __name__ == "__main__":
    main()
