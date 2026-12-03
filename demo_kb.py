"""Demo of the image knowledge base with synthetic data: drawn CPE photos, a table, and test scenarios.

    python demo_kb.py                 create the demo data, build it, and run every scenario
    python demo_kb.py create          only create and build knowledge/_demo (photos, cpe_kb.csv, cpe_kb.db)
    python demo_kb.py run             only run the scenarios (after create)
    python demo_kb.py create --no-describe    build without asking the model to describe the photos

Everything goes into knowledge/_demo/ (git-ignored; the app skips it unless KNOWLEDGE_DIR points there):
    images/        reference photos for the knowledge base (good and bad examples)
    test_frames/   "camera" pictures for the scenarios: open them on a phone and hold it up to the
                   webcam to try the same questions in the live app
    cpe_kb.csv     the table (keywords, answer, photo, label); cpe_kb.db is built from it

To use the demo in the live app, set KNOWLEDGE_DIR = 'knowledge/_demo' in settings.py and run
live_camera.py. All answers and codes in the demo are made up (prefix DM-) and are not real procedures.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import cv2
import numpy as np

import build_kb
from config import HERE, parse_args
from knowledge import load_knowledge

DEMO_DIR = os.path.join(HERE, "knowledge", "_demo")
FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN, RED, AMBER, OFF = (0, 200, 0), (0, 0, 230), (0, 170, 255), None

# ------------------------------------------------------------------ drawing


def ont(lights: dict, shift: int = 0, wall=(200, 190, 180)) -> np.ndarray:
    """A white ONT box with labelled indicator lights. lights: {label: BGR colour or None (off)}."""
    img = np.full((480, 640, 3), wall, np.uint8)
    cv2.rectangle(img, (80 + shift, 120), (560 + shift, 330), (245, 245, 245), -1)
    cv2.rectangle(img, (80 + shift, 120), (560 + shift, 330), (120, 120, 120), 2)
    cv2.putText(img, "ONT  HG-DEMO", (105 + shift, 170), FONT, 0.9, (60, 60, 60), 2)
    for k, (label, colour) in enumerate(lights.items()):
        x = 130 + shift + k * 100
        cv2.circle(img, (x, 240), 16, colour or (90, 90, 90), -1)
        cv2.putText(img, label, (x - 35, 295), FONT, 0.65, (40, 40, 40), 2)
    return img


NORMAL = {"POWER": GREEN, "PON": GREEN, "LOS": OFF, "LAN": GREEN}
LOS_RED = {"POWER": GREEN, "PON": OFF, "LOS": RED, "LAN": OFF}
POWER_OFF = {"POWER": OFF, "PON": OFF, "LOS": OFF, "LAN": OFF}


def damaged(img: np.ndarray, seed: int) -> np.ndarray:
    """Cracks, a burn mark and dust on the ONT."""
    rng = np.random.default_rng(seed)
    cv2.ellipse(img, (450, 200), (55, 35), 20, 0, 360, (25, 30, 35), -1)        # scorch mark
    cv2.ellipse(img, (450, 200), (75, 50), 20, 0, 360, (70, 80, 90), 6)
    for _ in range(3):                                                         # cracks
        pts = np.cumsum(rng.integers(-25, 26, (6, 2)), axis=0) + [300, 150]
        cv2.polylines(img, [pts.astype(np.int32)], False, (20, 20, 20), 3)
    for x, y in rng.integers([90, 125], [550, 325], (250, 2)):                 # dust
        cv2.circle(img, (int(x), int(y)), 2, (150, 160, 165), -1)
    return img


def cables(img: np.ndarray, tidy: bool, seed: int) -> np.ndarray:
    """Five cables under the ONT: straight and tied, or tangled and hanging."""
    rng = np.random.default_rng(seed)
    colours = [(30, 30, 30), (0, 200, 255), (255, 120, 0), (0, 0, 200), (40, 160, 40)]
    for k, colour in enumerate(colours):
        if tidy:
            x = 200 + k * 50
            cv2.line(img, (x, 330), (x, 475), colour, 7)
        else:
            pts = np.column_stack([rng.integers(10, 630, 10), rng.integers(300, 478, 10)]).astype(np.int32)
            cv2.polylines(img, [pts], False, colour, 7)
    if tidy:
        cv2.rectangle(img, (185, 400), (420, 414), (255, 255, 255), -1)        # cable tie
        cv2.putText(img, "LABEL: FIBRE", (440, 420), FONT, 0.5, (30, 30, 30), 1)
    return img


def mug() -> np.ndarray:
    img = np.full((480, 640, 3), (180, 210, 230), np.uint8)
    cv2.rectangle(img, (230, 160), (400, 380), (30, 60, 140), -1)
    cv2.ellipse(img, (400, 270), (60, 70), 0, -90, 90, (30, 60, 140), 18)
    cv2.ellipse(img, (315, 160), (85, 22), 0, 0, 360, (20, 40, 80), -1)
    cv2.putText(img, "COFFEE", (250, 290), FONT, 1.0, (255, 255, 255), 2)
    return img


# ------------------------------------------------------------------ the demo table

# (category, label, keywords, answer, photo file, how to draw it)
TABLE = [
    ("status", "bad", "LOS red, LOS merah, lampu merah, red light, no internet, tiada internet, loss of signal",
     "DEMO: A red LOS light means no fibre signal reaches the ONT. Clean and reseat the fibre connector at "
     "the wall socket. If it stays red, report fault code DM-LOS-01.",
     "status_los_red.jpg", lambda: cables(ont(LOS_RED), True, 1)),
    ("status", "good", "lights normal, lampu normal, all green, PON green, internet ok",
     "DEMO: POWER, PON and LAN green with LOS off is normal. No action is needed.",
     "status_normal.jpg", lambda: cables(ont(NORMAL), True, 2)),
    ("status", "bad", "no lights, power off, tiada lampu, mati, dead, no power",
     "DEMO: No lights means no power. Check the adapter and the wall plug. If still off, report DM-PWR-03.",
     "status_power_off.jpg", lambda: cables(ont(POWER_OFF), True, 3)),
    ("condition", "good", "good condition, keadaan baik, clean, no damage, undamaged",
     "DEMO: The unit is clean and undamaged. It can stay in service.",
     "condition_good.jpg", lambda: cables(ont(NORMAL), True, 4)),
    ("condition", "bad", "bad condition, rosak, damaged, crack, retak, burn mark, terbakar, dusty, berhabuk",
     "DEMO: Cracks or burn marks mean the unit must be replaced for safety. Report DM-HW-02 and do not "
     "power it on again.",
     "condition_bad.jpg", lambda: cables(damaged(ont(NORMAL), 5), True, 5)),
    ("installation", "good", "tidy, kemas, neat cables, cable tie, labelled, pemasangan kemas, installation",
     "DEMO: Cables run straight down, are tied and labelled. This meets installation standard DS-7.",
     "install_tidy.jpg", lambda: cables(ont(NORMAL), True, 6)),
    ("installation", "bad", "messy, bersepah, tangled cables, kabel berselirat, hanging cables, untidy, "
     "installation",
     "DEMO: Tangled, hanging cables fail standard DS-7. Re-route them straight down, add cable ties and a "
     "label.",
     "install_messy.jpg", lambda: cables(ont(NORMAL), False, 7)),
]

# (name, camera picture, question, what a correct answer contains, expect reference photos?)
SCENARIOS = [
    ("1_status_los_red", lambda: cables(ont(LOS_RED, shift=15), True, 11),
     "Why is this light red and what should I do?", ["DM-LOS-01"], True),
    ("2_status_normal", lambda: cables(ont(NORMAL, shift=-10), True, 12),
     "Are the lights normal?", ["normal"], True),
    ("3_condition_bad", lambda: cables(damaged(ont(NORMAL, shift=10), 13), True, 13),
     "Is this unit in good condition?", ["DM-HW-02", "replace", "power it on", "powered on"], True),
    ("4_install_messy", lambda: cables(ont(NORMAL, shift=5), False, 14),
     "Is this installation tidy?", ["not", "tangled", "messy"], True),
    ("5_install_tidy_malay", lambda: cables(ont(NORMAL, shift=-15), True, 15),
     "Pemasangan ni kemas tak?", ["kemas", "DS-7"], True),
    ("6_unrelated_camera", mug, "Is this installation tidy?", ["mug", "cup", "not"], True),
    ("7_unrelated_question", mug, "What colour is this cup?", ["brown", "blue", "dark"], False),
]


def create(describe: bool) -> None:
    img_dir = os.path.join(DEMO_DIR, "images")
    frame_dir = os.path.join(DEMO_DIR, "test_frames")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(frame_dir, exist_ok=True)

    csv_path = os.path.join(DEMO_DIR, "cpe_kb.csv")
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "label", "keywords", "answer", "image", "image_desc"])
        for category, label, keywords, answer, name, draw in TABLE:
            cv2.imwrite(os.path.join(img_dir, name), draw())
            writer.writerow([category, label, keywords, answer, f"images/{name}", ""])
    for name, draw, *_ in SCENARIOS:
        cv2.imwrite(os.path.join(frame_dir, f"{name}.jpg"), draw())
    print(f"Created {len(TABLE)} reference photos in {img_dir}\n"
          f"Created {len(SCENARIOS)} test pictures in {frame_dir}")

    describer = None
    if describe:
        from live_camera import make_client
        client = make_client(parse_args())
        client.max_side = build_kb.IMAGE_SIDE

        def describer(image, row):
            return client.describe_image(image, build_kb.IMAGE_DESC_PROMPT, build_kb.instruction_for(row))
    db_path, rows, photos = build_kb.build(csv_path, describer)
    print(f"Built {db_path}: {rows} rows, {photos} photos.")


def run() -> int:
    from live_camera import make_client
    kb = load_knowledge(DEMO_DIR)
    if kb is None:
        sys.exit("No demo data. Run: python demo_kb.py create")
    args = parse_args()
    client = make_client(args)
    print(kb.summary())
    passed = 0
    for name, _, question, expect, expect_photos in SCENARIOS:
        frame = cv2.imread(os.path.join(DEMO_DIR, "test_frames", f"{name}.jpg"))
        sel = kb.select(question, None, args.knowledge_max_chars, args.knowledge_top_k, args.knowledge_max_images)
        text, secs = client.answer(question, [frame], language=args.language, knowledge=sel.text or None,
                                   reference_images=sel.images, max_tokens=args.chat_max_tokens)
        ok = any(word.lower() in text.lower() for word in expect) and bool(sel.images) == expect_photos
        passed += ok
        photos = "; ".join(caption.split(".")[0] for caption, _ in sel.images) or "none"
        print(f"\n[{'PASS' if ok else 'CHECK'}] {name}   (test picture: test_frames/{name}.jpg)\n"
              f"  Q: {question}\n  photos sent: {photos}\n  kb_images: {sel.image_refs}\n"
              f"  A ({secs:.1f}s): {text}\n  expected: one of {expect}, photos {'yes' if expect_photos else 'no'}")
    print(f"\n{passed}/{len(SCENARIOS)} scenarios as expected.")
    return 0 if passed == len(SCENARIOS) else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Image knowledge base demo with synthetic data.")
    parser.add_argument("step", nargs="?", choices=("all", "create", "run"), default="all")
    parser.add_argument("--no-describe", action="store_true", help="do not ask the model to describe photos")
    opts = parser.parse_args()
    from live_camera import load_env_files
    load_env_files()
    if opts.step in ("all", "create"):
        create(describe=not opts.no_describe)
    if opts.step in ("all", "run"):
        sys.exit(run())


if __name__ == "__main__":
    main()
