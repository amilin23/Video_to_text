"""Image table: CSV + photos -> SQLite, BM25 over keywords/answer/description, reference photos to Qwen."""

import csv
import sqlite3

import cv2
import numpy as np
import pytest

import build_kb
from knowledge import KnowledgeBase, chunk_db, load_knowledge
from tests.test_apigate import answer, make_client

ROWS = [
    # category, label, keywords, answer, image
    ("status", "info", "LOS red, LOS merah, no internet", "No fibre signal. Report FB-LOS-01.", "images/los.jpg"),
    ("condition", "good", "good condition, keadaan baik, clean", "Unit is fine.", "images/cond_good.jpg"),
    ("condition", "bad", "burn mark, crack, rosak, dusty", "Replace the unit.", "images/cond_bad.jpg"),
    ("installation", "good", "tidy, kemas, neat cables, cable tie", "Meets the standard.", "images/tidy.jpg"),
    ("installation", "bad", "messy, bersepah, tangled cables, hanging cable", "Re-route and tie the cables.",
     "images/messy.jpg"),
    ("status", "info", "reset ONT, factory reset", "Hold reset for 10 seconds.", ""),       # no photo
]


def make_table(folder, rows=ROWS, missing=()):
    (folder / "images").mkdir(parents=True, exist_ok=True)
    path = folder / "cpe_kb.csv"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["category", "label", "keywords", "answer", "image", "image_desc"])
        for i, (cat, label, kw, ans, img) in enumerate(rows):
            w.writerow([cat, label, kw, ans, img, ""])
            if img and img not in missing:
                cv2.imwrite(str(folder / img), np.full((40, 60, 3), 20 * i, np.uint8))
    return path


def fake_describe(image, row):
    return f"Photo of a CPE, {row['label']} {row['category']}."


def test_build_writes_db_with_base64_and_descriptions(tmp_path, capsys):
    csv_path = make_table(tmp_path, missing=("images/cond_good.jpg",))
    db_path, n_rows, n_photos = build_kb.build(str(csv_path), fake_describe)
    assert (n_rows, n_photos) == (6, 4)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute("SELECT keywords, image_name, image_b64, image_desc FROM kb ORDER BY id").fetchall()
    assert rows[0][2] and rows[0][3] == "Photo of a CPE, info status."
    assert rows[1][2] is None                       # photo missing: row kept, no image
    assert rows[5][1] == "" and rows[5][2] is None  # row without photo
    assert "not found" in capsys.readouterr().err
    with open(csv_path, encoding="utf-8-sig") as f:   # descriptions written back for review
        assert [r["image_desc"] for r in csv.DictReader(f)][0] == "Photo of a CPE, info status."


def test_existing_descriptions_are_kept_unless_refresh(tmp_path):
    csv_path = make_table(tmp_path)
    build_kb.build(str(csv_path), fake_describe)
    calls = []
    build_kb.build(str(csv_path), lambda img, row: calls.append(row) or "new")
    assert calls == []
    build_kb.build(str(csv_path), lambda img, row: calls.append(row) or "new", refresh=True)
    assert len(calls) == 5


def test_loader_uses_db_and_skips_its_csv(tmp_path):
    csv_path = make_table(tmp_path)
    kb = load_knowledge(str(tmp_path))               # not built yet: text only
    assert kb.files == ["cpe_kb.csv"] and kb.image_count == 0
    build_kb.build(str(csv_path), fake_describe)
    kb = load_knowledge(str(tmp_path))
    assert kb.files == ["cpe_kb.db"] and len(kb) == 6 and kb.image_count == 5
    assert "5 photos" in kb.summary()


@pytest.fixture
def kb(tmp_path):
    build_kb.build(str(make_table(tmp_path)), fake_describe)
    return KnowledgeBase(chunk_db(str(tmp_path / "cpe_kb.db"), "cpe_kb.db"))


def test_messy_question_sends_bad_and_good_example(kb):
    sel = kb.select("are these cables messy?", max_chars=100000, max_images=2)
    assert sel.image_refs == ["cpe_kb.db#5", "cpe_kb.db#4"]          # best match, then its opposite
    assert sel.images[0][0].startswith("R1: BAD example of CPE and wiring installation")
    assert sel.images[1][0].startswith("R2: GOOD example")
    assert all(url.startswith("data:image/jpeg;base64,") for _, url in sel.images)
    assert "(reference photo R1)" in sel.text and "Re-route" in sel.text


def test_malay_keyword_finds_the_row(kb):
    sel = kb.select("kabel bersepah", max_chars=400, top_k=1, max_images=1)
    assert sel.refs == ["cpe_kb.db#5"] and sel.image_refs == ["cpe_kb.db#5"]


def test_status_question_gets_its_photo_without_a_pair(kb):
    sel = kb.select("LOS light is red", max_chars=400, top_k=1, max_images=1)
    assert sel.refs == ["cpe_kb.db#1"] and sel.image_refs == ["cpe_kb.db#1"]
    assert "FB-LOS-01" in sel.text


def test_unrelated_question_gets_no_notes_and_no_photos(kb):
    sel = kb.select("what colour is this coffee mug?", max_chars=300, max_images=2)
    assert (sel.text, sel.refs, sel.images, sel.image_refs) == ("", [], [], [])
    # a small knowledge base still sends its text, but no photo is attached without a match
    small = kb.select("what colour is this coffee mug?", max_chars=100000, max_images=2)
    assert small.text and small.images == []


def test_model_written_description_alone_does_not_attach_a_photo(tmp_path):
    """'colour' only appears in the generated description, not in the keywords or answer you wrote."""
    build_kb.build(str(make_table(tmp_path)), lambda img, row: "Colour-coded cables, neatly tied.")
    kb = KnowledgeBase(chunk_db(str(tmp_path / "cpe_kb.db"), "cpe_kb.db"))
    sel = kb.select("What colour is this cup?", max_chars=100000, max_images=2)
    assert sel.images == []
    assert kb.select("tangled cables", max_chars=100000, max_images=2).image_refs[0] == "cpe_kb.db#5"


def test_clean_description_removes_repeated_keywords():
    text = "ONT, LOS red. Keywords: kabel rapi, LOS merah, kabel rapi, Kabel Rapi, " + "x, " * 40
    cleaned = build_kb.clean_description(text)
    assert cleaned.startswith("ONT, LOS red. Keywords: kabel rapi, LOS merah, x")
    assert cleaned.count("kabel rapi") + cleaned.count("Kabel Rapi") == 1
    assert build_kb.clean_description("No keyword line.") == "No keyword line."


def test_max_images_zero_sends_no_photos(kb):
    assert kb.select("messy cables", max_images=0).images == []


def test_answer_sends_reference_photos_before_the_live_camera():
    client, _ = make_client([answer("Closer to the bad example.")])
    frame = np.zeros((10, 10, 3), np.uint8)
    client.answer("Is it tidy?", [frame], reference_images=[("R1: BAD example. Tangled.", "data:image/jpeg;base64,AA")])
    content = client.session.calls[0][1]["json"]["messages"][-1]["content"]
    kinds = [p["type"] for p in content]
    assert kinds == ["text", "text", "image_url", "text", "image_url", "text"]
    assert "EXAMPLES, not the live camera" in content[0]["text"]
    assert "something different" in content[0]["text"]           # unrelated camera view is handled
    assert content[1]["text"] == "R1: BAD example. Tangled."
    assert content[2]["image_url"]["url"] == "data:image/jpeg;base64,AA"
    assert content[3]["text"].startswith("Now the LIVE camera.")
    assert content[-1]["text"] == "Question: Is it tidy?"


def test_answer_without_reference_photos_is_unchanged():
    client, _ = make_client([answer("ok")])
    client.answer("q", [np.zeros((10, 10, 3), np.uint8)])
    content = client.session.calls[0][1]["json"]["messages"][-1]["content"]
    assert [p["type"] for p in content] == ["text", "image_url", "text"]


def test_describe_image_sends_the_prompt_and_cleans_the_reply():
    client, _ = make_client([answer("**ONT** front.\n LOS  red.")])
    text = client.describe_image(np.zeros((10, 10, 3), np.uint8), build_kb.IMAGE_DESC_PROMPT, "Describe.")
    assert text == "ONT front. LOS red."
    payload = client.session.calls[0][1]["json"]
    assert payload["messages"][0]["content"] == build_kb.IMAGE_DESC_PROMPT
    assert [p["type"] for p in payload["messages"][1]["content"]] == ["image_url", "text"]
