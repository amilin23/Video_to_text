"""Knowledge base: reading files, choosing notes, and sending them with a question."""

from knowledge import KnowledgeBase, chunk_csv, chunk_text, load_knowledge, tokenize

MANUAL = """# ONT HG8145V5

## LOS light red
LOS (loss of signal) red means the ONT receives no fibre signal. Check the fibre patch cord
and the connector at the wall.

## PON light blinking
PON blinking means the ONT is registering with the OLT. Wait two minutes.

## Wi-Fi password
The default SSID and password are printed on the label under the device.
"""


def write(tmp_path, name, text):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_markdown_is_split_at_headings():
    chunks = chunk_text(MANUAL, "ont.md")
    sources = [c.source for c in chunks]
    assert sources == ["ont.md > LOS light red", "ont.md > PON light blinking", "ont.md > Wi-Fi password"]
    assert chunks[0].text.startswith("LOS light red\n")


def test_long_sections_are_split_into_pieces():
    text = "# Big\n\n" + "\n\n".join("word " * 60 for _ in range(10))     # ~3000 chars
    chunks = chunk_text(text, "big.md")
    assert len(chunks) > 1 and all(len(c.text) < 1000 for c in chunks)


def test_csv_faq_rows(tmp_path):
    path = write(tmp_path, "faq.csv", 'Question,Answer\n"Why no internet?","Check LOS."\n,\n')
    chunks = chunk_csv(str(path), "faq.csv")
    assert [c.source for c in chunks] == ["faq.csv row 2"]
    assert chunks[0].text == "Q: Why no internet?\nA: Check LOS."


def test_load_skips_readme_examples_and_unknown_files(tmp_path):
    write(tmp_path, "README.md", "# How to\ninstructions")
    write(tmp_path, "example_faq.csv", "question,answer\nq,a\n")
    write(tmp_path, "_draft.md", "# Draft\nnot yet")
    write(tmp_path, "photo.jpg", "binary")
    write(tmp_path, "sop/ont.md", MANUAL)
    kb = load_knowledge(str(tmp_path))
    assert kb.files == ["sop/ont.md"] and len(kb) == 3
    assert "3 chunks" in kb.summary()


def test_missing_or_empty_folder_is_none(tmp_path):
    assert load_knowledge(None) is None
    assert load_knowledge(str(tmp_path / "nope")) is None
    assert load_knowledge(str(tmp_path)) is None


def test_small_knowledge_is_sent_whole():
    kb = KnowledgeBase(chunk_text(MANUAL, "ont.md"))
    text, sources = kb.context_for("anything at all", max_chars=100000)
    assert "LOS light red" in text and "Wi-Fi password" in text
    assert sources == ["ont.md"]


def test_large_knowledge_picks_the_best_match():
    kb = KnowledgeBase(chunk_text(MANUAL, "ont.md"))
    text, sources = kb.context_for("What does the red LOS light mean?", max_chars=300, top_k=1)
    assert sources == ["ont.md#1"]
    assert "fibre" in text and len(text) <= 300


def test_logged_sources_hold_no_content():
    """Headings and FAQ text may contain personal data: only file#number is returned for logging."""
    kb = KnowledgeBase(chunk_text("# Customer Ali bin Abu, acc 12345\nRouter swapped on site.", "jobs.md")
                       + chunk_text("# Router swap\nSwap the router.", "sop.md"))
    _, sources = kb.context_for("router swapped", max_chars=120, top_k=2)
    assert sources and all(s in ("jobs.md#1", "sop.md#1") for s in sources)
    assert not any("Ali" in s or "12345" in s for s in sources)


def test_scene_helps_when_the_question_is_vague():
    kb = KnowledgeBase(chunk_text(MANUAL, "ont.md"))
    _, sources = kb.context_for("is this normal?", scene="An ONT with a blinking PON light.",
                                max_chars=300, top_k=1)
    assert sources == ["ont.md#2"]


def test_unrelated_question_gets_no_notes():
    kb = KnowledgeBase(chunk_text(MANUAL, "ont.md"))
    assert kb.context_for("Who won the football?", max_chars=300) == ("", [])


def test_tokenize_drops_stopwords_in_english_and_malay():
    assert tokenize("What is the LOS light? Apa itu lampu 5") == ["los", "light", "lampu", "5"]
