# Knowledge base

Files here are used when you **ask a question** (V key or typed). The automatic descriptions don't use them.
Everything except this README and the example is git-ignored, so internal manuals stay on this computer.

## How it works, in plain words

Think of the knowledge base as a **photo album with notes** that the bot opens before it answers.

1. **You make the album once.** One page per case: a photo (for example messy cables), your checked
   note ("Messy. Tie the cables and label them.") and the **search words** technicians would say
   ("messy, bersepah, tangled"). The bot writes a short description of each photo; you check it.
2. **Someone asks a question** while the camera points at the equipment: "Is this installation tidy?"
3. **The bot finds the pages whose search words match the question** ("tidy", "installation").
4. **It puts the good photo, the bad photo and the live camera picture side by side**, decides which
   one the live picture is closer to, and answers with **your note**: "No, the cables are tangled.
   Tie them and add a label."
5. **If the question has nothing to do with the album**, it ignores it. A coffee mug with "Is this
   installation tidy?" gets "That's a coffee mug, not an installation"; "What colour is this cup?"
   gets just "Brown."

Good to know:
- It matches **words, not meaning**, so write search words the way technicians talk, in English and Malay.
- A small knowledge base (under `KNOWLEDGE_MAX_CHARS`) sends all notes with every question; photos are
  still only sent when the question's words match.
- The bot judges by looking, so blurry or dark pictures can still give a wrong answer, and it does not
  always repeat a note word for word. Put the important part (action, fault code) first in the note.
- The album stays on this computer. It is only sent to the company AI gateway (APIGate) with a question.

## Process flow

```
BUILD (once, and after every change)                 python build_kb.py
  knowledge/cpe_kb.csv  +  knowledge/images/*.jpg
        │  for each row: shrink photo to 768 px → base64
        │                 photo + CPE prompt → Qwen → image_desc (written back to the CSV to check)
        ▼
  knowledge/cpe_kb.db   (SQLite table kb: category, label, keywords, answer, image_b64, image_desc)
  + other files: faq.csv, *.md, *.txt (read as text notes)

ASK (every voice or typed question, no key: just talk) live_camera.py → talk.py (Pipecat)
  1. Voice → text while you talk (ElevenLabs realtime); the frame on screen when you START is kept
  2. Search: score every row/note on shared words    knowledge.py  select()
       keywords ×2, answer, category, image_desc,
       + what the camera currently shows (half weight)
  3. Pick:  notes  = best matches (KNOWLEDGE_TOP_K), or everything if the knowledge base is small
            photos = best match whose keywords/answer share a word with the question,
                     + the opposite good/bad example of the same category (KNOWLEDGE_MAX_IMAGES)
  4. Send to Qwen: notes (system message) → reference photos R1, R2 → live frame(s) → question
                                                     talk.py  prepare_messages()
  5. Qwen compares the live frame with R1/R2 and answers from the notes
  6. Text → voice (ElevenLabs, streamed from the first sentence); the .jsonl log lists kb_sources
     and kb_images (file#row, no content) and frame_at_s (which frame was used)
```

| File | How it is read |
|---|---|
| `.md`, `.txt` | Split at headings (`#`, `##`, ...) and blank lines into pieces of about 800 characters |
| `.csv` | One piece per row. Use the columns `question,answer` for an FAQ |
| `.pdf` | Only with `pip install pypdf`. Converting it to `.md` by hand usually works better |
| `cpe_kb.csv` → `cpe_kb.db` | **Image table**: keywords + answer + photo, built with `python build_kb.py` (below) |

## Image table (CPE status, condition, installation)

Copy `example_cpe_kb.csv` to `cpe_kb.csv`, put photos in `knowledge/images/`, and fill one row per case:

| Column | Example |
|---|---|
| `category` | `status`, `condition` or `installation` |
| `label` | `good`, `bad` or `info` |
| `keywords` | `messy, bersepah, tangled cables, kabel berselirat` |
| `answer` | Your checked answer, e.g. how to fix it and the code to report |
| `image` | `images/cpe_install_messy.jpg` |
| `image_desc` | Leave empty: the vision model writes it |

Then run `.\.venv\Scripts\python.exe build_kb.py`. It:
1. stores each photo (shrunk to 768 px) as base64 in `cpe_kb.db`, a SQLite table
2. sends each photo without a description to Qwen once, with a CPE prompt (lights, damage, tidiness),
   and writes the description back into `image_desc` in the CSV. **Check and correct it**, then run
   `build_kb.py` again (descriptions you keep are not regenerated; `--refresh` regenerates all)

When a question matches (keywords, answer and description are searched), the photo is sent to the
model with the live camera. For a `good`/`bad` row the opposite example of the same category is sent
too, so the model can say which one the camera is closer to. If the camera shows something else, the
model says so and ignores the examples. Each answer's `.jsonl` line lists `kb_images` (`cpe_kb.db#n`).

A photo is sent only when the question shares a word with that row's `keywords` or `answer` (the
parts you wrote and checked). The model-written `image_desc` helps the ranking but never attaches a
photo by itself.

**Demo with synthetic data:** `.\.venv\Scripts\python.exe demo_kb.py` draws CPE photos, writes and
builds `knowledge/_demo/`, and runs 7 test questions (including a coffee mug, to show unrelated
pictures and questions are handled). The test pictures are in `knowledge/_demo/test_frames/`.
To try it with the webcam, set `KNOWLEDGE_DIR = 'knowledge/_demo'` in `settings.py`, open a test
picture on your phone and hold it up to the camera.

Photo tips: one case per photo, the device or wiring fills the frame, good light, and nothing
personal in view (faces, papers, the customer's home). Have at least one `good` and one `bad` photo
per category.

Subfolders are read too. Files starting with `example` or `_` are skipped, so you can keep drafts.
Restart the app after changing files. The terminal shows `Knowledge: N files, M chunks, K characters`.

## How it is used

- **Small** (all files together under `KNOWLEDGE_MAX_CHARS`, default 12000 characters, about 5 pages):
  everything is sent with every question.
- **Larger**: only the `KNOWLEDGE_TOP_K` pieces (default 5) whose words best match the question and
  what the camera currently shows are sent. Each voice line in the `.jsonl` lists them under `kb_sources`.

The search matches **words**, not meaning, so write the way people ask:

1. **One topic per heading**, and put the device and the symptom in it:
   `## ONT HG8145V5: LOS light red`, not `## Section 4.2`.
2. **Spell out abbreviations once** next to the short form: "LOS (loss of signal)".
3. **Add Malay words** if questions are asked in Malay: "lampu merah", "tiada internet".
4. **FAQ rows in the technicians' own words**: copy real questions from the `.jsonl` logs
   when an answer was wrong or missing.
5. Keep procedures as numbered steps under a heading. Short pieces are found more reliably than long ones.

To start an FAQ, copy `example_faq.csv` to `faq.csv` and replace the rows with your own checked answers.
The model is told to prefer these notes and to say it is not sure when they don't cover the question.
