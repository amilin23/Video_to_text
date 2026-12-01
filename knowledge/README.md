# Knowledge base

Files here are used when you **ask a question** (V key or typed). The automatic descriptions don't use them.
Everything except this README and the example is git-ignored, so internal manuals stay on this computer.

| File | How it is read |
|---|---|
| `.md`, `.txt` | Split at headings (`#`, `##`, ...) and blank lines into pieces of about 800 characters |
| `.csv` | One piece per row. Use the columns `question,answer` for an FAQ |
| `.pdf` | Only with `pip install pypdf`. Converting it to `.md` by hand usually works better |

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
