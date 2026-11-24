---
name: check-and-push
description: Check the code (syntax, lint, tests, secrets, diff review), then commit and push it to the D3vnadthan/i-bot GitHub repo. Stops without pushing if a check fails.
disable-model-invocation: true
argument-hint: "[commit message | check-only]"
allowed-tools: Bash(python .github/skills/check-and-push/check_and_push.py *) Bash(git status *) Bash(git diff *) Bash(git log *)
---

Text the user gave with the command: $ARGUMENTS

Read `.github/skills/check-and-push/SKILL.md` and follow it exactly. That file is the single copy of
the instructions, shared with other coding assistants; change it there, not here.
