---
name: check-and-push
description: Check the code (syntax, lint, tests, secrets, diff review), then commit and push it to the D3vnadthan/i-bot GitHub repo. Stops without pushing if a check fails. Use only when the user runs /check-and-push or explicitly asks to check and push.
disable-model-invocation: true
argument-hint: "[commit message | check-only]"
---

# Check and push

The user may add text to the command: a commit message, or `check-only`.

Run every command from the repository root, with Python 3.10 or newer (the script finds `.venv` by
itself for the tests). The user running this command is approval to commit and push once, to
`https://github.com/D3vnadthan/i-bot.git` only. Do not push anywhere else.

1. **Run the checks**

   ```
   python .github/skills/check-and-push/check_and_push.py check
   ```

   If anything says FAIL, stop. Report what failed and suggest a fix. Do not edit code, weaken a
   test or bypass a check to get a pass; if the user then asks for a fix, start again from step 1.
   Never print a secret that was found; the script gives file and line only. Do not open `.env`.

2. **Review the changes.** Read `git status --short`, the diff of changed files and each new file.
   Look for bugs, internal or personal data that should not leave this machine, and docs that no
   longer match the code. If there is a real bug or a data concern, stop and report it. Mention
   minor points in the final summary without blocking.

3. If the user said `check-only`, report the results and stop here.

4. **Commit and push.** Write the commit message to a temporary file outside the repository: the
   user's message if they gave one, otherwise one that summarises the changes. End it with the
   attribution lines your session specifies, if any. Then:

   ```
   python .github/skills/check-and-push/check_and_push.py push -F "<message file>"
   ```

   The script repeats the checks, commits all non-ignored changes, pushes the current branch, and
   confirms GitHub has the same commit. If it refuses, report why. Never force-push, and never
   merge or rebase to get past a refusal without asking.

5. **Report** the check results, the commit hash, the branch, and any minor review points.
   Say "pushed" only if the script printed `PUSHED`.
