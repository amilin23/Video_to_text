"""Check this repository, then commit and push it to GitHub. Used by the check-and-push skill.

    check_and_push.py check              run the checks, change nothing
    check_and_push.py push -F msg.txt    run the checks, commit everything, push, verify

Secrets are reported by file and line only; their values are never printed.
"""

from __future__ import annotations

import argparse
import base64
import binascii
import os
import re
import subprocess
import sys

REMOTE = "ibot"
REMOTE_URL = "https://github.com/D3vnadthan/i-bot.git"
MAX_FILE_MB = 10
ENV_FILES = (".env", ".env.public", ".env.private")     # local credential files, never pushed

# Files that must never be pushed, even if someone removes them from .gitignore
FORBIDDEN = re.compile(
    r"(^|/)(\.env(\.(?!example$)[^/]*)?|settings\.py|settings\.local\.json|\.venv|venv)(/|$)"
    r"|^(results|results_stream)/"
    r"|^knowledge/(?!(README\.md|example_faq\.csv|example_cpe_kb\.csv)$)"
    r"|\.(mp4|mov|avi|mkv|webm|m4v|jsonl|pem|pfx|p12|key|wav|mp3|m4a|flac|ogg|pcm|log|db|sqlite|sqlite3)$",
    re.IGNORECASE)

TOKEN_PATTERNS = re.compile(
    r"(?<![A-Za-z0-9])sk[_-][A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_\w{30,}"
    r"|xox[abprs]-[A-Za-z0-9-]{10,}|-----BEGIN [A-Z ]*PRIVATE KEY-----"
    r"|Basic [A-Za-z0-9+/]{30,}={0,2}|Bearer [A-Za-z0-9._-]{30,}")
ASSIGNMENT = re.compile(
    r"(?i)(?:api_?key|basic_auth|secret|token|password|passwd)\w*[\"']?\s*[=:]\s*[\"']?([A-Za-z0-9+/_=.-]{20,})")
PRIVATE_NAME = re.compile(r"(?i)key|auth|secret|token|password|passwd|url|endpoint")


def run(*cmd: str, check: bool = True) -> subprocess.CompletedProcess:
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if check and r.returncode != 0:
        sys.exit(f"STOPPED: {' '.join(cmd[:3])} failed:\n{(r.stderr or r.stdout).strip()}")
    return r


def python() -> str:
    for path in (".venv/Scripts/python.exe", ".venv/bin/python"):
        if os.path.isfile(path):
            return os.path.abspath(path)
    return sys.executable


def candidate_files() -> list[str]:
    """Every file a commit of the whole tree would contain (tracked + new, not ignored)."""
    out = run("git", "ls-files", "-z", "--cached", "--others", "--exclude-standard").stdout
    return sorted({f for f in out.split("\0") if f and os.path.isfile(f)})


def env_secrets() -> list[str]:
    """Actual private values in the local credential files (.env, .env.public, .env.private):
    keys, both halves of Basic Auth, gateway URLs."""
    values: list[str] = []
    for path in ENV_FILES:
        if os.path.isfile(path):
            values += _secrets_in(path)
    return values


def _secrets_in(path: str) -> list[str]:
    values: list[str] = []
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            name, sep, value = line.strip().partition("=")
            value = value.strip().strip("'\"")
            if not sep or name.startswith("#") or not PRIVATE_NAME.search(name):
                continue
            if len(value) < 12:
                continue
            values.append(value)
            try:
                decoded = base64.b64decode(value, validate=True).decode("ascii")
            except (binascii.Error, ValueError):
                continue
            if ":" in decoded:
                values += [part for part in decoded.split(":") if len(part) >= 12]
    return values


def secret_rule(line: str, known: list[str]) -> str | None:
    if any(value in line for value in known):
        return "value from your .env files"
    if TOKEN_PATTERNS.search(line):
        return "looks like a credential"
    m = ASSIGNMENT.search(line)
    # Real keys mix letters and digits; names and placeholders usually don't
    if m and re.search(r"\d", m.group(1)) and re.search(r"[A-Za-z]", m.group(1)):
        return "credential-like assignment"
    return None


# ------------------------------ checks: each returns a list of problems ------------------------

def check_syntax(files: list[str]) -> list[str]:
    problems = []
    for path in files:
        if path.endswith(".py"):
            try:
                with open(path, "rb") as f:
                    compile(f.read(), path, "exec")
            except (SyntaxError, ValueError) as exc:
                problems.append(f"{path}: {exc}")
    return problems


def check_lint(files: list[str]) -> list[str]:
    targets = [f for f in files if f.endswith(".py") and not f.startswith("archive/")]
    if run(python(), "-m", "ruff", "--version", check=False).returncode != 0:
        return ["ruff is not installed: pip install -r requirements-dev.txt (in the virtual environment)"]
    # E9 + F: real errors (undefined names, unused imports), not style
    r = run(python(), "-m", "ruff", "check", "--isolated", "--no-cache", "--select", "E9,F",
            "--output-format", "concise", *targets, check=False)
    return [] if r.returncode == 0 else (r.stdout + r.stderr).strip().splitlines()


def check_tests(files: list[str]) -> list[str]:
    r = run(python(), "-m", "pytest", "-q", check=False)
    lines = (r.stdout + r.stderr).strip().splitlines()
    return [] if r.returncode == 0 else lines[-25:] or [f"pytest exited with {r.returncode}"]


def check_files(files: list[str]) -> list[str]:
    problems = [f"{f}: must not be pushed" for f in files if FORBIDDEN.search(f)]
    problems += [f"{f}: larger than {MAX_FILE_MB} MB" for f in files
                 if os.path.getsize(f) > MAX_FILE_MB * 1024 * 1024]
    return problems


def check_secrets(files: list[str]) -> list[str]:
    known = env_secrets()
    problems = []
    for path in files:
        with open(path, "rb") as f:
            text = f.read().decode("utf-8", errors="replace")
        for number, line in enumerate(text.splitlines(), 1):
            rule = secret_rule(line, known)
            if rule:
                problems.append(f"{path}:{number}: {rule}")
    # The index can differ from the file on disk, and it is what "git commit" would use
    for path, number, line in added_lines(run("git", "diff", "--cached", "-U0", "--no-color").stdout):
        rule = secret_rule(line, known)
        if rule:
            problems.append(f"staged {path}:{number}: {rule}")
    return sorted(set(problems))


def check_history(files: list[str]) -> list[str]:
    """Commits that are not on the target yet: pushing sends those too, even deleted files."""
    if run("git", "rev-parse", "-q", "--verify", "HEAD", check=False).returncode != 0:
        return []                               # fresh history: no commits yet
    known = env_secrets()
    problems = []
    for sha in run("git", "rev-list", "HEAD", "--not", f"--remotes={REMOTE}").stdout.split():
        names = run("git", "show", "-m", "--format=", "--name-only", "--diff-filter=AM", sha).stdout
        for name in sorted(set(names.splitlines())):
            if FORBIDDEN.search(name):
                problems.append(f"commit {sha[:8]}: contains {name}")
        diff = run("git", "show", "-m", "--format=", "-U0", "--no-color", sha).stdout
        for path, number, line in added_lines(diff):
            rule = secret_rule(line, known)
            if rule:
                problems.append(f"commit {sha[:8]} {path}:{number}: {rule}")
    return sorted(set(problems))


def added_lines(diff: str):
    path, number = "?", 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = line[4:].removeprefix("b/")
        elif line.startswith("@@"):
            m = re.search(r"\+(\d+)", line)
            number = int(m.group(1)) if m else 0
        elif line.startswith("+"):
            yield path, number, line[1:]
            number += 1


CHECKS = (("syntax", check_syntax), ("lint", check_lint), ("tests", check_tests),
          ("files", check_files), ("secrets", check_secrets), ("unpushed history", check_history))


def run_checks() -> bool:
    files = candidate_files()
    passed = True
    for name, check in CHECKS:
        problems = check(files)
        print(f"{'FAIL' if problems else 'PASS'}  {name}", flush=True)
        for problem in problems:
            print(f"      {problem}")
        passed = passed and not problems
    return passed


# ------------------------------------------ push -----------------------------------------------

def prepare_remote() -> None:
    """Make sure REMOTE points at REMOTE_URL (and nothing else) and is up to date."""
    for flag in ((), ("--push",)):
        r = run("git", "remote", "get-url", "--all", *flag, REMOTE, check=False)
        if r.returncode != 0:
            run("git", "remote", "add", REMOTE, REMOTE_URL)
        elif r.stdout.split() != [REMOTE_URL]:
            sys.exit(f"STOPPED: git remote '{REMOTE}' does not point only at {REMOTE_URL}.")
    run("git", "fetch", "--quiet", "--prune", REMOTE)


def remote_head(branch: str) -> str | None:
    out = run("git", "ls-remote", REMOTE, f"refs/heads/{branch}").stdout.split()
    return out[0] if out else None


def push(message_file: str) -> None:
    if not os.path.isfile(message_file):
        sys.exit(f"STOPPED: message file {message_file} not found.")
    branch = run("git", "branch", "--show-current").stdout.strip()
    if not branch:
        sys.exit("STOPPED: not on a branch (detached HEAD).")
    prepare_remote()

    # Refuse before committing if GitHub has commits that are missing here
    theirs = remote_head(branch)
    if theirs and run("git", "merge-base", "--is-ancestor", theirs, "HEAD", check=False).returncode != 0:
        sys.exit(f"STOPPED: {branch} on GitHub has commits that are not here. Pull or merge first.")

    if not run_checks():
        sys.exit("STOPPED: checks failed, nothing was committed or pushed.")

    run("git", "add", "-A")
    if run("git", "diff", "--cached", "--quiet", check=False).returncode != 0:
        run("git", "commit", "--quiet", "-F", message_file)
        # Judge what was really committed, in case files changed while the checks ran
        problems = check_history([]) + [f"{f}: must not be pushed" for f in
                                        run("git", "ls-tree", "-r", "--name-only", "HEAD").stdout.splitlines()
                                        if FORBIDDEN.search(f)]
        if problems:
            sys.exit("STOPPED: committed locally but NOT pushed:\n  " + "\n  ".join(problems))
    else:
        print("Nothing new to commit.")

    head = run("git", "rev-parse", "HEAD").stdout.strip()
    if theirs == head:
        print(f"UP TO DATE  {branch} {head[:8]} is already on {REMOTE_URL}")
        return
    # A plain push: git itself refuses to overwrite commits on GitHub
    run("git", "push", REMOTE, f"{head}:refs/heads/{branch}")
    if remote_head(branch) != head:
        sys.exit("STOPPED: push finished but GitHub does not show the new commit.")
    print(f"PUSHED  {branch} {head[:8]} -> {REMOTE_URL}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    sub.add_parser("push").add_argument("-F", "--message-file", required=True)
    args = parser.parse_args()
    os.chdir(run("git", "rev-parse", "--show-toplevel").stdout.strip())
    if args.action == "check":
        sys.exit(0 if run_checks() else 1)
    push(os.path.abspath(args.message_file))


if __name__ == "__main__":
    main()
