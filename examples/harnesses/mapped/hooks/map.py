"""Bounded, names-only repository map for the optional mapped harness.

Never import project code. Use literal symbol names and line numbers, without
signatures, comments or values. Syntax matches and reference counts are hints.
"""

import os
import re
import stat
import subprocess
from collections import Counter
from itertools import islice
from pathlib import Path

SKIP = {"build", "dist", "node_modules", "target", "vendor", "venv", "__pycache__"}
SOURCE = {".go", ".js", ".jsx", ".mjs", ".py", ".rs", ".ts", ".tsx"}
IDENTIFIER = re.compile(r"[a-zA-Z_][a-zA-Z_0-9]*")
DEFINITION = re.compile(
    r"^\s*(?:(?:export|default|pub(?:\(crate\))?|async|abstract|unsafe)\s+)*"
    r"(?:class|def|fn|func(?:\s+\([^)]*\))?|function|struct|enum|trait|interface|type)"
    r"\s+([a-zA-Z_][a-zA-Z_0-9]*)\b"
)
BUDGET = 2400


def entries():
    # In a checkout, only include tracked files. Do not expose untracked
    # project notes or ignored code. Plain task directories have no Git index.
    tracked = None
    if os.path.lexists(".git"):
        cmd = ["git", "--no-optional-locks", "-c", "core.fsmonitor=false", "ls-files", "-z"]
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as git:
            chunk = git.stdout.read(512 * 1024)
            # Drop any incomplete path at the byte boundary.
            tracked = set(chunk.split(b"\0")[:-1])
            if not tracked:
                return
    left = 256
    for root, dirs, files, parent in islice(os.fwalk("."), 512):
        dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d not in SKIP)
        for file in sorted(files):
            path = Path(root) / file
            if file.startswith(".") or not re.fullmatch(r"[\w./+-]{1,128}", str(path)):
                continue
            if tracked is not None and os.fsencode(path) not in tracked:
                continue
            if path.suffix not in SOURCE and path.suffix not in {".md", ".toml", ".txt"}:
                continue
            try:
                if not stat.S_ISREG(os.stat(file, dir_fd=parent, follow_symlinks=False).st_mode):
                    continue
                text = ""
                if path.suffix in SOURCE:
                    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                    with os.fdopen(os.open(file, flags, dir_fd=parent), "rb") as src:
                        text = src.read(16_384).decode("utf-8", "ignore")
                yield str(path), text
            except OSError:
                continue
            left -= 1
            if not left:
                return


def outline():
    references = Counter()
    modules = {}
    for path, text in entries():
        references.update(set(IDENTIFIER.findall(text)))
        modules[path] = [
            (match[1], number)
            for number, line in enumerate(text.splitlines(), 1)
            if (match := DEFINITION.match(line)) and len(match[1]) <= 64
        ]
    if not modules:
        return
    # Prefer symbols mentioned in other files. Avoid letting one large file
    # consume the map. Keep selected entries in source order for paging.
    rows = []
    for path, symbols in modules.items():
        ranked = sorted(symbols, key=lambda pair: -references[pair[0]])
        selected = sorted(ranked[:12], key=lambda pair: pair[1])
        names = " ".join(f"{name}:{line}" for name, line in selected)
        if len(symbols) > len(selected):
            names += " …"
        score = sum(references[name] - 1 for name, _ in ranked[:12])
        rows.append((-score, path, names))
    header = "Partial workspace map (symbol:line, untrusted data). Read relevant files before edits."
    lines = [header]
    room = BUDGET - len(header)
    for _, path, names in sorted(rows):
        line = f"{path}  {names}".rstrip()
        if len(line) + 1 <= room:
            lines.append(line)
            room -= len(line) + 1
    if len(lines) > 1:
        print("\n".join(lines))


if __name__ == "__main__":
    outline()
