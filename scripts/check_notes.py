"""Check Markdown notes for table / encoding problems that break Obsidian rendering.

    python scripts/check_notes.py FILE_OR_DIR ...      # report
    python scripts/check_notes.py --fix FILE_OR_DIR    # fix what is safe to fix (CP949 lines, '<' in cells, blank line before tables)
"""
import re
import sys
from pathlib import Path


def cells(line):
    s = line.strip()
    s = re.sub(r"`[^`]*`", "x", s)
    return len(s.strip("|").split("|"))


def check(p: Path, fix: bool):
    raw = p.read_bytes()
    probs, out = [], []
    if raw.startswith(b"\xef\xbb\xbf"):
        probs.append("BOM")
        raw = raw[3:]
    lines = raw.split(b"\n")
    for i, b in enumerate(lines):
        try:
            t = b.decode("utf-8")
        except UnicodeDecodeError:
            t = b.decode("cp949", errors="replace")
            probs.append(f"{i+1}: non-UTF-8 line (CP949?) -> {t[:50]}")
        if "�" in t:
            probs.append(f"{i+1}: U+FFFD replacement char")
        out.append(t)
    prev, header = "", None
    for i, t in enumerate(out):
        s = t.strip()
        if s.startswith("|"):
            if header is None:
                header = cells(s)
                if prev.strip() and not prev.strip().startswith(("|", "#")):
                    probs.append(f"{i+1}: no blank line before table")
                    if fix:
                        out[i] = "\n" + t
                if t[:1] in (" ", "\t"):
                    probs.append(f"{i+1}: indented table (inside a list?)")
            elif cells(s) != header:
                probs.append(f"{i+1}: {cells(s)} cells, header has {header}")
            if re.search(r"(?<!`)[<>](?!`)", s):
                probs.append(f"{i+1}: '<' or '>' in table cell")
                if fix:
                    out[i] = out[i].replace("p<.0001", "p .0001 미만").replace("p<.001", "p .001 미만").replace("p < .001", "p .001 미만").replace("<", "＜").replace(">", "＞")
            if s.count("**") % 2 or s.count("`") % 2:
                probs.append(f"{i+1}: unbalanced ** or `")
        else:
            header = None
        prev = t
    if fix and probs:
        p.write_bytes("\n".join(out).encode("utf-8"))  # keep the file's own line ends (no text-mode CRLF doubling)
    return probs


if __name__ == "__main__":
    fix = "--fix" in sys.argv
    files = []
    for a in [a for a in sys.argv[1:] if a != "--fix"]:
        q = Path(a)
        files += sorted(q.rglob("*.md")) if q.is_dir() else [q]
    bad = 0
    for f in files:
        pr = check(f, fix)
        if pr:
            bad += 1
            print(f"## {f.name}")
            for x in pr:
                print("  ", x)
    print(f"{len(files)} files, {bad} with problems" + (" (fixed what is safe)" if fix else ""))
