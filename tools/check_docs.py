"""Check the tracked Markdown and experiment links without any network access."""
from pathlib import Path
import re
import subprocess
import sys
import unicodedata
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
INDEX = Path("docs/models/versions.md")
RESULTS = Path("benchmarks/results")
LINK = re.compile(r"\]\(([^)]+)\)")
TITLE = re.compile(r"^#{1,6} +(.+)$", re.M)


def anchors(body):
    """Handle inline formatting and repeated headings in the project guides."""
    used = set()
    for title in TITLE.findall(body):
        title = re.sub(r"\[([^]]+)\]\([^)]+\)", r"\1", title).lower().strip()
        key = "".join(c for c in title if c in "-_ " or unicodedata.category(c)[0] in "LN")
        key = key.replace(" ", "-")
        name, i = key, 0
        while name in used:
            i += 1
            name = f"{key}-{i}"
        used.add(name)
    return used


def check(root, tracked):
    folders = {parent for path in tracked for parent in path.parents}
    pages = {path: (root / path).read_text(encoding="utf-8")
             for path in sorted(tracked) if path.suffix == ".md"}
    headings = {path: anchors(body) for path, body in pages.items()}
    links = {path: set() for path in pages}
    issues = []
    total = 0
    for path, body in pages.items():
        for number, line in enumerate(body.splitlines(), 1):
            for href in LINK.findall(line):
                url = urlsplit(href)
                if url.scheme or url.netloc:
                    continue
                total += 1
                where = f"{path}:{number} ({href})"
                part = unquote(url.path)
                dest = (root / path.parent / part).resolve() if part else root / path
                if not dest.is_relative_to(root):
                    issues.append(f"{where} leaves the checkout")
                    continue
                target = dest.relative_to(root)
                if target not in tracked and target not in folders:
                    issues.append(f"{where} has no tracked destination")
                    continue
                if target in folders:
                    target /= "README.md"
                if target in pages and url.fragment and unquote(url.fragment) not in headings[target]:
                    issues.append(f"{where} has no matching heading")
                links[path].add(target)

    visited = set()
    todo = [Path("README.md")]
    while todo:
        path = todo.pop()
        if path not in visited:
            visited.add(path)
            todo.extend(links.get(path, ()))
    reports = {p for p in tracked if p.parent == RESULTS and p.suffix in (".csv", ".json")}
    for path in sorted((set(pages) | reports) - visited):
        issues.append(f"No link from the project guide reaches {path}")

    # Separate confirmations share a study number and have their own ledger rows.
    versions = [int(v) for v in re.findall(r"^\| \[V(\d+)\]", pages[INDEX], re.M)]
    if sorted(versions) != list(range(1, max(versions, default=1) + 1)):
        issues.append(f"Missing or repeated study number in {INDEX}")
    return issues, f"{len(pages)} documents, {total} local links, {len(reports)} result files"


def main():
    files = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
    tracked = {Path(p) for p in files.decode().split("\0") if p}
    issues, summary = check(ROOT, tracked)
    for issue in issues:
        print(issue, file=sys.stderr)
    print(f"{summary}, {len(issues)} issues")
    return int(bool(issues))


if __name__ == "__main__":
    raise SystemExit(main())
