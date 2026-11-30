#!/usr/bin/env python3
"""Documentation guardrails, run by CI from the repository root.

1. Relative links: every relative Markdown link in README.md, docs/ and specs/ points at a file or directory that
   exists in the checkout (URLs and in-page anchors are skipped; a link's own #anchor is ignored).
2. Version labels: no raw protocol version label (the VERSION pattern below, with its spellings) in tracked text outside
   vendored and upstream code.
3. Placeholders: no unresolved placeholder (the PLACEHOLDER pattern below: a name ending in -TBD in angle brackets)
   anywhere in tracked text.

Exit status 1 on any finding; every finding is printed as path:line: message.
"""
import os
import re
import subprocess
import sys

LINK = re.compile(r"(?<!\!)\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)|\!\[[^\]]*\]\(([^)\s]+)\)")
VERSION = re.compile(r"v[3]\.[0-9]|\bv[3][-_]|\bv[3]\b|_v[3][0-9]?\b|\bV[3][0-9]|v[3][0-9]-|\bv[3][0-9]_|_v[3][0-9]")
PLACEHOLDER = re.compile(r"<[A-Za-z0-9_.-]+-TBD>")
# Upstream and vendored code keeps its own names; the binary-jolt sources, specs and docs are scanned.
VERSION_SCOPE = ("crates/binary-jolt/", "specs/", "docs/", "tools/", "artifacts/", "tests/", "README.md", "MODIFICATIONS.md", "NOTICE")
# Register names and format tags that only look like version labels.
VERSION_KEEP = re.compile(r"\bv[0-3]\.\.v[3]\b|\bv[3] = |jolt-exec/(state/)?v[3]\b|S\{W,D\} v[3]|low w bytes of v[3]|\bv[3][2-9]\b|\bv[4-6][0-9]\b")
# Documents copied verbatim from another tree: they say so in their first lines, and their relative links resolve there.
LINK_EXEMPT = ("docs/security/artifacts/block-rows/README.md", "docs/security/artifacts/large-rows/README.md")


def tracked():
    out = subprocess.run(["git", "ls-files", "-z"], check=True, capture_output=True).stdout.decode()
    return [p for p in out.split("\0") if p]


def text(path):
    # A tracked symlink is not followed: it could point outside the checkout.
    if os.path.islink(path):
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except (UnicodeDecodeError, IsADirectoryError, FileNotFoundError):
        return None


def main():
    files = tracked()
    findings = []
    for path in files:
        body = text(path)
        if body is None:
            continue
        lines = body.splitlines()
        if (path == "README.md" or (path.startswith(("docs/", "specs/")) and path.endswith(".md"))) and path not in LINK_EXEMPT:
            for n, line in enumerate(lines, 1):
                for m in LINK.finditer(line):
                    target = m.group(1) or m.group(2)
                    if re.match(r"^[a-z][a-z0-9+.-]*:", target) or target.startswith("#"):
                        continue
                    target = target.split("#", 1)[0]
                    if not target:
                        continue
                    resolved = os.path.normpath(target.lstrip("/") if target.startswith("/") else os.path.join(os.path.dirname(path), target))
                    if not os.path.exists(resolved):
                        findings.append(f"{path}:{n}: broken relative link: {target}")
        if path.startswith(VERSION_SCOPE) and not path.startswith(("third-party/",)):
            for n, line in enumerate(lines, 1):
                if VERSION.search(line) and not VERSION_KEEP.search(line):
                    findings.append(f"{path}:{n}: version label: {line.strip()[:120]}")
        for n, line in enumerate(lines, 1):
            if PLACEHOLDER.search(line):
                findings.append(f"{path}:{n}: unresolved placeholder: {PLACEHOLDER.search(line).group(0)}")
    for f in findings:
        print(f)
    print(f"doc guardrails: {len(files)} tracked files, {len(findings)} findings")
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
