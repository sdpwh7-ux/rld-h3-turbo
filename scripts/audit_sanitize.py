"""Fail closed on non-release files, private identifiers and public copy issues."""
import re
import sys
from collections import Counter
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = re.compile(
    r"(?:\b(?:10|127)\.\d{1,3}|\b192\.168|\b172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"
    r"|\.24[1]\b|sdp[w]h|vm1[0]3|LocalVoice[C]lone|[构]方|gou[f]ang|k[p]\.rldgo\.com"
    r"|wei[h]eng|claude[-]bot|gf[-]control|AGY[-]AUDIT|re[l]ay\.py|[冷]知识|[宇]宙奥秘图鉴|[书]封"
    r"|/(?:Us[e]rs|ho[m]e|co[n]tent|s[r]v|ro[o]t|va[r]/folders)/|[A-Z]:\\Users\\"
    r"|https?://[^/\s]+:[^/\s]+@|BEGIN [A-Z ]*PRIVATE KE[Y]|\b(?:gh[pousr]_|sk-)[\w-]{16,}",
    re.I)
EMOJI = re.compile("[\U0001f1e6-\U0001faff\u2600-\u27bf\u2b50\ufe0f\u20e3]")
COPY = re.compile(r"\b(?:del[v]e|seam[l]ess(?:ly)?|game[- ]chang[e]r|unle[a]sh\w*|"
                  r"empo[w]er\w*|revolu[t]ionary|in the rapidly evolving lands[c]ape)\b"
                  r"|[赋]能|[重]磅|[颠]覆|[遥]遥领先", re.I)
RULES = {"forbidden": PRIVATE, "emoji": EMOJI, "cliche": COPY}


def scan(root):
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if ".git" in rel.parts:
            continue
        if p.is_symlink():
            yield "unexpected", rel
            continue
        if not p.is_file() or "__pycache__" in rel.parts or ".pytest_cache" in rel.parts:
            continue
        is_demo_mp4 = p.suffix == ".mp4" and rel.parts[:2] == ("assets", "demos")
        size_limit = 2_000_000 if is_demo_mp4 else 1_000_000
        if p.stat().st_size >= size_limit:
            yield "large", rel
            continue
        if is_demo_mp4:
            body = ""
        elif p.suffix == ".png":
            with Image.open(p) as im:
                body = str(im.info)
                im.verify()
        elif p.suffix in (".svg", ".csv", ".toml", ".md", ".py") or p.name in ("LICENSE", ".gitignore"):
            body = p.read_text(encoding="utf-8")
        else:
            yield "unexpected", rel
            continue
        for tag, rule in RULES.items():
            for i, line in enumerate([str(rel)] + body.splitlines()):
                if rule.search(line):
                    yield tag, f"{rel}:{i}"


if __name__ == "__main__":
    counts = Counter()
    for kind, name in scan(ROOT):
        counts[kind] += 1
        print(kind, name)
    print(" ".join(f"{key}={counts[key]}" for key in (*RULES, "large", "unexpected")))
    sys.exit(bool(counts))
