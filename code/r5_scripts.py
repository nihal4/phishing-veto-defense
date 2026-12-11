"""R5-D scan (EXPERIMENTS.md). Reads saved pages from the zip as text only: nothing is extracted or executed.
    python3 -I r5_scripts.py     writes results_r5_scripts.txt
"""
import collections
import io
import re
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data_external/mendeley_phishing/n96ncsr5g4-1.zip"
INPUT = re.compile(r"<input\b[^>]{0,2000}>", re.I)
CRED = re.compile(r"""type\s*=\s*["']?password|(?:name|id)\s*=\s*["']?[^"'\s>]{0,40}(?:pass|pwd|otp|cvv|card)""", re.I)
SCRIPT = re.compile(r"<script\b[^>]*>(.*?)</script>", re.I | re.S)
MAKES = re.compile(r"""(?<!\[)\btype[\\"']*\s*(?:=|:|,)\s*[\\"']*password""", re.I)
DECODED = re.compile(r"(?:document\.write(?:ln)?\s*\(|eval\s*\(|innerHTML\s*=)\s*(?:window\.)?(?:unescape|atob|decodeURIComponent|String\.fromCharCode)", re.I)
DEAD = re.compile(r"404|not found|not acceptable|access .{0,30}denied|forbidden|suspended|for sale|parked", re.I)
TITLE = re.compile(r"<title[^>]*>(.{0,300}?)</title>", re.I | re.S)


def classify(t):
    title = TITLE.search(t)
    if len(t) < 600 and not (SCRIPT.search(t) and DECODED.search(t)) or (title and DEAD.search(title.group(1))):
        return "dead", False
    static = any(CRED.search(m) for m in INPUT.findall(SCRIPT.sub(" ", t)))
    external = bool(re.search(r"<script\b[^>]{0,500}\bsrc\s*=", t, re.I))
    if static:
        return "static credential", external
    code = " ".join(SCRIPT.findall(t))
    if MAKES.search(code) or DECODED.search(code):
        return "script-only", external
    return "no evidence", external


def main():
    assert classify("<html>" + "x" * 600 + "<input type='password'>")[0] == "static credential"
    assert classify("<html>" + "x" * 600 + "<script>e.type='password'</script>")[0] == "script-only"
    assert classify("<html>" + "x" * 600 + "<script>q('input[type=password]')</script>")[0] == "no evidence"
    assert classify("<script>document.write(unescape('%3c'))</script>")[0] == "script-only"
    z = zipfile.ZipFile(ZIP)
    sql = z.read("n96ncsr5g4-1/index.sql").decode("utf-8", "replace")
    rows = re.findall(r"\((\d+),\s*'((?:[^'\\]|\\.|'')*)',\s*'((?:[^'\\]|\\.|'')*)',\s*'?([01])'?,\s*'([^']*)'\)", sql)
    label = {r[2]: r[3] for r in rows}
    count, external = collections.Counter(), collections.Counter()
    for part in range(1, 9):
        inner = zipfile.ZipFile(io.BytesIO(z.read(f"n96ncsr5g4-1/dataset/dataset_part_{part}.zip")))
        for info in inner.infolist():
            y = label.get(info.filename.split("/")[-1])
            if y is None or info.is_dir():
                continue
            if info.file_size > 5_000_000:
                count[y, "too large, skipped"] += 1
                continue
            kind, ext = classify(inner.read(info).decode("utf-8", "replace"))
            count[y, kind] += 1
            external[y, kind] += ext
        print("part", part, "done", flush=True)
    out = []
    for y, name in (("1", "phishing"), ("0", "legitimate")):
        total = sum(v for (c, _), v in count.items() if c == y)
        out.append(f"\n{name}: {total} pages matched to the index")
        out += [f"  {k:20s} {count[y, k]:6d}  {100 * count[y, k] / total:5.1f}%" for (c, k) in sorted(count) if c == y]
        cred = count[y, "static credential"] + count[y, "script-only"]
        out.append(f"  script-only among pages with credential evidence: {100 * count[y, 'script-only'] / cred:.1f}% (n={cred})")
        out.append(f"  'no evidence' pages that load external scripts: {100 * external[y, 'no evidence'] / max(count[y, 'no evidence'], 1):.1f}%")
    text = "\n".join(out)
    (ROOT / "code/results_r5_scripts.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
