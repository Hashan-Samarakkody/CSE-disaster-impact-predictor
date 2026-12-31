"""SCSE 2027 submission checklist for the built paper PDF (RP-04 / review items A7, C4).

    python tools/check_paper_pdf.py SCSE2027_submission.pdf [--thesis Thesis.pdf]

Runs the reviewer's own tools/audit/conference_release_audit.py unchanged and adds the
checklist items it does not cover. The division is deliberate: the reviewer's script is
the record of what they asked for and is never edited, so anything further lives here.

Covered there, not repeated here:
    4-6 pages, A4 geometry, Times New Roman present, author metadata, the generic IEEE
    copyright placeholder, the two forbidden phrases, and the thesis/paper number
    comparison.

Added here:
    font exclusivity      only TimesNewRoman and symbol faces embedded, so a silent
                          Liberation Serif substitution is caught even when some Times
                          face is also present
    references last page  the last page carries the reference list and nothing else
    abstract <= 300 words
    keywords <= 5
    numbering             TABLE I, II, III... and Fig. 1, 2, 3... appear in order with
                          no gap and no repeat

Requires PyMuPDF, which this repository deliberately keeps out of the analysis
environment. Use the audit virtualenv:

    .venv-audit/Scripts/python.exe tools/check_paper_pdf.py <pdf>

Exit status is 1 when any check fails, so the build can gate on it.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEWER_AUDIT = ROOT / "tools" / "audit" / "conference_release_audit.py"

# Symbol and maths faces an IEEE template legitimately embeds alongside the body font.
ALLOWED_FONT_HINTS = ("timesnewroman", "symbol", "cmsy", "cmmi", "cmex", "msam", "msbm",
                      "stix", "dejavusans-oblique")
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI", "XII"]


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2010", "-").replace("\u2011", "-"))


def _column_text(page) -> str:
    """Page text in reading order for a two-column layout.

    PyMuPDF's sort=True orders blocks by position on the page, which interleaves the
    two columns of an IEEE template line by line. That turns an abstract into the
    abstract plus the start of the body, and makes table captions look out of order.
    Blocks are split at the page midpoint and each column read top to bottom instead.
    A block spanning both columns, such as a full-width title, stays ahead of them.
    """
    blocks = [b for b in page.get_text("blocks") if (b[4] or "").strip()]
    mid = page.rect.width / 2
    full, left, right = [], [], []
    for b in blocks:
        x0, y0, x1 = b[0], b[1], b[2]
        if x0 < mid and x1 > mid:
            full.append((y0, b[4]))
        elif x0 < mid:
            left.append((y0, b[4]))
        else:
            right.append((y0, b[4]))
    ordered = ([t for _, t in sorted(full)]
               + [t for _, t in sorted(left)]
               + [t for _, t in sorted(right)])
    return _norm(" ".join(ordered))


def _run_reviewer_audit(pdf: Path, thesis: Path | None) -> list[str]:
    if not REVIEWER_AUDIT.exists():
        return [f"reviewer audit missing at {REVIEWER_AUDIT.relative_to(ROOT)}"]
    cmd = [sys.executable, str(REVIEWER_AUDIT), str(pdf)]
    if thesis:
        cmd += ["--thesis", str(thesis)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    sys.stdout.write(proc.stdout)
    if proc.stderr.strip():
        sys.stderr.write(proc.stderr)
    return [line.strip()[len("CHECK:"):].strip()
            for line in proc.stdout.splitlines() if line.strip().startswith("CHECK:")]


def _font_check(doc) -> list[str]:
    fonts = set()
    for page in doc:
        fonts.update(f[3] for f in page.get_fonts())
    stray = [f for f in sorted(fonts)
             if not any(hint in f.lower().replace(" ", "") for hint in ALLOWED_FONT_HINTS)]
    if stray:
        return [f"Non-Times face embedded: {stray}. LibreOffice substitutes Liberation "
                f"Serif when Times New Roman is absent; export from Word or install the "
                f"font, then rerun."]
    return []


def _references_last_page(pages: list[str]) -> list[str]:
    if not pages:
        return ["No pages to inspect"]
    last = pages[-1]
    if "REFERENCES" not in last.upper():
        return ["Last page carries no reference list"]
    before = last.upper().split("REFERENCES", 1)[0]
    # A running header or the tail of a column is fine; a section of body text is not.
    if len(before.split()) > 40:
        return [f"Last page holds {len(before.split())} words before REFERENCES; "
                "the checklist wants references alone on the final page"]
    return []


def _abstract_and_keywords(text: str) -> list[str]:
    notes = []
    m = re.search(r"Abstract[\u2014\u2013:\-\s]+(.*?)(?:Index Terms|Keywords)", text,
                  re.IGNORECASE | re.DOTALL)
    if not m:
        notes.append("Abstract not located between 'Abstract' and 'Index Terms'")
    else:
        n_words = len(m.group(1).split())
        if n_words > 300:
            notes.append(f"Abstract is {n_words} words, over the 300-word limit")

    k = re.search(r"(?:Index Terms|Keywords)[\u2014\u2013:\-\s]+(.*?)(?:\.|I\.\s)", text,
                  re.IGNORECASE | re.DOTALL)
    if not k:
        notes.append("Keyword list not located")
    else:
        keywords = [part for part in re.split(r"[,;]", k.group(1)) if part.strip()]
        if len(keywords) > 5:
            notes.append(f"{len(keywords)} keywords listed, over the limit of 5")
    return notes


def _sequential(labels: list[str], kind: str) -> list[str]:
    if not labels:
        return [f"No {kind} labels found"]
    seen = list(dict.fromkeys(labels))
    expected = labels_expected = None
    if kind == "table":
        expected = ROMAN[:len(seen)]
    else:
        expected = [str(i) for i in range(1, len(seen) + 1)]
    if seen != expected:
        return [f"{kind.capitalize()} numbering is {seen}, expected {expected}"]
    del labels_expected
    return []


def check(pdf: Path, thesis: Path | None) -> list[str]:
    try:
        import fitz
    except ImportError:
        return ["PyMuPDF is not installed in this interpreter; use .venv-audit"]

    notes = list(_run_reviewer_audit(pdf, thesis))

    with fitz.open(pdf) as doc:
        notes += _font_check(doc)
        pages = [_column_text(p) for p in doc]

    text = " ".join(pages)
    notes += _references_last_page(pages)
    notes += _abstract_and_keywords(text)
    notes += _sequential(re.findall(r"\bTABLE\s+([IVX]+)\b", text), "table")
    notes += _sequential(re.findall(r"\bFig\.\s*(\d+)", text), "figure")
    return notes


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", nargs="?", help="the built submission PDF")
    parser.add_argument("--thesis", help="the dissertation PDF, for the number comparison")
    parser.add_argument("--self-test", action="store_true",
                        help="exercise the text checks without a PDF")
    args = parser.parse_args()

    if args.self_test:
        assert _sequential(["I", "II", "III"], "table") == []
        assert _sequential(["I", "III"], "table")
        assert _sequential(["1", "2", "3"], "figure") == []
        assert _sequential(["2", "1"], "figure")
        assert _abstract_and_keywords(
            "Abstract-- " + "word " * 320 + "Index Terms-- a, b. I. ")
        assert _abstract_and_keywords(
            "Abstract-- short one. Index Terms-- a, b, c, d, e, f. I. ")
        assert _references_last_page(["body", "REFERENCES [1] x"]) == []
        assert _references_last_page(["body", "tail " * 60 + "REFERENCES"])
        assert _sequential(["I", "II", "III", "IV", "V", "VII", "VI"], "table"), (
            "out-of-order roman numerals must still be reported")
        print("self-test passed")
        return 0

    if not args.pdf:
        parser.error("give a PDF, or --self-test")
    pdf = Path(args.pdf)
    if not pdf.exists():
        print(f"ERROR: {pdf} does not exist")
        return 1

    notes = check(pdf, Path(args.thesis) if args.thesis else None)
    print()
    if notes:
        print(f"{len(notes)} item(s) to address:")
        for note in notes:
            print(f"  CHECK: {note}")
        return 1
    print("All checklist items pass.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
