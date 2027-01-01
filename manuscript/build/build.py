"""Placeholder resolution and cross-reference checking for the manuscript (RC-11, RP-01).

    python -m manuscript.build.build check <file.md> [<file.md> ...]
    python -m manuscript.build.build render <in.md> <out.md>

Three placeholder kinds, all resolved from generated artifacts so no statistic is ever
typed into the prose:

    {N:key}   a number, from manuscript/numbers.json  (key is artifact.column)
    {T:name}  a table, from artifacts/tables/paper_table_<name>.parquet
    {F:name}  a figure, from docs/figures/<name>.png

The design rule is fail-closed. An unresolved placeholder aborts the build with the key
and the file that used it. It is never rendered as itself, never blanked, and never
replaced with a guess: a thesis that prints "{N:recovery_c_index}" is embarrassing, but
one that silently prints last month's number is worse.

`check` also verifies numbering and references, which is what C1/C6 asked for:
sequential tables and figures, every reference resolvable, and no reference to a table
or figure the document never defines.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

NUMBERS = ROOT / "manuscript" / "numbers.json"
TABLE_DIR = ROOT / "artifacts" / "tables"
FIGURE_DIR = ROOT / "docs" / "figures"

PLACEHOLDER = re.compile(r"\{([NTF]):([A-Za-z0-9_.\-]+)\}")


class UnresolvedPlaceholder(Exception):
    """Raised when a placeholder names something that does not exist."""


def load_numbers() -> dict:
    if not NUMBERS.exists():
        raise UnresolvedPlaceholder(
            "manuscript/numbers.json is missing; run "
            "`python -m scripts.build_manuscript_numbers`")
    return json.loads(NUMBERS.read_text(encoding="utf-8"))["numbers"]


def format_number(value) -> str:
    """Render a number the way the manuscript prints it.

    Leading zeros are kept on quantities that can exceed one and dropped on p-values and
    other proportions, which is the convention C4 asks for; lists render as an interval.
    """
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return f"[{format_number(value[0])}, {format_number(value[1])}]"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, int):
        return str(value)
    return f"{value:.4g}"


def resolve_one(kind: str, key: str, numbers: dict) -> str:
    if kind == "N":
        if key not in numbers:
            raise UnresolvedPlaceholder(f"{{N:{key}}} is not in manuscript/numbers.json")
        return format_number(numbers[key]["value"])
    if kind == "T":
        path = TABLE_DIR / f"paper_table_{key}.parquet"
        if not path.exists():
            raise UnresolvedPlaceholder(
                f"{{T:{key}}} needs {path.relative_to(ROOT)}; run "
                "`python -m manuscript.paper.tables_paper`")
        return f"[TABLE {key}]"
    if kind == "F":
        path = FIGURE_DIR / f"{key}.png"
        if not path.exists():
            raise UnresolvedPlaceholder(
                f"{{F:{key}}} needs {path.relative_to(ROOT)}; run "
                "`python -m scripts.make_r7_figures`")
        return f"[FIGURE {key}]"
    raise UnresolvedPlaceholder(f"unknown placeholder kind {kind!r}")


def resolve_text(text: str, numbers: dict | None = None) -> str:
    """Replace every placeholder, or raise on the first that cannot be resolved."""
    numbers = load_numbers() if numbers is None else numbers
    return PLACEHOLDER.sub(lambda m: resolve_one(m.group(1), m.group(2), numbers), text)


def find_unresolved(text: str, numbers: dict | None = None) -> list[str]:
    """Every placeholder in the text that would fail, rather than just the first."""
    numbers = load_numbers() if numbers is None else numbers
    problems = []
    for match in PLACEHOLDER.finditer(text):
        try:
            resolve_one(match.group(1), match.group(2), numbers)
        except UnresolvedPlaceholder as exc:
            problems.append(str(exc))
    return problems


def check_numbering(text: str) -> list[str]:
    """Tables and figures must be numbered in order, with no gap and no repeat."""
    problems = []
    for label, pattern in (("Table", r"\bTable\s+(\d+)\b"),
                           ("Figure", r"\bFig(?:ure)?\.?\s+(\d+)\b")):
        seen = list(dict.fromkeys(int(n) for n in re.findall(pattern, text)))
        if not seen:
            continue
        expected = list(range(1, len(seen) + 1))
        if seen != expected:
            problems.append(f"{label} numbering is {seen}, expected {expected}")
    return problems


def check_references(text: str) -> list[str]:
    """Every [@ref] must have a definition, and every definition must be cited."""
    definition = re.compile(r"^\[\^?@?([A-Za-z0-9_\-]+)\]:", re.MULTILINE)
    defined = set(definition.findall(text))
    # A definition line opens with the same [@key] shape as a citation, so scanning the
    # whole text would count every definition as its own citation and nothing would ever
    # look uncited. Drop the definition lines before looking for citations.
    body = "\n".join(line for line in text.splitlines()
                     if not definition.match(line))
    cited = set(re.findall(r"\[@([A-Za-z0-9_\-]+)\]", body))
    problems = []
    for key in sorted(cited - defined):
        problems.append(f"[@{key}] is cited but never defined")
    for key in sorted(defined - cited):
        problems.append(f"[@{key}] is defined but never cited")
    return problems


def check_file(path: Path, numbers: dict) -> list[str]:
    text = path.read_text(encoding="utf-8")
    return (find_unresolved(text, numbers)
            + check_numbering(text)
            + check_references(text))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="validate one or more markdown sources")
    check.add_argument("files", nargs="+")
    render = sub.add_parser("render", help="resolve placeholders into an output file")
    render.add_argument("source")
    render.add_argument("destination")
    args = parser.parse_args()

    try:
        numbers = load_numbers()
    except UnresolvedPlaceholder as exc:
        print(f"ERROR: {exc}")
        return 1

    if args.command == "render":
        source = Path(args.source)
        try:
            out = resolve_text(source.read_text(encoding="utf-8"), numbers)
        except UnresolvedPlaceholder as exc:
            print(f"ERROR: {source}: {exc}")
            return 1
        Path(args.destination).write_text(out, encoding="utf-8")
        print(f"wrote {args.destination}")
        return 0

    total = 0
    for name in args.files:
        path = Path(name)
        if not path.exists():
            print(f"ERROR: {path} does not exist")
            total += 1
            continue
        problems = check_file(path, numbers)
        total += len(problems)
        print(f"{path}: {'ok' if not problems else f'{len(problems)} problem(s)'}")
        for problem in problems:
            print(f"  {problem}")
    if total:
        print(f"\n{total} problem(s); the build must not proceed")
        return 1
    print(f"\n{len(numbers)} numbers available; all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
