# `manuscript/` — build machinery, no prose

**The chapter sources are not here.** This directory holds the machinery the thesis and
the paper are built *by*, not the text they are built *from*. The prose lives on branch
`revision7-completion`, which has never been pushed to origin.

Everything here was written against the release artifacts, so it works the moment the
sources arrive. Nothing here was reconstructed from the submitted PDF: re-typing 119
pages would introduce transcription drift into the exact text the reviewer wants held to
one canonical source.

## What is here

| Path | What it does | Spec item |
|---|---|---|
| `numbers.json` | 96 keyed numbers, written by `scripts/build_manuscript_numbers.py`. Keys are `artifact.column` | RC-02, RP-01 |
| `build/build.py` | Resolves `{N:key}`, `{T:name}`, `{F:name}`; checks numbering and references | RC-11, RP-01 |
| `paper/tables_paper.py` | Generates paper Tables II, III, IV, VI, VII from artifacts | RP-03 |
| `build/tables.py` | Thesis tables: `realized` (four rows), `survival_all` (fitted headers), `hypotheses` | RC-05, RC-11 |
| `Makefile` | `thesis`, `paper`, `paper-blind`, `check` targets | RC-02, RP-05 |

## What is missing, and what it blocks

| Missing | Blocks |
|---|---|
| `thesis/00_front.md` … `13_back.md` | RC-02, and every Section 4 wording item |
| `build/turnover_breakdown.py` | whatever the thesis used it for; the spec names the file but not its contents, so it was not invented |
| `assets/`, `references.json` | the thesis build |
| `paper/content.py`, `paper/build_paper.py` | RP-01, RP-06 |
| IEEE template | RP-02, RP-05 |

`paper-blind` in the Makefile is written but cannot run until `paper/build_paper.py`
exists; seven of the eleven checks in
[`../docs/audit/paper/anonymity_checklist.md`](../docs/audit/paper/anonymity_checklist.md)
wait on it.

## The rule the machinery enforces

Fail closed. An unresolved `{N:key}` aborts the build, naming the key and the file. It
is never rendered literally, never blanked, never guessed. A document printing
`{N:recovery_c_index}` is embarrassing; one silently printing last month's number is
worse. `tests/test_manuscript_build_r8.py` drives this with synthetic documents, so the
guarantee is tested today rather than when the prose lands.

## One caveat on the Makefile

`make` is not installed on the machine this was written on, so `manuscript/Makefile` is
**committed unexercised**. Its targets were written against the spec and read carefully,
but none has been run. The Python entry points below have all been run and are the
reliable path until someone with `make` confirms the targets.

## Running it

```bash
python -m scripts.build_manuscript_numbers     # refresh numbers.json
python -m manuscript.paper.tables_paper        # regenerate the paper tables
python -m manuscript.build.build check path/to/chapter.md
python -m manuscript.build.build render in.md out.md
```
