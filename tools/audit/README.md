# Reviewer audit tools (RC-03)

`thesis_release_audit.py` and `conference_release_audit.py` are Prof. Z. Rachev's
scripts from the 28 December 2026 review, committed **unchanged**. They are kept here
so that the same checks the reviewer ran can be rerun against any future release.

They are audit tools, not part of the pipeline. Nothing in `scripts/` or `src/`
imports them, and no reported number depends on them.

## Environment

Both scripts `import fitz` (PyMuPDF), which is **not** in this repository's frozen
environment and must not be added to it — the reviewer's instruction is to install in a
separate audit environment, so that auditing cannot perturb the study's dependency set.

```
python -m venv .venv-audit
.venv-audit/Scripts/pip install pymupdf pandas numpy pyarrow
```

Because PyMuPDF is absent from the study environment, `--self-test` does not run here.
It has not been executed in this checkout; run it in the audit environment before
relying on either script.

## Use

```
# Dissertation
.venv-audit/Scripts/python tools/audit/thesis_release_audit.py <thesis>.pdf --commit <sha>
.venv-audit/Scripts/python tools/audit/thesis_release_audit.py <thesis>.pdf --principal-csv principal_predictions.csv
.venv-audit/Scripts/python tools/audit/thesis_release_audit.py --self-test

# Conference paper
.venv-audit/Scripts/python tools/audit/conference_release_audit.py <paper>.pdf --thesis <thesis>.pdf
.venv-audit/Scripts/python tools/audit/conference_release_audit.py --self-test
```

Save output under `docs/audit/` (dissertation) and `docs/audit/paper/` (conference).

## Reading the output

The `EXPECTED` manifest in each script holds **candidate** values from the December
response, not values this repository has verified. A `CHECK:` line means "inspect",
not "wrong" — a stale value may be a legitimate historical mention. Do not edit the
manifest to silence a check without recording why in
`docs/revision7_changelog.md`.

The principal CSV must have exactly one row per held-out event, with columns
`event_id, episode, observed, predicted, baseline, fold`, in decimal **percent-log**
returns (Y1 = 100·log(P5/P0)); `baseline` must be the zero forecast. Produce it from
the canonical artifacts; do not hand-edit it.

The paired cluster bootstrap in `thesis_release_audit.py` is a descriptive check with a
fixed seed. It will not reproduce an interval computed under a different seed, and its
tail proportion is deliberately **not** a formally valid p-value.
