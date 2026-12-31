# Anonymity checklist — SCSE 2027 submission (RP-05)

Double-blind review fails on the small things: a file name, a PDF metadata field, a
repository URL in a footnote. This list is the set of places that have leaked identity in
practice, with the command that checks each one.

Run every check against the **exported** PDF, not the source document. Export rewrites
metadata, and a clean source can still produce a PDF carrying the author's name.

Status column: `pass`, `fail`, or `pending` — `pending` where the check cannot run yet
because the build target does not exist in this checkout.

| # | Check | How | Status |
|---|---|---|---|
| 1 | File name carries no author name | the file is `SCSE2027_submission.pdf` | pending |
| 2 | PDF `author` metadata empty | `pdfinfo SCSE2027_submission.pdf` or `tools/check_paper_pdf.py` | pending |
| 3 | PDF `title` metadata empty or neutral | same | pending |
| 4 | PDF `creator` / `producer` carry no user name | same — Word writes the account name into `creator` | pending |
| 5 | No acknowledgements section | search the built text | pending |
| 6 | No repository URL, no GitHub handle | search for `github`, `Hashan`, the repository name | pending |
| 7 | No supervisor or institution name outside the references | search the built text | pending |
| 8 | Self-citations phrased in the third person | read each citation to the author's own work | pending |
| 9 | Figures carry no file paths or user directories in captions or embedded text | inspect each figure | pending |
| 10 | Supplementary files, if any, are anonymised to the same standard | inspect each | pending |
| 11 | Document properties in the source are cleared before export | Word: File → Info → Inspect Document | pending |

## Why these are `pending`

The blind build target lives in `manuscript/Makefile`, and the `manuscript/` tree is not
in this checkout. Checks 1–7 become runnable the moment the paper is built from source
here; checks 8–11 are read-and-judge steps that no script can close.

`tools/check_paper_pdf.py` already covers checks 2 and 4 by way of the reviewer's audit,
and will report them against any PDF handed to it today:

```
.venv-audit/Scripts/python.exe tools/check_paper_pdf.py SCSE2027_submission.pdf
```

## What the current paper shows

The last run against `SCSE2027_Paper.pdf` is saved in
[check_paper_pdf.txt](check_paper_pdf.txt). It raised no author-metadata finding, so
check 2 passes on that file. That is one check of eleven, on a document that is not the
blind build — it is not evidence that the submission is anonymous.

One finding in that run bears directly on anonymity: the PDF embeds Liberation Serif
rather than Times New Roman, which identifies the build machine as LibreOffice on Linux.
That is weak identifying information, but it is identifying, and the checklist's point is
that weak signals are the ones that get missed.
