# Manuscript build (RC-02, RP-05).
#
# Targets that depend on the absent chapter sources stop with a message naming what is
# missing, rather than producing a partial document. A half-built thesis that looks
# finished is the failure mode worth preventing.

PY      ?= python
ROOT    := $(CURDIR)/..
THESIS  := $(CURDIR)/thesis
PAPER   := $(CURDIR)/paper
BUILD   := $(CURDIR)/build
OUTDIR  := $(CURDIR)/out

.PHONY: all numbers tables check thesis paper paper-blind clean sources

all: check

## Regenerate the keyed number file every placeholder resolves against.
numbers:
	cd $(ROOT) && $(PY) -m scripts.build_manuscript_numbers

## Regenerate the paper tables from release artifacts.
tables:
	cd $(ROOT) && $(PY) -m manuscript.paper.tables_paper

## Validate every markdown source: unresolved placeholders, numbering, references.
check: numbers
	@if [ -d "$(THESIS)" ]; then \
	  cd $(ROOT) && $(PY) -m manuscript.build.build check $(THESIS)/*.md; \
	else \
	  echo "no thesis sources; checking the machinery only"; \
	  cd $(ROOT) && $(PY) -m pytest tests/test_manuscript_build_r8.py -q; \
	fi

## Guard used by the document targets.
sources:
	@test -d "$(THESIS)" || { \
	  echo "ERROR: manuscript/thesis/ is absent."; \
	  echo "The chapter sources live on branch revision7-completion, which has not"; \
	  echo "been pushed. See manuscript/README.md."; \
	  exit 1; }

thesis: sources numbers tables
	mkdir -p $(OUTDIR)
	cd $(ROOT) && $(PY) -m manuscript.build.build render \
	    $(THESIS)/thesis.md $(OUTDIR)/thesis.md

paper: numbers tables
	@test -f "$(PAPER)/build_paper.py" || { \
	  echo "ERROR: manuscript/paper/build_paper.py is absent (RP-01)."; exit 1; }
	mkdir -p $(OUTDIR)
	cd $(ROOT) && $(PY) -m manuscript.paper.build_paper --out $(OUTDIR)/paper.pdf

## Blind build for double-blind review (RP-05): neutral file name, empty metadata.
## The anonymity checklist in docs/audit/paper/ lists what must hold afterwards.
paper-blind: numbers tables
	@test -f "$(PAPER)/build_paper.py" || { \
	  echo "ERROR: manuscript/paper/build_paper.py is absent (RP-01)."; exit 1; }
	mkdir -p $(OUTDIR)
	cd $(ROOT) && $(PY) -m manuscript.paper.build_paper \
	    --blind --out $(OUTDIR)/SCSE2027_submission.pdf
	cd $(ROOT) && .venv-audit/Scripts/python.exe tools/check_paper_pdf.py \
	    $(OUTDIR)/SCSE2027_submission.pdf

clean:
	rm -rf $(OUTDIR)
