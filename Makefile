PY ?= python3
TYPST ?= typst

.PHONY: smoke width samples noise analyze pdf report ingest all clean

smoke:           ## 2-minute sanity check (CPU ok)
	PYTHONPATH=src $(PY) -m dd.run --stage smoke

width:           ## main sweep: 11 widths x 2 seeds, 100 epochs (GPU, ~90 min)
	PYTHONPATH=src $(PY) -m dd.run --stage width --epochs 100 --seeds 2

samples:         ## sample-size sweep: 6 sizes x 2 seeds (GPU, ~55 min)
	PYTHONPATH=src $(PY) -m dd.run --stage samples --epochs 100 --seeds 2

noise:           ## optional: 20% label noise across widths (GPU, ~45 min)
	PYTHONPATH=src $(PY) -m dd.run --stage noise --epochs 100

analyze:         ## summary tables, figures, report/generated.typ
	PYTHONPATH=src $(PY) -m dd.analyze

pdf:             ## headless Chrome: report/report.html -> report/report.pdf (offline)
	PYTHONPATH=src $(PY) -m dd.render_html

report: analyze  ## alternative: compile the Typst source (needs typst installed)
	cd report && $(TYPST) compile --root .. report.typ

ingest:          ## take Kaggle artifacts: make ingest DIR=<folder with results/ and figures/>
	@test -n "$(DIR)" || { echo "usage: make ingest DIR=<folder holding results/ and figures/>"; exit 1; }
	@cp -R "$(DIR)/results/." results/ 2>/dev/null || true
	@cp -R "$(DIR)/figures/." figures/ 2>/dev/null || true
	@echo "ingested:" && ls results figures
	@$(MAKE) analyze
	@$(MAKE) pdf

all: analyze pdf

clean:
	rm -f results/*.csv results/*.txt figures/*.png
