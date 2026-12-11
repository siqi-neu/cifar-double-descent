PY ?= python3
TYPST ?= typst

.PHONY: smoke width samples noise analyze pdf report all clean

smoke:           ## 2-minute sanity check (CPU ok)
	PYTHONPATH=src $(PY) -m dd.run --stage smoke

width:           ## main sweep: 9 widths x 2 seeds, 100 epochs (GPU, ~100 min)
	PYTHONPATH=src $(PY) -m dd.run --stage width --epochs 100 --seeds 2

samples:         ## sample-size sweep: 6 sizes x 2 seeds (GPU, ~40 min)
	PYTHONPATH=src $(PY) -m dd.run --stage samples --epochs 100 --seeds 2

noise:           ## optional: 20% label noise across widths
	PYTHONPATH=src $(PY) -m dd.run --stage noise --epochs 100

analyze:         ## summary tables, figures, report/values.typ
	PYTHONPATH=src $(PY) -m dd.analyze

pdf:             ## 用无头 Chrome 打印 report/report.html -> report/report.pdf（无需网络）
	PYTHONPATH=src $(PY) -m dd.render_html

report: analyze  ## 备选：用 Typst 编译（需已安装 typst，且 report.typ 数据来自 generated.typ）
	cd report && $(TYPST) compile --root .. report.typ

all: analyze pdf

clean:
	rm -f results/*.csv results/*.txt figures/*.png
