IMAGE_NAME := yubi-challenge-4
PYTHON ?= python

.PHONY: run test build benchmark

build:
	docker build -t $(IMAGE_NAME) .

run: build
	docker run --rm -v "$(CURDIR):/out" $(IMAGE_NAME) python -m src.pipeline --calls 10000 --db /out/audit_results.db --html /out/report.html

benchmark: build
	docker run --rm $(IMAGE_NAME) python -m src.pipeline --benchmark --calls 100000

test:
	$(PYTHON) -m pytest -v
