IMAGE ?= apms:1.0.0
PY ?= python3
export PYTHONPATH := src
export PYTHONHASHSEED := 0

.PHONY: run build docker-run local test stress bench clean

## One command: build the pinned image (runs the test suite as a build gate) and execute
## the 50-client / 504-day simulation end-to-end. Artefacts land in ./reports.
run: build docker-run

build:
	docker build -t $(IMAGE) .

docker-run:
	mkdir -p reports && chmod 777 reports
	docker run --rm -v "$(CURDIR)/reports:/app/reports" $(IMAGE)

## Same pipeline without Docker (Python >= 3.11, stdlib only).
local: test
	$(PY) -m apms run --out reports

test:
	$(PY) -m unittest discover -s tests -t . -v

stress:
	$(PY) -m apms stress --seeds 3 --out reports

bench:
	$(PY) -m apms bench --sizes 50 100 200 500

clean:
	rm -rf reports .pytest_cache build *.egg-info
	find . -name __pycache__ -type d -exec rm -rf {} +
