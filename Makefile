IMAGE := yubi-illiquid-val

.PHONY: run build test demo local clean

# One command: build the pinned container, run tests + end-to-end demo
run: build
	docker run --rm -v "$(CURDIR)/output:/app/output" $(IMAGE)

build:
	docker build -t $(IMAGE) .

# Without Docker (Python 3.13 venv)
local:
	python -m venv .venv && .venv/bin/pip install --no-deps -r requirements.lock
	.venv/bin/python -m pytest && PYTHONPATH=src .venv/bin/python -m illiquid_val demo

test:
	PYTHONPATH=src python -m pytest

demo:
	PYTHONPATH=src python -m illiquid_val demo

clean:
	rm -rf output data .venv .pytest_cache
