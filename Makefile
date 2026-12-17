PYTHON ?= python
INPUT ?= data/sample_future.csv
OUTPUT ?= pred.csv
PORT ?= 8000

.PHONY: help setup run predict drift serve test docker-build docker-run

help:
	@echo "Targets:"
	@echo "  make setup                          Install dependencies in active Python env"
	@echo "  make run                            Train, validate, calibrate, and export artifacts"
	@echo "  make predict INPUT=... OUTPUT=...   Generate predictions CSV (job_id,p_fail,decision)"
	@echo "  make drift                          Run validation-week drift report"
	@echo "  make serve                          Start FastAPI server on port $(PORT)"
	@echo "  make test                           Run pytest suite (incl. 1,000-row latency benchmark)"

setup:
	$(PYTHON) -m pip install -r requirements.txt

run:
	$(PYTHON) -m src.train

predict:
	$(PYTHON) -m src.predict --input "$(INPUT)" --output "$(OUTPUT)"

drift:
	$(PYTHON) drift_report.py

serve:
	$(PYTHON) -m uvicorn src.api:app --host 0.0.0.0 --port $(PORT)

test:
	$(PYTHON) -m pytest -v

docker-build:
	docker build -t imdx-early-warning:latest .

docker-run:
	docker run --rm -p $(PORT):8000 imdx-early-warning:latest
