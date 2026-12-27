PYTHON ?= python
.PHONY: replay test demo
replay:
	OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 $(PYTHON) planner.py --download
test:
	$(PYTHON) -m unittest discover -s tests -v
demo:
	$(PYTHON) review.py --margin 0.40 --cost-per-contact 0.05
