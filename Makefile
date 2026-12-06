# Reproduce the submission end to end.
PY ?= python3
PROCS ?= 4

.PHONY: all test sweep jam submission validate clean

all: test submission validate

test:
	$(PY) -m pytest -q tests

sweep:            ## ~5 min on 4 cores: polycrystal constructions for every n
	$(PY) -m sqpack.sweep data/polycrystal_sweep.json 1 31

jam:              ## optional: NPT hard-square Monte Carlo on small n
	PROCS=$(PROCS) $(PY) scripts/run_jamming.py data/jamming.json 60000 6 11 17 18 19 29 37 41 50 54 55 69 71

submission:
	$(PY) -m sqpack.build data/polycrystal_sweep.json data/jamming.json submission.csv

validate:
	$(PY) -m sqpack.validate submission.csv

clean:
	rm -f submission.csv
