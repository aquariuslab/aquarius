.PHONY: build test verify proofs run clean

LOOP_FILE := paper/figures/Aquarius_Loop.mp4
LOOP_URL  := https://zenodo.org/records/24639306/files/Aquarius_Loop.mp4?download=1

build:
	npm run build

test:
	npm test

verify:
	@if [ ! -f "$(LOOP_FILE)" ]; then \
		mkdir -p "$$(dirname "$(LOOP_FILE)")"; \
		curl -fsSL -o "$(LOOP_FILE).tmp" "$(LOOP_URL)" && mv "$(LOOP_FILE).tmp" "$(LOOP_FILE)"; \
	fi
	cd paper && python3 verify.py

proofs:
	cd proofs/lean && ( [ -d .lake/packages/mathlib/.lake/build ] || lake exe cache get ) && lake build Reversible
	python3 proofs/swap_check.py
	npm test

run:
	npx aquarius

clean:
	npm --workspace=engine run clean
	rm -f paper/paper.aux paper/paper.log paper/paper.out
