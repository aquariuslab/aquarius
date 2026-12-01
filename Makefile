.PHONY: build native test verify proofs run clean

LOOP_FILE := paper/figures/Aquarius_Loop.mp4
LOOP_URL  := https://zenodo.org/records/24660792/files/Aquarius_Loop.mp4?download=1
UE5_FILE  := paper/figures/Aquarius_Loop_UE5_4K.mp4
UE5_URL   := https://zenodo.org/records/24660792/files/Aquarius_Loop_UE5_4K.mp4?download=1

build:
	npm run build

test:
	npm test

verify:
	@if [ ! -f "$(LOOP_FILE)" ]; then \
		mkdir -p "$$(dirname "$(LOOP_FILE)")"; \
		curl -fsSL -o "$(LOOP_FILE).tmp" "$(LOOP_URL)" && mv "$(LOOP_FILE).tmp" "$(LOOP_FILE)"; \
	fi
	@if [ ! -f "$(UE5_FILE)" ]; then \
		mkdir -p "$$(dirname "$(UE5_FILE)")"; \
		curl -fsSL -o "$(UE5_FILE).tmp" "$(UE5_URL)" && mv "$(UE5_FILE).tmp" "$(UE5_FILE)"; \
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

native:
	$(MAKE) -C native all

clean-native:
	$(MAKE) -C native clean
