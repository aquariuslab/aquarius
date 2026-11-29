.PHONY: all lean visual paper verify clean

TEX := $(shell command -v xelatex 2>/dev/null)
BLENDER := $(shell command -v blender 2>/dev/null)

all: lean visual paper verify

lean:
	cd lean && LEAN_NUM_THREADS=4 lake build Aquarius
	cd lean && LEAN_NUM_THREADS=4 lake env lean Aquarius.lean > ../evidence/lean_axioms.txt

visual:
	$(MAKE) -C visual/ue -f MAKE_VISUAL.mk all BLENDER=$(BLENDER)

paper:
ifneq ($(TEX),)
	xelatex -interaction=nonstopmode -halt-on-error paper.tex
	xelatex -interaction=nonstopmode -halt-on-error paper.tex
	rm -f paper.aux paper.log paper.out
else
	tectonic paper.tex
	rm -f paper.aux paper.log paper.out
endif

verify:
	python3 verify.py

clean:
	rm -f paper.aux paper.log paper.out
	rm -rf figures/_frames
