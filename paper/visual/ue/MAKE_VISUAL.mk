# Aquarius 1.2.0 — Reproducible Visual Regeneration Makefile
#
# Regenerates every published 1.2.0 visual strictly from the bundle alone
# (`paper.tex` + the four scripts in this directory):
#   - data       : `generate_exact_data.py` -> `data/`
#   - plate03    : `render_v4_loop.py --mode plate03` -> `../../figures/03-aquarius-plate.{png,jpg}`
#   - closeups   : `render_closeups_4k.py` -> `../../figures/04..06-aquarius-*.{png,jpg}`
#   - loop-frames: `render_v4_loop.py --mode loop` -> `_build/loop_frames/frame_0000..0900.png`
#   - loop-encode: `ffmpeg` (H.264 High, CRF 15, yuv420p, bt709, 30 fps) -> `../../figures/Aquarius_Loop.mp4`
#
# Run from the bundle root (`aquarius/`):
#   make -C visual/ue -f MAKE_VISUAL.mk all
# Or from `aquarius/visual/ue/`:
#   make -f MAKE_VISUAL.mk all
#
# Override executables or Cycles compute backend as needed:
#   make -C visual/ue -f MAKE_VISUAL.mk all BLENDER=blender DEVICE=OPTIX
#   make -C visual/ue -f MAKE_VISUAL.mk all BLENDER=blender DEVICE=CUDA
#   make -C visual/ue -f MAKE_VISUAL.mk all BLENDER=blender DEVICE=METAL
#
# Imported helper modules in this directory:
#   - `generate_exact_data.py` (imported by `render_v4_loop.py` and `render_closeups_4k.py`)
#   - `blender_lookdev.py`     (imported by `render_v4_loop.py` and `render_closeups_4k.py`)

PYTHON      ?= python3
BLENDER     ?= blender
FFMPEG      ?= ffmpeg
DEVICE      ?= OPTIX

DATA_DIR    := data
BUILD_DIR   := _build
FIGURES_DIR := ../../figures
EVIDENCE_DIR:= ../../evidence

PLATE03_DIR := $(BUILD_DIR)/plate03
CLOSEUP_DIR := $(BUILD_DIR)/closeups
LOOP_DIR    := $(BUILD_DIR)/loop_frames

.PHONY: all data plate03 closeups loop-frames loop-encode loop clean

all: data plate03 closeups loop

data: $(DATA_DIR)/manifest.json

$(DATA_DIR)/manifest.json: generate_exact_data.py ../../paper.tex
	$(PYTHON) generate_exact_data.py

plate03: data
	mkdir -p $(PLATE03_DIR) $(FIGURES_DIR) $(EVIDENCE_DIR)
	$(BLENDER) -b -P render_v4_loop.py -- \
		--mode plate03 \
		--data-dir $(DATA_DIR) \
		--out-dir $(PLATE03_DIR) \
		--res 3840x2705 \
		--samples 192 \
		--device $(DEVICE) \
		--shard-name plate03_v4
	cp $(PLATE03_DIR)/03-aquarius-plate.png $(FIGURES_DIR)/03-aquarius-plate.png
	$(FFMPEG) -y -v error -i $(FIGURES_DIR)/03-aquarius-plate.png -qscale:v 2 $(FIGURES_DIR)/03-aquarius-plate.jpg
	cp $(PLATE03_DIR)/aquarius_plate_receipt.json $(EVIDENCE_DIR)/aquarius_plate_receipt.json

closeups: data
	mkdir -p $(CLOSEUP_DIR) $(FIGURES_DIR) $(EVIDENCE_DIR)
	$(BLENDER) -b -P render_closeups_4k.py -- \
		--data-dir $(DATA_DIR) \
		--out-dir $(CLOSEUP_DIR) \
		--shots equator,pole,oblique \
		--res 3840x2705 \
		--samples-equator 256 \
		--samples-other 192 \
		--device $(DEVICE)
	for name in 04-aquarius-equator 05-aquarius-pole 06-aquarius-oblique; do \
		cp $(CLOSEUP_DIR)/$$name.png $(FIGURES_DIR)/$$name.png; \
		$(FFMPEG) -y -v error -i $(FIGURES_DIR)/$$name.png -qscale:v 2 $(FIGURES_DIR)/$$name.jpg; \
	done
	for name in aquarius_equator_receipt aquarius_pole_receipt aquarius_oblique_receipt; do \
		cp $(CLOSEUP_DIR)/$$name.json $(EVIDENCE_DIR)/$$name.json; \
	done

loop-frames: data
	mkdir -p $(LOOP_DIR)
	$(BLENDER) -b -P render_v4_loop.py -- \
		--mode loop \
		--data-dir $(DATA_DIR) \
		--out-dir $(LOOP_DIR) \
		--start-frame 0 \
		--end-frame 900 \
		--extra-frame 900 \
		--skip-existing \
		--res 1920x1080 \
		--samples 36 \
		--adaptive-threshold 0.032 \
		--transparent-bounces 32 \
		--max-bounces 8 \
		--transmission-bounces 8 \
		--volume-step-rate 2.8 \
		--device $(DEVICE) \
		--shard-name loop_v4

loop-encode:
	mkdir -p $(FIGURES_DIR)
	$(FFMPEG) -y -v error \
		-framerate 30 \
		-start_number 0 \
		-i $(LOOP_DIR)/frame_%04d.png \
		-frames:v 900 \
		-c:v libx264 -profile:v high -crf 15 -preset slow \
		-pix_fmt yuv420p \
		-colorspace bt709 -color_primaries bt709 -color_trc bt709 \
		-movflags +faststart \
		$(FIGURES_DIR)/Aquarius_Loop.mp4
	$(FFMPEG) -v error -i $(FIGURES_DIR)/Aquarius_Loop.mp4 -f null -

loop: loop-frames loop-encode

clean:
	rm -rf $(BUILD_DIR)
