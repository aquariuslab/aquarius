# Aquarius 1.2.2 — Reproducible Unreal Engine 5.8.4 4K Visual Regeneration Makefile
#
# Regenerates the published Unreal Engine 5.8.4 4K all-axes seamless loop
# (`Aquarius_Loop_UE5_4K.mp4`) and 4K Plate 03 (`03-aquarius-plate-ue5-4k.{png,jpg}`)
# strictly from the bundle (`../../paper.tex`, `../ue/generate_exact_data.py`, and
# the four Python scripts in this directory):
#   - data       : `../ue/generate_exact_data.py` -> `../ue/data/`, then
#                  `bake_v5_ue_cache.py` -> `data_v5/` (meshes, channels, camera curve,
#                  Theorem A9 parameters, showcase & Plate 03 caches)
#   - project    : creates minimal UE 5.8.4 project (`_build/AquariusUE5/AquariusUE5.uproject`
#                  + `Config/DefaultEngine.ini` with Vulkan HWRT Lumen, MRQ, Niagara, Python)
#   - tests      : builds & renders the three 1080p showcase pass frames (0, 126, 225)
#   - plate03    : builds & renders 4K Plate 03 (`3840x2705`, Spatial 8 x Temporal 4)
#                  -> `../../figures/03-aquarius-plate-ue5-4k.{png,jpg}`
#   - loop-frames: renders 4K UHD frames `0..899` + seam `900` (`3840x2160`,
#                  Spatial 4 x Temporal 4, keyframed camera Motion Blur) via EXR-WPO VAT
#                  (`run_v5_ue5_shard.py` + `ue5_v5_vat_batch.py`)
#   - loop-encode: `ffmpeg` (H.264 High, level 5.2, CRF 15, yuv420p, bt709, 30 fps)
#                  -> `../../figures/Aquarius_Loop_UE5_4K.mp4`
#
# Run from the bundle root (`aquarius/`):
#   make -C visual/ue5 -f MAKE_UE5.mk all UE_EDITOR_CMD=/path/to/UnrealEditor-Cmd
# Or from `aquarius/visual/ue5/`:
#   make -f MAKE_UE5.mk all UE_EDITOR_CMD=/path/to/UnrealEditor-Cmd
#
# Multi-GPU sharding example (render disjoint ranges then run `loop-encode`):
#   make -f MAKE_UE5.mk loop-frames START_FRAME=0   END_FRAME=450 EXTRA_FRAME=-1
#   make -f MAKE_UE5.mk loop-frames START_FRAME=450 END_FRAME=900 EXTRA_FRAME=900
#
# Imported helper module from sibling directory:
#   - `../ue/generate_exact_data.py` (exact paper.tex geometry & flow solvers)

PYTHON        ?= python3
UE_EDITOR_CMD ?= UnrealEditor-Cmd
FFMPEG        ?= ffmpeg

BASE_DATA_DIR := ../ue/data
DATA_DIR      := data_v5
BUILD_DIR     := _build
UE_PROJ_DIR   := $(BUILD_DIR)/AquariusUE5
UE_PROJECT    := $(UE_PROJ_DIR)/AquariusUE5.uproject
TESTS_DIR     := $(BUILD_DIR)/tests_1080p
PLATE03_DIR   := $(BUILD_DIR)/plate03_4k
LOOP_DIR      := $(BUILD_DIR)/loop_4k_frames
FIGURES_DIR   := ../../figures

START_FRAME   ?= 0
END_FRAME     ?= 900
EXTRA_FRAME   ?= 900
BATCH_SIZE    ?= 25
WORKERS       ?= 8
LUMEN_AA_LOOP ?= 4,4
LUMEN_AA_STILL?= 8,4

UE_COMMON_FLAGS := -RenderOffscreen -vulkan -unattended -nop4 -nosplash -NoSound -stdout -FullStdOutLogOutput

.PHONY: all data project tests plate03 loop-frames loop-encode loop clean

all: data project plate03 loop

$(BASE_DATA_DIR)/manifest.json: ../ue/generate_exact_data.py ../../paper.tex
	$(PYTHON) ../ue/generate_exact_data.py

data: $(DATA_DIR)/manifest_v5.json

$(DATA_DIR)/manifest_v5.json: bake_v5_ue_cache.py $(BASE_DATA_DIR)/manifest.json
	$(PYTHON) bake_v5_ue_cache.py \
		--base-data-dir $(BASE_DATA_DIR) \
		--out-dir $(DATA_DIR) \
		--frames 0,126,225 \
		--include-plate03

project: $(UE_PROJECT)

$(UE_PROJECT):
	mkdir -p $(UE_PROJ_DIR)/Config $(UE_PROJ_DIR)/Content/AquariusV5
	printf '%s\n' \
		'{' \
		'  "FileVersion": 3,' \
		'  "EngineAssociation": "5.8",' \
		'  "Category": "",' \
		'  "Description": "Aquarius v5 First-Principles Circulation + Theorem A9",' \
		'  "Plugins": [' \
		'    { "Name": "PythonScriptPlugin", "Enabled": true },' \
		'    { "Name": "EditorScriptingUtilities", "Enabled": true },' \
		'    { "Name": "MovieRenderPipeline", "Enabled": true },' \
		'    { "Name": "Niagara", "Enabled": true },' \
		'    { "Name": "SequencerScripting", "Enabled": true }' \
		'  ]' \
		'}' > $(UE_PROJECT)
	printf '%s\n' \
		'[/Script/Engine.RendererSettings]' \
		'r.DefaultRHI=Vulkan' \
		'r.DynamicGlobalIlluminationMethod=1' \
		'r.ReflectionMethod=1' \
		'r.RayTracing=True' \
		'r.RayTracing.EnableInGame=True' \
		'r.Lumen.HardwareRayTracing=True' \
		'r.Lumen.HardwareRayTracing.LightingMode=2' \
		'r.Lumen.Reflections.HardwareRayTracing=True' \
		'r.Lumen.Reflections.MaxRoughnessToTrace=0.65' \
		'r.Lumen.TranslucencyReflections.FrontLayer.Enable=True' \
		'r.RayTracing.Translucency=True' \
		'r.RayTracing.Translucency.MaxRefractionRays=8' \
		'r.DefaultFeature.MotionBlur=True' \
		'r.MotionBlurQuality=4' \
		'r.DefaultFeature.Bloom=True' \
		'r.BloomQuality=5' \
		'r.VolumetricFog=True' \
		'r.VolumetricFog.GridPixelSize=4' \
		'r.PostProcessAAQuality=6' \
		'r.Tonemapper.Quality=5' \
		'' \
		'[/Script/PythonScriptPlugin.PythonScriptPluginSettings]' \
		'bDeveloperMode=True' > $(UE_PROJ_DIR)/Config/DefaultEngine.ini

tests: data project
	mkdir -p $(TESTS_DIR)
	AQUARIUS_DATA_DIR="$(CURDIR)/$(DATA_DIR)" \
	AQUARIUS_OUT_DIR="$(CURDIR)/$(TESTS_DIR)" \
	AQUARIUS_MRQ_MODE=tests \
	AQUARIUS_RENDER_ENGINE=lumen \
	AQUARIUS_RES=1920x1080 \
	AQUARIUS_FRAMES=0,126,225 \
	AQUARIUS_LUMEN_AA=$(LUMEN_AA_STILL) \
	"$(UE_EDITOR_CMD)" "$(CURDIR)/$(UE_PROJECT)" $(UE_COMMON_FLAGS) \
		-ExecutePythonScript="$(CURDIR)/ue5_build_and_mrq.py"
	"$(UE_EDITOR_CMD)" "$(CURDIR)/$(UE_PROJECT)" -game $(UE_COMMON_FLAGS) \
		-MoviePipelineConfig="/Game/AquariusV5/MRQ_V5_tests.MRQ_V5_tests" \
		-ResX=1920 -ResY=1080 -Windowed

plate03: data project
	mkdir -p $(PLATE03_DIR) $(FIGURES_DIR)
	AQUARIUS_DATA_DIR="$(CURDIR)/$(DATA_DIR)" \
	AQUARIUS_OUT_DIR="$(CURDIR)/$(PLATE03_DIR)" \
	AQUARIUS_MRQ_MODE=plate03 \
	AQUARIUS_RENDER_ENGINE=lumen \
	AQUARIUS_RES=3840x2705 \
	AQUARIUS_LUMEN_AA=$(LUMEN_AA_STILL) \
	"$(UE_EDITOR_CMD)" "$(CURDIR)/$(UE_PROJECT)" $(UE_COMMON_FLAGS) \
		-ExecutePythonScript="$(CURDIR)/ue5_build_and_mrq.py"
	"$(UE_EDITOR_CMD)" "$(CURDIR)/$(UE_PROJECT)" -game $(UE_COMMON_FLAGS) \
		-MoviePipelineConfig="/Game/AquariusV5/MRQ_V5_plate03.MRQ_V5_plate03" \
		-ResX=3840 -ResY=2705 -Windowed
	cp $(PLATE03_DIR)/03-aquarius-plate-v5-lumen.png $(FIGURES_DIR)/03-aquarius-plate-ue5-4k.png
	$(FFMPEG) -y -v error -i $(FIGURES_DIR)/03-aquarius-plate-ue5-4k.png -qscale:v 2 $(FIGURES_DIR)/03-aquarius-plate-ue5-4k.jpg

loop-frames: data project
	mkdir -p $(LOOP_DIR)
	$(PYTHON) run_v5_ue5_shard.py \
		--ue-editor "$(UE_EDITOR_CMD)" \
		--uproject "$(CURDIR)/$(UE_PROJECT)" \
		--data-dir "$(CURDIR)/$(DATA_DIR)" \
		--out-dir "$(CURDIR)/$(LOOP_DIR)" \
		--start-frame $(START_FRAME) \
		--end-frame $(END_FRAME) \
		--extra-frame $(EXTRA_FRAME) \
		--res 3840x2160 \
		--lumen-aa $(LUMEN_AA_LOOP) \
		--batch-size $(BATCH_SIZE) \
		--workers $(WORKERS) \
		--shard-name ue5_v5_4k

loop-encode:
	mkdir -p $(FIGURES_DIR)
	$(FFMPEG) -y -v error \
		-framerate 30 \
		-start_number 0 \
		-i $(LOOP_DIR)/frame_%04d.png \
		-frames:v 900 \
		-c:v libx264 -profile:v high -level:v 5.2 -crf 15 -preset medium \
		-pix_fmt yuv420p \
		-colorspace bt709 -color_primaries bt709 -color_trc bt709 \
		-movflags +faststart \
		$(FIGURES_DIR)/Aquarius_Loop_UE5_4K.mp4
	$(FFMPEG) -v error -i $(FIGURES_DIR)/Aquarius_Loop_UE5_4K.mp4 -f null -

loop: loop-frames loop-encode

clean:
	rm -rf $(BUILD_DIR)
