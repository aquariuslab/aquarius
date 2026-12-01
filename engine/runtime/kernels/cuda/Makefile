# Aquarius Wave 009 — CUDA A0-Contracted Particle RV32 Backend & R05 Harness Makefile
#
# Usage on an operator-approved CUDA host with direct S3 mount:
#   make -C lanes/gpu/cuda                     # single-arch native auto-detect (fast)
#   make -C lanes/gpu/cuda CUDA_ARCH=sm_75     # explicit Tesla T4 build
#   make -C lanes/gpu/cuda CUDA_ARCH=sm_89     # explicit L4 build
#   make -C lanes/gpu/cuda CUDA_ARCH=sm_80     # explicit A100 build
#   make -C lanes/gpu/cuda CUDA_ARCH=all       # multi-arch fatbin (V100/T4/A100/L4/H100)

NVCC             ?= nvcc
CUDA_ARCH        ?= native
AQ_ENABLE_A0_VEC ?= 1
A0_ARTIFACTS_DIR ?= ../../fixtures/a0-schedule
COMMON_DIR       ?= ../common
OUT_DIR          ?= ../../build
TARGET           := $(OUT_DIR)/rv32_cuda_host
SRCS             := rv32_cuda_host.cu
HDRS             := rv32_cuda_common.h rv32_particle_cuda.cuh rv32_particle_cuda_a0_overlay.cuh
STACKED_CU_SRC   := $(wildcard stacked_capacity_cuda_host.cu)
STACKED_TARGET   := $(if $(STACKED_CU_SRC),$(OUT_DIR)/stacked_capacity_cuda_host,)

ifeq ($(CUDA_ARCH),all)
  GENCODE := \
    -gencode arch=compute_70,code=sm_70 \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90
else ifeq ($(CUDA_ARCH),native)
  GENCODE := -arch=native
else
  GENCODE := -gencode arch=compute_$(patsubst sm_%,%,$(CUDA_ARCH)),code=$(CUDA_ARCH)
endif

# Explicit IEEE-754 RN controls preserve Pass H EFT (TwoProd/FastTwoSum) while
# keeping explicit fmaf() calls hardware-fused; never passes invalid --use_fast_math=false.
NVCC_FLAGS := -O3 -std=c++17 $(GENCODE) \
  -DAQ_ENABLE_A0_VEC=$(AQ_ENABLE_A0_VEC) \
  -I$(A0_ARTIFACTS_DIR) -I$(COMMON_DIR) \
  --fmad=false --ftz=false --prec-div=true --prec-sqrt=true \
  --ptxas-options=-v -Xcompiler -Wall,-Wextra

.PHONY: all stacked clean

all: $(TARGET) $(STACKED_TARGET)

stacked: $(OUT_DIR)/stacked_capacity_cuda_host

$(OUT_DIR):
	mkdir -p $(OUT_DIR)

$(TARGET): $(SRCS) $(HDRS) | $(OUT_DIR)
	$(NVCC) $(NVCC_FLAGS) $(SRCS) -o $(TARGET)

$(OUT_DIR)/stacked_capacity_cuda_host: stacked_capacity_cuda_host.cu stacked_capacity_resident.cuh $(COMMON_DIR)/stacked_capacity_abi.h $(COMMON_DIR)/fib200_lut3_extracted.h | $(OUT_DIR)
	$(NVCC) $(NVCC_FLAGS) $< -o $@

clean:
	rm -f $(TARGET) $(OUT_DIR)/stacked_capacity_cuda_host
