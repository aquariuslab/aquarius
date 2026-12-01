# Aquarius Unified Runtime — Portable macOS / Apple Silicon Native Build
#
# Usage from portable release archive or engine worktree:
#   make -C runtime/kernels/metal              # compile all staged Metal & CPU-ref hosts
#   make -C runtime/kernels/metal stacked      # compile stacked_capacity_metal_host & cpu_ref
#   make -C runtime/kernels/metal clean        # remove compiled host binaries

CXX        ?= clang++
SRC_DIR    ?= ../../src
COMMON_DIR ?= ../common
A0_DIR     ?= ../../fixtures/a0-schedule
OUT_DIR    ?= ../../build

CXXFLAGS_COMMON := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter \
  -I$(SRC_DIR) -I$(COMMON_DIR) -I$(A0_DIR)
OBJCXX_FLAGS    := $(CXXFLAGS_COMMON) -fobjc-arc \
  -framework Foundation -framework Metal

RV32_METAL_SRC      := $(wildcard $(SRC_DIR)/rv32_metal_host.mm)
RV32_METAL_A0_SRC   := $(wildcard $(SRC_DIR)/rv32_metal_host_a0.mm)
M1_HIGHLINE_SRC     := $(wildcard $(SRC_DIR)/m1_native_highline_comparator.mm)
STACKED_METAL_SRC   := $(wildcard $(SRC_DIR)/stacked_capacity_metal_host.mm)
STACKED_CPU_REF_SRC := $(wildcard $(SRC_DIR)/stacked_capacity_cpu_ref.cpp)

TARGETS :=
ifneq ($(RV32_METAL_SRC),)
  TARGETS += $(OUT_DIR)/rv32_metal_host
endif
ifneq ($(RV32_METAL_A0_SRC),)
  TARGETS += $(OUT_DIR)/rv32_metal_host_a0
endif
ifneq ($(M1_HIGHLINE_SRC),)
  TARGETS += $(OUT_DIR)/m1_native_highline_comparator
endif
ifneq ($(STACKED_METAL_SRC),)
  TARGETS += $(OUT_DIR)/stacked_capacity_metal_host
endif
ifneq ($(STACKED_CPU_REF_SRC),)
  TARGETS += $(OUT_DIR)/stacked_capacity_cpu_ref
endif

STACKED_TARGETS :=
ifneq ($(STACKED_METAL_SRC),)
  STACKED_TARGETS += $(OUT_DIR)/stacked_capacity_metal_host
endif
ifneq ($(STACKED_CPU_REF_SRC),)
  STACKED_TARGETS += $(OUT_DIR)/stacked_capacity_cpu_ref
endif

.PHONY: all stacked clean

all: $(TARGETS)

stacked: $(STACKED_TARGETS)

$(OUT_DIR):
	mkdir -p $(OUT_DIR)

$(OUT_DIR)/rv32_metal_host: $(SRC_DIR)/rv32_metal_host.mm | $(OUT_DIR)
	$(CXX) $(OBJCXX_FLAGS) $< -o $@

$(OUT_DIR)/rv32_metal_host_a0: $(SRC_DIR)/rv32_metal_host_a0.mm $(SRC_DIR)/a0_schedule_common.h | $(OUT_DIR)
	$(CXX) $(OBJCXX_FLAGS) $< -o $@

$(OUT_DIR)/m1_native_highline_comparator: $(SRC_DIR)/m1_native_highline_comparator.mm | $(OUT_DIR)
	$(CXX) $(OBJCXX_FLAGS) $< -o $@

$(OUT_DIR)/stacked_capacity_metal_host: $(SRC_DIR)/stacked_capacity_metal_host.mm $(COMMON_DIR)/stacked_capacity_abi.h $(COMMON_DIR)/fib200_lut3_extracted.h $(SRC_DIR)/a0_schedule_common.h | $(OUT_DIR)
	$(CXX) $(OBJCXX_FLAGS) $< -o $@

$(OUT_DIR)/stacked_capacity_cpu_ref: $(SRC_DIR)/stacked_capacity_cpu_ref.cpp $(COMMON_DIR)/stacked_capacity_abi.h $(COMMON_DIR)/fib200_lut3_extracted.h | $(OUT_DIR)
	$(CXX) $(CXXFLAGS_COMMON) $< -o $@

clean:
	rm -f $(OUT_DIR)/rv32_metal_host $(OUT_DIR)/rv32_metal_host_a0 \
	      $(OUT_DIR)/m1_native_highline_comparator \
	      $(OUT_DIR)/stacked_capacity_metal_host $(OUT_DIR)/stacked_capacity_cpu_ref
