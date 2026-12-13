# S1 SoC - reference model, RTL verification and synthesis
#
#   make test      golden-model unit tests + RTL vs golden-model simulation
#   make lint      Verilator lint of all RTL
#   make faults    fault injection: every injected RTL bug must be caught
#   make synth     Yosys generic synthesis -> synth/area_report.md
#   make experiments  numerical experiments (writes results/)
#   make perf      SoC performance / area / power model
#   make colab-train  train the experiments on a Google Colab GPU (colab/README.md)
#
# Needs: python3 (numpy, pytest; torch for experiments), iverilog, verilator, yosys

PY      ?= python3
IVERILOG ?= iverilog -g2012
VVP     ?= vvp -n
BUILD   := build
VEC     := $(BUILD)/vec
SIM     := $(BUILD)/sim

RTL_CORE := rtl/s1_decode.v rtl/s1_decode16.v rtl/s1_bdu16.v rtl/s1_aacc.v rtl/s1_fx2fp32.v
TBS      := bdu16 aacc xacc fwht16 rng quant16 tile

tb_deps_bdu16   := rtl/s1_bdu16.v rtl/s1_decode16.v rtl/s1_decode.v
tb_deps_aacc    := rtl/s1_aacc.v rtl/s1_fx2fp32.v
tb_deps_xacc    := rtl/s1_xacc.v
tb_deps_fwht16  := rtl/s1_fwht16.v
tb_deps_rng     := rtl/s1_rng.v
tb_deps_quant16 := rtl/s1_quant16.v
tb_deps_tile    := rtl/s1_tile.v $(RTL_CORE)

.PHONY: all test model-test vectors sim lint faults synth experiments perf colab-train clean

all: test

test: model-test sim

model-test:
	$(PY) -m pytest model/tests -q

$(VEC)/counts.vh: tb/gen_vectors.py model/s1/hw.py
	$(PY) tb/gen_vectors.py

vectors: $(VEC)/counts.vh

.SECONDEXPANSION:
$(SIM)/%: tb/tb_%.v $(VEC)/counts.vh $$(tb_deps_%)
	@mkdir -p $(SIM)
	$(IVERILOG) -I $(VEC) -o $@ $< $(tb_deps_$*)

sim: $(addprefix $(SIM)/,$(TBS))
	@fail=0; cd tb && for t in $(TBS); do \
	  out=$$($(VVP) ../$(SIM)/$$t | grep '^tb_'); echo "$$out"; \
	  echo "$$out" | grep -q PASS || fail=1; done; \
	if [ $$fail -ne 0 ]; then echo "RTL SIMULATION FAILED"; exit 1; fi; \
	echo "all RTL testbenches passed"

lint:
	verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL --top-module s1_tile rtl/s1_tile.v $(RTL_CORE)
	verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL rtl/s1_quant16.v
	verilator --lint-only -Wall -Wno-DECLFILENAME -Wno-UNUSEDSIGNAL rtl/s1_xacc.v
	verilator --lint-only -Wall -Wno-DECLFILENAME rtl/s1_fwht16.v
	verilator --lint-only -Wall -Wno-DECLFILENAME rtl/s1_rng.v
	@echo "lint clean"

faults: vectors
	$(PY) tb/fault_injection.py

synth:
	$(PY) synth/run_synth.py

experiments:
	$(PY) model/experiments/formats_snr.py
	$(PY) model/experiments/train_charlm.py
	$(PY) model/experiments/kv_compress.py

perf:
	$(PY) model/perf/perf_model.py

colab-train:
	colab/train_on_colab.sh

clean:
	rm -rf $(BUILD)
