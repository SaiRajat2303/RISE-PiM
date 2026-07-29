# rise-pim-eval -- top-level targets
PY ?= python3
ELEMS ?= 64

guards:            ## vendor integrity + baseline fidelity + RISE + partner guards
	$(PY) tests/test_vendor_integrity.py
	$(PY) tests/test_fidelity.py
	$(PY) tests/test_partner.py
	$(PY) tests/test_workload_smoke.py
	$(PY) tests/test_barrier_semantics.py
	$(PY) tests/test_real_trace_pipeline.py

demo:              ## RISE-vs-GMC ImgBin demo incl. tFAW-relief result
	$(PY) rise_sim/rise_ext.py

partner-demo:      ## partner-subarray per-query latency demo (range vs interleave)
	$(PY) rise_sim/rise_partner.py

imgbin-real:       ## real-photo ImgBin runs (three images)
	$(PY) examples/run_imgbin_real.py

head-to-head:      ## E1-lite: all pLUTo variants vs RISE + partners on ImgBin
	$(PY) examples/imgbin_head_to_head.py

hw-sim:            ## functional sim of the control periphery RTL (P=1 + partner pairs)
	iverilog -g2005 -o /tmp/tb hw/tb/tb_rise_pim_ctrl.v hw/rtl/rise_pim_ctrl.v && vvp /tmp/tb
	iverilog -g2005 -o /tmp/tbp hw/tb/tb_rise_pim_partner.v hw/rtl/rise_pim_ctrl.v && vvp /tmp/tbp

hw-synth:          ## ASAP7 synthesis (fetch libs first: hw/scripts/get_asap7.sh)
	sed -e 's|__ELEMS__|$(ELEMS)|' -e 's|__IDXW__|9|' \
	    -e 's|__LIB__|hw/pdk/asap7/asap7_merged_RVT_TT.lib|g' \
	    -e 's|__OUT__|hw/netlist/rise_pim_ctrl_$(ELEMS).v|' \
	    -e 's|__RPT__|hw/reports/area_$(ELEMS).txt|' hw/syn/synth.ys > /tmp/synth.ys
	mkdir -p hw/netlist hw/reports && yosys -q /tmp/synth.ys

.PHONY: guards demo partner-demo imgbin-real head-to-head hw-sim hw-synth
