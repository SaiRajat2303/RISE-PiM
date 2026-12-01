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
	$(PY) tests/test_query_model.py

demo:              ## RISE-vs-GMC ImgBin demo incl. tFAW-relief result
	$(PY) rise_sim/rise_ext.py

partner-demo:      ## partner-subarray per-query latency demo (range vs interleave)
	$(PY) rise_sim/rise_partner.py

imgbin-real:       ## real-photo ImgBin runs (three images)
	$(PY) examples/run_imgbin_real.py

head-to-head:      ## E1-lite: all pLUTo variants vs RISE + partners on ImgBin
	$(PY) examples/imgbin_head_to_head.py

# ---- paper flow -----------------------------------------------------------
# make paper            regenerate traces + every number/table/figure
# make sync-paper PAPER=/path/to/manuscript   copy them into <PAPER>/generated
# make check-paper PAPER=/path/to/manuscript  verify the manuscript is in sync
traces:            ## all index traces (photos, uniform, LeNet-5 W4A5/W6A6/W8A8)
	$(PY) traces/gen_images.py
	$(PY) traces/gen_uniform.py
	$(PY) traces/gen_lenet.py
	$(PY) traces/gen_lenet.py --w-bits 6 --a-bits 6
	$(PY) traces/gen_lenet.py --w-bits 8 --a-bits 8

paper-results:     ## constants -> evaluation -> macros, tables, figures
	$(PY) flow/make_constants.py
	$(PY) flow/evaluate.py
	$(PY) flow/report.py

paper: traces paper-results   ## everything the manuscript \input's, from scratch

sync-paper:        ## copy results/paper/* into $(PAPER)/generated/
	@test -n "$(PAPER)" || (echo "usage: make sync-paper PAPER=<manuscript folder>"; exit 1)
	mkdir -p "$(PAPER)/generated" && cp results/paper/* "$(PAPER)/generated/"

check-paper:       ## fail if the manuscript is stale or has hand-typed results
	@test -n "$(PAPER)" || (echo "usage: make check-paper PAPER=<manuscript folder>"; exit 1)
	$(PY) flow/check_paper.py "$(PAPER)"

hw-sweep:          ## ASAP7 synthesis sweep (minutes to ~1 h; needs yosys + PDK)
	$(PY) hw/scripts/synth_sweep.py --tops rise_added_only,rise_match_only \
	    --points 64x8,1024x8,1024x9,8192x8,7281x9
	$(PY) hw/scripts/synth_sweep.py --tops rise_pim_ctrl --points 64x8,1024x8,8192x8

hw-sim:            ## functional sim of the control periphery RTL (P=1 + partner pairs)
	iverilog -g2005 -o /tmp/tb hw/tb/tb_rise_pim_ctrl.v hw/rtl/rise_pim_ctrl.v && vvp /tmp/tb
	iverilog -g2005 -o /tmp/tbp hw/tb/tb_rise_pim_partner.v hw/rtl/rise_pim_ctrl.v && vvp /tmp/tbp

hw-synth:          ## ASAP7 synthesis (fetch libs first: hw/scripts/get_asap7.sh)
	sed -e 's|__ELEMS__|$(ELEMS)|' -e 's|__IDXW__|9|' -e 's|rtl/rise_pim_ctrl.v|hw/rtl/rise_pim_ctrl.v|' \
	    -e 's|__LIB__|hw/pdk/asap7/asap7_merged_RVT_TT.lib|g' \
	    -e 's|__OUT__|hw/netlist/rise_pim_ctrl_$(ELEMS).v|' \
	    -e 's|__RPT__|hw/reports/area_$(ELEMS).txt|' hw/syn/synth.ys > /tmp/synth.ys
	mkdir -p hw/netlist hw/reports && yosys -q /tmp/synth.ys

.PHONY: guards demo partner-demo imgbin-real head-to-head hw-sim hw-synth \
        traces paper-results paper sync-paper check-paper hw-sweep
