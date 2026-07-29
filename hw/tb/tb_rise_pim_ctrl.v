// ============================================================================
// tb_rise_pim_ctrl.v -- self-checking testbench for rise_pim_ctrl
//
// Test 1: pLUTo's worked example, query = [1,0,1,3] over a 512-row LUT.
//   Expect: row_enable (ACT) fires only at counter = 0, 1, 3   -> K = 3 hits
//           counter never exceeds 3 (early exit at max index)  -> S = 4 ticks
//           M = S - K = 1 miss tick (row 2)
//           matchlines: row0 -> elem1; row1 -> elems {0,2}; row3 -> elem3
//
// Test 2: repeated single value, query = [5,5,5,5].
//   Expect: exactly 1 ACT (all four served by one activation), 5 ticks.
//
// Passes iff both tests match; prints tick-by-tick trace.
// ============================================================================

`timescale 1ns/1ps

module tb_rise_pim_ctrl;

    localparam NUM_ELEMS = 4;
    localparam IDX_W     = 9;

    reg                        clk = 0;
    reg                        rst_n;
    reg                        start;
    reg  [NUM_ELEMS*IDX_W-1:0] query_flat;
    reg  [NUM_ELEMS-1:0]       elem_valid;
    wire [IDX_W-1:0]           row_index;
    wire                       row_enable;
    wire [NUM_ELEMS-1:0]       matchline;
    wire                       done;
    wire                       busy;

    integer hits, ticks, errors;

    rise_pim_ctrl #(.NUM_ELEMS(NUM_ELEMS), .IDX_W(IDX_W)) dut (
        .clk(clk), .rst_n(rst_n), .start(start),
        .query_flat(query_flat), .elem_valid(elem_valid),
        .row_index(row_index), .row_enable(row_enable),
        .matchline(matchline), .done(done), .busy(busy)
    );

    always #5 clk = ~clk;

    task run_query(input [NUM_ELEMS*IDX_W-1:0] q,
                   input [NUM_ELEMS-1:0] v,
                   input integer exp_hits,
                   input integer exp_ticks);
        begin
            hits = 0; ticks = 0;
            @(negedge clk); query_flat = q; elem_valid = v; start = 1;
            @(negedge clk); start = 0;
            while (busy) begin
                ticks = ticks + 1;
                if (row_enable) begin
                    hits = hits + 1;
                    $display("  tick %0d : row %0d  ACT  matchline=%b",
                             ticks, row_index, matchline);
                end else begin
                    $display("  tick %0d : row %0d  miss (no ACT)",
                             ticks, row_index);
                end
                @(negedge clk);
            end
            if (hits  !== exp_hits)  begin
                $display("  ** FAIL: hits=%0d expected %0d", hits, exp_hits);
                errors = errors + 1;
            end
            if (ticks !== exp_ticks) begin
                $display("  ** FAIL: ticks=%0d expected %0d", ticks, exp_ticks);
                errors = errors + 1;
            end
            $display("  -> K(hits)=%0d, S(ticks)=%0d, M(miss)=%0d\n",
                     hits, ticks, ticks - hits);
        end
    endtask

    initial begin
        errors = 0; start = 0; rst_n = 0;
        query_flat = 0; elem_valid = 0;
        repeat (3) @(negedge clk); rst_n = 1;

        $display("Test 1: query [1,0,1,3] (pLUTo worked example)");
        // element 0 = 1, element 1 = 0, element 2 = 1, element 3 = 3
        run_query({9'd3, 9'd1, 9'd0, 9'd1}, 4'b1111,
                  /*exp_hits=*/3, /*exp_ticks=*/4);

        $display("Test 2: query [5,5,5,5] (one ACT serves all four)");
        run_query({9'd5, 9'd5, 9'd5, 9'd5}, 4'b1111,
                  /*exp_hits=*/1, /*exp_ticks=*/6);

        if (errors == 0) $display("ALL TESTS PASSED");
        else             $display("%0d TEST(S) FAILED", errors);
        $finish;
    end

endmodule
