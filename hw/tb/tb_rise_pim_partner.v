// ============================================================================
// tb_rise_pim_partner.v -- partner-subarray testbench
//
// Encodes the worked example from the partner-subarray proposal document:
// query vector [1,2,1,1,2,7,3,9,C,1] over a 16-row LUT (IDX_W=4), all
// elements valid. Four controller instances model two partner pairs fed
// the SAME query:
//
//   RANGE pair (the document's odd/even-halves split):
//     p0 owns rows 0-7  : unique owned {1,2,7,3} -> 4 ACTs, sweep 8 ticks
//     p1 owns rows 8-15 : unique owned {9,C}     -> 2 ACTs, sweep 5 ticks
//     pair completes at max(8,5) = 8 ticks
//
//   INTERLEAVED pair (mod-2 variant):
//     p0 owns even rows : unique owned {2,C}     -> 2 ACTs, sweep 7 ticks
//     p1 owns odd rows  : unique owned {1,7,3,9} -> 4 ACTs, sweep 5 ticks
//     pair completes at max(7,5) = 7 ticks  (< range's 8)
//
// Also asserted:
//   * ACT-count invariant: p0+p1 ACTs = 6 = single-sweep K for both pairs
//   * mask-complement trick: initial served masks of a pair XOR to all-1s
//   * AND-join: pair done cycle equals the max of the two sweep lengths
// ============================================================================

`timescale 1ns/1ps

module tb_rise_pim_partner;

    localparam NE = 10;
    localparam IW = 4;

    reg clk = 0, rst_n, start;
    reg [NE*IW-1:0] q;
    reg [NE-1:0]    v;

    // range pair
    wire [IW-1:0] ri_r0, ri_r1;  wire re_r0, re_r1;
    wire [NE-1:0] ml_r0, ml_r1;  wire dn_r0, dn_r1, by_r0, by_r1;
    // interleaved pair
    wire [IW-1:0] ri_i0, ri_i1;  wire re_i0, re_i1;
    wire [NE-1:0] ml_i0, ml_i1;  wire dn_i0, dn_i1, by_i0, by_i1;

    rise_pim_ctrl #(.NUM_ELEMS(NE), .IDX_W(IW), .PARTNER_ID(0),
                    .NUM_PARTNERS(2), .PART_INTERLEAVE(0)) u_r0 (
        .clk(clk), .rst_n(rst_n), .start(start), .query_flat(q),
        .elem_valid(v), .row_index(ri_r0), .row_enable(re_r0),
        .matchline(ml_r0), .done(dn_r0), .busy(by_r0));
    rise_pim_ctrl #(.NUM_ELEMS(NE), .IDX_W(IW), .PARTNER_ID(1),
                    .NUM_PARTNERS(2), .PART_INTERLEAVE(0)) u_r1 (
        .clk(clk), .rst_n(rst_n), .start(start), .query_flat(q),
        .elem_valid(v), .row_index(ri_r1), .row_enable(re_r1),
        .matchline(ml_r1), .done(dn_r1), .busy(by_r1));
    rise_pim_ctrl #(.NUM_ELEMS(NE), .IDX_W(IW), .PARTNER_ID(0),
                    .NUM_PARTNERS(2), .PART_INTERLEAVE(1)) u_i0 (
        .clk(clk), .rst_n(rst_n), .start(start), .query_flat(q),
        .elem_valid(v), .row_index(ri_i0), .row_enable(re_i0),
        .matchline(ml_i0), .done(dn_i0), .busy(by_i0));
    rise_pim_ctrl #(.NUM_ELEMS(NE), .IDX_W(IW), .PARTNER_ID(1),
                    .NUM_PARTNERS(2), .PART_INTERLEAVE(1)) u_i1 (
        .clk(clk), .rst_n(rst_n), .start(start), .query_flat(q),
        .elem_valid(v), .row_index(ri_i1), .row_enable(re_i1),
        .matchline(ml_i1), .done(dn_i1), .busy(by_i1));

    always #5 clk = ~clk;

    integer act_r0, act_r1, act_i0, act_i1;
    integer tk_r0, tk_r1, tk_i0, tk_i1;
    integer pair_r_ticks, pair_i_ticks, tick, errors;

    task check(input [127:0] name, input integer got, input integer exp);
        if (got !== exp) begin
            $display("  ** FAIL %0s: got %0d expected %0d", name, got, exp);
            errors = errors + 1;
        end else begin
            $display("     ok   %0s = %0d", name, got);
        end
    endtask

    initial begin
        errors = 0; start = 0; rst_n = 0; q = 0; v = 0;
        // query [1,2,1,1,2,7,3,9,C,1]  (element 0 first)
        q = {4'd1, 4'hC, 4'd9, 4'd3, 4'd7, 4'd2, 4'd1, 4'd1, 4'd2, 4'd1};
        v = {NE{1'b1}};
        repeat (3) @(negedge clk); rst_n = 1;
        @(negedge clk); start = 1;
        @(negedge clk); start = 0;

        // mask-complement trick: initial served masks XOR to all-1s
        if ((u_r0.served_q ^ u_r1.served_q) !== {NE{1'b1}}) begin
            $display("  ** FAIL range-pair mask complement"); errors = errors+1;
        end else $display("     ok   range-pair init masks are complements");
        if ((u_i0.served_q ^ u_i1.served_q) !== {NE{1'b1}}) begin
            $display("  ** FAIL intlv-pair mask complement"); errors = errors+1;
        end else $display("     ok   intlv-pair init masks are complements");

        act_r0=0; act_r1=0; act_i0=0; act_i1=0;
        tk_r0=0;  tk_r1=0;  tk_i0=0;  tk_i1=0;
        pair_r_ticks=0; pair_i_ticks=0; tick=0;

        while (by_r0 | by_r1 | by_i0 | by_i1) begin
            tick = tick + 1;
            if (by_r0) begin tk_r0=tick; if (re_r0) act_r0=act_r0+1; end
            if (by_r1) begin tk_r1=tick; if (re_r1) act_r1=act_r1+1; end
            if (by_i0) begin tk_i0=tick; if (re_i0) act_i0=act_i0+1; end
            if (by_i1) begin tk_i1=tick; if (re_i1) act_i1=act_i1+1; end
            if (by_r0 | by_r1) pair_r_ticks = tick;   // AND-join = max
            if (by_i0 | by_i1) pair_i_ticks = tick;
            @(negedge clk);
        end

        $display("RANGE pair (document's split):");
        check("p0 ACTs (rows 1,2,3,7)", act_r0, 4);
        check("p0 sweep ticks",         tk_r0,  8);
        check("p1 ACTs (rows 9,C)",     act_r1, 2);
        check("p1 sweep ticks",         tk_r1,  5);
        check("pair join (max ticks)",  pair_r_ticks, 8);
        $display("INTERLEAVED pair (mod-2 variant):");
        check("p0 ACTs (rows 2,C)",     act_i0, 2);
        check("p0 sweep ticks",         tk_i0,  7);
        check("p1 ACTs (rows 1,3,7,9)", act_i1, 4);
        check("p1 sweep ticks",         tk_i1,  5);
        check("pair join (max ticks)",  pair_i_ticks, 7);
        $display("Invariants:");
        check("range ACT total = K",    act_r0 + act_r1, 6);
        check("intlv ACT total = K",    act_i0 + act_i1, 6);

        if (errors == 0) $display("ALL PARTNER TESTS PASSED");
        else             $display("%0d PARTNER TEST(S) FAILED", errors);
        $finish;
    end

endmodule
