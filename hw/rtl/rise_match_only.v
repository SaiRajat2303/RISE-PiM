// rise_match_only.v -- the comparator array alone (area/timing attribution).
// This is the block RISE-PIM shares with pLUTo's match logic: one IDX_W-bit
// equality comparator per source-row-buffer element against the row index.
`default_nettype none
module rise_match_only #(
    parameter integer NUM_ELEMS = 64,
    parameter integer IDX_W     = 9
) (
    input  wire [NUM_ELEMS*IDX_W-1:0] query_flat,
    input  wire [IDX_W-1:0]           row_index,
    output wire [NUM_ELEMS-1:0]       match_raw
);
    genvar gi;
    generate
        for (gi = 0; gi < NUM_ELEMS; gi = gi + 1) begin : g_match
            assign match_raw[gi] = (query_flat[gi*IDX_W +: IDX_W] == row_index);
        end
    endgenerate
endmodule
`default_nettype wire
