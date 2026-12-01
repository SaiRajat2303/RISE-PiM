// rise_added_only.v -- ONLY the logic RISE-PIM adds on top of a pLUTo match
// array (area/timing attribution). Inputs are the raw per-element match
// signals that pLUTo's comparators already produce.
//   * sweep counter + busy FSM
//   * MC bitmask (one "served" bit per element) and its gating
//   * OR reduction  -> row_enable (gates the activation)
//   * AND reduction -> done       (early exit)
`default_nettype none
module rise_added_only #(
    parameter integer NUM_ELEMS = 64,
    parameter integer IDX_W     = 9
) (
    input  wire                 clk,
    input  wire                 rst_n,
    input  wire                 start,
    input  wire [NUM_ELEMS-1:0] match_raw,   // from the shared comparators
    input  wire [NUM_ELEMS-1:0] elem_valid,
    output reg  [IDX_W-1:0]     row_index,
    output wire                 row_enable,
    output wire [NUM_ELEMS-1:0] matchline,
    output wire                 done,
    output reg                  busy
);
    reg  [NUM_ELEMS-1:0] served_q;
    wire [NUM_ELEMS-1:0] match      = match_raw & elem_valid & ~served_q;
    wire [NUM_ELEMS-1:0] served_nxt = served_q | match;
    assign matchline  = match & {NUM_ELEMS{busy}};
    assign row_enable = (|match) & busy;
    wire all_served   = &(served_nxt | ~elem_valid);
    assign done       = all_served & busy;
    wire last_row     = &row_index;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy <= 1'b0; row_index <= {IDX_W{1'b0}};
            served_q <= {NUM_ELEMS{1'b0}};
        end else if (start && !busy) begin
            busy <= 1'b1; row_index <= {IDX_W{1'b0}};
            served_q <= {NUM_ELEMS{1'b0}};
        end else if (busy) begin
            served_q <= served_nxt;
            if (done || last_row) begin
                busy <= 1'b0; row_index <= {IDX_W{1'b0}};
            end else row_index <= row_index + 1'b1;
        end
    end
endmodule
`default_nettype wire
