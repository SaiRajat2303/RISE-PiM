// ============================================================================
// rise_pim_ctrl.v -- RISE-PIM control periphery (paper Fig. 2)
//
// Implements the per-subarray logic added by RISE-PIM on top of a DRAM
// subarray, now with PARTNER-SUBARRAY support (P-way partitioned sweep):
//   * row counter (walks the partition's row indices; START/STRIDE below)
//   * match logic  ML_i = (idx_i == cnt)  (one comparator per element)
//   * OR-tree      row_enable = |ML       (gates the ACT)
//   * MC bitmask   served_i, PRE-INITIALIZED to the complement of this
//                  partition's ownership vector (the "elementwise NOT"
//                  trick: for P=2, partner B's init mask = ~partner A's;
//                  ownership is a slice of each element's index bits)
//   * AND-tree     done = &(served|~valid)  -> per-partner done. The pair
//                  join is one external AND of partner done signals (the
//                  hardwired rung of the fence ladder); the inter-subarray
//                  output merge uses DRAM primitives and is out of scope.
//
// Partitioning (NUM_PARTNERS = P, power of 2; PARTNER_ID = 0..P-1):
//   PART_INTERLEAVE=0 (range): owns indices [ID*N/P, (ID+1)*N/P);
//       counter START = ID*N/P, STRIDE = 1, LAST = START + N/P - 1.
//       Ownership = top log2(P) bits of the element index == ID.
//   PART_INTERLEAVE=1 (mod-P): owns indices with idx % P == ID;
//       counter START = ID, STRIDE = P, LAST = N - P + ID.
//       Ownership = bottom log2(P) bits of the element index == ID.
//   NUM_PARTNERS=1 degenerates to the original single-subarray behavior.
//
// Timing paths of interest are unchanged (T_miss: counter->cmp->OR).
// ============================================================================

`default_nettype none

module rise_pim_ctrl #(
    parameter integer NUM_ELEMS       = 64,
    parameter integer IDX_W           = 9,
    parameter integer PARTNER_ID      = 0,
    parameter integer NUM_PARTNERS    = 1,
    parameter integer PART_INTERLEAVE = 0
) (
    input  wire                        clk,
    input  wire                        rst_n,

    // command interface
    input  wire                        start,       // latch query, begin sweep
    input  wire [NUM_ELEMS*IDX_W-1:0]  query_flat,  // LUT-index query vector
    input  wire [NUM_ELEMS-1:0]        elem_valid,  // live slots in the buffer

    // to the (pLUTo-style) local row decoder
    output reg  [IDX_W-1:0]            row_index,   // current counter value
    output wire                        row_enable,  // gate for ACT (hit tick)

    // to the output-buffer writeback switches
    output wire [NUM_ELEMS-1:0]        matchline,   // per-element write enable

    // status
    output wire                        done,        // early exit fired
    output reg                         busy
);

    // ---- partition constants ------------------------------------------------
    localparam integer NUM_ROWS = (1 << IDX_W);
    localparam integer PW  = (NUM_PARTNERS <= 1) ? 1 : $clog2(NUM_PARTNERS);
    localparam integer START_I = (NUM_PARTNERS <= 1) ? 0 :
        (PART_INTERLEAVE ? PARTNER_ID
                         : PARTNER_ID * (NUM_ROWS / NUM_PARTNERS));
    localparam integer STRIDE_I = (NUM_PARTNERS <= 1) ? 1 :
        (PART_INTERLEAVE ? NUM_PARTNERS : 1);
    localparam integer LAST_I = (NUM_PARTNERS <= 1) ? (NUM_ROWS - 1) :
        (PART_INTERLEAVE ? (NUM_ROWS - NUM_PARTNERS + PARTNER_ID)
                         : (PARTNER_ID * (NUM_ROWS / NUM_PARTNERS)
                            + (NUM_ROWS / NUM_PARTNERS) - 1));
    localparam [IDX_W-1:0] START  = START_I[IDX_W-1:0];
    localparam [IDX_W-1:0] STRIDE = STRIDE_I[IDX_W-1:0];
    localparam [IDX_W-1:0] LAST   = LAST_I[IDX_W-1:0];

    // ---- input query buffer (latched on start) -----------------------------
    reg [NUM_ELEMS*IDX_W-1:0] query_q;
    reg [NUM_ELEMS-1:0]       valid_q;

    // ---- ownership: does element gi's index fall in this partition? --------
    // (evaluated on the raw inputs so the served mask can be pre-initialized
    //  in the same cycle the query is latched)
    wire [NUM_ELEMS-1:0] owned_in;
    genvar gi;
    generate
        for (gi = 0; gi < NUM_ELEMS; gi = gi + 1) begin : g_own
            if (NUM_PARTNERS <= 1) begin : g_own1
                assign owned_in[gi] = 1'b1;
            end else if (PART_INTERLEAVE) begin : g_own_il
                assign owned_in[gi] =
                    (query_flat[gi*IDX_W +: PW] == PARTNER_ID[PW-1:0]);
            end else begin : g_own_rg
                assign owned_in[gi] =
                    (query_flat[gi*IDX_W + (IDX_W-PW) +: PW]
                     == PARTNER_ID[PW-1:0]);
            end
        end
    endgenerate

    // ---- match logic: one IDX_W-bit equality comparator per element --------
    wire [NUM_ELEMS-1:0] match_raw;
    generate
        for (gi = 0; gi < NUM_ELEMS; gi = gi + 1) begin : g_match
            assign match_raw[gi] =
                valid_q[gi] &&
                (query_q[gi*IDX_W +: IDX_W] == row_index);
        end
    endgenerate

    // ---- MC bitmask: which elements have already been served ---------------
    // Pre-initialized with ~owned_in: foreign-partition elements are born
    // "served" here (they are someone else's job), so per-partner done fires
    // as soon as the LOCAL work is finished.
    reg  [NUM_ELEMS-1:0] served_q;
    wire [NUM_ELEMS-1:0] match  = match_raw & ~served_q;   // first-time hits
    wire [NUM_ELEMS-1:0] served_nxt = served_q | match;

    assign matchline  = match & {NUM_ELEMS{busy}};
    assign row_enable = (|match) & busy;                    // OR gate -> ACT

    // ---- early exit: all valid elements served -----------------------------
    wire all_served = &(served_nxt | ~valid_q);             // AND gate
    assign done = all_served & busy;

    wire last_row = (row_index == LAST);                    // partition end

    // ---- counter / control --------------------------------------------------
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            busy      <= 1'b0;
            row_index <= START;
            served_q  <= {NUM_ELEMS{1'b0}};
            query_q   <= {NUM_ELEMS*IDX_W{1'b0}};
            valid_q   <= {NUM_ELEMS{1'b0}};
        end else if (start && !busy) begin
            busy      <= 1'b1;
            row_index <= START;
            served_q  <= ~owned_in;                         // complement trick
            query_q   <= query_flat;
            valid_q   <= elem_valid;
        end else if (busy) begin
            served_q <= served_nxt;
            if (done || last_row) begin                     // counter reset+stall
                busy      <= 1'b0;
                row_index <= START;
            end else begin
                row_index <= row_index + STRIDE;
            end
        end
    end

endmodule

`default_nettype wire
