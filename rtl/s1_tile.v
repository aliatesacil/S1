// ---------------------------------------------------------------------------
// s1_tile : R x C output-stationary tensor tile on compressed S1Q operands
//
// Each cycle R compressed A-blocks (16 elements of one row of the left
// operand along K) and C compressed B-blocks (16 elements of one column of
// the right operand) enter the tile.  They are decoded once at the edge
// (R + C decoder banks) and broadcast along rows / columns.  BDU[r][c]
// computes the 16-element block dot product, AACC[r][c] accumulates it in
// anchored fixed point.  One cycle = R*C*16 MACs while reading only
// (R+C) x 72 bits of operand data (64 code bits + 8 scale bits per block).
//
// Anchors: a_xmax[r] / b_xmax[c] are the maximum effective block exponents
// (UE5M3 exponent + format offset) of that row / column over the K range
// of the tile.  They come from the tensor descriptors (the compressor tracks
// them when it writes a tensor) and must be valid with in_first.
//
// Output: when the last K-block has been accumulated the results are
// copied to a shadow bank and drained one column per cycle through R shared
// fixed-point -> FP32 converters (out_valid, out_col, out_fp32[R]), while
// the array is already free to start the next output tile.  A new tile may
// end no sooner than C cycles after the previous one (K-blocks >= C, or idle
// cycles in between).
//
// Pipeline: edge decode (1) + BDU (2) + accumulate (1).
// Bit-exact reference: model/s1/hw.py :: tile_gemm
// ---------------------------------------------------------------------------
module s1_tile #(
    parameter R  = 4,
    parameter C  = 4,
    parameter CW = 2               // log2(C)
) (
    input  wire              clk,
    input  wire              rst,
    input  wire              in_valid,
    input  wire              in_first,
    input  wire              in_last,
    input  wire [2:0]        fmt_a,
    input  wire [2:0]        fmt_b,
    input  wire [R*64-1:0]   a_codes,
    input  wire [R*8-1:0]    a_scale,
    input  wire [R*7-1:0]    a_xmax,
    input  wire [C*64-1:0]   b_codes,
    input  wire [C*8-1:0]    b_scale,
    input  wire [C*7-1:0]    b_xmax,
    output reg               out_valid,
    output reg  [CW-1:0]     out_col,
    output wire [R*32-1:0]   out_fp32,     // row r at [32r+31:32r], column out_col
    output wire              ovf           // some anchor was violated (sticky per tile)
);
    localparam W = 48, G = 16;
    genvar r, c;

    // ---------------- edge decode (registered) ----------------
    reg  [79:0] qa_r [0:R-1];
    reg  [6:0]  xa_r [0:R-1];
    reg  [2:0]  ma_r [0:R-1];
    reg  [79:0] qb_r [0:C-1];
    reg  [6:0]  xb_r [0:C-1];
    reg  [2:0]  mb_r [0:C-1];
    generate
        for (r = 0; r < R; r = r + 1) begin : g_ea
            wire [79:0] q; wire [6:0] x; wire [2:0] m;
            s1_decode16 u (.codes(a_codes[64*r+63:64*r]), .fmt(fmt_a), .scale(a_scale[8*r+7:8*r]),
                           .q(q), .x(x), .m(m));
            always @(posedge clk) begin qa_r[r] <= q; xa_r[r] <= x; ma_r[r] <= m; end
        end
        for (c = 0; c < C; c = c + 1) begin : g_eb
            wire [79:0] q; wire [6:0] x; wire [2:0] m;
            s1_decode16 u (.codes(b_codes[64*c+63:64*c]), .fmt(fmt_b), .scale(b_scale[8*c+7:8*c]),
                           .q(q), .x(x), .m(m));
            always @(posedge clk) begin qb_r[c] <= q; xb_r[c] <= x; mb_r[c] <= m; end
        end
    endgenerate

    // ---------------- control / anchor pipeline (3 stages to the AACC) ----------------
    reg [2:0] vld_d, fst_d, lst_d;
    reg [R*7-1:0] axm_d [0:2];
    reg [C*7-1:0] bxm_d [0:2];
    always @(posedge clk) begin
        vld_d <= rst ? 3'b000 : {vld_d[1:0], in_valid};
        fst_d <= {fst_d[1:0], in_first};
        lst_d <= {lst_d[1:0], in_last};
        axm_d[0] <= a_xmax; axm_d[1] <= axm_d[0]; axm_d[2] <= axm_d[1];
        bxm_d[0] <= b_xmax; bxm_d[1] <= bxm_d[0]; bxm_d[2] <= bxm_d[1];
    end
    wire acc_v = vld_d[2], acc_first = fst_d[2], acc_last = lst_d[2];
    wire [R*7-1:0] axm = axm_d[2];
    wire [C*7-1:0] bxm = bxm_d[2];

    // ---------------- BDU + AACC array, shadow bank ----------------
    reg  signed [W-1:0] shadow [0:R-1][0:C-1];
    reg  [R*7-1:0]      axm_s;
    reg  [C*7-1:0]      bxm_s;
    wire [R*C-1:0]      ovf_v;
    generate
        for (r = 0; r < R; r = r + 1) begin : g_row
            for (c = 0; c < C; c = c + 1) begin : g_col
                wire               bv;
                wire signed [20:0] v;
                wire signed [7:0]  e;
                wire signed [W-1:0] acc, acc_next;
                wire signed [7:0]  eref = $signed({axm[7*r+6], axm[7*r+6:7*r]})
                                        + $signed({bxm[7*c+6], bxm[7*c+6:7*c]}) - 8'sd36;
                s1_bdu16 u_bdu (
                    .clk(clk), .rst(rst), .in_valid(vld_d[0]),
                    .qa(qa_r[r]), .qb(qb_r[c]), .xa(xa_r[r]), .xb(xb_r[c]),
                    .ma(ma_r[r]), .mb(mb_r[c]), .out_valid(bv), .v(v), .e(e));
                s1_aacc #(.G(G), .W(W)) u_acc (
                    .clk(clk), .rst(rst), .in_valid(acc_v), .in_first(acc_first),
                    .v(v), .e(e), .eref(eref), .acc(acc), .acc_next(acc_next), .ovf(ovf_v[r*C+c]));
                always @(posedge clk)
                    if (acc_v && acc_last) shadow[r][c] <= acc_next;
            end
        end
    endgenerate
    assign ovf = |ovf_v;

    // ---------------- drain through R shared converters ----------------
    reg draining;
    always @(posedge clk) begin
        if (rst) begin
            draining <= 1'b0; out_valid <= 1'b0; out_col <= {CW{1'b0}};
        end else if (acc_v && acc_last) begin
            axm_s <= axm; bxm_s <= bxm;
            draining <= 1'b1; out_valid <= 1'b1; out_col <= {CW{1'b0}};
        end else if (draining) begin
            if (out_col == CW'(C - 1)) begin
                draining <= 1'b0; out_valid <= 1'b0;
            end else begin
                out_col <= out_col + 1'b1;
            end
        end
    end

    wire [6:0] bx_sel = bxm_s[7*out_col +: 7];
    generate
        for (r = 0; r < R; r = r + 1) begin : g_cv
            wire signed [9:0] ex = $signed({{3{axm_s[7*r+6]}}, axm_s[7*r+6:7*r]})
                                 + $signed({{3{bx_sel[6]}}, bx_sel}) - 10'sd36 - G;
            s1_fx2fp32 #(.W(W)) u_cv (.acc(shadow[r][out_col]), .ex(ex), .fp32(out_fp32[32*r+31:32*r]));
        end
    endgenerate
endmodule
