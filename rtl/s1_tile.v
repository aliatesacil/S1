// ---------------------------------------------------------------------------
// s1_tile : R x C output-stationary array of BDU16 + XACC
//
// Each cycle R compressed A-blocks (rows of the left operand) and C
// compressed B-blocks (columns of the right operand) are broadcast along the
// rows/columns of the array.  BDU[r][c] computes the 16-element block dot
// product of A[r] and B[c]; XACC[r][c] accumulates successive K-blocks.
// One cycle therefore performs R*C*16 MACs on 4-bit operands while reading
// only (R+C) * 72 bits of operand data: (R+C) blocks of 64 code bits + 8
// scale bits.
//
//   in_first : first K-block of a new output tile (accumulators restart)
//   in_last  : last K-block; out_valid pulses when the results are final
//
// The S1 cluster uses a 16x16 instance (4096 MAC/cycle); the testbench uses
// the default 4x4.  A physical implementation adds a register stage on the
// broadcast nets.
// ---------------------------------------------------------------------------
module s1_tile #(
    parameter R = 4,
    parameter C = 4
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
    input  wire [C*64-1:0]   b_codes,
    input  wire [C*8-1:0]    b_scale,
    output reg               out_valid,
    output wire [R*C*32-1:0] out_fp32       // element (r,c) at [(r*C+c)*32 +: 32]
);
    localparam LAT = 3;    // s1_bdu16 latency

    reg [LAT-1:0] first_d, last_d, valid_d;
    always @(posedge clk) begin
        first_d <= {first_d[LAT-2:0], in_first};
        last_d  <= {last_d[LAT-2:0],  in_last};
        valid_d <= rst ? {LAT{1'b0}} : {valid_d[LAT-2:0], in_valid};
    end

    genvar r, c;
    generate
        for (r = 0; r < R; r = r + 1) begin : g_row
            for (c = 0; c < C; c = c + 1) begin : g_col
                wire               bv;
                wire signed [20:0] v;
                wire signed [7:0]  e;
                wire signed [39:0] am;
                wire signed [9:0]  ae;
                s1_bdu16 u_bdu (
                    .clk(clk), .rst(rst), .in_valid(in_valid),
                    .fmt_a(fmt_a), .fmt_b(fmt_b),
                    .sa(a_scale[8*r+7:8*r]), .sb(b_scale[8*c+7:8*c]),
                    .a_codes(a_codes[64*r+63:64*r]), .b_codes(b_codes[64*c+63:64*c]),
                    .out_valid(bv), .v(v), .e(e));
                s1_xacc u_acc (
                    .clk(clk), .rst(rst), .in_valid(bv), .in_first(first_d[LAT-1]),
                    .v(v), .e(e), .acc_m(am), .acc_e(ae),
                    .out_fp32(out_fp32[(r*C+c)*32+31:(r*C+c)*32]));
            end
        end
    endgenerate

    always @(posedge clk) begin
        if (rst) out_valid <= 1'b0;
        else     out_valid <= valid_d[LAT-1] & last_d[LAT-1];
    end
endmodule
