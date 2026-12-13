// ---------------------------------------------------------------------------
// s1_bdu16 : S1 Block Dot-product Unit (16 lanes = one S1Q block pair)
//
// Consumes pre-decoded operands (see s1_decode16):
//   sum_i a_i*b_i  ==  v * 2^e   exactly, with
//     v = (sum_i qa_i*qb_i) * (8+ma)*(8+mb)        21-bit signed
//     e = xa + xb - 36                             8-bit signed
// where xa = e_a + off(fmt_a) is the decoded effective block exponent.
//
// The 16 element products are 5x5-bit integer multiplies feeding a 4-level
// adder tree.  The UE5M3 block scales cost one 4x4 multiply (mantissas) and
// one 14x8 multiply per 16 MACs, i.e. they are amortised over the block.
//
// Pipeline (latency 2):
//   S1: 16 products + adder levels 1-2, scale-mantissa product, exponent sum
//   S2: adder levels 3-4, integer sum x scale-mantissa product
// ---------------------------------------------------------------------------
module s1_bdu16 (
    input  wire               clk,
    input  wire               rst,
    input  wire               in_valid,
    input  wire [79:0]        qa,        // 16 x 5-bit signed, lane i at [5i+4:5i]
    input  wire [79:0]        qb,
    input  wire signed [6:0]  xa,        // effective block exponents
    input  wire signed [6:0]  xb,
    input  wire [2:0]         ma,        // UE5M3 scale mantissas
    input  wire [2:0]         mb,
    output reg                out_valid,
    output reg  signed [20:0] v,
    output reg  signed [7:0]  e
);
    genvar i;

    // ---------------- S1: products and first two adder levels ----------------
    wire signed [9:0]  prod [0:15];
    wire signed [10:0] s_l1 [0:7];
    wire signed [11:0] s_l2 [0:3];
    reg  signed [11:0] s_l2_r [0:3];
    generate
        for (i = 0; i < 16; i = i + 1) begin : g_mul
            assign prod[i] = $signed(qa[5*i+4:5*i]) * $signed(qb[5*i+4:5*i]);
        end
        for (i = 0; i < 8; i = i + 1) begin : g_l1
            assign s_l1[i] = prod[2*i] + prod[2*i+1];
        end
        for (i = 0; i < 4; i = i + 1) begin : g_l2
            assign s_l2[i] = s_l1[2*i] + s_l1[2*i+1];
            always @(posedge clk) s_l2_r[i] <= s_l2[i];
        end
    endgenerate

    reg [7:0]        pm_r;          // (8+ma)*(8+mb), 64..225
    reg signed [7:0] e_r;
    always @(posedge clk) begin
        pm_r <= {1'b1, ma} * {1'b1, mb};
        e_r  <= $signed({xa[6], xa}) + $signed({xb[6], xb}) - 8'sd36;
    end

    // ---------------- S2: finish the tree, apply scale mantissas ----------------
    wire signed [12:0] s_l3a = s_l2_r[0] + s_l2_r[1];
    wire signed [12:0] s_l3b = s_l2_r[2] + s_l2_r[3];
    wire signed [13:0] sum   = s_l3a + s_l3b;
    wire signed [22:0] vfull = sum * $signed({1'b0, pm_r});
    always @(posedge clk) begin
        v <= vfull[20:0];
        e <= e_r;
    end

    // ---------------- valid pipeline ----------------
    reg v1_r;
    always @(posedge clk) begin
        if (rst) begin
            v1_r <= 1'b0; out_valid <= 1'b0;
        end else begin
            v1_r <= in_valid; out_valid <= v1_r;
        end
    end
endmodule
