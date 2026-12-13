// ---------------------------------------------------------------------------
// s1_bdu16 : S1 Block Dot-product Unit (16 lanes = one S1Q block pair)
//
//   sum_i a_i*b_i  ==  v * 2^e   exactly, with
//     v = (sum_i qa_i*qb_i) * (8+ma)*(8+mb)            21-bit signed
//     e = ea + eb - 36 + off(fmt_a) + off(fmt_b)       8-bit signed
//
// The 16 element products are 5x5-bit integer multiplies feeding a 4-level
// adder tree.  The UE5M3 block scales cost one 4x4 multiply (mantissas) and
// one 14x8 multiply per 16 MACs, i.e. they are amortised over the block.
//
// Pipeline (latency 3):
//   S1: decode + 16 products, scale-mantissa product, exponent sum
//   S2: adder tree
//   S3: integer sum x scale-mantissa product
// ---------------------------------------------------------------------------
module s1_bdu16 (
    input  wire               clk,
    input  wire               rst,
    input  wire               in_valid,
    input  wire [2:0]         fmt_a,
    input  wire [2:0]         fmt_b,
    input  wire [7:0]         sa,        // UE5M3 scale of block A
    input  wire [7:0]         sb,        // UE5M3 scale of block B
    input  wire [63:0]        a_codes,   // 16 x 4-bit codes, lane i at [4i+3:4i]
    input  wire [63:0]        b_codes,
    output reg                out_valid,
    output reg  signed [20:0] v,
    output reg  signed [7:0]  e
);
    // ---------------- format offsets ----------------
    function signed [7:0] fmt_off(input [2:0] f);
        case (f)
            3'd1, 3'd2: fmt_off = -8'sd1;
            3'd4:       fmt_off = 8'sd4;
            default:    fmt_off = 8'sd0;
        endcase
    endfunction

    // ---------------- S1: decode and multiply ----------------
    wire signed [4:0] qa [0:15];
    wire signed [4:0] qb [0:15];
    reg  signed [9:0] prod_r [0:15];
    reg  [7:0]        pm_r;          // (8+ma)*(8+mb), 64..225
    reg  signed [7:0] e1_r;
    reg               v1_r;

    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : g_lane
            s1_decode u_da (.code(a_codes[4*i+3:4*i]), .fmt(fmt_a), .q(qa[i]));
            s1_decode u_db (.code(b_codes[4*i+3:4*i]), .fmt(fmt_b), .q(qb[i]));
            always @(posedge clk) prod_r[i] <= qa[i] * qb[i];
        end
    endgenerate

    wire [3:0] ma1 = {1'b1, sa[2:0]};
    wire [3:0] mb1 = {1'b1, sb[2:0]};
    wire signed [7:0] esum = $signed({3'b000, sa[7:3]}) + $signed({3'b000, sb[7:3]})
                           - 8'sd36 + fmt_off(fmt_a) + fmt_off(fmt_b);

    always @(posedge clk) begin
        pm_r <= ma1 * mb1;
        e1_r <= esum;
    end

    // ---------------- S2: adder tree ----------------
    wire signed [10:0] s_l1 [0:7];
    wire signed [11:0] s_l2 [0:3];
    wire signed [12:0] s_l3 [0:1];
    wire signed [13:0] s_l4;
    generate
        for (i = 0; i < 8; i = i + 1) begin : g_l1
            assign s_l1[i] = prod_r[2*i] + prod_r[2*i+1];
        end
        for (i = 0; i < 4; i = i + 1) begin : g_l2
            assign s_l2[i] = s_l1[2*i] + s_l1[2*i+1];
        end
        for (i = 0; i < 2; i = i + 1) begin : g_l3
            assign s_l3[i] = s_l2[2*i] + s_l2[2*i+1];
        end
    endgenerate
    assign s_l4 = s_l3[0] + s_l3[1];

    reg signed [13:0] sum_r;
    reg [7:0]         pm2_r;
    reg signed [7:0]  e2_r;
    always @(posedge clk) begin
        sum_r <= s_l4;
        pm2_r <= pm_r;
        e2_r  <= e1_r;
    end

    // ---------------- S3: apply scale mantissas ----------------
    wire signed [22:0] vfull = sum_r * $signed({1'b0, pm2_r});
    always @(posedge clk) begin
        v <= vfull[20:0];
        e <= e2_r;
    end

    // ---------------- valid pipeline ----------------
    reg v2_r;
    always @(posedge clk) begin
        if (rst) begin
            v1_r <= 1'b0; v2_r <= 1'b0; out_valid <= 1'b0;
        end else begin
            v1_r <= in_valid; v2_r <= v1_r; out_valid <= v2_r;
        end
    end
endmodule
