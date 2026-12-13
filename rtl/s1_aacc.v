// ---------------------------------------------------------------------------
// s1_aacc : S1 anchored block accumulator (used inside the tensor tile)
//
// Block scales are metadata: before a GEMM tile starts, the maximum
// effective block exponent of each A row (xmax_a) and each B column
// (xmax_b) is already known from the tensor descriptors.  Every block
// product of that output then satisfies e <= eref = xmax_a + xmax_b - 36,
// and |v| < 2^20, so the dot product can be accumulated in plain fixed point
// anchored at eref - G:
//
//     acc += (v << G) >>> (eref - e)          G = 16 guard bits
//     result = acc * 2^(eref - G)
//
// One shifter and one 48-bit adder per output: no exponent compare, no
// leading-zero count, no normalisation (that happens once per output in the
// shared s1_fx2fp32 converter).  48 bits hold 2^11 worst-case blocks
// (K = 32768).  If e > eref (anchor violated) the block is added unshifted
// and the sticky ovf flag is raised.
//
// Bit-exact reference: model/s1/hw.py :: Aacc
// ---------------------------------------------------------------------------
module s1_aacc #(
    parameter G = 16,
    parameter W = 48
) (
    input  wire               clk,
    input  wire               rst,
    input  wire               in_valid,
    input  wire               in_first,     // restart accumulation
    input  wire signed [20:0] v,
    input  wire signed [7:0]  e,
    input  wire signed [7:0]  eref,
    output reg  signed [W-1:0] acc,
    output wire signed [W-1:0] acc_next,    // value after this cycle's add
    output reg                ovf
);
    wire signed [8:0]  d    = $signed({eref[7], eref}) - $signed({e[7], e});
    wire               neg  = d[8];
    wire [5:0]         dsh  = neg ? 6'd0 : (d > 9'sd63) ? 6'd63 : d[5:0];
    wire signed [W-1:0] vx  = {{(W-21){v[20]}}, v};
    wire signed [W-1:0] c   = (vx <<< G) >>> dsh;

    assign acc_next = in_first ? c : (acc + c);

    always @(posedge clk) begin
        if (rst) begin
            acc <= {W{1'b0}};
            ovf <= 1'b0;
        end else if (in_valid) begin
            acc <= acc_next;
            ovf <= (in_first ? 1'b0 : ovf) | neg;
        end
    end
endmodule
