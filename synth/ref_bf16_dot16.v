// Reference design for area comparison only (not part of S1):
// 16-lane BF16 x BF16 dot product, deliberately simplified (no denormals,
// NaN/Inf, or final rounding), so it UNDER-estimates a real BF16 unit and
// the S1 comparison is conservative.
//   - 16 x (8x8 mantissa multiply + exponent add)
//   - max-exponent tree, per-lane alignment shift into a 28-bit window
//   - signed adder tree
module ref_bf16_dot16 (
    input  wire               clk,
    input  wire [255:0]       a,       // 16 x bf16
    input  wire [255:0]       b,
    output reg  signed [32:0] sum,
    output reg  [8:0]         sum_e
);
    integer i;
    reg [15:0] pm  [0:15];
    reg [8:0]  pe  [0:15];
    reg        ps  [0:15];
    always @(posedge clk)
        for (i = 0; i < 16; i = i + 1) begin
            pm[i] <= {1'b1, a[16*i+6 -: 7]} * {1'b1, b[16*i+6 -: 7]};
            pe[i] <= {1'b0, a[16*i+14 -: 8]} + {1'b0, b[16*i+14 -: 8]};
            ps[i] <= a[16*i+15] ^ b[16*i+15];
        end
    reg [8:0] emax;
    always @* begin
        emax = 9'd0;
        for (i = 0; i < 16; i = i + 1) if (pe[i] > emax) emax = pe[i];
    end
    reg signed [28:0] al [0:15];
    reg [8:0] d;
    reg [27:0] sh;
    always @(posedge clk) begin
        for (i = 0; i < 16; i = i + 1) begin
            d = emax - pe[i];
            sh = {pm[i], 12'd0} >> d;
            al[i] <= ps[i] ? -$signed({1'b0, sh}) : $signed({1'b0, sh});
        end
        sum_e <= emax;
    end
    reg signed [32:0] s;
    always @* begin
        s = 33'sd0;
        for (i = 0; i < 16; i = i + 1) s = s + al[i];
    end
    always @(posedge clk) sum <= s;
endmodule
