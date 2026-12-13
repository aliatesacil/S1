// ---------------------------------------------------------------------------
// s1_rng : 16-lane xorshift32 random source for stochastic rounding
//
// load : state_i <= lane_seed(seed, i) = (seed + i*0x9E3779B9) | (==0 ? 1 : 0)
// step : state_i <= xorshift32(state_i)        (x^=x<<13; x^=x>>17; x^=x<<5)
// Each lane is ~100 XOR gates.  The quantiser uses the top 10 bits per lane.
// Bit-exact reference: model/s1/hw.py :: lane_seed, xorshift32
// ---------------------------------------------------------------------------
module s1_rng (
    input  wire         clk,
    input  wire         load,
    input  wire         step,
    input  wire [31:0]  seed,
    output wire [511:0] state       // 16 x 32-bit, lane i at [32i+31:32i]
);
    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : g_lane
            localparam [31:0] OFS = i * 32'h9E3779B9;
            reg  [31:0] s;
            wire [31:0] sd = seed + OFS;
            wire [31:0] x1 = s  ^ (s  << 13);
            wire [31:0] x2 = x1 ^ (x1 >> 17);
            wire [31:0] x3 = x2 ^ (x2 << 5);
            always @(posedge clk) begin
                if (load)      s <= (sd == 32'd0) ? 32'd1 : sd;
                else if (step) s <= x3;
            end
            assign state[32*i+31:32*i] = s;
        end
    endgenerate
endmodule
