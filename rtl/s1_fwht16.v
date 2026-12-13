// ---------------------------------------------------------------------------
// s1_fwht16 : 16-point Walsh-Hadamard rotation with random sign flips
//
//   y = H16 * D * x      (unnormalised Sylvester Hadamard, D = diag(+-1))
//
// The orthonormal transform is y/4.  Because 16 = 4^2 the 1/4 is an exact
// exponent shift and is folded into the block exponent downstream, so the
// unit is adders only (4 butterfly levels, 64 add/sub, no multipliers).
// Rotating both GEMM operands by the same D*H leaves the product unchanged
// (H*H^T = 16 I) while spreading outliers across the block before 4-bit
// compression.
//
// Pipeline (latency 2): register after levels 1-2 and after levels 3-4.
// Bit-exact reference: model/s1/hw.py :: fwht16
// ---------------------------------------------------------------------------
module s1_fwht16 (
    input  wire         clk,
    input  wire         rst,
    input  wire         in_valid,
    input  wire [15:0]  flip,       // bit i set -> negate x[i]
    input  wire [255:0] x,          // 16 x 16-bit signed, lane i at [16i+15:16i]
    output reg          out_valid,
    output wire [319:0] y           // 16 x 20-bit signed
);
    wire signed [16:0] d  [0:15];
    wire signed [17:0] l1 [0:15];
    wire signed [18:0] l2 [0:15];
    reg  signed [18:0] l2_r [0:15];
    wire signed [19:0] l3 [0:15];
    wire signed [19:0] l4 [0:15];
    reg  signed [19:0] l4_r [0:15];

    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : g_in
            wire signed [16:0] xi = {x[16*i+15], x[16*i+15:16*i]};
            assign d[i] = flip[i] ? -xi : xi;
        end
        // level 1: stride 1
        for (i = 0; i < 16; i = i + 1) begin : g_l1
            if ((i & 1) == 0) begin : g_a
                assign l1[i] = d[i] + d[i+1];
            end else begin : g_b
                assign l1[i] = d[i-1] - d[i];
            end
        end
        // level 2: stride 2
        for (i = 0; i < 16; i = i + 1) begin : g_l2
            if ((i & 2) == 0) begin : g_a
                assign l2[i] = l1[i] + l1[i+2];
            end else begin : g_b
                assign l2[i] = l1[i-2] - l1[i];
            end
            always @(posedge clk) l2_r[i] <= l2[i];
        end
        // level 3: stride 4
        for (i = 0; i < 16; i = i + 1) begin : g_l3
            if ((i & 4) == 0) begin : g_a
                assign l3[i] = l2_r[i] + l2_r[i+4];
            end else begin : g_b
                assign l3[i] = l2_r[i-4] - l2_r[i];
            end
        end
        // level 4: stride 8 (20 bits suffice: |y| <= 16 * 2^15 = 2^19)
        for (i = 0; i < 16; i = i + 1) begin : g_l4
            if ((i & 8) == 0) begin : g_a
                assign l4[i] = l3[i] + l3[i+8];
            end else begin : g_b
                assign l4[i] = l3[i-8] - l3[i];
            end
            always @(posedge clk) l4_r[i] <= l4[i];
            assign y[20*i+19:20*i] = l4_r[i];
        end
    endgenerate

    reg v1_r;
    always @(posedge clk) begin
        if (rst) begin
            v1_r <= 1'b0; out_valid <= 1'b0;
        end else begin
            v1_r <= in_valid; out_valid <= v1_r;
        end
    end
endmodule
