// Reference design for area comparison only (not part of S1):
// 16-lane INT8 x INT8 dot product with an INT32 accumulator, using the
// same structure as s1_bdu16 + s1_aacc (products and first two adder
// levels, then the rest of the tree, then the accumulator).
module ref_int8_dot16 (
    input  wire               clk,
    input  wire               first,
    input  wire [127:0]       a,
    input  wire [127:0]       b,
    output reg  signed [31:0] acc
);
    integer i;
    reg signed [17:0] s2 [0:3];
    reg signed [17:0] t;
    always @(posedge clk)
        for (i = 0; i < 4; i = i + 1) begin
            t = $signed(a[32*i+7 -: 8]) * $signed(b[32*i+7 -: 8])
              + $signed(a[32*i+15 -: 8]) * $signed(b[32*i+15 -: 8])
              + $signed(a[32*i+23 -: 8]) * $signed(b[32*i+23 -: 8])
              + $signed(a[32*i+31 -: 8]) * $signed(b[32*i+31 -: 8]);
            s2[i] <= t;
        end
    reg signed [19:0] sum_r;
    always @(posedge clk) sum_r <= s2[0] + s2[1] + s2[2] + s2[3];
    always @(posedge clk) acc <= first ? {{12{sum_r[19]}}, sum_r} : acc + sum_r;
endmodule
