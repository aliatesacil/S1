// Testbench: s1_tile (4x4) running small GEMM tiles end to end, results
// drained one column per cycle through the shared FP32 converters
`timescale 1ns/1ps
`include "counts.vh"
module tb_tile;
    localparam R = 4, C = 4, WI = 660, WO = 132, NI = `N_TILE_IN, NO = `N_TILE_OUT;
    reg [WI-1:0] min [0:NI-1];
    reg [WO-1:0] mout [0:NO-1];
    reg clk = 0, rst = 1, in_valid = 0, first = 0, last = 0;
    reg [2:0] fa, fb; reg [R*64-1:0] a; reg [R*8-1:0] sa; reg [R*7-1:0] axm;
    reg [C*64-1:0] b; reg [C*8-1:0] sb; reg [C*7-1:0] bxm;
    wire ov, ovf; wire [1:0] col; wire [R*32-1:0] out;
    integer i, oi, errors;
    always #5 clk = ~clk;
    s1_tile #(.R(R), .C(C), .CW(2)) dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(first),
        .in_last(last), .fmt_a(fa), .fmt_b(fb), .a_codes(a), .a_scale(sa), .a_xmax(axm),
        .b_codes(b), .b_scale(sb), .b_xmax(bxm), .out_valid(ov), .out_col(col), .out_fp32(out), .ovf(ovf));
    initial begin
        $readmemh("../build/vec/tile_in.hex", min);
        $readmemh("../build/vec/tile_out.hex", mout);
        errors = 0; oi = 0;
        repeat (2) @(negedge clk); rst = 0;
        for (i = 0; i < NI + 12; i = i + 1) begin
            @(negedge clk);
            if (i < NI) begin
                in_valid = min[i][656]; first = min[i][652]; last = min[i][648];
                fa = min[i][646:644]; fb = min[i][642:640];
                a = min[i][639:384]; sa = min[i][383:352]; axm = min[i][347:320];
                b = min[i][319:64];  sb = min[i][63:32];   bxm = min[i][27:0];
            end else begin in_valid = 0; first = 0; last = 0; end
        end
        $display("tb_tile: %0d output columns (%0d tiles), %0d errors -> %s", oi, oi / C, errors,
                 (errors == 0 && oi == NO) ? "PASS" : "FAIL");
        $finish;
    end
    always @(posedge clk) if (ov) begin
        if (col !== mout[oi][129:128] || out !== mout[oi][127:0] || ovf) begin
            if (errors < 10) $display("  mismatch column %0d: col=%0d got %h exp %h", oi, col, out, mout[oi][127:0]);
            errors = errors + 1;
        end
        oi = oi + 1;
    end
endmodule
