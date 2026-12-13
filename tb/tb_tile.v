// Testbench: s1_tile (4x4 BDU16+XACC array) running small GEMMs end to end
`timescale 1ns/1ps
`include "counts.vh"
module tb_tile;
    localparam R = 4, C = 4, WI = 592, NI = `N_TILE_IN, NO = `N_TILE_OUT;
    reg [WI-1:0] min [0:NI-1];
    reg [R*C*32-1:0] mout [0:NO-1];
    reg clk = 0, rst = 1, in_valid = 0, first = 0, last = 0;
    reg [2:0] fa, fb; reg [R*64-1:0] a; reg [R*8-1:0] sa; reg [C*64-1:0] b; reg [C*8-1:0] sb;
    wire ov; wire [R*C*32-1:0] out;
    integer i, oi, errors;
    always #5 clk = ~clk;
    s1_tile #(.R(R), .C(C)) dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(first), .in_last(last),
        .fmt_a(fa), .fmt_b(fb), .a_codes(a), .a_scale(sa), .b_codes(b), .b_scale(sb),
        .out_valid(ov), .out_fp32(out));
    initial begin
        $readmemh("../build/vec/tile_in.hex", min);
        $readmemh("../build/vec/tile_out.hex", mout);
        errors = 0; oi = 0;
        repeat (2) @(negedge clk); rst = 0;
        for (i = 0; i < NI + 8; i = i + 1) begin
            @(negedge clk);
            if (i < NI) begin
                in_valid = 1; first = min[i][588]; last = min[i][584];
                fa = min[i][582:580]; fb = min[i][578:576];
                a = min[i][575:320]; sa = min[i][319:288]; b = min[i][287:32]; sb = min[i][31:0];
            end else begin in_valid = 0; first = 0; last = 0; end
        end
        $display("tb_tile: %0d GEMM tiles (%0d K-block cycles), %0d errors -> %s", oi, NI, errors,
                 (errors == 0 && oi == NO) ? "PASS" : "FAIL");
        $finish;
    end
    always @(posedge clk) if (ov) begin
        if (out !== mout[oi]) begin
            if (errors < 10) $display("  mismatch tile %0d", oi);
            errors = errors + 1;
        end
        oi = oi + 1;
    end
endmodule
