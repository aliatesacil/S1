// Testbench: s1_decode16 x2 + s1_bdu16 vs golden vectors (build/vec/bdu.hex)
`timescale 1ns/1ps
`include "counts.vh"
module tb_bdu16;
    localparam W = 184, N = `N_BDU, LAT = 2;
    reg [W-1:0] mem [0:N-1];
    reg clk = 0, rst = 1, in_valid = 0;
    reg [2:0] fa, fb; reg [7:0] sa, sb; reg [63:0] a, b;
    wire ov; wire signed [20:0] v; wire signed [7:0] e;
    integer i, oi, errors;
    always #5 clk = ~clk;
    // edge decoders + BDU core, as in s1_tile
    wire [79:0] qa, qb; wire [6:0] xa, xb; wire [2:0] ma, mb;
    s1_decode16 da (.codes(a), .fmt(fa), .scale(sa), .q(qa), .x(xa), .m(ma));
    s1_decode16 db (.codes(b), .fmt(fb), .scale(sb), .q(qb), .x(xb), .m(mb));
    s1_bdu16 dut (.clk(clk), .rst(rst), .in_valid(in_valid), .qa(qa), .qb(qb), .xa(xa), .xb(xb),
                  .ma(ma), .mb(mb), .out_valid(ov), .v(v), .e(e));
    initial begin
        $readmemh("../build/vec/bdu.hex", mem);
        errors = 0; oi = 0;
        repeat (2) @(negedge clk); rst = 0;
        for (i = 0; i < N + LAT + 2; i = i + 1) begin
            @(negedge clk);
            if (i < N) begin
                in_valid = 1;
                {fa, fb, sa, sb, a, b} = {mem[i][182:180], mem[i][178:176], mem[i][175:32]};
            end else in_valid = 0;
        end
        $display("tb_bdu16: %0d vectors, %0d errors -> %s", oi, errors, (errors == 0 && oi == N) ? "PASS" : "FAIL");
        $finish;
    end
    always @(posedge clk) if (ov) begin
        if (v !== mem[oi][28:8] || e !== mem[oi][7:0]) begin
            if (errors < 10) $display("  mismatch %0d: got v=%0d e=%0d exp v=%0d e=%0d", oi, v, e,
                                      $signed(mem[oi][28:8]), $signed(mem[oi][7:0]));
            errors = errors + 1;
        end
        oi = oi + 1;
    end
endmodule
