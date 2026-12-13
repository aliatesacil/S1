// Testbench: s1_xacc vs golden vectors (build/vec/xacc.hex)
`timescale 1ns/1ps
`include "counts.vh"
module tb_xacc;
    localparam W = 120, N = `N_XACC;
    reg [W-1:0] mem [0:N-1];
    reg clk = 0, rst = 1, in_valid = 0, first = 0;
    reg signed [20:0] v; reg signed [7:0] e;
    wire signed [39:0] am; wire signed [9:0] ae; wire [31:0] f32;
    integer i, errors;
    always #5 clk = ~clk;
    s1_xacc dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(first), .v(v), .e(e),
                 .acc_m(am), .acc_e(ae), .out_fp32(f32));
    initial begin
        $readmemh("../build/vec/xacc.hex", mem);
        errors = 0;
        repeat (2) @(negedge clk); rst = 0;
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk);
            in_valid = 1; first = mem[i][116]; v = mem[i][112:92]; e = mem[i][91:84];
            @(posedge clk); #1;
            if (am !== mem[i][83:44] || ae !== mem[i][41:32] || f32 !== mem[i][31:0]) begin
                if (errors < 10) $display("  mismatch %0d: got m=%h e=%0d f=%h exp m=%h e=%0d f=%h", i, am, ae, f32,
                                          mem[i][83:44], $signed(mem[i][41:32]), mem[i][31:0]);
                errors = errors + 1;
            end
        end
        $display("tb_xacc: %0d steps, %0d errors -> %s", N, errors, errors == 0 ? "PASS" : "FAIL");
        $finish;
    end
endmodule
