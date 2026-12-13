// Testbench: s1_aacc + s1_fx2fp32 vs golden vectors (build/vec/aacc.hex)
`timescale 1ns/1ps
`include "counts.vh"
module tb_aacc;
    localparam W = 128, N = `N_AACC;
    reg [W-1:0] mem [0:N-1];
    reg clk = 0, rst = 1, in_valid = 0, first = 0;
    reg signed [20:0] v; reg signed [7:0] e, eref;
    wire signed [47:0] acc, accn; wire ovf; wire [31:0] f32;
    integer i, errors;
    always #5 clk = ~clk;
    s1_aacc dut (.clk(clk), .rst(rst), .in_valid(in_valid), .in_first(first), .v(v), .e(e), .eref(eref),
                 .acc(acc), .acc_next(accn), .ovf(ovf));
    wire signed [9:0] ex = {{2{eref[7]}}, eref} - 10'sd16;
    s1_fx2fp32 cv (.acc(acc), .ex(ex), .fp32(f32));
    initial begin
        $readmemh("../build/vec/aacc.hex", mem);
        errors = 0;
        repeat (2) @(negedge clk); rst = 0;
        for (i = 0; i < N; i = i + 1) begin
            @(negedge clk);
            in_valid = 1; first = mem[i][124]; v = mem[i][120:100]; e = mem[i][99:92]; eref = mem[i][91:84];
            @(posedge clk); #1;
            if (acc !== mem[i][83:36] || ovf !== mem[i][32] || f32 !== mem[i][31:0]) begin
                if (errors < 10) $display("  mismatch %0d: got acc=%h ovf=%b f=%h exp acc=%h ovf=%b f=%h", i,
                    acc, ovf, f32, mem[i][83:36], mem[i][32], mem[i][31:0]);
                errors = errors + 1;
            end
        end
        $display("tb_aacc: %0d steps, %0d errors -> %s", N, errors, errors == 0 ? "PASS" : "FAIL");
        $finish;
    end
endmodule
