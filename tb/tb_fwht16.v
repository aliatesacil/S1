// Testbench: s1_fwht16 vs golden vectors (build/vec/fwht.hex)
`timescale 1ns/1ps
`include "counts.vh"
module tb_fwht16;
    localparam W = 592, N = `N_FWHT, LAT = 2;
    reg [W-1:0] mem [0:N-1];
    reg clk = 0, rst = 1, in_valid = 0;
    reg [15:0] flip; reg [255:0] x;
    wire ov; wire [319:0] y;
    integer i, oi, errors;
    always #5 clk = ~clk;
    s1_fwht16 dut (.clk(clk), .rst(rst), .in_valid(in_valid), .flip(flip), .x(x), .out_valid(ov), .y(y));
    initial begin
        $readmemh("../build/vec/fwht.hex", mem);
        errors = 0; oi = 0;
        repeat (2) @(negedge clk); rst = 0;
        for (i = 0; i < N + LAT + 2; i = i + 1) begin
            @(negedge clk);
            if (i < N) begin in_valid = 1; flip = mem[i][591:576]; x = mem[i][575:320]; end
            else in_valid = 0;
        end
        $display("tb_fwht16: %0d vectors, %0d errors -> %s", oi, errors, (errors == 0 && oi == N) ? "PASS" : "FAIL");
        $finish;
    end
    always @(posedge clk) if (ov) begin
        if (y !== mem[oi][319:0]) begin
            if (errors < 10) $display("  mismatch %0d", oi);
            errors = errors + 1;
        end
        oi = oi + 1;
    end
endmodule
