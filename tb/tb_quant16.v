// Testbench: s1_quant16 vs golden vectors (build/vec/quant.hex)
`timescale 1ns/1ps
`include "counts.vh"
module tb_quant16;
    localparam W = 568, N = `N_QUANT, LAT = 3;
    reg [W-1:0] mem [0:N-1];
    reg clk = 0, rst = 1, in_valid = 0, fmt, mode;
    reg [7:0] eblk; reg [319:0] x; reg [159:0] rnd;
    wire ov; wire [63:0] codes; wire [7:0] scale;
    integer i, oi, errors;
    always #5 clk = ~clk;
    s1_quant16 dut (.clk(clk), .rst(rst), .in_valid(in_valid), .fmt(fmt), .mode(mode), .eblk(eblk),
                    .x(x), .rnd(rnd), .out_valid(ov), .codes(codes), .scale(scale));
    initial begin
        $readmemh("../build/vec/quant.hex", mem);
        errors = 0; oi = 0;
        repeat (2) @(negedge clk); rst = 0;
        for (i = 0; i < N + LAT + 2; i = i + 1) begin
            @(negedge clk);
            if (i < N) begin
                in_valid = 1; fmt = mem[i][564]; mode = mem[i][560]; eblk = mem[i][559:552];
                rnd = mem[i][551:392]; x = mem[i][391:72];
            end else in_valid = 0;
        end
        $display("tb_quant16: %0d vectors, %0d errors -> %s", oi, errors, (errors == 0 && oi == N) ? "PASS" : "FAIL");
        $finish;
    end
    always @(posedge clk) if (ov) begin
        if (codes !== mem[oi][71:8] || scale !== mem[oi][7:0]) begin
            if (errors < 10) $display("  mismatch %0d: fmt=%0d mode=%0d got %h/%h exp %h/%h", oi,
                mem[oi][564], mem[oi][560], codes, scale, mem[oi][71:8], mem[oi][7:0]);
            errors = errors + 1;
        end
        oi = oi + 1;
    end
endmodule
