// Testbench: s1_rng vs golden sequence (build/vec/rng.hex)
`timescale 1ns/1ps
`include "counts.vh"
module tb_rng;
    localparam N = `N_RNG;
    reg [511:0] mem [0:N-1];
    reg [31:0] seedm [0:0];
    reg clk = 0, load = 0, step = 0; reg [31:0] seed;
    wire [511:0] st;
    integer i, errors;
    always #5 clk = ~clk;
    s1_rng dut (.clk(clk), .load(load), .step(step), .seed(seed), .state(st));
    initial begin
        $readmemh("../build/vec/rng.hex", mem);
        $readmemh("../build/vec/rng_seed.hex", seedm);
        errors = 0; seed = seedm[0];
        @(negedge clk); load = 1;
        @(negedge clk); load = 0; step = 1;
        for (i = 0; i < N; i = i + 1) begin
            if (st !== mem[i]) begin
                if (errors < 5) $display("  mismatch step %0d", i);
                errors = errors + 1;
            end
            @(negedge clk);
        end
        $display("tb_rng: %0d states, %0d errors -> %s", N, errors, errors == 0 ? "PASS" : "FAIL");
        $finish;
    end
endmodule
