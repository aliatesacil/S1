// ---------------------------------------------------------------------------
// s1_xacc : S1 extended-precision block accumulator
//
// Accumulates the (v, e) stream of a BDU across the K dimension of a GEMM.
// State m * 2^ex, with m == 0 or normalised so that it has exactly 38
// significant (non-sign) bits:  m in [2^37, 2^38)  or  m in [-2^38, -2^37).
//
// One accumulate step (single cycle in this reference RTL; a physical
// implementation splits it in two and interleaves two output accumulators):
//   1. normalise incoming v (exact left shift by 38 - sigbits(v))
//   2. align: shift the operand with the smaller exponent right (floor)
//   3. add
//   4. renormalise (right by 1 or left by LZC)
// in_first replaces the accumulator instead of adding (start of a new dot
// product).  out_fp32 is the round-to-nearest-even IEEE binary32 view of the
// state (flush-to-zero below normal range, +-inf above).
//
// Bit-exact reference: model/s1/hw.py :: Xacc, xacc_to_fp32_bits
// ---------------------------------------------------------------------------
module s1_xacc (
    input  wire               clk,
    input  wire               rst,
    input  wire               in_valid,
    input  wire               in_first,
    input  wire signed [20:0] v,
    input  wire signed [7:0]  e,
    output reg  signed [39:0] acc_m,
    output reg  signed [9:0]  acc_e,
    output wire [31:0]        out_fp32
);
    // ------------------------------------------------------------------
    // significant-bit count of a two's complement value: highest bit of
    // (x XOR sign) + 1.
    // ------------------------------------------------------------------
    function [5:0] sig21(input [20:0] x);
        integer k;
        reg [20:0] w;
        begin
            w = x ^ {21{x[20]}};
            sig21 = 6'd0;
            for (k = 0; k < 20; k = k + 1)
                if (w[k]) sig21 = k[5:0] + 6'd1;
        end
    endfunction

    function [5:0] sig41(input [40:0] x);
        integer k;
        reg [40:0] w;
        begin
            w = x ^ {41{x[40]}};
            sig41 = 6'd0;
            for (k = 0; k < 40; k = k + 1)
                if (w[k]) sig41 = k[5:0] + 6'd1;
        end
    endfunction

    // ---------------- 1. normalise incoming ----------------
    wire [5:0]         lv    = sig21(v);
    wire [5:0]         shl_i = 6'd38 - lv;                  // 18..38
    wire signed [39:0] v40   = {{19{v[20]}}, v};
    wire signed [39:0] mi    = v40 <<< shl_i;
    wire signed [10:0] ei    = $signed({{3{e[7]}}, e}) - $signed({5'b0, shl_i});
    wire               v_zero = (v == 21'sd0);

    // ---------------- 2. align ----------------
    wire signed [10:0] ea    = {acc_e[9], acc_e};
    wire signed [11:0] diff  = $signed({ea[10], ea}) - $signed({ei[10], ei});
    wire               acc_ge = ~diff[11];                    // acc_e >= ei
    wire [11:0]        dabs  = acc_ge ? diff : -diff;
    wire [5:0]         dsh   = (dabs > 12'd63) ? 6'd63 : dabs[5:0];
    wire signed [40:0] ma_x  = {acc_m[39], acc_m};
    wire signed [40:0] mi_x  = {mi[39], mi};
    wire signed [40:0] ma_al = acc_ge ? ma_x : (ma_x >>> dsh);
    wire signed [40:0] mi_al = acc_ge ? (mi_x >>> dsh) : mi_x;
    wire signed [10:0] et    = acc_ge ? ea : ei;

    // ---------------- 3. add ----------------
    wire signed [40:0] s     = ma_al + mi_al;

    // ---------------- 4. renormalise ----------------
    wire [5:0]         ls    = sig41(s);
    wire               s_zero = (s == 41'sd0);
    wire               sh_r  = (ls == 6'd39);
    wire [5:0]         sh_l  = 6'd38 - ls;
    wire signed [40:0] sn    = sh_r ? (s >>> 1) : (s <<< sh_l);
    wire signed [10:0] en    = sh_r ? (et + 11'sd1) : (et - $signed({5'b0, sh_l}));

    wire take_in = in_first | (acc_m == 40'sd0);

    always @(posedge clk) begin
        if (rst) begin
            acc_m <= 40'sd0;
            acc_e <= 10'sd0;
        end else if (in_valid) begin
            if (v_zero) begin
                if (in_first) begin
                    acc_m <= 40'sd0;
                    acc_e <= 10'sd0;
                end
            end else if (take_in) begin
                acc_m <= mi;
                acc_e <= ei[9:0];
            end else if (s_zero) begin
                acc_m <= 40'sd0;
                acc_e <= 10'sd0;
            end else begin
                acc_m <= sn[39:0];
                acc_e <= en[9:0];
            end
        end
    end

    // ---------------- FP32 view (RNE) ----------------
    wire               sgn   = acc_m[39];
    wire [39:0]        mag   = sgn ? (~acc_m + 40'd1) : acc_m;
    wire               big   = mag[38];                       // only m == -2^38
    wire [23:0]        mant0 = big ? mag[38:15] : mag[37:14];
    wire [14:0]        rem   = big ? mag[14:0]  : {1'b0, mag[13:0]};
    wire [14:0]        half  = big ? 15'h4000   : 15'h2000;
    wire               rup   = (rem > half) || ((rem == half) && mant0[0]);
    wire [24:0]        mant1 = {1'b0, mant0} + {24'd0, rup};
    wire signed [11:0] eunb0 = $signed({{2{acc_e[9]}}, acc_e}) + (big ? 12'sd38 : 12'sd37);
    wire signed [11:0] eunb  = mant1[24] ? (eunb0 + 12'sd1) : eunb0;
    wire [22:0]        frac  = mant1[24] ? mant1[23:1] : mant1[22:0];
    wire signed [11:0] ebias = eunb + 12'sd127;

    assign out_fp32 = (acc_m == 40'sd0)       ? 32'd0 :
                      (ebias >= 12'sd255)     ? {sgn, 8'hFF, 23'd0} :
                      (ebias <= 12'sd0)       ? {sgn, 31'd0} :
                                                {sgn, ebias[7:0], frac};
endmodule
