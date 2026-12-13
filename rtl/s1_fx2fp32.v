// ---------------------------------------------------------------------------
// s1_fx2fp32 : anchored fixed-point -> IEEE-754 binary32 (round to nearest
// even, flush-to-zero below the normal range, +-inf above it)
//
//   value = acc * 2^ex
//
// One converter per tile row, time-shared over the row's outputs while the
// tile drains, so its cost (leading-zero count + 48-bit shifter + rounder) is
// amortised over C outputs.  Combinational.
// Bit-exact reference: model/s1/hw.py :: fx_to_fp32_bits
// ---------------------------------------------------------------------------
module s1_fx2fp32 #(
    parameter W = 48
) (
    input  wire signed [W-1:0] acc,
    input  wire signed [9:0]   ex,
    output wire [31:0]         fp32
);
    wire          sgn = acc[W-1];
    wire [W-1:0]  mag = sgn ? (~acc + {{(W-1){1'b0}}, 1'b1}) : acc;

    // leading-zero count of mag (mag <= 2^(W-1))
    reg [6:0] lz;
    integer k;
    always @* begin
        lz = W[6:0];
        for (k = 0; k < W; k = k + 1)
            if (mag[k]) lz = W[6:0] - 7'd1 - k[6:0];
    end

    wire [W-1:0]  nrm   = mag << lz;                 // leading one at bit W-1
    wire [23:0]   mant0 = nrm[W-1:W-24];
    wire [W-25:0] rem   = nrm[W-25:0];
    wire [W-25:0] half  = {1'b1, {(W-25){1'b0}}};
    wire          rup   = (rem > half) || ((rem == half) && mant0[0]);
    wire [24:0]   mant1 = {1'b0, mant0} + {24'd0, rup};

    // exponent of the leading one: ex + (W-1-lz)
    localparam signed [11:0] WM1 = W - 1;
    wire signed [11:0] eunb0 = $signed({{2{ex[9]}}, ex}) + WM1 - $signed({5'd0, lz});
    wire signed [11:0] eunb  = mant1[24] ? (eunb0 + 12'sd1) : eunb0;
    wire [22:0]        frac  = mant1[24] ? mant1[23:1] : mant1[22:0];
    wire signed [11:0] ebias = eunb + 12'sd127;

    assign fp32 = (mag == {W{1'b0}})  ? 32'd0 :
                  (ebias >= 12'sd255) ? {sgn, 8'hFF, 23'd0} :
                  (ebias <= 12'sd0)   ? {sgn, 31'd0} :
                                        {sgn, ebias[7:0], frac};
endmodule
