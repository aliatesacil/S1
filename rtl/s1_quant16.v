// ---------------------------------------------------------------------------
// s1_quant16 : S1 block compressor (16 values -> 16 x 4-bit codes + UE5M3)
//
// Input  : 16 signed 20-bit integers x_i with a shared block exponent eblk
//          (value_i = x_i * 2^eblk), typically straight from s1_fwht16.
// Output : 16 INT4 or FP4 (E2M1) codes and one UE5M3 scale s, where s is the
//          smallest UE5M3 value with QMAX * s >= max|value_i|.
//
// Scale search without a divider: normalise amax to its top 8 bits a8 plus a
// sticky bit at leading-one position p.  Then
//     QMAX*(8+m)*2^k >= amax   <=>   QMAX*(8+m)*2^j >= a8.sticky,  j = k-p+7
// and j is always 1 or 2, so the search is 16 constant comparisons.
//
// Element division uses an 8-entry reciprocal ROM 2^16/(8+m) and a variable
// right shift, keeping 9 fraction bits plus a sticky bit, then rounds:
//   mode 0 : round to nearest, ties to even
//   mode 1 : stochastic rounding with 10 random bits per lane (s1_rng)
// FP4 rounding uses the local grid step (0.5 / 1 / 2) of E2M1.
//
// Pipeline (latency 3): S1 abs+amax, S2 scale search, S3 multiply+round.
// Bit-exact reference: model/s1/hw.py :: quant16, choose_scale_lzc
// ---------------------------------------------------------------------------
module s1_quant16 (
    input  wire         clk,
    input  wire         rst,
    input  wire         in_valid,
    input  wire         fmt,        // 0 = INT4, 1 = FP4
    input  wire         mode,       // 0 = nearest-even, 1 = stochastic
    input  wire [7:0]   eblk,       // signed block exponent of x
    input  wire [319:0] x,          // 16 x 20-bit signed
    input  wire [159:0] rnd,        // 16 x 10 random bits
    output reg          out_valid,
    output reg  [63:0]  codes,
    output reg  [7:0]   scale
);
    integer k;
    genvar i;

    // =================== S1: magnitude and block max ===================
    wire [19:0] mag [0:15];
    generate
        for (i = 0; i < 16; i = i + 1) begin : g_abs
            wire [19:0] xi = x[20*i+19:20*i];
            assign mag[i] = xi[19] ? (~xi + 20'd1) : xi;
        end
    endgenerate

    reg [19:0] amax_c;
    always @* begin
        amax_c = 20'd0;
        for (k = 0; k < 16; k = k + 1)
            if (mag[k] > amax_c) amax_c = mag[k];
    end

    reg [19:0]  mag1 [0:15];
    reg [15:0]  sgn1;
    reg [19:0]  amax1;
    reg [7:0]   eblk1;
    reg         fmt1, mode1, v1;
    reg [159:0] rnd1;
    always @(posedge clk) begin
        for (k = 0; k < 16; k = k + 1) begin
            mag1[k] <= mag[k];
            sgn1[k] <= x[20*k+19];
        end
        amax1 <= amax_c;
        eblk1 <= eblk;
        fmt1  <= fmt;
        mode1 <= mode;
        rnd1  <= rnd;
    end

    // =================== S2: scale search ===================
    // leading-one position of amax (0..19)
    reg [4:0] p;
    always @* begin
        p = 5'd0;
        for (k = 0; k < 20; k = k + 1)
            if (amax1[k]) p = k[4:0];
    end

    wire        p_ge7  = (p >= 5'd7);
    wire [4:0]  rsh    = p - 5'd7;
    wire [4:0]  lsh    = 5'd7 - p;
    /* verilator lint_off UNUSEDSIGNAL */
    wire [19:0] a_r    = amax1 >> rsh;
    wire [19:0] a_l    = amax1 << lsh;
    /* verilator lint_on UNUSEDSIGNAL */
    wire [7:0]  a8     = p_ge7 ? a_r[7:0] : a_l[7:0];
    wire [19:0] lowm   = (20'd1 << rsh) - 20'd1;
    wire        sticky = p_ge7 && ((amax1 & lowm) != 20'd0);

    // c >= a8.sticky
    function ge(input [9:0] c, input [7:0] a, input st);
        ge = (c > {2'b00, a}) || ((c == {2'b00, a}) && !st);
    endfunction

    // C_m = QMAX * (8 + m)
    function [9:0] cm(input f, input [2:0] m);
        cm = f ? (10'd6 * (10'd8 + {7'd0, m})) : (10'd7 * (10'd8 + {7'd0, m}));
    endfunction

    wire       j1 = ge(cm(fmt1, 3'd7) << 1, a8, sticky);
    reg  [2:0] m_sel;
    always @* begin
        m_sel = 3'd7;
        for (k = 7; k >= 0; k = k - 1)
            if (ge(cm(fmt1, k[2:0]) << (j1 ? 1 : 2), a8, sticky)) m_sel = k[2:0];
    end

    // k = j + p - 7 ; e = k + 18 + eblk
    wire signed [9:0] kexp  = $signed({8'd0, j1 ? 2'd1 : 2'd2}) + $signed({5'd0, p}) - 10'sd7;
    wire signed [9:0] eblks = {{2{eblk1[7]}}, eblk1};
    wire signed [9:0] e_raw = kexp + 10'sd18 + eblks;
    wire              azero = (amax1 == 20'd0);

    reg [4:0] e_sel;
    reg [2:0] m_fin;
    always @* begin
        if (azero) begin
            e_sel = 5'd0;  m_fin = 3'd0;
        end else if (e_raw > 10'sd31) begin
            e_sel = 5'd31; m_fin = 3'd7;
        end else if (e_raw < 10'sd0) begin
            e_sel = 5'd0;  m_fin = 3'd0;
        end else begin
            e_sel = e_raw[4:0]; m_fin = m_sel;
        end
    end

    // element shift: sh = clamp(e - 18 - eblk + 7, 0, 63)
    wire signed [9:0] shs = $signed({5'd0, e_sel}) - 10'sd11 - eblks;
    wire [5:0]        sh  = shs[9] ? 6'd0 : (shs > 10'sd63) ? 6'd63 : shs[5:0];

    reg [19:0]  mag2 [0:15];
    reg [15:0]  sgn2;
    reg [2:0]   m2;
    reg [5:0]   sh2;
    reg [7:0]   scale2;
    reg         fmt2, mode2, v2;
    reg [159:0] rnd2;
    always @(posedge clk) begin
        for (k = 0; k < 16; k = k + 1) mag2[k] <= mag1[k];
        sgn2   <= sgn1;
        m2     <= m_fin;
        sh2    <= sh;
        scale2 <= {e_sel, m_fin};
        fmt2   <= fmt1;
        mode2  <= mode1;
        rnd2   <= rnd1;
    end

    // =================== S3: divide by scale and round ===================
    function [13:0] recip(input [2:0] m);       // round(2^16 / (8+m))
        case (m)
            3'd0: recip = 14'd8192;
            3'd1: recip = 14'd7282;
            3'd2: recip = 14'd6554;
            3'd3: recip = 14'd5958;
            3'd4: recip = 14'd5461;
            3'd5: recip = 14'd5041;
            3'd6: recip = 14'd4681;
            default: recip = 14'd4369;
        endcase
    endfunction

    wire [33:0] lowmask = (34'd1 << sh2) - 34'd1;   // all ones when sh2 >= 34

    wire [63:0] codes_c;
    generate
        for (i = 0; i < 16; i = i + 1) begin : g_q
            wire [33:0] prod = mag2[i] * recip(m2);
            wire [33:0] tf   = prod >> sh2;
            wire [12:0] t    = (tf > 34'd8191) ? 13'd8191 : tf[12:0];
            wire        st   = (prod & lowmask) != 34'd0;
            wire [9:0]  r    = rnd2[10*i+9:10*i];

            // rounding position: 9 for INT4; 8/9/10 by E2M1 binade for FP4
            wire [3:0]  rs   = !fmt2          ? 4'd9 :
                               (t < 13'd1024) ? 4'd8 :
                               (t < 13'd2048) ? 4'd9 : 4'd10;
            wire [9:0]  dith = r >> (4'd10 - rs);
            wire [13:0] tsr  = {1'b0, t} + {4'd0, dith};
            wire [13:0] q_sw = tsr >> rs;
            wire [12:0] q0w  = t >> rs;
            wire [5:0]  q_sr = q_sw[5:0];        // <= 35
            wire [5:0]  q0   = q0w[5:0];         // <= 31
            wire [12:0] rem  = t & ((13'd1 << rs) - 13'd1);
            wire [12:0] half = 13'd1 << (rs - 4'd1);
            wire        up   = (rem > half) || ((rem == half) && (st || q0[0]));
            wire [5:0]  q_ne = q0 + {5'd0, up};
            wire [5:0]  q    = mode2 ? q_sr : q_ne;

            // INT4
            wire [2:0]  qi   = (q > 6'd7) ? 3'd7 : q[2:0];
            wire [3:0]  ci   = sgn2[i] ? (4'd0 - {1'b0, qi}) : {1'b0, qi};

            // FP4: h = q << (rs-8), clamp 12, map to E2M1 code
            wire [7:0]  hraw = {2'b00, q} << (rs - 4'd8);
            wire [3:0]  h    = (hraw > 8'd12) ? 4'd12 : hraw[3:0];
            reg  [2:0]  cmag;
            always @* begin
                case (h)
                    4'd0: cmag = 3'd0;
                    4'd1: cmag = 3'd1;
                    4'd2: cmag = 3'd2;
                    4'd3: cmag = 3'd3;
                    4'd4: cmag = 3'd4;
                    4'd6: cmag = 3'd5;
                    4'd8: cmag = 3'd6;
                    default: cmag = 3'd7;
                endcase
            end
            wire [3:0]  cf   = {sgn2[i] && (h != 4'd0), cmag};

            assign codes_c[4*i+3:4*i] = fmt2 ? cf : ci;
        end
    endgenerate

    always @(posedge clk) begin
        codes <= codes_c;
        scale <= scale2;
    end

    always @(posedge clk) begin
        if (rst) begin
            v1 <= 1'b0; v2 <= 1'b0; out_valid <= 1'b0;
        end else begin
            v1 <= in_valid; v2 <= v1; out_valid <= v2;
        end
    end
endmodule
