// ---------------------------------------------------------------------------
// s1_decode16 : edge decoder for one compressed S1Q block
//
// Turns 16 four-bit codes + the block's UE5M3 scale into the operand form the
// BDU array consumes:  16 x 5-bit signed q, the block's effective exponent
// x = e_scale + off(fmt)  (signed 7-bit), and the 3-bit scale mantissa.
// In a tile, one decoder bank sits on each row (A) and each column (B), so
// R+C banks serve R*C BDUs.
// ---------------------------------------------------------------------------
module s1_decode16 (
    input  wire [63:0] codes,
    input  wire [2:0]  fmt,
    input  wire [7:0]  scale,          // UE5M3
    output wire [79:0] q,              // 16 x 5-bit signed, lane i at [5i+4:5i]
    output wire [6:0]  x,              // signed effective block exponent
    output wire [2:0]  m               // scale mantissa
);
    genvar i;
    generate
        for (i = 0; i < 16; i = i + 1) begin : g
            wire signed [4:0] qi;
            s1_decode u (.code(codes[4*i+3:4*i]), .fmt(fmt), .q(qi));
            assign q[5*i+4:5*i] = qi;
        end
    endgenerate

    reg signed [6:0] off;
    always @* begin
        case (fmt)
            3'd1, 3'd2: off = -7'sd1;
            3'd4:       off = 7'sd4;
            default:    off = 7'sd0;
        endcase
    end
    assign x = $signed({2'b00, scale[7:3]}) + off;
    assign m = scale[2:0];
endmodule
