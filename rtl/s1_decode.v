// ---------------------------------------------------------------------------
// s1_decode : S1 element decoder
//
// Every S1 element format decodes to a 5-bit signed integer q.  The format's
// power-of-two offset is applied on the (shared) block exponent path, so the
// multiplier array only ever sees 5x5-bit signed integer products.
//
//   fmt 0 INT4  : q = sext(code)              value = q
//   fmt 1 FP4   : q = +-{0,1,2,3,4,6,8,12}    value = q/2   (E2M1)
//   fmt 2 INT2S : q = 2*code[1:0] - 3         value = q/2   (+-0.5, +-1.5)
//   fmt 3 U4    : q = code (0..15)            value = q     (INT8 low nibble)
//   fmt 4 S4H   : q = sext(code)              value = 16q   (INT8 high nibble)
// ---------------------------------------------------------------------------
module s1_decode (
    input  wire [3:0]        code,
    input  wire [2:0]        fmt,
    output reg  signed [4:0] q
);
    reg [4:0] mag;
    always @* begin
        case (code[2:0])
            3'd0: mag = 5'd0;
            3'd1: mag = 5'd1;
            3'd2: mag = 5'd2;
            3'd3: mag = 5'd3;
            3'd4: mag = 5'd4;
            3'd5: mag = 5'd6;
            3'd6: mag = 5'd8;
            default: mag = 5'd12;
        endcase
        case (fmt)
            3'd0, 3'd4: q = {code[3], code};
            3'd1:       q = code[3] ? -$signed(mag) : $signed(mag);
            3'd2:       q = $signed({2'b00, code[1:0], 1'b0}) - 5'sd3;
            3'd3:       q = $signed({1'b0, code});
            default:    q = 5'sd0;
        endcase
    end
endmodule
