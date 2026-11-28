// Exercise 25.8: the MAC with a saturating accumulator. The sum is formed one bit wider than
// the accumulator; if it falls outside the accumulator's range, the nearest end is kept.
module mac #(parameter ACC = 32) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  en,
    input  wire signed [7:0]     a,
    input  wire signed [7:0]     b,
    output reg  signed [ACC-1:0] acc
);
    wire signed [ACC:0] sum = acc + a * b;  // one more bit: the true sum always fits
    wire signed [ACC:0] top = {2'b00, {(ACC-1){1'b1}}};     //  2^(ACC-1) - 1
    wire signed [ACC:0] bottom = {2'b11, {(ACC-1){1'b0}}};  // -2^(ACC-1)

    always @(posedge clk)
        if (rst)
            acc <= 0;
        else if (en)
            acc <= sum > top ? top[ACC-1:0] : sum < bottom ? bottom[ACC-1:0] : sum[ACC-1:0];
endmodule
