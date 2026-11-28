// A multiply-accumulate unit: on each rising clock edge with en high, acc += a * b, where a
// and b are signed bytes and the accumulator is ACC bits wide (32 unless the instance says
// otherwise). rst clears it. A sum that does not fit wraps around, as two's complement does.
module mac #(parameter ACC = 32) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  en,
    input  wire signed [7:0]     a,
    input  wire signed [7:0]     b,
    output reg  signed [ACC-1:0] acc
);
    wire signed [ACC-1:0] product = a * b;  // computed at ACC bits, the bytes sign-extended

    always @(posedge clk)
        if (rst)
            acc <= 0;
        else if (en)
            acc <= acc + product;
endmodule
