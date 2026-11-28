// The MAC with one pipeline register: the product of the pair that arrives on one clock is
// added on the next. Each stage does half the work in a cycle, so the clock can be faster;
// a result comes out one cycle later, and a new pair still goes in every cycle.
module mac_pipe #(parameter ACC = 32) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  en,
    input  wire signed [7:0]     a,
    input  wire signed [7:0]     b,
    output reg  signed [ACC-1:0] acc
);
    reg signed [ACC-1:0] product;  // stage 1: the multiplier's result, held
    reg                  valid;    // whether product holds a pair to add

    always @(posedge clk)
        if (rst) begin
            product <= 0;
            valid <= 0;
            acc <= 0;
        end else begin
            product <= a * b;
            valid <= en;
            if (valid)
                acc <= acc + product;  // stage 2
        end
endmodule
