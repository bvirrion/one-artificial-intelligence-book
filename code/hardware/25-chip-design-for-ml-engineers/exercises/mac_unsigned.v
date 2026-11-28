// Exercise 25.4: the MAC with `signed` left off its two inputs. Everything else is as mac.v.
module mac #(parameter ACC = 32) (
    input  wire                  clk,
    input  wire                  rst,
    input  wire                  en,
    input  wire        [7:0]     a,
    input  wire        [7:0]     b,
    output reg  signed [ACC-1:0] acc
);
    wire signed [ACC-1:0] product = a * b;  // computed at ACC bits, the bytes sign-extended

    always @(posedge clk)
        if (rst)
            acc <= 0;
        else if (en)
            acc <= acc + product;
endmodule
