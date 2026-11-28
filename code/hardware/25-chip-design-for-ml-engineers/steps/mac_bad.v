// The MAC with two mistakes that simulate without complaint: the product kept in 8 bits,
// and an enable computed from itself, a loop of logic with no register in it.
module mac_bad (
    input  wire               clk,
    input  wire               rst,
    input  wire               en,
    input  wire signed [7:0]  a,
    input  wire signed [7:0]  b,
    output reg  signed [31:0] acc
);
    wire signed [7:0] product = a * b;  // 16 bits of product into 8
    wire go = en & ~go;                 // go depends on go

    always @(posedge clk)
        if (rst)
            acc <= 0;
        else if (go)
            acc <= acc + product;
endmodule
