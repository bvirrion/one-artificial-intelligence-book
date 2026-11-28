// A testbench for a generated multiplier of W bits: every pair when there are at most 2^16,
// otherwise 20,000 pairs from a seeded generator, each checked against Verilog's own *.
`timescale 1ns / 1ns
module tb;
    parameter W = 8;
    reg [W-1:0] a, b;
    wire [2*W-1:0] p;
    integer k, pairs, wrong = 0, seed = 1;
    mult unit (.a(a), .b(b), .p(p));

    initial begin
        pairs = (2 * W <= 16) ? (1 << (2 * W)) : 20000;
        for (k = 0; k < pairs; k = k + 1) begin
            if (2 * W <= 16) {b, a} = k;
            else {b, a} = {$random(seed), $random(seed)};
            #1;
            if (p !== a * b) wrong = wrong + 1;
        end
        $display("%0d x %0d bits: %0d pairs, %0d wrong", W, W, pairs, wrong);
        $finish;
    end
endmodule
