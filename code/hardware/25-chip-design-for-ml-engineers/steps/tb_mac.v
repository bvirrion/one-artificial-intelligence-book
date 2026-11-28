// The testbench: reads N pairs of bytes from vectors.hex, gives the unit one pair a clock
// cycle, and prints the accumulator after every L pairs, then clears it. vvp tb +N=.. +L=..
// LAT is the unit's latency in cycles; +TRACE prints its first six cycles.
`timescale 1ns / 1ns
module tb;
    parameter ACC = 32, LAT = 1;
    reg clk = 0, rst = 1, en = 0;
    reg signed [7:0] a = 0, b = 0;
    wire signed [ACC-1:0] acc;
    reg [15:0] vectors [0:1048575];
    integer n, l, i, cycle = 0;
`ifdef PIPE
    mac_pipe #(.ACC(ACC)) unit (.clk(clk), .rst(rst), .en(en), .a(a), .b(b), .acc(acc));
`else
    mac #(.ACC(ACC)) unit (.clk(clk), .rst(rst), .en(en), .a(a), .b(b), .acc(acc));
`endif
    always #5 clk = ~clk;
    always @(posedge clk) if (!rst) begin  // the pair this edge takes, then acc after it
        cycle = cycle + 1;
        if ($test$plusargs("TRACE") && cycle <= 6)
            #1 $display("cycle %0d: in a %0d, b %0d, en %0d; acc %0d", cycle, a, b, en, acc);
    end

    initial begin
        if (!$value$plusargs("N=%d", n)) n = 1024;
        if (!$value$plusargs("L=%d", l)) l = 16;
        $readmemh("vectors.hex", vectors, 0, n - 1);
        @(negedge clk) rst = 0;
        for (i = 0; i < n; i = i + 1) begin
            {a, b} = vectors[i];
            en = 1;
            @(negedge clk);
            if ((i + 1) % l == 0) begin
                en = 0;
                repeat (LAT - 1) @(negedge clk);  // let the last pair through the pipeline
                $display("%0d", acc);
                rst = 1;
                @(negedge clk) rst = 0;
            end
        end
        $finish;
    end
endmodule
