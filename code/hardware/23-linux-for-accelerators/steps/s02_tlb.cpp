// Ask the CPU for its TLBs. CPUID leaf 2 lists one-byte descriptors; 0xFE says "see leaf 0x18",
// and leaf 0x18 describes one TLB per subleaf until a subleaf of type 0.
#include <cpuid.h>
#include <cstdio>
#include <initializer_list>

int main() {
    unsigned a, b, c, d;
    __cpuid(2, a, b, c, d);
    bool see18 = false;
    for (unsigned reg : {a & ~0xffu, b, c, d})   // the low byte of eax is not a descriptor
        for (int k = 0; k < 4; k++) see18 |= ((reg >> (8 * k)) & 0xff) == 0xfe;
    std::printf("leaf 2: %s\n",
                see18 ? "the TLBs are described in leaf 0x18" : "no pointer to leaf 0x18");
    int found = 0;
    for (unsigned sub = 0; sub < 16; sub++) {
        __cpuid_count(0x18, sub, a, b, c, d);
        if ((d & 0x1f) == 0) continue;               // type 0: no TLB in this subleaf
        found++;
        std::printf("subleaf %u: level %u, %u ways x %u sets, page sizes mask %x\n",
                    sub, (d >> 5) & 7, b >> 16, c, b & 0xf);
    }
    std::printf("leaf 0x18: %d TLBs described\n", found);
}
