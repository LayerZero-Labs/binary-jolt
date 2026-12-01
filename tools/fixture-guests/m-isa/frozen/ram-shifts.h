/* Exact ram-shifts-v2 semantics. No platform runtime or accelerator. */
#include <stdint.h>
static uint64_t ram_shifts(uint64_t n, uint64_t seed) {
    volatile uint64_t a[256];
    for (uint64_t i = 0; i < 256; ++i) a[i] = seed ^ (i * UINT64_C(0x9e3779b97f4a7c15));
    uint64_t x = seed;
    for (uint64_t i = 0; i < n; ++i) {
        unsigned j = (unsigned)((x ^ i) & 255);
        uint64_t old = a[j];
        unsigned shift = (unsigned)(x >> 58);
        uint64_t rotated = (old << shift) | (old >> ((64 - shift) & 63));
        x = (x + rotated + i) ^ (old >> (i & 63));
        a[j] = (old ^ x) + UINT64_C(0xd1b54a32d192ed03);
    }
    for (unsigned j = 0; j < 256; ++j) x ^= a[j];
    return x;
}
