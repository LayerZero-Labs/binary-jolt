/* Division-heavy: per round, a xorshift64 step, the eight RV64M divisions and remainders on
 * data-dependent operands (64-bit DIV/DIVU/REM/REMU, 32-bit DIVW/DIVUW/REMW/REMUW) and three
 * products (MULH: signed x signed high, MULHSU: signed x full-range unsigned high, MULW). Each
 * remainder has its own dividend, so the compiler cannot derive it from a quotient (x - q*d).
 * Divisors are nonzero with magnitude >= 2 where signed: no division by zero, no signed overflow,
 * no undefined behaviour, and identical results with and without the M extension. */
#include <stdint.h>
static uint64_t word(const volatile unsigned char *p) {
    uint64_t value = 0;
    for (unsigned j = 0; j < 8; ++j) value |= (uint64_t)p[j] << (8 * j);
    return value;
}
uint64_t guest_main(const volatile unsigned char *p) {
    uint64_t n = word(p), x = word(p + 8) | 1, acc = 0;
    for (uint64_t i = 0; i < n; ++i) {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        uint64_t d = (x >> 37) | 1;                                 /* [1, 2^27) */
        int64_t sd = (int64_t)((x >> 40) | 2);                      /* magnitude [2, 2^24) */
        if (x & 4) sd = -sd;
        int32_t sd32 = (int32_t)((x >> 45) | 2);                    /* magnitude [2, 2^19) */
        if (x & 8) sd32 = -sd32;
        uint32_t ud32 = (uint32_t)(x >> 50) | 1;                    /* [1, 2^14) */
        acc += x / d;                                               /* DIVU */
        acc ^= (x ^ acc) % d;                                       /* REMU */
        acc += (uint64_t)((int64_t)(x ^ i) / sd);                   /* DIV */
        acc ^= (uint64_t)((int64_t)(x + acc) % sd);                 /* REM */
        acc += (uint64_t)(int64_t)((int32_t)(uint32_t)(x >> 3) / sd32);   /* DIVW */
        acc ^= (uint64_t)(int64_t)((int32_t)(uint32_t)(acc >> 7) % sd32); /* REMW */
        acc += (uint32_t)(x >> 11) / ud32;                          /* DIVUW */
        acc ^= (uint32_t)(acc >> 13) % ud32;                        /* REMUW */
        acc += (uint64_t)(((__int128)(int64_t)x * (__int128)(int64_t)acc) >> 64);  /* MULH */
        acc ^= (uint64_t)(((__int128)(int64_t)acc * (__int128)(unsigned __int128)x) >> 64); /* MULHSU */
        acc += (uint64_t)(int64_t)(int32_t)((uint32_t)acc * (uint32_t)x);  /* MULW */
    }
    return acc;
}
