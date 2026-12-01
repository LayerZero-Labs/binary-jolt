/* Multiplication-heavy: n rounds of a 256 x 256 -> 512-bit schoolbook product (16 64x64->128
 * partial products: MUL + MULHU each under rv64im, __multi3 under rv64i), folded back to 256 bits:
 *   z = x * y (512 bits);  x = (z_lo ^ z_hi) + i  (mod 2^256).
 * x and y come from splitmix64(seed); y's limbs are odd. Returns the XOR of x's limbs. */
#include <stdint.h>
typedef unsigned __int128 u128;
static uint64_t word(const volatile unsigned char *p) {
    uint64_t value = 0;
    for (unsigned j = 0; j < 8; ++j) value |= (uint64_t)p[j] << (8 * j);
    return value;
}
static uint64_t splitmix64(uint64_t *s) {
    uint64_t z = (*s += UINT64_C(0x9e3779b97f4a7c15));
    z = (z ^ (z >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)) * UINT64_C(0x94d049bb133111eb);
    return z ^ (z >> 31);
}
uint64_t guest_main(const volatile unsigned char *p) {
    uint64_t n = word(p), s = word(p + 8), x[4], y[4];
    for (unsigned k = 0; k < 4; ++k) {
        x[k] = splitmix64(&s);
        y[k] = splitmix64(&s) | 1;
    }
    for (uint64_t i = 0; i < n; ++i) {
        uint64_t z[8];
        for (unsigned k = 0; k < 8; ++k) z[k] = 0;
        for (unsigned a = 0; a < 4; ++a) {
            uint64_t carry = 0;
            for (unsigned b = 0; b < 4; ++b) {
                u128 t = (u128)x[a] * y[b] + z[a + b] + carry;
                z[a + b] = (uint64_t)t;
                carry = (uint64_t)(t >> 64);
            }
            z[a + 4] = carry;
        }
        uint64_t c = i;
        for (unsigned k = 0; k < 4; ++k) {
            u128 t = (u128)(z[k] ^ z[k + 4]) + c;
            x[k] = (uint64_t)t;
            c = (uint64_t)(t >> 64);
        }
    }
    return x[0] ^ x[1] ^ x[2] ^ x[3];
}
