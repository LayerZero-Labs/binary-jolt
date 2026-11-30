/* Host-native oracle for a common guest: native/<workload> N SEED prints guest_main's output on
 * the 16-byte little-endian (N, SEED) input. Independent of the RISC-V compilation. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
uint64_t guest_main(const volatile unsigned char *p);
int main(int argc, char **argv) {
    if (argc != 3) return 2;
    uint64_t v[2] = {strtoull(argv[1], 0, 0), strtoull(argv[2], 0, 0)};
    unsigned char in[16];
    for (unsigned k = 0; k < 16; ++k) in[k] = (unsigned char)(v[k / 8] >> (8 * (k % 8)));
    printf("%llu\n", (unsigned long long)guest_main(in));
    return 0;
}
