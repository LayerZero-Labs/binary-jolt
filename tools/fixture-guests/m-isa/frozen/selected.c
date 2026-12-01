/* Use with the unchanged selected entry/linker and an approved profile adapter.
 * The private-input offset is supplied from the actual approved EEI catalog. */
#include "ram-shifts.h"
#include "software-sha256.h"
#ifndef WORKLOAD_SHA256
#define WORKLOAD_SHA256 0
#endif
static uint64_t word(const volatile unsigned char *p) {
    uint64_t value=0;
    for (unsigned j=0;j<8;++j) value|=(uint64_t)p[j]<<(8*j);
    return value;
}
uint64_t guest_main(const volatile unsigned char *p) {
    uint64_t n=word(p),seed=word(p+8);
    return WORKLOAD_SHA256 ? software_sha256(n,seed) : ram_shifts(n,seed);
}
