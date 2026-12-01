/* Start/IO shim for the jolt-akita guest ABI (Jolt fork 92688c2d4, default MemoryLayout of a host
 * Program with 4096-byte input/output/advice windows): the jolt counterpart of
 * benchmarks/core/guests/selected/start.c. Registers start at zero and pc at e_entry; _start sets
 * sp from the linker's __stack_top (= program end + 128-byte canary + stack size, as the host
 * derives it). The input window holds the raw input file, two Postcard varints (n, seed); they are
 * decoded into the 16-byte little-endian buffer guest_main reads. The result is written to the
 * output window as a Postcard varint in whole zero-padded doublewords, 1 is stored to the
 * termination byte and the guest spins on `j .`, exactly as the #[jolt::provable] macro ends. A
 * malformed input sets the panic byte instead. */
#include <stdint.h>

#define INPUT_START  0x7FFFA000UL
#define OUTPUT_START 0x7FFFB000UL
#define PANIC        0x7FFFC000UL
#define TERMINATION  0x7FFFC008UL

uint64_t guest_main(const volatile unsigned char *p);

__attribute__((noreturn)) static void stop(uintptr_t flag) {
    *(volatile unsigned char *)flag = 1;
    for (;;) __asm__ volatile("j .");
}

static uint64_t take_varint(const volatile unsigned char **cursor) {
    const volatile unsigned char *p = *cursor;
    uint64_t value = 0;
    for (unsigned i = 0; i < 10; ++i) {
        unsigned char byte = p[i];
        if (i == 9 && byte > 1) break; /* u64 overflow */
        value |= (uint64_t)(byte & 0x7f) << (7 * i);
        if (!(byte & 0x80)) {
            *cursor = p + i + 1;
            return value;
        }
    }
    stop(PANIC);
}

__attribute__((noreturn, used)) void jolt_main(void) {
    const volatile unsigned char *in = (const volatile unsigned char *)INPUT_START;
    volatile uint64_t args[2];
    args[0] = take_varint(&in);
    args[1] = take_varint(&in);
    uint64_t r = guest_main((const volatile unsigned char *)args);
    uint64_t lo = 0, hi = 0;
    unsigned len = 0;
    do {
        uint64_t byte = r & 0x7f;
        r >>= 7;
        if (r) byte |= 0x80;
        if (len < 8) lo |= byte << (8 * len); else hi |= byte << (8 * (len - 8));
        ++len;
    } while (r);
    volatile uint64_t *out = (volatile uint64_t *)OUTPUT_START;
    out[0] = lo;
    if (len > 8) out[1] = hi;
    stop(TERMINATION);
}

__attribute__((naked, section(".text.boot"), used)) void _start(void) {
    __asm__ volatile("lla sp, __stack_top\n"
                     "andi sp, sp, -16\n"
                     "call jolt_main");
}
