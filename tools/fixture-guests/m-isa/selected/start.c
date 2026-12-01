/* LLVM bitcode carries the selected RV64I entry to the installed Rust LLVM LTO
 * backend. a0 already holds the frozen input pointer; a0 is also the output. */
__attribute__((naked, section(".text.entry"), used))
void _start(void) {
    __asm__ volatile("call guest_main\nebreak");
}
