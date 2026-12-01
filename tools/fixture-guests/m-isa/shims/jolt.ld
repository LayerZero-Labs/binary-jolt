/* jolt-akita guest image: code from 0x80000000 (RAM_START), no data sections (the workload and
 * shim objects carry none, as on Magnetar). The host places the stack after the program end:
 * stack_end = program end, stack_start = stack_end + 128 (canary) + stack size (4096 here, the
 * host's default set_stack_size); the heap follows and is unused. */
OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS {
  . = 0x80000000;
  .text : ALIGN(8) { KEEP(*(.text.boot)) *(.text .text.*) . = ALIGN(8); }
  .rodata : { *(.rodata .rodata.* .srodata .srodata.*) }
  .data : { *(.data .data.* .sdata .sdata.*) }
  .bss : { *(.bss .bss.* .sbss .sbss.* COMMON) }
  __program_end = .;
  __stack_top = __program_end + 128 + 4096;
  /DISCARD/ : { *(.riscv.attributes) *(.comment) *(.note .note.*) *(.eh_frame*) }
  ASSERT(SIZEOF(.rodata) == 0, "common guest has no data")
  ASSERT(SIZEOF(.data) == 0, "common guest has no data")
  ASSERT(SIZEOF(.bss) == 0, "common guest has no data")
}
