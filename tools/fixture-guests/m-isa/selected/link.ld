OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS {
  . = 0;
  .text : ALIGN(4) { *(.text.entry) *(.text .text.*) } = 0x13000000
  .rodata : { *(.rodata .rodata.*) }
  .data : { *(.data .data.*) *(.sdata .sdata.*) }
  .bss : { *(.bss .bss.*) *(.sbss .sbss.*) *(COMMON) }
  /DISCARD/ : { *(.riscv.attributes) *(.comment) *(.eh_frame*) }
  ASSERT(SIZEOF(.rodata) == 0, "selected test guest has no mapped ROM data")
  ASSERT(SIZEOF(.data) == 0, "selected test guest has no implicit initialized RAM")
  ASSERT(SIZEOF(.bss) == 0, "selected test guest has no implicit BSS")
  ASSERT(SIZEOF(.text) <= 65536, "selected ROM overflow")
}
