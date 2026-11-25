/* STM32F103C8: 64 kB flash at 0x08000000, 20 kB SRAM at 0x20000000.
 * FLASH_KB can be overridden from the Makefile (many "C8" chips actually have 128 kB). */
FLASH_KB = DEFINED(FLASH_KB) ? FLASH_KB : 64;
STACK_SIZE = 2048;      /* the link fails if .data + .bss + this do not fit in 20 kB */

MEMORY
{
    FLASH (rx)  : ORIGIN = 0x08000000, LENGTH = 128K
    RAM   (rwx) : ORIGIN = 0x20000000, LENGTH = 20K
}

ENTRY(Reset_Handler)
_estack = ORIGIN(RAM) + LENGTH(RAM);

SECTIONS
{
    .isr_vector : { KEEP(*(.isr_vector)) } > FLASH

    .text :
    {
        *(.text*)
        *(.rodata*)
        KEEP(*(.init)) KEEP(*(.fini))
        . = ALIGN(4);
    } > FLASH

    .ARM.extab : { *(.ARM.extab* .gnu.linkonce.armextab.*) } > FLASH
    .ARM.exidx : { __exidx_start = .; *(.ARM.exidx*) __exidx_end = .; } > FLASH
    .init_array : { KEEP(*(.init_array*)) } > FLASH
    .fini_array : { KEEP(*(.fini_array*)) } > FLASH

    /* first word of RAM: semihosting request written by OpenOCD (see main.c) */
    .noinit (NOLOAD) :
    {
        KEEP(*(.noinit*))
        . = ALIGN(4);
    } > RAM
    ASSERT(ADDR(.noinit) == 0x20000000, ".noinit must start at 0x20000000 (openocd.cfg)")

    _sidata = LOADADDR(.data);
    .data :
    {
        . = ALIGN(4);
        _sdata = .;
        *(.data*)
        . = ALIGN(4);
        _edata = .;
    } > RAM AT > FLASH

    .bss (NOLOAD) :
    {
        . = ALIGN(4);
        _sbss = .;
        *(.bss*)
        *(COMMON)
        . = ALIGN(4);
        _ebss = .;
    } > RAM
    end = _ebss;      /* for newlib's _sbrk (malloc is not used) */

    _flash_used = LOADADDR(.data) + SIZEOF(.data) - ORIGIN(FLASH);
    ASSERT(_flash_used <= FLASH_KB * 1024, "Image larger than FLASH_KB: build with make FLASH_KB=128 (only if your chip has 128 kB)")
    ASSERT(_ebss + STACK_SIZE <= _estack, "Not enough RAM for .data + .bss + 2 kB stack")

}
