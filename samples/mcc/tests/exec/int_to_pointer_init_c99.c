/* Test: pointers initialized from integer constant expressions (C11 6.6p9):
 * a memory-mapped register bank, a zero address, pointer arithmetic on one,
 * arrays, records and nested casts of one, static locals, and the same cast
 * used in a function body (the address is the value, not a dereference). */
#include <stdio.h>

typedef struct uart { unsigned int dr; unsigned int sr; } UART;

UART *uart1 = (UART *)(0x20000000);
char *nowhere = (char *)(0);
long *stepped = (long *)(0x1000) + 4;
long *back = (long *)(0x1020) - 4;
int *table[3] = { (int *)(0x10), (int *)(0x20), (int *)(0x30) };
struct map { int *p; unsigned short tag; } mapping = { (int *)(0x40), 7 };
void *nested = (void *)(int *)(void *)(int *)(0x50);
UART *zero_uart = (UART *)0;

static UART *static_uart = (UART *)(0x30000000);

static UART *whoami(void)
{
    return (UART *)(0x40000000);
}

int main(void)
{
    unsigned long uart_address = (unsigned long)uart1;
    unsigned long zero_address = (unsigned long)zero_uart + (unsigned long)nowhere;
    int *local = (int *)(0x60);
    printf("%lu %lu %lu\n", uart_address >> 28, uart_address & 0xffff,
           (unsigned long)static_uart >> 28);
    printf("%lu %lu %lu\n", zero_address,
           (unsigned long)((char *)stepped - (char *)uart1 - 0x20000000),
           (unsigned long)back & 0xffff);
    printf("%lu %lu %lu %d\n", (unsigned long)table[0] & 0xff,
           (unsigned long)table[2] & 0xff, (unsigned long)mapping.p & 0xff,
           mapping.tag);
    printf("%lu %lu %lu\n", (unsigned long)(int *)nested & 0xff,
           (unsigned long)local & 0xff, (unsigned long)whoami() >> 28);
    return (int)(uart_address >> 28) - (int)((unsigned long)table[1] & 0xff);
}
