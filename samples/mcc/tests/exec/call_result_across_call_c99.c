/* Test: a call's result must survive across a later call.
 *
 * On RISC-V RV32I a 32-bit multiply is an ilp32 helper call, and the result
 * of an earlier call is still live when the helper (or any other call) runs.
 * The value comes back in the fixed return register, which the next call
 * clobbers, so the lowering must copy it out (not keep it pinned there).
 * Before the fix this failed to allocate registers on RV32; the output is
 * checked against the native compiler. */
int putchar(int c);

static volatile int seed;

int pick(void) {
    seed += 3;
    return seed;
}

int scaled(int n) {
    int a = pick();          /* call result, live across the multiply call */
    int product = a * n;     /* RV32I: __mulsi3 call clobbers the return reg */
    return product + a;
}

int two_picks(void) {
    int a = pick();          /* first call result, live across the second */
    int b = pick();
    return a + b;
}

static void emit(int value) {
    if (value >= 10) putchar('0' + (value / 10) % 10);
    putchar('0' + value % 10);
    putchar('\n');
}

int main(void) {
    seed = 0;
    emit(scaled(2));   /* a=3, product=6, 6+3=9 */
    emit(two_picks()); /* a=6, b=9, 15 */
    return 0;
}
