/*
 * ANVIL - RISC-V RV32I target.
 *
 * ILP32, little-endian, no floating point.  The pools follow the psABI:
 * a0-a5 and t0-t6 are caller-saved, s1-s11 keep their values across a call,
 * and s0 is the frame pointer the printer uses as its base.  x0 reads as
 * zero; ra, sp and s0 are reserved.
 */

#include "../riscv_internal.h"
#include "../riscv_target.h"

/* Argument registers first, then the temporaries, then the saved ones: a
 * value that does not cross a call needs no save. */
static const uint8_t rv32i_alloc_gprs[] = {
    12, 13, 14, 15,             /* a2-a5 */
    10, 11,                     /* a0-a1 */
    5, 6, 7,                    /* t0-t2 */
    9, 18, 19, 20, 21, 22, 23,  /* s1, s2-s8 */
    24, 25, 26, 27              /* s9-s11 */
};

/* Spill materialization and printer temporaries: t3-t6 are printed by the
 * printer for constants and addresses outside any call, so no value may be
 * assigned to them (the allocator only names values in alloc_gprs).  t1-t2
 * follow them for spill reloads and the call's argument shuffles. */
static const uint8_t rv32i_scratch_gprs[] = {
    28, 29, 30, 31,             /* t3-t6: printer temporaries */
    6, 7                        /* t1-t2: spill and call scratch */
};

/* ILP32 registers a call may clobber: ra, t0-t6, a0-a7.  a0-a7 (x10-x17) are
 * a contiguous range; the temporaries and ra are named individually. */
static const uint64_t rv32i_call_gpr_clobbers =
    (UINT64_C(1) << RISCV_GPR_RA) | (UINT64_C(1) << RISCV_GPR_T0) | (UINT64_C(1) << RISCV_GPR_T1) |
    (UINT64_C(1) << RISCV_GPR_T2) | (UINT64_C(1) << RISCV_GPR_T3) | (UINT64_C(1) << RISCV_GPR_T4) |
    (UINT64_C(1) << RISCV_GPR_T5) | (UINT64_C(1) << RISCV_GPR_T6) |
    (((UINT64_C(1) << (RISCV_GPR_A7 + 1)) - 1) & ~((UINT64_C(1) << RISCV_GPR_A0) - 1));

const riscv_target_desc_t rv32i_target_desc = {
    .arch = ANVIL_ARCH_RISCV32,
    .name = "RISC-V RV32I",
    .alloc_gprs = rv32i_alloc_gprs,
    .num_alloc_gprs = sizeof(rv32i_alloc_gprs) / sizeof(rv32i_alloc_gprs[0]),
    .scratch_gprs = rv32i_scratch_gprs,
    .num_scratch_gprs = sizeof(rv32i_scratch_gprs) / sizeof(rv32i_scratch_gprs[0]),
    .gpr_return_reg = RISCV_GPR_A0,
    .gpr_second_return_reg = RISCV_GPR_A1,
    .indirect_call_reg = RISCV_GPR_T0,
    .num_gpr_args = 6,          /* a0-a5; the rest go on the stack */
    .call_gpr_clobbers = rv32i_call_gpr_clobbers,
    .fp_reg = RISCV_GPR_S0,
    .sret_reg = RISCV_GPR_A0,   /* a structure result pointer is the first word */
};

const riscv_target_desc_t *riscv_target_for(anvil_arch_t arch)
{
    return arch == ANVIL_ARCH_RISCV32 ? &rv32i_target_desc : NULL;
}

uint64_t riscv_printer_scratch(const riscv_target_desc_t *desc)
{
    (void)desc;
    return (UINT64_C(1) << RISCV_GPR_T3) | (UINT64_C(1) << RISCV_GPR_T4) | (UINT64_C(1) << RISCV_GPR_T5) |
           (UINT64_C(1) << RISCV_GPR_T6);
}
