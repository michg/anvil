/*
 * ANVIL - RISC-V family internals.
 *
 * The family serves the RV32 targets.  Target policy (register pools, the
 * integer register counts of the ISA variant, load/store and branch
 * immediate ranges) comes from a riscv_target_desc_t; linkage from the ABI
 * ops, syntax from the assembler ops.
 */

#ifndef ANVIL_BACKEND_RISCV_INTERNAL_H
#define ANVIL_BACKEND_RISCV_INTERNAL_H

#include "anvil/anvil_internal.h"
#include "anvil/anvil_machine.h"

/* x0 is the constant zero: 31 registers hold values. */
enum {
    RISCV_NUM_GPRS = 32,
    RISCV_ZERO_GPR = 0
};

/* Integer register numbers (ILP32 names: temporaries, ABI registers and
 * saved registers). */
enum {
    RISCV_GPR_RA = 1,
    RISCV_GPR_SP = 2,
    RISCV_GPR_T0 = 5,
    RISCV_GPR_T1 = 6,
    RISCV_GPR_T2 = 7,
    RISCV_GPR_S0 = 8,
    RISCV_GPR_S1 = 9,
    RISCV_GPR_A0 = 10,
    RISCV_GPR_A1 = 11,
    RISCV_GPR_A7 = 17,
    RISCV_GPR_S11 = 27,
    RISCV_GPR_T3 = 28,
    RISCV_GPR_T4 = 29,
    RISCV_GPR_T5 = 30,
    RISCV_GPR_T6 = 31
};

/* ra, the stack pointer, the frame pointer and x0 never hold a value the
 * allocator may move. */
enum {
    RISCV_RESERVED_GPRS = (1u << RISCV_ZERO_GPR) | (1u << RISCV_GPR_RA) | (1u << RISCV_GPR_SP) | (1u << RISCV_GPR_S0)
};

typedef struct {
    anvil_arch_t arch;
    const char *name;
    const uint8_t *alloc_gprs;      /* caller-saved first */
    size_t num_alloc_gprs;
    const uint8_t *scratch_gprs;    /* spill and printer temporaries */
    size_t num_scratch_gprs;
    int gpr_return_reg;
    int gpr_second_return_reg;      /* the second word of a 64-bit result */
    int indirect_call_reg;          /* indirect call target (t0) */
    uint64_t call_gpr_clobbers;     /* registers a call destroys (ra, t0-t6, a0-a7) */
    int num_gpr_args;
    int fp_reg;                     /* s0 */
    unsigned sret_reg;              /* the incoming structure-return pointer */
} riscv_target_desc_t;

typedef struct {
    anvil_ctx_t *ctx;
    const riscv_target_desc_t *desc;
} riscv_backend_t;

const riscv_target_desc_t *riscv_target_for(anvil_arch_t arch);

/* The printer temporaries (t3-t6) as a register mask: they hold none of a
 * value, so an instruction the printer prints through one declares it. */
uint64_t riscv_printer_scratch(const riscv_target_desc_t *desc);

/* Source IR to MachineIR; NULL when the function cannot be lowered. */
anvil_mir_func_t *anvil_riscv_lower_func(const riscv_target_desc_t *desc, anvil_func_t *func);

/* Variadic cursors (ILP32): a state struct of the first stack argument, the
 * register save area and the byte offset into it. */
anvil_value_t *anvil_riscv_build_va_arg(anvil_backend_t *be, anvil_value_t *storage, anvil_type_t *type, const char *name);
anvil_value_t *anvil_riscv_build_va_copy(anvil_backend_t *be, anvil_value_t *cursor, const char *name);
bool anvil_riscv_build_va_copy_into(anvil_backend_t *be, anvil_value_t *destination, anvil_value_t *cursor);

/* Legality for the target, then allocation and spill materialization. */
bool anvil_riscv_regalloc_mir(const riscv_target_desc_t *desc, anvil_mir_func_t *mir);

/* Allocated MachineIR to GAS text for the RV32 targets.  `gp_model` says
 * whether the linker may rewrite a symbol reference into a gp-relative
 * access: ANVIL_RISCV_GP_NO_RELAX emits the reference sequences under
 * `.option norelax`, so no R_RISCV_RELAX reaches the linker and none of the
 * relaxed gp forms appear. */
bool anvil_riscv_emit_mir(const riscv_target_desc_t *desc, const anvil_mir_func_t *mir, anvil_riscv_gp_model_t gp_model, char **out,
                          size_t *len);

#endif /* ANVIL_BACKEND_RISCV_INTERNAL_H */
