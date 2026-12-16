/*
 * ANVIL - RISC-V MachineIR to GAS text.
 *
 * RV32I, ilp32: a GPR vreg is one of x1..x31 (x0 reads as zero), so
 * eight-bit, 16-bit and 32-bit loads and stores cover every access.  The
 * printer frames a function with the psABI record (ra and the caller's s0
 * at the top of the frame), saves the s-registers the function writes,
 * keeps the stack 16-byte aligned and materializes any constant its
 * instruction has no field for through a printer temporary with `li`.
 */

#include "../common/gnu_data.h"
#include "../common/mir_isel.h"
#include "../common/obj_format.h"
#include "../common/parallel_move.h"
#include "riscv_internal.h"
#include "riscv_target.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* GAS register names in x-number order. */
static const char *const riscv_gpr_names[RISCV_NUM_GPRS] = {
    "zero", "ra", "sp", "gp", "tp", "t0", "t1", "t2",
    "s0", "s1", "a0", "a1", "a2", "a3", "a4", "a5",
    "a6", "a7", "s2", "s3", "s4", "s5", "s6", "s7",
    "s8", "s9", "s10", "s11", "t3", "t4", "t5", "t6",
};

enum { RISCV_NUM_SAVED = RISCV_GPR_S11 - RISCV_GPR_S1 + 1 };

/* The printer temporaries: t3-t6, never in a value pool. */
enum { RISCV_NUM_TEMPS = 4 };

/* The frame is one allocation of `frame_span` bytes below the caller's sp.
 * s0 points into it so that every object has the same `s0 - offset` address
 * with and without a dynamic alloca: below the record are the outgoing
 * arguments, then the record (ra and the caller's s0), then the frame and
 * spill slots downward, and s0 sits `fp_from_sp` bytes above sp. */
enum {
    RISCV_RECORD_RA = 0,        /* the incoming ra, at s0 + 0 */
    RISCV_RECORD_FP = 4,        /* the caller's s0, at s0 + 4 */
    RISCV_FRAME_HEADER = 8,     /* outgoing arguments start there */
    RISCV_STACK_ALIGN = 16      /* the psABI stack alignment */
};

typedef struct {
    const anvil_mir_func_t *mir;
    const riscv_target_desc_t *desc;
    anvil_strbuf_t code;
    anvil_mir_isel_facts_t isel;
    anvil_mir_layout_t layout;
    anvil_mir_block_t block;
    size_t num_spill_offsets;
    int *frame_slot_offsets;
    size_t num_frame_slot_offsets;
    int *spill_slot_offsets;
    int saved_offsets[RISCV_NUM_SAVED];
    int outgoing_size;
    int frame_span;             /* the whole allocation, a multiple of the stack align */
    int fp_from_sp;             /* s0's offset from the allocated sp: -lo */
    int located;                /* the offset from s0 of the caller's first stack word */
    anvil_cpu_features_t features; /* the CPU model's extensions (RV32M, ...) */
    anvil_riscv_gp_model_t gp_model; /* whether symbol references may relax to gp-relative */
    bool has_frame;
    bool uses_fp;               /* s0 addresses the frame (not only the record) */
    bool needs_record;          /* ra and the caller's s0 are saved at s0 */
    bool failed;
} riscv_mir_emit_t;

static void riscv_load_imm(riscv_mir_emit_t *emit, const char *reg, int64_t value);
static const char *riscv_operand(riscv_mir_emit_t *emit, anvil_mir_vreg_t vreg, int slot, int64_t *constant);

static int riscv_align_up(int value, int align)
{
    return (value + align - 1) & ~(align - 1);
}

static int riscv_bytes(uint16_t size_bits)
{
    return size_bits > 32 ? 4 : (int)((size_bits + 7) / 8);
}

static bool riscv_is_power_of_two(int64_t value)
{
    return value > 0 && (value & (value - 1)) == 0;
}

/* The shift count of a power of two. */
static int riscv_log2(int64_t value)
{
    int shift = 0;
    for (int64_t rest = value; rest > 1; rest >>= 1)
        shift++;
    return shift;
}

static const char *riscv_temp(int slot)
{
    static const int temps[RISCV_NUM_TEMPS] = { RISCV_GPR_T3, RISCV_GPR_T4, RISCV_GPR_T5, RISCV_GPR_T6 };
    return riscv_gpr_names[temps[slot]];
}

/* The register `vreg` holds.  A value with no live interval at all is read
 * or written by no instruction: zero.  A registerless value has no register
 * of its own: every reader takes it in place (riscv_operand), never as a
 * register name; a destination must then be named here. */
static const char *riscv_reg_name(riscv_mir_emit_t *emit, anvil_mir_vreg_t vreg)
{
    const anvil_regalloc_assignment_t *assignment = anvil_mir_get_assignment(emit->mir, vreg);
    if (!assignment || assignment->phys_reg < 0 || assignment->phys_reg >= RISCV_NUM_GPRS) {
        const anvil_mir_vreg_info_t *info = anvil_mir_get_vreg_info(emit->mir, vreg);
        if (!info || !info->registerless)
            emit->failed = true;
        return riscv_gpr_names[RISCV_ZERO_GPR];
    }
    return riscv_gpr_names[assignment->phys_reg];
}

static bool riscv_fits_imm12(int64_t value)
{
    return value >= -2048 && value <= 2047;
}

static const char *riscv_load_op(int bytes, bool is_signed)
{
    if (bytes <= 1)
        return is_signed ? "lb" : "lbu";
    if (bytes <= 2)
        return is_signed ? "lh" : "lhu";
    return "lw";
}

static const char *riscv_store_op(int bytes)
{
    if (bytes <= 1)
        return "sb";
    if (bytes <= 2)
        return "sh";
    return "sw";
}

/* `li` with a 32-bit constant: the assembler expands it into lui/addi
 * (lui/addi/nop when bit 31 needs sign correction). */
static void riscv_load_imm(riscv_mir_emit_t *emit, const char *reg, int64_t value)
{
    anvil_strbuf_appendf(&emit->code, "\tli %s, %lld\n", reg, (long long)(int32_t)value);
}

static void riscv_emit_mv(riscv_mir_emit_t *emit, const char *dst, const char *src)
{
    if (strcmp(dst, src) != 0)
        anvil_strbuf_appendf(&emit->code, "\tmv %s, %s\n", dst, src);
}

/* The vregs a move/select's value uses were claimed for: a value written
 * when the printer reads it, never to be folded into another instruction. */
static void riscv_mark_value_read(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    for (size_t use = 0; use < info->num_uses; use++) {
        anvil_mir_vreg_t vreg = anvil_mir_get_instr_use(emit->mir, index, use);
        if (vreg < emit->isel.num_vregs)
            emit->isel.materialize[vreg] = true;
    }
}

/* An immediate can be folded in place only where the printer puts it in the
 * instruction's own immediate field.  RISC-V's arithmetic and logical
 * immediates are the second operand (`addi dst, lhs, imm` etc.); a constant
 * first operand goes through riscv_operand, i.e. it must be materialized.
 * Declaring operand 0 foldable here would leave it uninitialized. */
static bool riscv_isel_takes_imm(void *ctx, size_t index, const anvil_mir_instr_info_t *info, size_t use, int64_t value)
{
    (void)ctx;
    (void)index;
    switch (info->op) {
        case ANVIL_MIR_OP_ADD:
            return use == 1 && riscv_fits_imm12(value);
        case ANVIL_MIR_OP_SUB:
            return use == 1 && riscv_fits_imm12(-value);
        case ANVIL_MIR_OP_AND:
        case ANVIL_MIR_OP_OR:
        case ANVIL_MIR_OP_XOR:
            return use == 1 && riscv_fits_imm12(value);
        case ANVIL_MIR_OP_SHL:
        case ANVIL_MIR_OP_SHR:
        case ANVIL_MIR_OP_SAR:
            return use == 1 && value >= 0 && value <= 31;
        case ANVIL_MIR_OP_LOAD:
        case ANVIL_MIR_OP_STORE:
        case ANVIL_MIR_OP_CALL_STACK_ARG:
            return (info->has_imm && info->imm == value) || riscv_fits_imm12(value);
        default:
            return false;
    }
}

static bool riscv_isel_takes_symbol(void *ctx, size_t index, const anvil_mir_instr_info_t *info, size_t use, const char *symbol,
                                    int64_t offset)
{
    (void)ctx;
    (void)index;
    (void)info;
    (void)use;
    (void)symbol;
    (void)offset;
    return false;
}

static bool riscv_build_frame(riscv_mir_emit_t *emit)
{
    for (int i = 0; i < RISCV_NUM_SAVED; i++)
        emit->saved_offsets[i] = 0;

    /* Saved registers first, below s0: the callee-saved registers of the
     * allocation pool the function writes (a call preserves them).  Offsets
     * are negative (s0 relative), so zero marks an unused slot. */
    int offset = 0;
    int pool[RISCV_NUM_GPRS];
    for (int i = 0; i < emit->desc->num_alloc_gprs; i++)
        pool[i] = emit->desc->alloc_gprs[i];
    int saved[RISCV_NUM_GPRS];
    size_t num_saved = anvil_mir_isel_saved_registers(emit->mir, &emit->isel, ANVIL_MIR_REG_GPR, pool,
                                                      (size_t)emit->desc->num_alloc_gprs, emit->desc->call_gpr_clobbers, saved);
    for (size_t i = 0; i < num_saved; i++)
        emit->saved_offsets[saved[i] - RISCV_GPR_S1] = offset -= 4;

    size_t num_instrs = anvil_mir_num_instrs(emit->mir);
    for (size_t index = 0; index < num_instrs; index++) {
        anvil_mir_instr_info_t info;
        if (!anvil_mir_get_instr_info(emit->mir, index, &info))
            return false;
        if (info.op != ANVIL_MIR_OP_CALL_STACK_ARG)
            continue;
        anvil_mir_vreg_t value = info.num_uses ? anvil_mir_get_instr_use(emit->mir, index, 0) : ANVIL_MIR_NO_VREG;
        const anvil_mir_vreg_info_t *value_info = value != ANVIL_MIR_NO_VREG ? anvil_mir_get_vreg_info(emit->mir, value) : NULL;
        if (!value_info || !info.has_imm || info.imm < 0 || info.imm > INT32_MAX - RISCV_FRAME_HEADER - 4)
            return false;
        int end = RISCV_FRAME_HEADER + (int)info.imm + riscv_bytes(value_info->size_bits);
        if (end > emit->outgoing_size)
            emit->outgoing_size = end;
    }
    emit->outgoing_size = riscv_align_up(emit->outgoing_size, RISCV_STACK_ALIGN);

    /* Everything below s0 is addressed `s0 + offset` with a negative offset:
     * the saved registers first, then the frame slots, then the spill slots,
     * each layer stacked below the one above it and never above s0, so no
     * object shares an address with the record (ra at s0 + 0, the caller's s0
     * at s0 + 4).  The slot layouts below their top report each slot's end, so
     * a slot's base below a 16-byte aligned layer bottom `lo` is `lo - end`,
     * which keeps every slot aligned because s0 and `lo` are 16-byte aligned. */
    int lo = offset & ~(RISCV_STACK_ALIGN - 1);
    emit->num_frame_slot_offsets = anvil_mir_num_frame_slots(emit->mir);
    if (emit->num_frame_slot_offsets > 0) {
        emit->frame_slot_offsets = calloc(emit->num_frame_slot_offsets, sizeof(*emit->frame_slot_offsets));
        if (!emit->frame_slot_offsets)
            return false;
        int end = 0;
        if (!anvil_mir_layout_frame_slots(emit->mir, 0, 4, RISCV_STACK_ALIGN, 0, true, emit->frame_slot_offsets, &end))
            return false;
        for (size_t i = 0; i < emit->num_frame_slot_offsets; i++)
            emit->frame_slot_offsets[i] = lo - emit->frame_slot_offsets[i];
        lo -= end;
    }

    emit->num_spill_offsets = anvil_mir_num_spills(emit->mir);
    if (emit->num_spill_offsets > 0) {
        emit->spill_slot_offsets = calloc(emit->num_spill_offsets, sizeof(*emit->spill_slot_offsets));
        if (!emit->spill_slot_offsets)
            return false;
        int end = 0;
        if (!anvil_mir_layout_spill_slots(emit->mir, 0, 4, RISCV_STACK_ALIGN, true, emit->spill_slot_offsets, &end))
            return false;
        for (size_t i = 0; i < emit->num_spill_offsets; i++)
            emit->spill_slot_offsets[i] = lo - emit->spill_slot_offsets[i];
        lo -= end;
    }

    /* s0 addresses the frame when the function has slots, spilled values or
     * saved registers (`lo` is below s0) or must save its caller's s0.  A
     * function that sets s0 must preserve the caller's copy, so it needs the
     * record too; a leaf that touches neither is a leaf that keeps no state
     * across a call and needs no record. */
    emit->uses_fp = lo < 0 || emit->num_frame_slot_offsets > 0 || emit->num_spill_offsets > 0;
    /* The epilogue reads the record through s0, and s0's caller copy is saved
     * in the record, so a function with a record always sets s0. */
    emit->needs_record = anvil_mir_needs_frame_record(emit->mir) || emit->uses_fp;
    emit->uses_fp = emit->uses_fp || emit->needs_record;
    int above = emit->needs_record ? emit->outgoing_size + RISCV_FRAME_HEADER : 0;
    emit->fp_from_sp = riscv_align_up(riscv_align_up(-lo, RISCV_STACK_ALIGN) + above, RISCV_STACK_ALIGN);
    emit->frame_span = riscv_align_up(emit->fp_from_sp + above, RISCV_STACK_ALIGN);
    emit->located = above + (emit->frame_span - emit->fp_from_sp);
    emit->has_frame = emit->frame_span > 0;
    return true;
}

/* A load or store of `reg` at `offset` bytes from `base`: the immediate
 * field of the instruction, or a temporary holding the full 32-bit offset
 * with the base added to it. */
static void riscv_load_from(riscv_mir_emit_t *emit, const char *op, const char *reg, const char *base, int64_t offset)
{
    if (riscv_fits_imm12(offset)) {
        anvil_strbuf_appendf(&emit->code, "\t%s %s, %lld(%s)\n", op, reg, (long long)offset, base);
        return;
    }
    const char *temp = riscv_temp(0);
    riscv_load_imm(emit, temp, offset);
    anvil_strbuf_appendf(&emit->code, "\tadd %s, %s, %s\n", temp, base, temp);
    anvil_strbuf_appendf(&emit->code, "\t%s %s, 0(%s)\n", op, reg, temp);
}

/* The address `offset` bytes from `base`, in the same temporary slot. */
static void riscv_address_from(riscv_mir_emit_t *emit, const char *reg, const char *base, int64_t offset)
{
    if (riscv_fits_imm12(offset))
        anvil_strbuf_appendf(&emit->code, "\taddi %s, %s, %lld\n", reg, base, (long long)offset);
    else
        riscv_load_from(emit, "addi", reg, base, offset);
}

/* A frame object at s0 + `offset`.  Only a dynamic allocation moves sp, and
 * it leaves s0 where it is. */
static void riscv_frame_access(riscv_mir_emit_t *emit, const char *op, const char *reg, int64_t offset)
{
    riscv_load_from(emit, op, reg, riscv_gpr_names[emit->desc->fp_reg], offset);
}

/* sp + `bytes` (negative: sp - |bytes|), through a temporary when the
 * immediate field cannot hold it. */
static void riscv_emit_sp_offset(riscv_mir_emit_t *emit, const char *op, int64_t bytes)
{
    const char *sp = riscv_gpr_names[RISCV_GPR_SP];
    if (riscv_fits_imm12(bytes)) {
        anvil_strbuf_appendf(&emit->code, "\taddi %s, %s, %lld\n", sp, sp, (long long)bytes);
        return;
    }
    const char *temp = riscv_temp(0);
    riscv_load_imm(emit, temp, bytes);
    anvil_strbuf_appendf(&emit->code, "\t%s %s, %s, %s\n", op, sp, sp, temp);
}

/* The record (ra and the caller's s0) at s0 + 0.  Reading it writes ra and
 * s0 only. */
static void riscv_emit_record(riscv_mir_emit_t *emit, const char *op, bool restore)
{
    const char *ra = riscv_gpr_names[RISCV_GPR_RA];
    const char *fp = riscv_gpr_names[emit->desc->fp_reg];
    if (restore) {
        /* ra before fp: fp is the record base, so it must stay the frame
         * pointer until ra is read; restoring it first would aim the ra load
         * at the caller's frame. */
        riscv_load_from(emit, op, ra, fp, RISCV_RECORD_RA);
        riscv_load_from(emit, op, fp, fp, RISCV_RECORD_FP);
        return;
    }
    riscv_load_from(emit, op, ra, fp, RISCV_RECORD_RA);
    riscv_load_from(emit, op, fp, fp, RISCV_RECORD_FP);
}

/* The prologue part of va_start: each va_start's register save area gets the
 * incoming a0-a5 before any body instruction can overwrite them (the body
 * ones may be allocated those registers). */
static void riscv_emit_variadic_register_save(riscv_mir_emit_t *emit)
{
    size_t num_instrs = anvil_mir_num_instrs(emit->mir);
    for (size_t index = 0; index < num_instrs; index++) {
        anvil_mir_instr_info_t info;
        if (!anvil_mir_get_instr_info(emit->mir, index, &info)) {
            emit->failed = true;
            return;
        }
        if (info.op != ANVIL_MIR_OP_VA_START || info.frame_slot < 0 || (size_t)info.frame_slot >= emit->num_frame_slot_offsets)
            continue;
        int64_t save = emit->frame_slot_offsets[info.frame_slot];
        for (int arg = 0; arg < emit->desc->num_gpr_args; arg++)
            riscv_frame_access(emit, "sw", riscv_gpr_names[RISCV_GPR_A0 + arg], save + arg * 4);
    }
}

static void riscv_emit_prologue(riscv_mir_emit_t *emit)
{
    const char *name = anvil_mir_func_name(emit->mir);
    anvil_strbuf_appendf(&emit->code, "\t.text\n\t.globl %s\n\t.type %s, @function\n%s:\n", name, name, name);
    if (!emit->has_frame)
        return;

    riscv_emit_sp_offset(emit, "sub", -(int64_t)emit->frame_span);
    if (emit->needs_record) {
        /* Save the caller's ra and s0 into the record at the incoming fp, sp
         * relative, before fp is repointed at this frame; storing through fp
         * afterwards would write the callee's own fp over the caller's. */
        const char *sp = riscv_gpr_names[RISCV_GPR_SP];
        riscv_load_from(emit, "sw", riscv_gpr_names[RISCV_GPR_RA], sp, (int64_t)emit->fp_from_sp + RISCV_RECORD_RA);
        riscv_load_from(emit, "sw", riscv_gpr_names[emit->desc->fp_reg], sp, (int64_t)emit->fp_from_sp + RISCV_RECORD_FP);
    }
    if (emit->uses_fp)
        riscv_address_from(emit, riscv_gpr_names[emit->desc->fp_reg], riscv_gpr_names[RISCV_GPR_SP], emit->fp_from_sp);

    riscv_emit_variadic_register_save(emit);

    for (int index = 0; index < RISCV_NUM_SAVED; index++)
        if (emit->saved_offsets[index] != 0)
            riscv_frame_access(emit, "sw", riscv_gpr_names[RISCV_GPR_S1 + index], emit->saved_offsets[index]);
}

/* The return value in a0, from `vreg`: a narrow one extended to its own
 * width (the psABI leaves the rest unspecified). */
static void riscv_emit_return_value(riscv_mir_emit_t *emit, anvil_mir_vreg_t vreg)
{
    const anvil_mir_vreg_info_t *info = anvil_mir_get_vreg_info(emit->mir, vreg);
    if (!info) {
        emit->failed = true;
        return;
    }
    const char *dst = riscv_gpr_names[emit->desc->gpr_return_reg];
    int64_t constant = 0;
    const char *src = riscv_operand(emit, vreg, 0, &constant);
    int bytes = riscv_bytes(info->size_bits);
    if (bytes <= 1 && info->is_signed)
        anvil_strbuf_appendf(&emit->code, "\tslli %s, %s, 24\n\tsrai %s, %s, 24\n", dst, src, dst, dst);
    else if (bytes <= 1)
        anvil_strbuf_appendf(&emit->code, "\tandi %s, %s, 255\n", dst, src);
    else if (bytes <= 2 && info->is_signed)
        anvil_strbuf_appendf(&emit->code, "\tslli %s, %s, 16\n\tsrai %s, %s, 16\n", dst, src, dst, dst);
    else if (bytes <= 2)
        anvil_strbuf_appendf(&emit->code, "\tslli %s, %s, 16\n\tsrli %s, %s, 16\n", dst, src, dst, dst);
    else
        riscv_emit_mv(emit, dst, src);
}

static void riscv_emit_epilogue(riscv_mir_emit_t *emit)
{
    if (!emit->has_frame) {
        anvil_strbuf_append(&emit->code, "\tret\n");
        return;
    }

    for (int index = RISCV_NUM_SAVED - 1; index >= 0; index--)
        if (emit->saved_offsets[index] != 0)
            riscv_frame_access(emit, "lw", riscv_gpr_names[RISCV_GPR_S1 + index], emit->saved_offsets[index]);

    if (emit->needs_record)
        riscv_emit_record(emit, "lw", true);
    riscv_emit_sp_offset(emit, "add", emit->frame_span);
    anvil_strbuf_append(&emit->code, "\tret\n");
}

/* An operand register: its vreg, or the constant it holds materialized in
 * a printer temporary (`slot`).  `constant` receives what the temporary
 * holds, so an instruction that can take the constant in its own field
 * emits it in place. */
static const char *riscv_operand(riscv_mir_emit_t *emit, anvil_mir_vreg_t vreg, int slot, int64_t *constant)
{
    int64_t value = 0;
    if (anvil_mir_isel_constant(&emit->isel, vreg, &value) && !anvil_mir_isel_materialize(&emit->isel, vreg)) {
        *constant = value;
        const char *reg = riscv_temp(slot);
        riscv_load_imm(emit, reg, value);
        return reg;
    }
    return riscv_reg_name(emit, vreg);
}

static void riscv_emit_label(riscv_mir_emit_t *emit, anvil_mir_block_t block)
{
    anvil_mir_block_t target = anvil_mir_layout_target(&emit->layout, block);
    anvil_strbuf_appendf(&emit->code, ".L%s_%u", anvil_mir_func_name(emit->mir), (unsigned)target);
}

static void riscv_emit_branch(riscv_mir_emit_t *emit, anvil_mir_block_t to)
{
    anvil_mir_block_t target = anvil_mir_layout_target(&emit->layout, to);
    if (anvil_mir_layout_falls_into(&emit->layout, emit->block, target))
        return;
    anvil_strbuf_append(&emit->code, "\tj ");
    riscv_emit_label(emit, to);
    anvil_strbuf_append(&emit->code, "\n");
}

static void riscv_emit_binary(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    anvil_mir_vreg_t lhs = anvil_mir_get_instr_use(emit->mir, index, 0);
    anvil_mir_vreg_t rhs = anvil_mir_get_instr_use(emit->mir, index, 1);
    if (lhs == ANVIL_MIR_NO_VREG || rhs == ANVIL_MIR_NO_VREG) {
        emit->failed = true;
        return;
    }
    riscv_mark_value_read(emit, index, info);
    const char *dst = riscv_reg_name(emit, info->def);
    int64_t lhs_constant = 0;
    const char *a = riscv_operand(emit, lhs, 0, &lhs_constant);
    int64_t constant = 0;
    bool known = anvil_mir_isel_constant(&emit->isel, rhs, &constant);

    switch (info->op) {
        case ANVIL_MIR_OP_ADD:
            if (known && riscv_fits_imm12(constant)) {
                anvil_strbuf_appendf(&emit->code, "\taddi %s, %s, %lld\n", dst, a, (long long)constant);
                return;
            }
            anvil_strbuf_appendf(&emit->code, "\tadd %s, %s, %s\n", dst, a, riscv_operand(emit, rhs, 1, &constant));
            return;
        case ANVIL_MIR_OP_SUB:
            if (known && riscv_fits_imm12(-constant)) {
                anvil_strbuf_appendf(&emit->code, "\taddi %s, %s, %lld\n", dst, a, (long long)-constant);
                return;
            }
            anvil_strbuf_appendf(&emit->code, "\tsub %s, %s, %s\n", dst, a, riscv_operand(emit, rhs, 1, &constant));
            return;
        case ANVIL_MIR_OP_AND:
        case ANVIL_MIR_OP_OR:
        case ANVIL_MIR_OP_XOR: {
            const char *op = info->op == ANVIL_MIR_OP_AND ? "and" : info->op == ANVIL_MIR_OP_OR ? "or" : "xor";
            if (known && riscv_fits_imm12(constant)) {
                anvil_strbuf_appendf(&emit->code, "\t%si %s, %s, %lld\n", op, dst, a, (long long)constant);
                return;
            }
            anvil_strbuf_appendf(&emit->code, "\t%s %s, %s, %s\n", op, dst, a, riscv_operand(emit, rhs, 1, &constant));
            return;
        }
        case ANVIL_MIR_OP_SHL:
        case ANVIL_MIR_OP_SHR:
        case ANVIL_MIR_OP_SAR: {
            const char *op = info->op == ANVIL_MIR_OP_SHL ? "sll" : info->op == ANVIL_MIR_OP_SHR ? "srl" : "sra";
            if (known) {
                anvil_strbuf_appendf(&emit->code, "\t%si %s, %s, %lld\n", op, dst, a, (long long)(constant & 31));
                return;
            }
            anvil_strbuf_appendf(&emit->code, "\t%s %s, %s, %s\n", op, dst, a, riscv_operand(emit, rhs, 1, &constant));
            return;
        }
        case ANVIL_MIR_OP_MUL:
            /* RV32M has a product in one instruction; without it the lowering
             * calls __mulsi3, and a constant factor becomes a shift here. */
            if (emit->features & ANVIL_FEATURE_RISCV_M) {
                anvil_strbuf_appendf(&emit->code, "\tmul %s, %s, %s\n", dst, a, riscv_operand(emit, rhs, 1, &constant));
                return;
            }
            if (known && (riscv_is_power_of_two(constant) || riscv_is_power_of_two(-constant)) && constant != INT64_MIN) {
                int shift = riscv_log2(constant < 0 ? -constant : constant);
                anvil_strbuf_appendf(&emit->code, "\tslli %s, %s, %d\n", dst, a, shift);
                if (constant < 0)
                    anvil_strbuf_appendf(&emit->code, "\tsub %s, %s, %s\n", dst, riscv_gpr_names[RISCV_ZERO_GPR], dst);
                return;
            }
            emit->failed = true;
            return;
        case ANVIL_MIR_OP_SDIV:
        case ANVIL_MIR_OP_UDIV:
        case ANVIL_MIR_OP_SMOD:
        case ANVIL_MIR_OP_UMOD:
            /* RV32M divides in one instruction; without it the lowering calls
             * the ilp32 helpers, and none of these reaches the printer. */
            if (emit->features & ANVIL_FEATURE_RISCV_M) {
                const char *op = info->op == ANVIL_MIR_OP_SDIV   ? "div"
                                 : info->op == ANVIL_MIR_OP_UDIV ? "divu"
                                 : info->op == ANVIL_MIR_OP_SMOD ? "rem"
                                                                 : "remu";
                anvil_strbuf_appendf(&emit->code, "\t%s %s, %s, %s\n", op, dst, a, riscv_operand(emit, rhs, 1, &constant));
                return;
            }
            emit->failed = true;
            return;
        default:
            /* Division and modulo have no RV32I instruction: the lowering
             * calls the ilp32 run-time helpers. */
            emit->failed = true;
            return;
    }
}

static void riscv_emit_unary(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    anvil_mir_vreg_t src = anvil_mir_get_instr_use(emit->mir, index, 0);
    if (src == ANVIL_MIR_NO_VREG) {
        emit->failed = true;
        return;
    }
    riscv_mark_value_read(emit, index, info);
    const char *dst = riscv_reg_name(emit, info->def);
    int64_t constant = 0;
    const char *a = riscv_operand(emit, src, 0, &constant);
    if (info->op == ANVIL_MIR_OP_NEG)
        anvil_strbuf_appendf(&emit->code, "\tsub %s, %s, %s\n", dst, riscv_gpr_names[RISCV_ZERO_GPR], a);
    else if (info->op == ANVIL_MIR_OP_NOT)
        anvil_strbuf_appendf(&emit->code, "\txori %s, %s, -1\n", dst, a);
    else
        emit->failed = true;
}

/* A narrow value widened to 32 bits, in `reg` (signed or not). */
static void riscv_emit_widen(riscv_mir_emit_t *emit, const char *reg, const char *src, unsigned bits, bool is_signed)
{
    unsigned shift = 32 - bits;
    anvil_strbuf_appendf(&emit->code, "\tslli %s, %s, %u\n", reg, src, shift);
    anvil_strbuf_appendf(&emit->code, "\tsr%ci %s, %s, %u\n", is_signed ? 'a' : 'l', reg, reg, shift);
}

static void riscv_emit_compare(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    anvil_mir_vreg_t lhs = anvil_mir_get_instr_use(emit->mir, index, 0);
    anvil_mir_vreg_t rhs = anvil_mir_get_instr_use(emit->mir, index, 1);
    const anvil_mir_vreg_info_t *lhs_info = lhs != ANVIL_MIR_NO_VREG ? anvil_mir_get_vreg_info(emit->mir, lhs) : NULL;
    const anvil_mir_vreg_info_t *rhs_info = rhs != ANVIL_MIR_NO_VREG ? anvil_mir_get_vreg_info(emit->mir, rhs) : NULL;
    if (!lhs_info || !rhs_info) {
        emit->failed = true;
        return;
    }
    riscv_mark_value_read(emit, index, info);
    const char *dst = riscv_reg_name(emit, info->def);
    const char *zero = riscv_gpr_names[RISCV_ZERO_GPR];

    /* RV32I compares whole registers: a narrow operand is widened to its own
     * width first, in a printer temporary. */
    int64_t lhs_constant = 0;
    const char *a = riscv_operand(emit, lhs, 0, &lhs_constant);
    if (lhs_info->size_bits < 32) {
        const char *wide = riscv_temp(2);
        riscv_emit_widen(emit, wide, a, lhs_info->size_bits, lhs_info->is_signed);
        a = wide;
    }
    int64_t rhs_constant = 0;
    const char *b = riscv_operand(emit, rhs, 1, &rhs_constant);
    if (rhs_info->size_bits < 32) {
        const char *wide = riscv_temp(3);
        riscv_emit_widen(emit, wide, b, rhs_info->size_bits, rhs_info->is_signed);
        b = wide;
    }

    switch (info->op) {
        case ANVIL_MIR_OP_CMP_EQ:
            anvil_strbuf_appendf(&emit->code, "\txor %s, %s, %s\n\tsltiu %s, %s, 1\n", dst, a, b, dst, dst);
            return;
        case ANVIL_MIR_OP_CMP_NE:
            anvil_strbuf_appendf(&emit->code, "\txor %s, %s, %s\n\tsltu %s, %s, %s\n", dst, a, b, dst, zero, dst);
            return;
        case ANVIL_MIR_OP_CMP_LT:
            anvil_strbuf_appendf(&emit->code, "\tslt %s, %s, %s\n", dst, a, b);
            return;
        case ANVIL_MIR_OP_CMP_GE:
            anvil_strbuf_appendf(&emit->code, "\tslt %s, %s, %s\n\txori %s, %s, 1\n", dst, a, b, dst, dst);
            return;
        case ANVIL_MIR_OP_CMP_GT:
            anvil_strbuf_appendf(&emit->code, "\tslt %s, %s, %s\n", dst, b, a);
            return;
        case ANVIL_MIR_OP_CMP_LE:
            anvil_strbuf_appendf(&emit->code, "\tslt %s, %s, %s\n\txori %s, %s, 1\n", dst, b, a, dst, dst);
            return;
        case ANVIL_MIR_OP_CMP_ULT:
            anvil_strbuf_appendf(&emit->code, "\tsltu %s, %s, %s\n", dst, a, b);
            return;
        case ANVIL_MIR_OP_CMP_UGE:
            anvil_strbuf_appendf(&emit->code, "\tsltu %s, %s, %s\n\txori %s, %s, 1\n", dst, a, b, dst, dst);
            return;
        case ANVIL_MIR_OP_CMP_UGT:
            anvil_strbuf_appendf(&emit->code, "\tsltu %s, %s, %s\n", dst, b, a);
            return;
        case ANVIL_MIR_OP_CMP_ULE:
            anvil_strbuf_appendf(&emit->code, "\tsltu %s, %s, %s\n\txori %s, %s, 1\n", dst, b, a, dst, dst);
            return;
        default:
            emit->failed = true;
            return;
    }
}

static void riscv_emit_mov(riscv_mir_emit_t *emit, const anvil_mir_instr_info_t *info)
{
    if (!anvil_mir_isel_materialize(&emit->isel, info->def))
        return;  /* every reader takes the immediate itself */
    riscv_load_imm(emit, riscv_reg_name(emit, info->def), info->imm);
}

/* A narrow value widened to 32 bits, in `reg` (signed or not).  x0 reads as
 * zero, so a constant extension is a copy from a zero-extended register only
 * when it is signed. */
static void riscv_emit_zext(riscv_mir_emit_t *emit, const char *reg, const char *src, unsigned bits)
{
    unsigned shift = 32 - bits;
    if (shift == 16) {
        anvil_strbuf_appendf(&emit->code, "\tslli %s, %s, 16\n", reg, src);
        anvil_strbuf_appendf(&emit->code, "\tsrli %s, %s, 16\n", reg, reg);
    } else if (shift == 24) {
        anvil_strbuf_appendf(&emit->code, "\tandi %s, %s, 255\n", reg, src);
    } else {
        anvil_strbuf_appendf(&emit->code, "\tslli %s, %s, %u\n", reg, src, shift);
        anvil_strbuf_appendf(&emit->code, "\tsrli %s, %s, %u\n", reg, reg, shift);
    }
}

static void riscv_emit_sext(riscv_mir_emit_t *emit, const char *reg, const char *src, unsigned bits)
{
    unsigned shift = 32 - bits;
    anvil_strbuf_appendf(&emit->code, "\tslli %s, %s, %u\n", reg, src, shift);
    anvil_strbuf_appendf(&emit->code, "\tsrai %s, %s, %u\n", reg, reg, shift);
}

static void riscv_emit_cast(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    anvil_mir_vreg_t src = anvil_mir_get_instr_use(emit->mir, index, 0);
    const anvil_mir_vreg_info_t *src_info = src != ANVIL_MIR_NO_VREG ? anvil_mir_get_vreg_info(emit->mir, src) : NULL;
    const anvil_mir_vreg_info_t *dst_info = anvil_mir_get_vreg_info(emit->mir, info->def);
    if (!src_info || !dst_info) {
        emit->failed = true;
        return;
    }
    riscv_mark_value_read(emit, index, info);
    const char *dst = riscv_reg_name(emit, info->def);
    int64_t source_constant = 0;
    bool source_known = anvil_mir_isel_constant(&emit->isel, src, &source_constant) && !anvil_mir_isel_materialize(&emit->isel, src);
    const char *a = riscv_operand(emit, src, 0, &source_constant);
    /* A truncation leaves the bits above its width; an extension reads the
     * source's own width. */
    unsigned from = src_info->size_bits < 32 ? src_info->size_bits : 32;
    unsigned to = info->op == ANVIL_MIR_OP_TRUNC ? (dst_info->size_bits < 32 ? dst_info->size_bits : 32)
                                                 : (src_info->size_bits < 32 ? src_info->size_bits : 32);
    if (info->op != ANVIL_MIR_OP_SEXT && info->op != ANVIL_MIR_OP_ZEXT)
        from = to;

    switch (info->op) {
        case ANVIL_MIR_OP_COPY:
        case ANVIL_MIR_OP_BITCAST:
            riscv_emit_mv(emit, dst, a);
            return;
        case ANVIL_MIR_OP_TRUNC:
            if (to >= from) {
                riscv_emit_mv(emit, dst, a);
                return;
            }
            riscv_emit_zext(emit, dst, a, to);
            return;
        case ANVIL_MIR_OP_ZEXT:
        case ANVIL_MIR_OP_SEXT: {
            bool sign = info->op == ANVIL_MIR_OP_SEXT;
            if (to >= 32) {
                riscv_emit_mv(emit, dst, a);
                return;
            }
            if (source_known) {
                /* The constant's own bits are the extension's value. */
                uint64_t value = (uint64_t)source_constant;
                if (sign) {
                    unsigned shift = 64 - to;
                    value = (uint64_t)(((int64_t)value << shift) >> shift);
                } else {
                    value &= (UINT64_C(1) << to) - 1;
                }
                riscv_load_imm(emit, dst, (int64_t)value);
                return;
            }
            if (sign)
                riscv_emit_sext(emit, dst, a, to);
            else
                riscv_emit_zext(emit, dst, a, to);
            return;
        }
        default:
            emit->failed = true;
            return;
    }
}

/* `dst` = the address of `symbol` + `addend`, as the `la` pseudo (an auipc +
 * addi pc-relative pair the linker relocates).  With NO_RELAX the pair sits
 * under `.option norelax`: the assembler then emits no R_RISCV_RELAX, and
 * because the psABI only relaxes a candidate relocation that has
 * R_RISCV_RELAX beside it, the linker leaves the pair as written, so nothing
 * depends on gp holding __global_pointer$.  The option stack makes the
 * region local to this sequence. */
static void riscv_emit_symbol(riscv_mir_emit_t *emit, const char *dst, const char *symbol, int64_t addend)
{
    char expression[256];
    if (addend != 0)
        snprintf(expression, sizeof(expression), "%s+%lld", symbol, (long long)addend);
    else
        snprintf(expression, sizeof(expression), "%s", symbol);
    if (emit->gp_model == ANVIL_RISCV_GP_NO_RELAX)
        anvil_strbuf_append(&emit->code, "\t.option push\n\t.option norelax\n");
    anvil_strbuf_appendf(&emit->code, "\tla %s, %s\n", dst, expression);
    if (emit->gp_model == ANVIL_RISCV_GP_NO_RELAX)
        anvil_strbuf_append(&emit->code, "\t.option pop\n");
}

static const char *riscv_address(riscv_mir_emit_t *emit, const char *base, int64_t displacement, int slot, char *out, size_t len)
{
    if (riscv_fits_imm12(displacement)) {
        snprintf(out, len, "%lld(%s)", (long long)displacement, base);
        return out;
    }
    const char *temp = riscv_temp(slot);
    riscv_load_imm(emit, temp, displacement);
    anvil_strbuf_appendf(&emit->code, "\tadd %s, %s, %s\n", temp, base, temp);
    snprintf(out, len, "0(%s)", temp);
    return out;
}

static void riscv_emit_load(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    anvil_mir_vreg_t base_vreg = anvil_mir_get_instr_use(emit->mir, index, 0);
    const anvil_mir_vreg_info_t *def_info = anvil_mir_get_vreg_info(emit->mir, info->def);
    if (base_vreg == ANVIL_MIR_NO_VREG || !def_info) {
        emit->failed = true;
        return;
    }
    const char *dst = riscv_reg_name(emit, info->def);
    int64_t base_constant = 0;
    const char *base = riscv_operand(emit, base_vreg, 1, &base_constant);
    char address[64];
    riscv_address(emit, base, base_constant + (info->has_imm ? info->imm : 0), 0, address, sizeof(address));
    anvil_strbuf_appendf(&emit->code, "\t%s %s, %s\n", riscv_load_op(riscv_bytes(def_info->size_bits), def_info->is_signed), dst, address);
}

static void riscv_emit_store(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    anvil_mir_vreg_t value_vreg = anvil_mir_get_instr_use(emit->mir, index, 0);
    anvil_mir_vreg_t base_vreg = anvil_mir_get_instr_use(emit->mir, index, 1);
    const anvil_mir_vreg_info_t *value_info = value_vreg != ANVIL_MIR_NO_VREG ? anvil_mir_get_vreg_info(emit->mir, value_vreg) : NULL;
    if (!value_info || base_vreg == ANVIL_MIR_NO_VREG) {
        emit->failed = true;
        return;
    }
    int64_t value_constant = 0;
    int64_t base_constant = 0;
    const char *src = riscv_operand(emit, value_vreg, 1, &value_constant);
    const char *base = riscv_operand(emit, base_vreg, 2, &base_constant);
    char address[64];
    riscv_address(emit, base, base_constant + (info->has_imm ? info->imm : 0), 0, address, sizeof(address));
    anvil_strbuf_appendf(&emit->code, "\t%s %s, %s\n", riscv_store_op(riscv_bytes(value_info->size_bits)), src, address);
}

static void riscv_emit_select(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    anvil_mir_vreg_t cond = anvil_mir_get_instr_use(emit->mir, index, 0);
    anvil_mir_vreg_t then_v = anvil_mir_get_instr_use(emit->mir, index, 1);
    anvil_mir_vreg_t else_v = anvil_mir_get_instr_use(emit->mir, index, 2);
    if (cond == ANVIL_MIR_NO_VREG || then_v == ANVIL_MIR_NO_VREG || else_v == ANVIL_MIR_NO_VREG) {
        emit->failed = true;
        return;
    }
    riscv_mark_value_read(emit, index, info);
    const char *dst = riscv_reg_name(emit, info->def);
    const char *c = riscv_reg_name(emit, cond);
    int64_t then_constant = 0;
    int64_t else_constant = 0;
    const char *t = riscv_operand(emit, then_v, 1, &then_constant);
    const char *e = riscv_operand(emit, else_v, 2, &else_constant);
    char label[160];
    snprintf(label, sizeof(label), ".L%s_select_%u", anvil_mir_func_name(emit->mir), (unsigned)index);
    /* RV32I has no conditional move: the destination starts at the else
     * value and the then value replaces it when the condition holds.  A
     * destination that already holds the then value copies only the else
     * arm (copying the else value first would destroy the then value). */
    if (strcmp(dst, c) == 0) {
        const char *cond = riscv_temp(3);
        riscv_emit_mv(emit, cond, c);
        char else_label[160];
        snprintf(else_label, sizeof(else_label), ".L%s_select_%u_else", anvil_mir_func_name(emit->mir), (unsigned)index);
        anvil_strbuf_appendf(&emit->code, "\tbeqz %s, %s\n", cond, else_label);
        riscv_emit_mv(emit, dst, t);
        anvil_strbuf_appendf(&emit->code, "\tj %s\n", label);
        anvil_strbuf_appendf(&emit->code, "%s:\n", else_label);
        riscv_emit_mv(emit, dst, e);
    } else if (strcmp(dst, t) == 0 && strcmp(dst, e) != 0) {
        anvil_strbuf_appendf(&emit->code, "\tbnez %s, %s\n", c, label);
        riscv_emit_mv(emit, dst, e);
    } else {
        riscv_emit_mv(emit, dst, e);
        anvil_strbuf_appendf(&emit->code, "\tbeqz %s, %s\n", c, label);
        riscv_emit_mv(emit, dst, t);
    }
    anvil_strbuf_appendf(&emit->code, "%s:\n", label);
}

static void riscv_emit_call_stack_arg(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    anvil_mir_vreg_t value = info->num_uses ? anvil_mir_get_instr_use(emit->mir, index, 0) : ANVIL_MIR_NO_VREG;
    const anvil_mir_vreg_info_t *value_info = value != ANVIL_MIR_NO_VREG ? anvil_mir_get_vreg_info(emit->mir, value) : NULL;
    if (!value_info || !info->has_imm || info->imm < 0) {
        emit->failed = true;
        return;
    }
    int64_t constant = 0;
    const char *src = riscv_operand(emit, value, 1, &constant);
    char address[64];
    riscv_address(emit, riscv_gpr_names[RISCV_GPR_SP], RISCV_FRAME_HEADER + info->imm, 0, address, sizeof(address));
    anvil_strbuf_appendf(&emit->code, "\t%s %s, %s\n", riscv_store_op(riscv_bytes(value_info->size_bits)), src, address);
}

typedef struct {
    riscv_mir_emit_t *emit;
} riscv_move_user_t;

static void riscv_call_move(void *user, int dst, int src)
{
    riscv_emit_mv(((riscv_move_user_t *)user)->emit, riscv_gpr_names[dst], riscv_gpr_names[src]);
}

static void riscv_emit_call(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    bool direct = info->symbol && info->symbol[0];
    /* The target of an indirect call is the call's first use (t0); the
     * register arguments follow it, or start at the first use. */
    size_t first_arg = direct ? 0 : 1;
    size_t num_args = info->num_uses > first_arg ? info->num_uses - first_arg : 0;
    if (num_args > (size_t)emit->desc->num_gpr_args || num_args > ANVIL_PARALLEL_MOVE_MAX) {
        emit->failed = true;
        return;
    }

    /* The arguments move together: one may sit where another one goes.  A
     * constant among them (never materialized for its own sake) is loaded
     * into its argument register once the moves are done, and the printer
     * temporaries serve as a cycle's scratch registers: the lowering
     * declared them for this call when a value may share an argument
     * register. */
    int move_dst[ANVIL_PARALLEL_MOVE_MAX];
    int move_src[ANVIL_PARALLEL_MOVE_MAX];
    size_t num_moves = 0;
    int constant_dst[ANVIL_PARALLEL_MOVE_MAX];
    int64_t constant_values[ANVIL_PARALLEL_MOVE_MAX];
    size_t num_constants = 0;
    for (size_t arg = 0; arg < num_args; arg++) {
        anvil_mir_vreg_t vreg = anvil_mir_get_instr_use(emit->mir, index, first_arg + arg);
        int target = RISCV_GPR_A0 + (int)arg;
        int64_t constant = 0;
        if (anvil_mir_isel_constant(&emit->isel, vreg, &constant) && !anvil_mir_isel_materialize(&emit->isel, vreg)) {
            constant_dst[num_constants] = target;
            constant_values[num_constants++] = constant;
            continue;
        }
        const anvil_regalloc_assignment_t *assignment = anvil_mir_get_assignment(emit->mir, vreg);
        if (!assignment || assignment->phys_reg < 0) {
            emit->failed = true;
            return;
        }
        move_dst[num_moves] = target;
        move_src[num_moves++] = assignment->phys_reg;
    }
    riscv_move_user_t user = { emit };
    const anvil_parallel_move_ops_t ops = { .move = riscv_call_move, .swap = NULL, .scratch = RISCV_GPR_T3 };
    if (!anvil_parallel_move(&ops, &user, move_dst, move_src, num_moves)) {
        emit->failed = true;
        return;
    }
    for (size_t c = 0; c < num_constants; c++)
        riscv_load_imm(emit, riscv_gpr_names[constant_dst[c]], constant_values[c]);

    if (direct)
        anvil_strbuf_appendf(&emit->code, "\tcall %s\n", info->symbol);
    else
        anvil_strbuf_appendf(&emit->code, "\tjalr %s\n", riscv_gpr_names[emit->desc->indirect_call_reg]);
}

/* va_start: spill a0-a5 into the save area, then fill the cursor state
 * { void *stack; void *top; int offset } that follows it in the same frame
 * slot, and return its address.  top addresses a0; offset is the byte index
 * of the first unnamed register (24 or more when the named parameters used
 * them all, so the cursor reads from stack straight away). */
static void riscv_emit_va_start(riscv_mir_emit_t *emit, const anvil_mir_instr_info_t *info)
{
    if (info->frame_slot < 0 || (size_t)info->frame_slot >= emit->num_frame_slot_offsets) {
        emit->failed = true;
        return;
    }
    int64_t base = emit->frame_slot_offsets[info->frame_slot];
    int64_t save = base;
    int64_t state = base + (int64_t)emit->desc->num_gpr_args * 4;
    const char *dst = riscv_reg_name(emit, info->def);
    int64_t stack = emit->located;
    const char *fp = riscv_gpr_names[emit->desc->fp_reg];
    riscv_address_from(emit, riscv_temp(0), fp, stack);
    riscv_frame_access(emit, "sw", riscv_temp(0), state);
    riscv_address_from(emit, riscv_temp(0), fp, save);
    riscv_frame_access(emit, "sw", riscv_temp(0), state + 4);
    riscv_load_imm(emit, riscv_temp(0), (int64_t)info->named_gpr * 4);
    riscv_frame_access(emit, "sw", riscv_temp(0), state + 8);
    riscv_address_from(emit, dst, fp, state);
}

static void riscv_emit_op(riscv_mir_emit_t *emit, size_t index, const anvil_mir_instr_info_t *info)
{
    switch (info->op) {
        case ANVIL_MIR_OP_MOV:
            riscv_emit_mov(emit, info);
            break;
        case ANVIL_MIR_OP_COPY: {
            anvil_mir_vreg_t src = anvil_mir_get_instr_use(emit->mir, index, 0);
            if (src == ANVIL_MIR_NO_VREG) {
                emit->failed = true;
                break;
            }
            riscv_mark_value_read(emit, index, info);
            /* A registerless source is a constant this instruction cannot
             * take in place: it is loaded into the destination. */
            int64_t constant = 0;
            if (anvil_mir_isel_constant(&emit->isel, src, &constant))
                riscv_load_imm(emit, riscv_reg_name(emit, info->def), constant);
            else
                riscv_emit_mv(emit, riscv_reg_name(emit, info->def), riscv_reg_name(emit, src));
            break;
        }
        case ANVIL_MIR_OP_ADD:
        case ANVIL_MIR_OP_SUB:
        case ANVIL_MIR_OP_AND:
        case ANVIL_MIR_OP_OR:
        case ANVIL_MIR_OP_XOR:
        case ANVIL_MIR_OP_SHL:
        case ANVIL_MIR_OP_SHR:
        case ANVIL_MIR_OP_SAR:
        case ANVIL_MIR_OP_MUL:
        case ANVIL_MIR_OP_SDIV:
        case ANVIL_MIR_OP_UDIV:
        case ANVIL_MIR_OP_SMOD:
        case ANVIL_MIR_OP_UMOD:
            riscv_emit_binary(emit, index, info);
            break;
        case ANVIL_MIR_OP_NEG:
        case ANVIL_MIR_OP_NOT:
            riscv_emit_unary(emit, index, info);
            break;
        case ANVIL_MIR_OP_CMP:
        case ANVIL_MIR_OP_CMP_EQ:
        case ANVIL_MIR_OP_CMP_NE:
        case ANVIL_MIR_OP_CMP_LT:
        case ANVIL_MIR_OP_CMP_LE:
        case ANVIL_MIR_OP_CMP_GT:
        case ANVIL_MIR_OP_CMP_GE:
        case ANVIL_MIR_OP_CMP_ULT:
        case ANVIL_MIR_OP_CMP_ULE:
        case ANVIL_MIR_OP_CMP_UGT:
        case ANVIL_MIR_OP_CMP_UGE:
            riscv_emit_compare(emit, index, info);
            break;
        case ANVIL_MIR_OP_ZEXT:
        case ANVIL_MIR_OP_SEXT:
        case ANVIL_MIR_OP_TRUNC:
        case ANVIL_MIR_OP_BITCAST:
            riscv_emit_cast(emit, index, info);
            break;
        case ANVIL_MIR_OP_SELECT:
            riscv_emit_select(emit, index, info);
            break;
        case ANVIL_MIR_OP_LOAD:
            riscv_emit_load(emit, index, info);
            break;
        case ANVIL_MIR_OP_STORE:
            riscv_emit_store(emit, index, info);
            break;
        case ANVIL_MIR_OP_SYMBOL_ADDR: {
            const char *dst = riscv_reg_name(emit, info->def);
            if (info->symbol && info->symbol[0]) {
                riscv_emit_symbol(emit, dst, info->symbol, info->has_imm ? info->imm : 0);
            } else if (info->has_imm) {
                riscv_load_imm(emit, dst, info->imm);
            } else {
                emit->failed = true;
            }
            break;
        }
        case ANVIL_MIR_OP_FRAME_ADDR: {
            if (info->frame_slot < 0 || (size_t)info->frame_slot >= emit->num_frame_slot_offsets) {
                emit->failed = true;
                break;
            }
            const char *dst = riscv_reg_name(emit, info->def);
            int64_t offset = emit->frame_slot_offsets[info->frame_slot];
            riscv_address_from(emit, dst, riscv_gpr_names[emit->desc->fp_reg], offset);
            break;
        }
        case ANVIL_MIR_OP_DYN_ALLOCA: {
            anvil_mir_vreg_t count = info->num_uses ? anvil_mir_get_instr_use(emit->mir, index, 0) : ANVIL_MIR_NO_VREG;
            if (count == ANVIL_MIR_NO_VREG || !info->has_imm || info->imm <= 0 || !riscv_is_power_of_two(info->imm)) {
                emit->failed = true;
                break;
            }
            /* The block goes below the frame: sp drops, 16-byte aligned, and
             * the address is sp plus the offset to the frame's top. */
            const char *dst = riscv_reg_name(emit, info->def);
            int64_t constant = 0;
            const char *count_reg = riscv_operand(emit, count, 1, &constant);
            const char *temp = riscv_temp(0);
            anvil_strbuf_appendf(&emit->code, "\tslli %s, %s, %d\n", temp, count_reg, riscv_log2(info->imm));
            anvil_strbuf_appendf(&emit->code, "\taddi %s, %s, 15\n", temp, temp);
            anvil_strbuf_appendf(&emit->code, "\tandi %s, %s, -16\n", temp, temp);
            anvil_strbuf_appendf(&emit->code, "\tsub %s, %s, %s\n", riscv_gpr_names[RISCV_GPR_SP], riscv_gpr_names[RISCV_GPR_SP], temp);
            riscv_address_from(emit, dst, riscv_gpr_names[RISCV_GPR_SP], emit->frame_span);
            break;
        }
        case ANVIL_MIR_OP_INCOMING_STACK_ARG: {
            const anvil_mir_vreg_info_t *def_info = anvil_mir_get_vreg_info(emit->mir, info->def);
            if (!def_info || !info->has_imm || info->imm < 0) {
                emit->failed = true;
                break;
            }
            /* The caller's first stack word sits just above the record, in
             * the caller's frame. */
            const char *dst = riscv_reg_name(emit, info->def);
            int64_t offset = emit->located + info->imm;
            riscv_load_from(emit, riscv_load_op(riscv_bytes(def_info->size_bits), def_info->is_signed), dst,
                            riscv_gpr_names[emit->desc->fp_reg], offset);
            break;
        }
        case ANVIL_MIR_OP_CALL:
            riscv_emit_call(emit, index, info);
            break;
        case ANVIL_MIR_OP_VA_START:
            riscv_emit_va_start(emit, info);
            break;
        case ANVIL_MIR_OP_CALL_STACK_ARG:
            riscv_emit_call_stack_arg(emit, index, info);
            break;
        case ANVIL_MIR_OP_BR:
            if (info->true_block != ANVIL_MIR_NO_BLOCK)
                riscv_emit_branch(emit, info->true_block);
            break;
        case ANVIL_MIR_OP_BR_COND: {
            anvil_mir_vreg_t cond = info->num_uses ? anvil_mir_get_instr_use(emit->mir, index, 0) : ANVIL_MIR_NO_VREG;
            if (cond == ANVIL_MIR_NO_VREG) {
                emit->failed = true;
                break;
            }
            anvil_mir_block_t fall = info->false_block;
            bool falls = fall != ANVIL_MIR_NO_BLOCK && anvil_mir_layout_falls_into(&emit->layout, emit->block,
                                                                                  anvil_mir_layout_target(&emit->layout, fall));
            anvil_mir_block_t taken = falls ? info->true_block : (fall != ANVIL_MIR_NO_BLOCK ? fall : info->true_block);
            if (taken == ANVIL_MIR_NO_BLOCK) {
                emit->failed = true;
                break;
            }
            /* beqz/bnez take the tested register and the target only. */
            anvil_strbuf_appendf(&emit->code, "\t%s %s, ", falls ? "bnez" : "beqz", riscv_reg_name(emit, cond));
            riscv_emit_label(emit, taken);
            anvil_strbuf_append(&emit->code, "\n");
            if (!falls && fall != ANVIL_MIR_NO_BLOCK)
                riscv_emit_branch(emit, info->true_block);
            break;
        }
        case ANVIL_MIR_OP_RET:
            if (info->num_uses)
                riscv_emit_return_value(emit, anvil_mir_get_instr_use(emit->mir, index, 0));
            riscv_emit_epilogue(emit);
            break;
        case ANVIL_MIR_OP_SPILL_LOAD: {
            if (info->spill_slot < 0 || (size_t)info->spill_slot >= emit->num_spill_offsets) {
                emit->failed = true;
                break;
            }
            anvil_mir_spill_slot_info_t slot;
            if (!anvil_mir_get_spill_slot_info(emit->mir, info->spill_slot, &slot)) {
                emit->failed = true;
                break;
            }
            const char *dst = riscv_reg_name(emit, info->def);
            riscv_frame_access(emit, riscv_load_op(riscv_bytes(slot.size_bits), false), dst, emit->spill_slot_offsets[info->spill_slot]);
            break;
        }
        case ANVIL_MIR_OP_SPILL_STORE: {
            anvil_mir_vreg_t src = info->num_uses ? anvil_mir_get_instr_use(emit->mir, index, 0) : ANVIL_MIR_NO_VREG;
            if (src == ANVIL_MIR_NO_VREG || info->spill_slot < 0 || (size_t)info->spill_slot >= emit->num_spill_offsets) {
                emit->failed = true;
                break;
            }
            anvil_mir_spill_slot_info_t slot;
            if (!anvil_mir_get_spill_slot_info(emit->mir, info->spill_slot, &slot)) {
                emit->failed = true;
                break;
            }
            riscv_frame_access(emit, riscv_store_op(riscv_bytes(slot.size_bits)), riscv_reg_name(emit, src),
                               emit->spill_slot_offsets[info->spill_slot]);
            break;
        }
        case ANVIL_MIR_OP_KEEPALIVE:
        case ANVIL_MIR_OP_CALL_RESULT:
            break;
        default:
            emit->failed = true;
            break;
    }
}

bool anvil_riscv_emit_mir(const riscv_target_desc_t *desc, const anvil_mir_func_t *mir, anvil_riscv_gp_model_t gp_model, char **out,
                          size_t *len)
{
    if (!desc || !mir || !out)
        return false;
    *out = NULL;
    if (len)
        *len = 0;

    riscv_mir_emit_t emit;
    memset(&emit, 0, sizeof(emit));
    emit.mir = mir;
    emit.desc = desc;
    emit.features = anvil_mir_func_cpu_features(mir);
    emit.gp_model = gp_model == ANVIL_RISCV_GP_NO_RELAX ? ANVIL_RISCV_GP_NO_RELAX : ANVIL_RISCV_GP_RELAX;
    emit.block = ANVIL_MIR_NO_BLOCK;
    anvil_strbuf_init(&emit.code);
    if (!emit.code.data)
        return false;

    bool ok = anvil_mir_isel_facts_build(&emit.isel, mir, riscv_isel_takes_imm, riscv_isel_takes_symbol, NULL) &&
              riscv_build_frame(&emit) && anvil_mir_layout_build(&emit.layout, mir);
    if (ok) {
        riscv_emit_prologue(&emit);
        size_t num_blocks = anvil_mir_num_blocks(mir);
        size_t num_instrs = anvil_mir_num_instrs(mir);
        for (size_t b = 0; b < num_blocks && !emit.failed && !emit.code.failed; b++) {
            emit.block = (anvil_mir_block_t)b;
            if (emit.layout.skip[b])
                continue;
            riscv_emit_label(&emit, (anvil_mir_block_t)b);
            anvil_strbuf_append(&emit.code, ":\n");
            for (size_t index = 0; index < num_instrs && !emit.failed && !emit.code.failed; index++) {
                anvil_mir_instr_info_t info;
                if (!anvil_mir_get_instr_info(mir, index, &info)) {
                    emit.failed = true;
                    break;
                }
                if (info.block != (anvil_mir_block_t)b)
                    continue;
                riscv_emit_op(&emit, index, &info);
            }
        }
        if (!emit.failed && !emit.code.failed)
            anvil_strbuf_appendf(&emit.code, "\t.size %s, .-%s\n", anvil_mir_func_name(mir), anvil_mir_func_name(mir));
    }

    if (!emit.failed && !emit.code.failed && !anvil_gnu_emit_mir_strings(&emit.code, mir, &anvil_obj_format_elf))
        emit.failed = true;

    free(emit.frame_slot_offsets);
    free(emit.spill_slot_offsets);
    anvil_mir_layout_destroy(&emit.layout);
    anvil_mir_isel_facts_destroy(&emit.isel);

    if (!ok || emit.failed || emit.code.failed) {
        anvil_strbuf_destroy(&emit.code);
        return false;
    }
    *out = anvil_strbuf_detach(&emit.code, len);
    return *out != NULL;
}
