/*
 * ANVIL - RISC-V IR to MachineIR.
 *
 * An RV32 value is one 32-bit register; a 64-bit integer is a pair, and
 * the shared wide helpers express its operations with 32-bit MachineIR,
 * calling libgcc helpers for multiplication, division, shifts and floating
 * conversion (ilp32).  ILP32 passes the first six integer arguments in
 * a0-a5 and the rest on the stack; aggregates and floating point are not
 * lowered yet, and a function that needs them is reported, not miscompiled.
 */

#include "riscv_internal.h"
#include "riscv_target.h"
#include "anvil/anvil_analysis.h"
#include "../common/ir_lower.h"
#include "../common/lower_map.h"
#include "../common/wide_mir.h"

#include <stdlib.h>
#include <string.h>

#define RISCV_MAX_CALL_USES 16
#define RISCV_NUM_ARG_REGS 6

typedef struct {
    anvil_ir_lower_t base;
    const riscv_target_desc_t *desc;
    anvil_mir_vreg_t sret_object;
    unsigned named_gpr;             /* argument registers the named parameters consumed */
    bool sret;
    bool failed;
} riscv_mir_lower_t;

static bool riscv_type_is_fp(anvil_type_t *type)
{
    return type && (type->kind == ANVIL_TYPE_F32 || type->kind == ANVIL_TYPE_F64);
}

static bool riscv_type_is_i64(anvil_type_t *type)
{
    return type && (type->kind == ANVIL_TYPE_I64 || type->kind == ANVIL_TYPE_U64);
}

static bool riscv_type_is_aggregate(anvil_type_t *type)
{
    return type && (type->kind == ANVIL_TYPE_STRUCT || type->kind == ANVIL_TYPE_ARRAY || type->kind == ANVIL_TYPE_VECTOR);
}

static uint16_t riscv_bits_for_type(anvil_type_t *type)
{
    if (!type) return 32;
    if (type->kind == ANVIL_TYPE_PTR) return 32;

    size_t size = anvil_type_size(type);
    if (size == 0) return 32;
    if (size > UINT16_MAX / 8) return 32;
    return (uint16_t)(size * 8);
}

static anvil_mir_vreg_t riscv_add_vreg_for_type(riscv_mir_lower_t *lower, anvil_type_t *type)
{
    return anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, riscv_bits_for_type(type),
                                    type && type->is_signed && !riscv_type_is_fp(type));
}

/* A 64-bit value's pair; false for a 32-bit one (its single register is in
 * the map with a zero second field, so the pair lookup alone cannot say which
 * kind of value it is). */
static bool riscv_ensure_pair(riscv_mir_lower_t *lower, anvil_value_t *value, anvil_wide_pair_t *pair)
{
    bool wide = value && value->type && riscv_type_is_i64(value->type);
    if (!wide)
        return false;
    if (anvil_lower_pair_get(&lower->base.pairs, value, &pair->hi, &pair->lo, NULL))
        return true;
    return anvil_wide_new(lower->base.mir, !value->type->is_signed, pair) &&
           anvil_lower_wide_put(&lower->base.pairs, value, *pair);
}

/* A base RV32I has no multiply, division or modulo: those become ilp32 libgcc
 * run-time helpers (__mulsi3 and friends).  With the M extension (the CPU
 * model carries ANVIL_FEATURE_RISCV_M) the printer emits mul/div/divu/rem/remu
 * directly, so the operations fall through to the shared lowering and no helper
 * is named.  The optimizer turns a power-of-two product into a shift and
 * `x * (2^k - 1)` into shifts and a subtract before lowering, so a base
 * product that reaches the helper is general. */
static const char *riscv_scalar_helper(anvil_op_t op, anvil_cpu_features_t features)
{
    switch (op) {
        case ANVIL_OP_MUL: return (features & ANVIL_FEATURE_RISCV_M) ? NULL : "__mulsi3";
        case ANVIL_OP_SDIV: return (features & ANVIL_FEATURE_RISCV_M) ? NULL : "__divsi3";
        case ANVIL_OP_UDIV: return (features & ANVIL_FEATURE_RISCV_M) ? NULL : "__udivsi3";
        case ANVIL_OP_SMOD: return (features & ANVIL_FEATURE_RISCV_M) ? NULL : "__modsi3";
        case ANVIL_OP_UMOD: return (features & ANVIL_FEATURE_RISCV_M) ? NULL : "__umodsi3";
        default: return NULL;
    }
}

/* Declares the printer temporaries on the instruction at `index`: the moves
 * into the argument registers are sequential in the IR but the printer may
 * order them through a temporary. */
static bool riscv_declare_printer_scratch(riscv_mir_lower_t *lower, size_t index)
{
    return anvil_mir_set_instr_scratch(lower->base.mir, index, ANVIL_MIR_REG_GPR, riscv_printer_scratch(lower->desc));
}

/* The run-time helper call for 64-bit arithmetic, in the C convention:
 * the words go in a0.. and the result comes back in a0 (a0:a1 for a
 * 64-bit value). */
static bool riscv_wide_call_helper(void *ctx, const char *name, const anvil_wide_pair_t *args, size_t num_args,
                                   anvil_wide_pair_t result)
{
    riscv_mir_lower_t *lower = ctx;
    const riscv_target_desc_t *desc = lower->desc;
    anvil_mir_vreg_t call_uses[RISCV_MAX_CALL_USES];
    size_t num_uses = 0;
    int reg = desc->gpr_return_reg;

    for (size_t i = 0; i < num_args; i++) {
        anvil_mir_vreg_t values[2] = { args[i].lo, args[i].hi };
        size_t count = args[i].hi != ANVIL_MIR_NO_VREG ? 2 : 1;
        for (size_t word = 0; word < count; word++) {
            const anvil_mir_vreg_info_t *info = anvil_mir_get_vreg_info(lower->base.mir, values[word]);
            if (!info || info->reg_class != ANVIL_MIR_REG_GPR || num_uses >= RISCV_MAX_CALL_USES ||
                reg >= desc->gpr_return_reg + desc->num_gpr_args)
                return false;
            anvil_mir_vreg_t fixed = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, info->size_bits, info->is_signed);
            anvil_mir_vreg_t copy_uses[] = { values[word] };
            if (fixed == ANVIL_MIR_NO_VREG || !anvil_mir_set_fixed_reg(lower->base.mir, fixed, reg) ||
                !anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, fixed, copy_uses, 1))
                return false;
            call_uses[num_uses++] = fixed;
            reg++;
        }
    }
    if (num_uses == 0)
        return false;

    if (result.lo == ANVIL_MIR_NO_VREG || !anvil_mir_set_fixed_reg(lower->base.mir, result.lo, desc->gpr_return_reg))
        return false;

    /* A 64-bit result: a0 holds the low word, a1 the high one.  The high
     * word is defined by the call too (CALL_RESULT follows it). */
    anvil_mir_vreg_t high = result.hi;
    if (high == ANVIL_MIR_NO_VREG) {
        high = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, false);
        if (high == ANVIL_MIR_NO_VREG)
            return false;
        result.hi = high;
    }
    if (!anvil_mir_set_fixed_reg(lower->base.mir, high, desc->gpr_second_return_reg))
        return false;
    size_t call_index = anvil_mir_num_instrs(lower->base.mir);
    return anvil_mir_add_call(lower->base.mir, result.lo, call_uses, num_uses, name, ANVIL_CC_SYSV, false, 0) &&
           anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_CALL_RESULT, high, NULL, 0) &&
           anvil_mir_set_instr_clobbers(lower->base.mir, call_index, ANVIL_MIR_REG_GPR, desc->call_gpr_clobbers) &&
           riscv_declare_printer_scratch(lower, call_index);
}

typedef struct {
    int next_arg;               /* the next integer argument register */
} riscv_arg_state_t;

/* Where the next word of a value goes: an argument register, or a stack
 * slot (negative register). */
typedef struct {
    int reg;
    int64_t offset;
} riscv_arg_loc_t;

static riscv_arg_loc_t riscv_next_arg(riscv_arg_state_t *state, int64_t *stack_bytes)
{
    riscv_arg_loc_t loc;
    loc.reg = state->next_arg < RISCV_NUM_ARG_REGS ? RISCV_GPR_A0 + state->next_arg++ : -1;
    loc.offset = loc.reg < 0 ? *stack_bytes : 0;
    if (loc.reg < 0)
        *stack_bytes += 4;
    return loc;
}

static riscv_arg_loc_t riscv_next_pair(riscv_arg_state_t *state, int64_t *stack_bytes)
{
    /* A 64-bit argument keeps its two words in one even/odd pair: an odd
     * register left over is skipped (the psABI). */
    if (state->next_arg < RISCV_NUM_ARG_REGS && (state->next_arg % 2) != 0)
        state->next_arg++;
    if (state->next_arg + 1 <= RISCV_NUM_ARG_REGS) {
        riscv_arg_loc_t loc = { RISCV_GPR_A0 + state->next_arg, 0 };
        state->next_arg += 2;
        return loc;
    }
    riscv_arg_loc_t loc = { -1, *stack_bytes };
    state->next_arg = RISCV_NUM_ARG_REGS;
    *stack_bytes += 8;
    return loc;
}

/* The incoming value of one parameter as an ordinary virtual register. */
static anvil_mir_vreg_t riscv_lower_param_word(riscv_mir_lower_t *lower, riscv_arg_loc_t loc, uint16_t bits, bool is_signed)
{
    anvil_mir_vreg_t value = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, bits, is_signed);
    if (value == ANVIL_MIR_NO_VREG)
        return ANVIL_MIR_NO_VREG;
    if (loc.reg < 0)
        return anvil_mir_add_instr_imm(lower->base.mir, ANVIL_MIR_OP_INCOMING_STACK_ARG, value, loc.offset) ? value : ANVIL_MIR_NO_VREG;

    anvil_mir_vreg_t incoming = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, bits, is_signed);
    anvil_mir_vreg_t uses[] = { incoming };
    if (incoming == ANVIL_MIR_NO_VREG || !anvil_mir_set_fixed_reg(lower->base.mir, incoming, loc.reg) ||
        !anvil_mir_set_live_in(lower->base.mir, incoming, true) ||
        !anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, value, uses, 1))
        return ANVIL_MIR_NO_VREG;
    return value;
}

static bool riscv_lower_params(riscv_mir_lower_t *lower)
{
    anvil_func_t *func = lower->base.func;
    riscv_arg_state_t state = { 0 };
    int64_t stack_bytes = 0;
    anvil_mir_block_t entry = anvil_lower_block_get(&lower->base.blocks, func->blocks);
    if (entry == ANVIL_MIR_NO_BLOCK || !anvil_mir_set_current_block(lower->base.mir, entry))
        return false;

    for (size_t index = 0; index < func->num_params; index++) {
        anvil_value_t *param = func->params[index];
        if (!param)
            return false;

        if (riscv_type_is_i64(param->type)) {
            riscv_arg_loc_t loc = riscv_next_pair(&state, &stack_bytes);
            anvil_mir_vreg_t lo = riscv_lower_param_word(lower, loc, 32, false);
            anvil_mir_vreg_t hi = riscv_lower_param_word(lower, (riscv_arg_loc_t) { loc.reg + 1, loc.offset + 4 }, 32, param->type->is_signed);
            if (lo == ANVIL_MIR_NO_VREG || hi == ANVIL_MIR_NO_VREG ||
                !anvil_lower_pair_put(&lower->base.pairs, param, hi, lo, !param->type->is_signed))
                return false;
        } else {
            riscv_arg_loc_t loc = riscv_next_arg(&state, &stack_bytes);
            anvil_mir_vreg_t value = riscv_lower_param_word(lower, loc, riscv_bits_for_type(param->type),
                                                            param->type && param->type->is_signed);
            if (value == ANVIL_MIR_NO_VREG || !anvil_lower_vreg_put(&lower->base.values, param, value))
                return false;
        }
    }
    /* Where the unnamed arguments begin: the next free argument register (or
     * past them, when the named parameters filled the six registers). */
    lower->named_gpr = state.next_arg < RISCV_NUM_ARG_REGS ? (unsigned)state.next_arg : RISCV_NUM_ARG_REGS;
    return true;
}

typedef struct {
    anvil_mir_vreg_t uses[RISCV_MAX_CALL_USES];
    size_t num_uses;
} riscv_call_args_t;

static bool riscv_outgoing_word(riscv_mir_lower_t *lower, riscv_arg_loc_t loc, anvil_mir_vreg_t value, riscv_call_args_t *args)
{
    const anvil_mir_vreg_info_t *info = anvil_mir_get_vreg_info(lower->base.mir, value);
    if (!info)
        return false;
    if (loc.reg < 0)
        return anvil_mir_add_instr_imm_uses(lower->base.mir, ANVIL_MIR_OP_CALL_STACK_ARG, ANVIL_MIR_NO_VREG, &value, 1, loc.offset);
    if (args->num_uses >= RISCV_MAX_CALL_USES)
        return false;
    args->uses[args->num_uses++] = value;
    return true;
}

/* The object at `src` (an aggregate, passed by value) word by word. */
static bool riscv_outgoing_aggregate(riscv_mir_lower_t *lower, anvil_mir_vreg_t src, size_t bytes, riscv_arg_state_t *state,
                                     int64_t *stack_bytes, riscv_call_args_t *args)
{
    for (size_t word = 0; word < (bytes + 3) / 4; word++) {
        riscv_arg_loc_t loc = riscv_next_arg(state, stack_bytes);
        anvil_mir_vreg_t value = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, false);
        if (value == ANVIL_MIR_NO_VREG)
            return false;
        anvil_mir_vreg_t base[] = { src };
        if (!anvil_mir_add_instr_imm_uses(lower->base.mir, ANVIL_MIR_OP_LOAD, value, base, 1, (int64_t)word * 4))
            return false;
        if (!riscv_outgoing_word(lower, loc, value, args))
            return false;
    }
    return true;
}

static bool riscv_lower_call(riscv_mir_lower_t *lower, anvil_instr_t *instr)
{
    const riscv_target_desc_t *desc = lower->desc;
    anvil_type_t *callee_type = anvil_ir_call_type(instr->operands[0]);
    if (!callee_type)
        return false;

    riscv_call_args_t args;
    memset(&args, 0, sizeof(args));
    riscv_arg_state_t state = { 0 };
    int64_t stack_bytes = 0;

    /* The target of an indirect call is the call's first use (t0): a fixed
     * copy, so the allocator never leaves it in a value register. */
    const char *symbol = NULL;
    if (anvil_ir_call_is_direct(instr->operands[0])) {
        symbol = anvil_ir_call_symbol(instr->operands[0]);
        if (!symbol)
            return false;
    } else {
        anvil_mir_vreg_t target = anvil_ir_lower_value(&lower->base, instr->operands[0]);
        anvil_mir_vreg_t fixed = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, false);
        anvil_mir_vreg_t uses[] = { target };
        size_t target_copy = anvil_mir_num_instrs(lower->base.mir);
        if (target == ANVIL_MIR_NO_VREG || fixed == ANVIL_MIR_NO_VREG ||
            !anvil_mir_set_fixed_reg(lower->base.mir, fixed, desc->indirect_call_reg) ||
            !anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, fixed, uses, 1) ||
            !riscv_declare_printer_scratch(lower, target_copy))
            return false;
        args.uses[args.num_uses++] = fixed;
    }

    /* Register arguments are plain uses of the call, in order from arg[1]
     * (the printer moves each into its ABI register); the stack words are
     * their own CALL_STACK_ARG instructions. */
    if (lower->sret && !riscv_outgoing_word(lower, riscv_next_arg(&state, &stack_bytes), lower->sret_object, &args))
        return false;

    for (size_t operand = 1; operand < instr->num_operands; operand++) {
        anvil_value_t *value = instr->operands[operand];
        if (riscv_type_is_aggregate(value->type)) {
            anvil_mir_vreg_t object = anvil_ir_lower_value(&lower->base, value);
            if (object == ANVIL_MIR_NO_VREG ||
                !riscv_outgoing_aggregate(lower, object, anvil_type_size(value->type), &state, &stack_bytes, &args))
                return false;
            continue;
        }
        if (riscv_type_is_i64(value->type)) {
            anvil_wide_pair_t pair;
            if (!riscv_ensure_pair(lower, value, &pair))
                return false;
            riscv_arg_loc_t loc = riscv_next_pair(&state, &stack_bytes);
            if (!riscv_outgoing_word(lower, loc, pair.lo, &args) ||
                !riscv_outgoing_word(lower, (riscv_arg_loc_t) { loc.reg + 1, loc.offset + 4 }, pair.hi, &args))
                return false;
            continue;
        }
        anvil_mir_vreg_t word = anvil_ir_lower_value(&lower->base, value);
        if (word == ANVIL_MIR_NO_VREG)
            return false;
        if (!riscv_outgoing_word(lower, riscv_next_arg(&state, &stack_bytes), word, &args))
            return false;
    }

    anvil_type_t *result_type = instr->result ? instr->result->type : NULL;
    /* A call defines its return registers itself: the value it defines is
     * the first one, fixed to a0. */
    anvil_mir_vreg_t def = ANVIL_MIR_NO_VREG;

    anvil_mir_vreg_t ret_pair[2] = { ANVIL_MIR_NO_VREG, ANVIL_MIR_NO_VREG };
    if (instr->result) {
        bool pair_result = riscv_type_is_i64(result_type);
        def = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, pair_result ? 32 : riscv_bits_for_type(result_type),
                                       result_type && result_type->is_signed);
        if (def == ANVIL_MIR_NO_VREG || !anvil_mir_set_fixed_reg(lower->base.mir, def, desc->gpr_return_reg))
            return false;
        if (pair_result) {
            ret_pair[0] = def;
            ret_pair[1] = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, result_type->is_signed);
            if (ret_pair[1] == ANVIL_MIR_NO_VREG ||
                !anvil_mir_set_fixed_reg(lower->base.mir, ret_pair[1], desc->gpr_second_return_reg))
                return false;
        }
    }

    if (!anvil_mir_add_call(lower->base.mir, def, args.uses, args.num_uses, symbol, ANVIL_CC_SYSV, false, 0))
        return false;
    size_t call_index = anvil_mir_num_instrs(lower->base.mir) - 1;
    /* The call destroys ra, t0-t6 and a0-a7: a value live across it must not
     * stay in one of those registers. */
    if (!anvil_mir_set_instr_clobbers(lower->base.mir, call_index, ANVIL_MIR_REG_GPR, desc->call_gpr_clobbers))
        return false;
    /* The register arguments are plain uses of the call: the printer moves
     * each value into its ABI register.  The values have no register yet, so
     * any of them may end up in another argument's register and the moves may
     * form a cycle: the call always declares the printer temporary. */
    if (args.num_uses > 0 && !riscv_declare_printer_scratch(lower, call_index))
        return false;

    if (!instr->result)
        return true;
    /* The call defines its result in the fixed return register(s).  Copy each
     * into a normal value register: the fixed one is not preserved across
     * another call, so a value the IR keeps live past this point (e.g. across
     * a later call) must not stay pinned to it. */
    if (riscv_type_is_i64(result_type)) {
        anvil_mir_vreg_t lo = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, result_type->is_signed);
        anvil_mir_vreg_t hi = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, result_type->is_signed);
        anvil_mir_vreg_t lo_uses[] = { ret_pair[0] };
        anvil_mir_vreg_t hi_uses[] = { ret_pair[1] };
        if (lo == ANVIL_MIR_NO_VREG || hi == ANVIL_MIR_NO_VREG ||
            !anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, lo, lo_uses, 1) ||
            !anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, hi, hi_uses, 1))
            return false;
        return anvil_lower_pair_put(&lower->base.pairs, instr->result, hi, lo, !result_type->is_signed);
    }
    anvil_mir_vreg_t value = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR,
                                                      riscv_bits_for_type(result_type),
                                                      result_type && result_type->is_signed);
    anvil_mir_vreg_t copy_uses[] = { def };
    if (value == ANVIL_MIR_NO_VREG || !anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, value, copy_uses, 1))
        return false;
    return anvil_lower_vreg_put(&lower->base.values, instr->result, value);
}

static bool riscv_add_return(riscv_mir_lower_t *lower, anvil_value_t *value)
{
    const riscv_target_desc_t *desc = lower->desc;
    if (lower->sret && !value) {
        anvil_mir_vreg_t ret_uses[] = { lower->sret_object };
        return anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_RET, ANVIL_MIR_NO_VREG, ret_uses, 1);
    }
    if (!value)
        return anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_RET, ANVIL_MIR_NO_VREG, NULL, 0);

    if (riscv_type_is_i64(value->type)) {
        anvil_wide_pair_t pair;
        if (!riscv_ensure_pair(lower, value, &pair))
            return false;
        anvil_mir_vreg_t ret_lo = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, value->type->is_signed);
        anvil_mir_vreg_t ret_hi = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, value->type->is_signed);
        if (ret_lo == ANVIL_MIR_NO_VREG || ret_hi == ANVIL_MIR_NO_VREG ||
            !anvil_mir_set_fixed_reg(lower->base.mir, ret_lo, desc->gpr_return_reg) ||
            !anvil_mir_set_fixed_reg(lower->base.mir, ret_hi, desc->gpr_second_return_reg))
            return false;
        anvil_mir_vreg_t lo_uses[] = { pair.lo };
        anvil_mir_vreg_t hi_uses[] = { pair.hi };
        anvil_mir_vreg_t keep_uses[] = { ret_hi };
        return anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, ret_lo, lo_uses, 1) &&
               anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, ret_hi, hi_uses, 1) &&
               anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_KEEPALIVE, ANVIL_MIR_NO_VREG, keep_uses, 1) &&
               anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_RET, ANVIL_MIR_NO_VREG, keep_uses, 1);
    }

    anvil_mir_vreg_t src = anvil_ir_lower_value(&lower->base, value);
    if (src == ANVIL_MIR_NO_VREG)
        return false;
    anvil_mir_vreg_t ret = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, riscv_bits_for_type(value->type),
                                                    value->type && value->type->is_signed);
    anvil_mir_vreg_t uses[] = { src };
    if (ret == ANVIL_MIR_NO_VREG || !anvil_mir_set_fixed_reg(lower->base.mir, ret, desc->gpr_return_reg) ||
        !anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, ret, uses, 1))
        return false;
    anvil_mir_vreg_t ret_uses[] = { ret };
    return anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_RET, ANVIL_MIR_NO_VREG, ret_uses, 1);
}

/* A 32-bit division or remainder when the target has no instruction for
 * it: RV32I has neither, and the operand copies into a0 and a1 follow the
 * same printer-scratch rule as the calls. */
static bool riscv_lower_helper_binary(riscv_mir_lower_t *lower, anvil_instr_t *instr)
{
    const char *helper = riscv_scalar_helper(instr->op, anvil_mir_func_cpu_features(lower->base.mir));
    anvil_mir_vreg_t def = riscv_add_vreg_for_type(lower, instr->result->type);
    if (!helper || def == ANVIL_MIR_NO_VREG)
        return false;

    anvil_mir_vreg_t fixed[2];
    for (size_t operand = 0; operand < 2; operand++) {
        anvil_mir_vreg_t value = anvil_ir_lower_value(&lower->base, instr->operands[operand]);
        if (value == ANVIL_MIR_NO_VREG)
            return false;
        size_t copy_index = anvil_mir_num_instrs(lower->base.mir);
        fixed[operand] = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, false);
        anvil_mir_vreg_t uses[] = { value };
        if (fixed[operand] == ANVIL_MIR_NO_VREG || !anvil_mir_set_fixed_reg(lower->base.mir, fixed[operand], RISCV_GPR_A0 + (int)operand) ||
            !anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, fixed[operand], uses, 1) ||
            !riscv_declare_printer_scratch(lower, copy_index))
            return false;
    }

    anvil_mir_vreg_t ret = anvil_mir_add_vreg_typed(lower->base.mir, ANVIL_MIR_REG_GPR, 32, false);
    size_t call_index = anvil_mir_num_instrs(lower->base.mir);
    if (ret == ANVIL_MIR_NO_VREG || !anvil_mir_set_fixed_reg(lower->base.mir, ret, lower->desc->gpr_return_reg) ||
        !anvil_mir_add_call(lower->base.mir, ret, fixed, 2, helper, ANVIL_CC_SYSV, false, 0) ||
        !anvil_mir_set_instr_clobbers(lower->base.mir, call_index, ANVIL_MIR_REG_GPR, lower->desc->call_gpr_clobbers) ||
        !riscv_declare_printer_scratch(lower, call_index))
        return false;
    anvil_mir_vreg_t copy_uses[] = { ret };
    if (!anvil_mir_add_instr(lower->base.mir, ANVIL_MIR_OP_COPY, def, copy_uses, 1))
        return false;
    return anvil_lower_vreg_put(&lower->base.values, instr->result, def);
}

/* The operations and conversions the target lowers itself: RV32I has no
 * floating point (any FP result or operand is rejected), and no divide
 * instruction (division, remainder and their unsigned forms call the ilp32
 * run-time helpers).  Everything else is left to the shared form. */
static bool riscv_ir_target_operation(anvil_ir_lower_t *base, anvil_instr_t *instr, bool *handled)
{
    riscv_mir_lower_t *lower = (riscv_mir_lower_t *)base;
    *handled = false;
    if (instr->result && riscv_type_is_fp(instr->result->type))
        return (*handled = true, false);
    for (size_t operand = 0; operand < instr->num_operands; operand++) {
        if (riscv_type_is_fp(instr->operands[operand]->type))
            return (*handled = true, false);
    }
    /* RV32I has no multiply, division or modulo: without the M extension the
     * operations call the ilp32 helpers; with it (the printer emits
     * mul/div/divu/rem/remu) they fall through to the shared lowering. */
    if (instr->op == ANVIL_OP_MUL || instr->op == ANVIL_OP_SDIV || instr->op == ANVIL_OP_UDIV || instr->op == ANVIL_OP_SMOD ||
        instr->op == ANVIL_OP_UMOD) {
        if (riscv_scalar_helper(instr->op, anvil_mir_func_cpu_features(lower->base.mir))) {
            *handled = true;
            return riscv_lower_helper_binary(lower, instr);
        }
    }
    return false;
}

/* Variadic callee state: the register save area (a0-a5, 24 bytes) directly
 * followed by the cursor state { void *stack; void *top; int offset }.  One
 * frame slot holds both so their addresses are a fixed offset apart. */
enum { RISCV_VA_SAVE_BYTES = RISCV_NUM_ARG_REGS * 4, RISCV_VA_STATE_BYTES = 12, RISCV_VA_SLOT_BYTES = RISCV_VA_SAVE_BYTES + RISCV_VA_STATE_BYTES };

static bool riscv_lower_va_start(riscv_mir_lower_t *lower, anvil_instr_t *instr)
{
    if (!instr->result || !lower->base.func->type->data.func.variadic)
        return false;
    anvil_mir_vreg_t def = riscv_add_vreg_for_type(lower, instr->result->type);
    int slot = anvil_mir_add_frame_slot(lower->base.mir, RISCV_VA_SLOT_BYTES, 4);
    if (def == ANVIL_MIR_NO_VREG || slot < 0 ||
        !anvil_mir_add_va_start(lower->base.mir, def, slot, lower->named_gpr, 0, 0))
        return false;
    /* The emitter builds addresses in the printer temporaries. */
    return riscv_declare_printer_scratch(lower, anvil_mir_num_instrs(lower->base.mir) - 1) &&
           anvil_lower_vreg_put(&lower->base.values, instr->result, def);
}

/* What the shared lowering leaves to the target: calls, returns and the
 * variadic cursor start.  The atomics have no RV32I form here, so they fail. */
static bool riscv_ir_target_instr(anvil_ir_lower_t *base, anvil_instr_t *instr)
{
    riscv_mir_lower_t *lower = (riscv_mir_lower_t *)base;
    switch (instr->op) {
    case ANVIL_OP_CALL:
        return riscv_lower_call(lower, instr);
    case ANVIL_OP_VA_START:
        return riscv_lower_va_start(lower, instr);
    case ANVIL_OP_RET:
        if (instr->num_operands == 0)
            return riscv_add_return(lower, NULL);
        if (instr->num_operands == 1)
            return riscv_add_return(lower, instr->operands[0]);
        return false;
    default:
        return false;
    }
}

/* anvil_ir_lower_t hooks. */
static anvil_mir_vreg_t riscv_ir_vreg_for_type(anvil_ir_lower_t *base, anvil_type_t *type)
{
    return riscv_add_vreg_for_type((riscv_mir_lower_t *)base, type);
}

static bool riscv_ir_lower_params(anvil_ir_lower_t *base)
{
    return riscv_lower_params((riscv_mir_lower_t *)base);
}

static bool riscv_ir_pair_type(const anvil_ir_lower_t *base, anvil_type_t *type)
{
    (void)base;
    return riscv_type_is_i64(type);
}

anvil_mir_func_t *anvil_riscv_lower_func(const riscv_target_desc_t *desc, anvil_func_t *func)
{
    if (!desc || !func || func->is_declaration || !func->type || func->type->kind != ANVIL_TYPE_FUNC)
        return NULL;
    anvil_type_t *func_type = func->type;
    if (func_type->data.func.cc != ANVIL_CC_DEFAULT && func_type->data.func.cc != ANVIL_CC_SYSV &&
        func_type->data.func.cc != ANVIL_CC_CDECL)
        return NULL;
    if (func_type->data.func.ret && (riscv_type_is_fp(func_type->data.func.ret) || func_type->data.func.ret->kind == ANVIL_TYPE_VECTOR))
        return NULL;

    riscv_mir_lower_t *lower = calloc(1, sizeof(*lower));
    if (!lower)
        return NULL;
    lower->base.func = func;
    lower->base.vreg_for_type = riscv_ir_vreg_for_type;
    lower->base.lower_params = riscv_ir_lower_params;
    lower->base.target_instr = riscv_ir_target_instr;
    lower->base.target_operation = riscv_ir_target_operation;
    lower->base.narrowest_operation_bits = 32;
    lower->base.pointer_bits = 32;
    lower->base.stack_alignment = 8;
    lower->base.pair_type = riscv_ir_pair_type;
    lower->base.select_classes = ANVIL_IR_SELECT_EVERY_CLASS;
    lower->desc = desc;
    lower->base.wide = (anvil_wide_target_t){ riscv_wide_call_helper, lower, &anvil_libgcc_helpers };
    return anvil_ir_lower_function(&lower->base);
}

/* The function's allocated MachineIR to the context's dump stream (set by
 * anvil_ctx_set_mir_dump), like the shared pipeline's final step. */
static bool riscv_dump_allocated(const anvil_mir_func_t *mir)
{
    anvil_mir_dump_func(anvil_mir_func_dump(mir), mir);
    return true;
}

bool anvil_riscv_regalloc_mir(const riscv_target_desc_t *desc, anvil_mir_func_t *mir)
{
    if (!desc || !mir || desc->num_alloc_gprs > RISCV_NUM_GPRS || desc->num_scratch_gprs > RISCV_NUM_GPRS)
        return false;

    /* The descriptor keeps the pools as bytes; the allocator reads ints. */
    int alloc_gprs[RISCV_NUM_GPRS], scratch_gprs[RISCV_NUM_GPRS];
    for (size_t i = 0; i < desc->num_alloc_gprs; i++)
        alloc_gprs[i] = desc->alloc_gprs[i];
    for (size_t i = 0; i < desc->num_scratch_gprs; i++)
        scratch_gprs[i] = desc->scratch_gprs[i];

    anvil_regalloc_class_config_t configs[] = {
        { .reg_class = ANVIL_MIR_REG_GPR, .num_phys_regs = (int)desc->num_alloc_gprs, .phys_regs = alloc_gprs },
    };
    anvil_regalloc_class_config_t scratch_configs[] = {
        { .reg_class = ANVIL_MIR_REG_GPR, .num_phys_regs = (int)desc->num_scratch_gprs,
          .phys_regs = scratch_gprs, .printer_declares_writes = true },
    };

    /* The lowering's shape rules are the only authority on what reaches
     * allocation: a violation here is a backend defect, reported rather than
     * printed as garbage. */
    char error[256];
    if (!anvil_mir_verify(mir, error, sizeof(error)))
        return false;
    return anvil_mir_optimize_before_allocation(mir, NULL, NULL, NULL) &&
           anvil_mir_order_blocks(mir) && anvil_mir_coalesce_copies(mir) && anvil_mir_split_early_return(mir) &&
           anvil_regalloc_allocate(mir, configs, 1, scratch_configs, 1) &&
           riscv_dump_allocated(mir);
}
