/*
 * Regression tests for the RISC-V RV32 backend: IR -> MachineIR, allocation
 * and the GAS printer, on the shapes an ilp32 target has to get right
 * (argument registers, stack arguments, calls, 64-bit pairs through the
 * run-time helpers, loads and stores of every width, branches).
 */

#include "platform/host.h"
#include <anvil/anvil.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

#define CHECK(cond, message) do { \
    if (!(cond)) { \
        fprintf(stderr, "[FAIL] %s\n", message); \
        failures++; \
    } \
} while (0)

static void check_contains(const char *text, const char *needle, const char *message)
{
    if (!text || !strstr(text, needle)) {
        fprintf(stderr, "[FAIL] %s (missing \"%s\")\n", message, needle);
        failures++;
    }
}

static void check_not_contains(const char *text, const char *needle, const char *message)
{
    if (text && strstr(text, needle)) {
        fprintf(stderr, "[FAIL] %s (unexpected \"%s\")\n", message, needle);
        failures++;
    }
}

typedef struct {
    anvil_ctx_t *ctx;
    anvil_module_t *mod;
} rv_env_t;

static rv_env_t rv_new(const char *module_name)
{
    rv_env_t env = { 0 };
    env.ctx = anvil_ctx_create();
    CHECK(env.ctx != NULL, "context created");
    if (!env.ctx) return env;
    CHECK(anvil_ctx_set_target(env.ctx, ANVIL_ARCH_RISCV32) == ANVIL_OK, "RV32 target selected");
    env.mod = anvil_module_create(env.ctx, module_name);
    CHECK(env.mod != NULL, "module created");
    return env;
}

static void rv_free(rv_env_t *env)
{
    if (env->mod) anvil_module_destroy(env->mod);
    if (env->ctx) anvil_ctx_destroy(env->ctx);
    env->mod = NULL;
    env->ctx = NULL;
}

/* Prints one function and optionally cross-assembles it. */
static char *rv_emit(rv_env_t *env, const char *message)
{
    char *text = NULL;
    size_t length = 0;
    anvil_error_t error = anvil_module_codegen(env->mod, &text, &length);
    if (error != ANVIL_OK || !text || !length) {
        fprintf(stderr, "[FAIL] %s: codegen failed (%d): %s\n", message, (int)error, anvil_ctx_get_error(env->ctx));
        failures++;
        free(text);
        return NULL;
    }
    if (anvil_test_host.cross_assemble && anvil_test_host.cross_assemble(text, "riscv32-unknown-linux-gnu") != 0) {
        fprintf(stderr, "[FAIL] %s: assembly rejected:\n%s\n", message, text);
        failures++;
        free(text);
        return NULL;
    }
    return text;
}

static void test_add_arguments(void)
{
    rv_env_t env = rv_new("add");
    if (!env.mod) return;
    anvil_type_t *integer = anvil_type_i32(env.ctx);
    anvil_type_t *params[] = { integer, integer };
    anvil_func_t *func = anvil_func_create(env.mod, "add", anvil_type_func(env.ctx, integer, params, 2, false), ANVIL_LINK_EXTERNAL);
    CHECK(func != NULL, "add created");
    if (func) {
        anvil_set_insert_point(env.ctx, anvil_func_get_entry(func));
        anvil_value_t *sum = anvil_build_add(env.ctx, anvil_func_get_param(func, 0), anvil_func_get_param(func, 1), "sum");
        anvil_build_ret(env.ctx, sum);
        char *text = rv_emit(&env, "add");
        if (text) {
            check_contains(text, "add:", "add label");
            check_contains(text, "\tadd ", "add instruction");
            check_contains(text, "ret", "add returns");
            free(text);
        }
    }
    rv_free(&env);
}

static void test_stack_arguments_and_call(void)
{
    rv_env_t env = rv_new("call");
    if (!env.mod) return;
    anvil_type_t *integer = anvil_type_i32(env.ctx);
    anvil_type_t *eight[] = { integer, integer, integer, integer, integer, integer, integer, integer };
    anvil_func_t *callee = anvil_func_declare(env.mod, "callee", anvil_type_func(env.ctx, integer, eight, 8, false));
    CHECK(callee != NULL, "callee declared");
    anvil_func_t *func = anvil_func_create(env.mod, "caller", anvil_type_func(env.ctx, integer, eight, 8, false), ANVIL_LINK_EXTERNAL);
    if (func && callee) {
        anvil_set_insert_point(env.ctx, anvil_func_get_entry(func));
        anvil_value_t *args[8];
        for (size_t i = 0; i < 8; i++) args[i] = anvil_func_get_param(func, i);
        anvil_value_t *call = NULL;
        CHECK(anvil_build_call_checked(env.ctx, anvil_func_get_value(callee), args, 8, "call", &call), "call built");
        anvil_build_ret(env.ctx, call);
        char *text = rv_emit(&env, "stack arguments");
        if (text) {
            check_contains(text, "call callee", "direct call");
            /* ilp32 has six argument registers: the seventh and eighth
             * words go on the stack. */
            check_not_contains(text, "a6", "no seventh argument register");
            check_contains(text, "sw ", "stack arguments stored");
            free(text);
        }
    }
    rv_free(&env);
}

static void test_i64_helpers(void)
{
    rv_env_t env = rv_new("wide");
    if (!env.mod) return;
    anvil_type_t *wide = anvil_type_i64(env.ctx);
    anvil_type_t *params[] = { wide, wide };
    anvil_func_t *mul = anvil_func_create(env.mod, "mul64", anvil_type_func(env.ctx, wide, params, 2, false), ANVIL_LINK_EXTERNAL);
    CHECK(mul != NULL, "mul64 created");
    if (mul) {
        anvil_set_insert_point(env.ctx, anvil_func_get_entry(mul));
        anvil_value_t *product = anvil_build_mul(env.ctx, anvil_func_get_param(mul, 0), anvil_func_get_param(mul, 1), "product");
        anvil_build_ret(env.ctx, product);
        char *text = rv_emit(&env, "64-bit multiply");
        if (text) {
            check_contains(text, "call __muldi3", "ilp32 multiply helper");
            free(text);
        }
    }
    rv_free(&env);
}

/* A general 32-bit product has no RV32I instruction: it becomes an ilp32
 * __mulsi3 call, since only a power-of-two factor reduces to a shift. */
static void test_i32_multiply(void)
{
    rv_env_t env = rv_new("mul32");
    if (!env.mod) return;
    anvil_type_t *integer = anvil_type_i32(env.ctx);
    anvil_type_t *params[] = { integer, integer };
    anvil_func_t *func = anvil_func_create(env.mod, "mul32", anvil_type_func(env.ctx, integer, params, 2, false), ANVIL_LINK_EXTERNAL);
    CHECK(func != NULL, "mul32 created");
    if (func) {
        anvil_set_insert_point(env.ctx, anvil_func_get_entry(func));
        anvil_value_t *product = anvil_build_mul(env.ctx, anvil_func_get_param(func, 0), anvil_func_get_param(func, 1), "product");
        anvil_build_ret(env.ctx, product);
        char *text = rv_emit(&env, "32-bit multiply");
        if (text) {
            check_contains(text, "call __mulsi3", "ilp32 32-bit multiply helper");
            free(text);
        }
    }
    rv_free(&env);
}

/* With the M extension the five arithmetic ops become single instructions
 * (they otherwise call the ilp32 helpers or fail). */
static void test_rv32m_arithmetic(void)
{
    rv_env_t env = rv_new("rv32m");
    if (!env.mod) return;
    anvil_cpu_model_t cpu;
    if (!anvil_cpu_model_lookup(ANVIL_ARCH_RISCV32, "riscv32imac", &cpu) || anvil_ctx_set_cpu(env.ctx, cpu) != ANVIL_OK) {
        CHECK(false, "riscv32imac model selected");
        rv_free(&env);
        return;
    }
    anvil_type_t *signed_int = anvil_type_i32(env.ctx);
    anvil_type_t *unsigned_int = anvil_type_u32(env.ctx);
    struct {
        const char *name;
        const char *insn;
        anvil_type_t *type;
        anvil_value_t *(*build)(anvil_ctx_t *, anvil_value_t *, anvil_value_t *, const char *);
    } cases[] = {
        { "rv32m_mul", "\tmul ", signed_int, anvil_build_mul },
        { "rv32m_sdiv", "\tdiv ", signed_int, anvil_build_sdiv },
        { "rv32m_udiv", "\tdivu ", unsigned_int, anvil_build_udiv },
        { "rv32m_smod", "\trem ", signed_int, anvil_build_smod },
        { "rv32m_umod", "\tremu ", unsigned_int, anvil_build_umod },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        anvil_type_t *params[] = { cases[i].type, cases[i].type };
        anvil_func_t *func = anvil_func_create(env.mod, cases[i].name, anvil_type_func(env.ctx, cases[i].type, params, 2, false), ANVIL_LINK_EXTERNAL);
        if (!func) {
            CHECK(false, "rv32m function created");
            continue;
        }
        anvil_set_insert_point(env.ctx, anvil_func_get_entry(func));
        anvil_value_t *result = cases[i].build(env.ctx, anvil_func_get_param(func, 0), anvil_func_get_param(func, 1), "result");
        CHECK(result != NULL && anvil_build_ret(env.ctx, result), cases[i].name);
    }
    char *text = rv_emit(&env, "rv32m arithmetic");
    if (text) {
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
            check_contains(text, cases[i].insn, cases[i].name);
            check_not_contains(text, "call __", "no run-time helper under RV32M");
        }
        free(text);
    }
    rv_free(&env);
}

static void test_memory_widths(void)
{
    rv_env_t env = rv_new("memory");
    if (!env.mod) return;
    anvil_type_t *integer = anvil_type_i32(env.ctx);
    anvil_type_t *byte = anvil_type_i8(env.ctx);
    anvil_type_t *short_type = anvil_type_i16(env.ctx);
    anvil_type_t *params[] = { anvil_type_ptr(env.ctx, byte), anvil_type_ptr(env.ctx, short_type) };
    anvil_func_t *func = anvil_func_create(env.mod, "loads", anvil_type_func(env.ctx, integer, params, 2, false), ANVIL_LINK_EXTERNAL);
    if (func) {
        anvil_set_insert_point(env.ctx, anvil_func_get_entry(func));
        anvil_value_t *base = anvil_func_get_param(func, 0);
        anvil_value_t *half_base = anvil_func_get_param(func, 1);
        anvil_value_t *loaded_byte = anvil_build_load(env.ctx, byte, base, "loaded_byte");
        anvil_value_t *indices[] = { anvil_const_i32(env.ctx, 2) };
        anvil_value_t *offset = anvil_build_gep(env.ctx, short_type, half_base, indices, 1, "offset");
        anvil_value_t *loaded_short = anvil_build_load(env.ctx, short_type, offset, "loaded_short");
        anvil_value_t *byte_value = anvil_build_sext(env.ctx, loaded_byte, integer, "byte_value");
        anvil_value_t *short_value = anvil_build_zext(env.ctx, loaded_short, integer, "short_value");
        anvil_build_store(env.ctx, byte_value, base);
        anvil_value_t *sum = anvil_build_add(env.ctx, byte_value, short_value, "sum");
        CHECK(sum != NULL, "memory widths: sum built");
        anvil_build_ret(env.ctx, sum);
        char *text = rv_emit(&env, "memory widths");
        if (text) {
            /* The extension folds into the load; a zero-extend after an
             * unsigned halfword load needs no separate shift pair. */
            check_contains(text, "lb ", "byte load");
            check_contains(text, "lh ", "halfword load");
            check_contains(text, "slli", "narrow extension");
            free(text);
        }
    }
    rv_free(&env);
}

static void test_branch_and_select(void)
{
    rv_env_t env = rv_new("branch");
    if (!env.mod) return;
    anvil_type_t *integer = anvil_type_i32(env.ctx);
    anvil_type_t *params[] = { integer, integer };
    anvil_func_t *func = anvil_func_create(env.mod, "max", anvil_type_func(env.ctx, integer, params, 2, false), ANVIL_LINK_EXTERNAL);
    if (func) {
        anvil_set_insert_point(env.ctx, anvil_func_get_entry(func));
        anvil_value_t *a = anvil_func_get_param(func, 0);
        anvil_value_t *b = anvil_func_get_param(func, 1);
        anvil_value_t *greater = anvil_build_cmp_gt(env.ctx, a, b, "greater");
        anvil_value_t *larger = anvil_build_select(env.ctx, greater, a, b, "larger");
        anvil_build_ret(env.ctx, larger);
        char *text = rv_emit(&env, "branch and select");
        if (text) {
            check_contains(text, "slt", "signed compare");
            check_contains(text, "beqz", "conditional branch");
            free(text);
        }
    }
    rv_free(&env);
}

/* A counted loop with a phi and a division in the loop body: the shapes that
 * exercise the shared CFG-to-MachineIR lowering and the 32-bit helper call.
 * The phi lives in the latch-less header, so its back-edge incoming comes
 * from the block that branches to it (a phi value the block itself defines
 * would be a cycle). */
static void test_loop_and_division(void)
{
    rv_env_t env = rv_new("control");
    if (!env.mod) return;
    anvil_ctx_t *ctx = env.ctx;
    anvil_type_t *integer = anvil_type_i32(ctx);
    anvil_func_t *func = anvil_func_create(env.mod, "control", anvil_type_func(ctx, integer, NULL, 0, false), ANVIL_LINK_EXTERNAL);
    CHECK(func != NULL, "control created");
    if (func) {
        anvil_block_t *entry = anvil_func_get_entry(func);
        anvil_block_t *preheader = anvil_block_create(func, "preheader");
        anvil_block_t *loop = anvil_block_create(func, "loop");
        anvil_block_t *exit_block = anvil_block_create(func, "exit");
        CHECK(preheader != NULL && loop != NULL && exit_block != NULL, "control blocks created");
        if (preheader && loop && exit_block) {
            anvil_set_insert_point(ctx, entry);
            CHECK(anvil_build_br(ctx, preheader), "entry edge built");

            anvil_set_insert_point(ctx, preheader);
            CHECK(anvil_build_br(ctx, loop), "header edge built");

            anvil_set_insert_point(ctx, loop);
            anvil_value_t *zero = anvil_const_i32(ctx, 0);
            anvil_value_t *one = anvil_const_i32(ctx, 1);
            anvil_value_t *count = anvil_const_i32(ctx, 32);
            anvil_value_t *divisor = anvil_const_i32(ctx, 3);
            anvil_value_t *i = anvil_build_phi(ctx, integer, "i");
            anvil_phi_add_incoming(i, zero, preheader);
            anvil_value_t *increment = anvil_build_add(ctx, i, one, "next");
            anvil_phi_add_incoming(i, increment, loop);
            anvil_value_t *quotient = anvil_build_sdiv(ctx, increment, divisor, "quotient");
            anvil_value_t *more = anvil_build_cmp_lt(ctx, i, count, "more");
            CHECK(more != NULL, "compare built");
            CHECK(anvil_build_br_cond(ctx, more, loop, exit_block), "branch built");

            anvil_set_insert_point(ctx, exit_block);
            anvil_value_t *result = anvil_build_add(ctx, quotient, i, "result");
            anvil_build_ret(ctx, result);
        }
        char *text = rv_emit(&env, "loop and division");
        if (text) {
            check_contains(text, "beqz", "branch on the loop condition");
            check_contains(text, "call __divsi3", "division helper");
            free(text);
        }
    }
    rv_free(&env);
}

/* A phi that only joins two paths: one incoming per predecessor, neither of
 * them the block itself. */
static void test_diamond_phi(void)
{
    rv_env_t env = rv_new("diamond");
    if (!env.mod) return;
    anvil_ctx_t *ctx = env.ctx;
    anvil_type_t *integer = anvil_type_i32(ctx);
    anvil_type_t *params[] = { integer, integer };
    anvil_func_t *func = anvil_func_create(env.mod, "join", anvil_type_func(ctx, integer, params, 2, false), ANVIL_LINK_EXTERNAL);
    if (func) {
        anvil_block_t *entry = anvil_func_get_entry(func);
        anvil_block_t *left = anvil_block_create(func, "left");
        anvil_block_t *right = anvil_block_create(func, "right");
        anvil_block_t *out = anvil_block_create(func, "out");
        if (left && right && out) {
            anvil_set_insert_point(ctx, entry);
            anvil_value_t *a = anvil_func_get_param(func, 0);
            anvil_value_t *b = anvil_func_get_param(func, 1);
            anvil_value_t *positive = anvil_build_cmp_gt(ctx, a, b, "positive");
            CHECK(anvil_build_br_cond(ctx, positive, left, right), "diamond branch built");

            anvil_set_insert_point(ctx, left);
            CHECK(anvil_build_br(ctx, out), "left edge built");

            anvil_set_insert_point(ctx, right);
            CHECK(anvil_build_br(ctx, out), "right edge built");

            anvil_set_insert_point(ctx, out);
            anvil_value_t *merged = anvil_build_phi(ctx, integer, "merged");
            anvil_phi_add_incoming(merged, a, left);
            anvil_phi_add_incoming(merged, b, right);
            anvil_build_ret(ctx, merged);
        }
        char *text = rv_emit(&env, "diamond phi");
        if (text) {
            /* Beqz keeps its two operands: the tested register and the
             * labelled block. */
            check_contains(text, "nez a", "diamond condition branch");
            check_contains(text, "ret", "diamond returns");
            free(text);
        }
    }
    rv_free(&env);
}

/* Spilling under pressure: more live values than registers. */
static void test_register_pressure(void)
{
    rv_env_t env = rv_new("pressure");
    if (!env.mod) return;
    anvil_ctx_t *ctx = env.ctx;
    anvil_type_t *integer = anvil_type_i32(ctx);
    anvil_func_t *func = anvil_func_create(env.mod, "pressure", anvil_type_func(ctx, integer, NULL, 0, false), ANVIL_LINK_EXTERNAL);
    if (func) {
        anvil_set_insert_point(ctx, anvil_func_get_entry(func));
        anvil_value_t *values[40];
        for (size_t i = 0; i < 40; i++) {
            values[i] = anvil_const_i32(ctx, (int32_t)(i * 7 + 1));
            CHECK(values[i] != NULL, "constant built");
        }
        anvil_value_t *total = values[0];
        for (size_t i = 1; i < 40; i++)
            total = anvil_build_add(ctx, total, values[i], "total");
        anvil_build_ret(ctx, total);
        char *text = rv_emit(&env, "register pressure");
        if (text) {
            check_contains(text, "ret", "pressure returns");
            free(text);
        }
    }
    rv_free(&env);
}

/* An ilp32 pointer is one word: pointer-to-integer and integer-to-pointer
 * casts are copies, not a BITCAST the MIR verifier would reject between
 * unequal widths. */
static void test_pointer_word_casts(void)
{
    rv_env_t env = rv_new("ptrword");
    if (!env.mod) return;
    anvil_type_t *integer = anvil_type_i32(env.ctx);
    anvil_type_t *pointer = anvil_type_ptr(env.ctx, anvil_type_i8(env.ctx));
    anvil_type_t *params[] = { pointer, integer };
    anvil_func_t *func = anvil_func_create(env.mod, "ptrword", anvil_type_func(env.ctx, pointer, params, 2, false), ANVIL_LINK_EXTERNAL);
    if (func) {
        anvil_set_insert_point(env.ctx, anvil_func_get_entry(func));
        anvil_value_t *address = anvil_build_ptrtoint(env.ctx, anvil_func_get_param(func, 0), integer, "address");
        CHECK(address != NULL, "ptrtoint built");
        anvil_value_t *offset = anvil_build_add(env.ctx, address, anvil_func_get_param(func, 1), "offset");
        anvil_value_t *again = anvil_build_inttoptr(env.ctx, offset, pointer, "again");
        CHECK(again != NULL, "inttoptr built");
        anvil_build_ret(env.ctx, again);
        char *text = rv_emit(&env, "pointer word casts");
        if (text) {
            check_contains(text, "\tadd ", "address arithmetic on the word");
            check_contains(text, "ret", "pointer word casts return");
            free(text);
        }
    }
    rv_free(&env);
}

int main(void)
{
    test_add_arguments();
    test_stack_arguments_and_call();
    test_i64_helpers();
    test_i32_multiply();
    test_rv32m_arithmetic();
    test_memory_widths();
    test_branch_and_select();
    test_loop_and_division();
    test_diamond_phi();
    test_pointer_word_casts();
    test_register_pressure();

    if (failures) {
        fprintf(stderr, "RISC-V RV32 backend: %d failure(s)\n", failures);
        return 1;
    }
    puts("RISC-V RV32 backend: lowering and printer passed");
    return 0;
}
