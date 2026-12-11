/* Integer address constants: a pointer whose value is only a number
 * (C's (struct dev *)0xe0000000).  Covers construction, constant-DAG
 * validation, global initializers, pointer casts of the number, nesting in
 * aggregates, emission on every target and the owned-value rollback. */
#include "anvil/anvil.h"
#include "anvil/anvil_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int failures;

#define CHECK(cond, msg) do {                                                   \
    if (!(cond)) {                                                              \
        fprintf(stderr, "FAIL:%d: %s\n", __LINE__, (msg));                    \
        failures++;                                                             \
    }                                                                           \
} while (0)

static anvil_ctx_t *new_ctx(anvil_arch_t arch)
{
    anvil_ctx_t *ctx = anvil_ctx_create_for_target(arch);
    CHECK(ctx != NULL, "target context creation should succeed");
    return ctx;
}

static bool emits(anvil_ctx_t *ctx, anvil_type_t *pointer,
                  int64_t address, const char *expected)
{
    anvil_module_t *mod = anvil_module_create(ctx, "int.to.ptr");
    anvil_value_t *value = mod && pointer
        ? anvil_const_int_to_ptr(ctx, address, pointer) : NULL;
    anvil_value_t *global = value
        ? anvil_module_add_global(mod, "bank", pointer, ANVIL_LINK_EXTERNAL)
        : NULL;
    bool ok = global && anvil_global_set_initializer(global, value);
    char *text = NULL;
    size_t length = 0;
    bool found = false;
    if (ok && anvil_module_verify(mod, NULL, 0) &&
        anvil_module_codegen(mod, &text, &length) == ANVIL_OK && text) {
        found = strstr(text, expected) != NULL;
        free(text);
    }
    if (global && mod) anvil_module_destroy(mod);
    return found;
}

static void test_construction_and_dumps(void)
{
    anvil_ctx_t *ctx = new_ctx(ANVIL_ARCH_X86_64);
    if (!ctx) return;
    anvil_type_t *pointer = anvil_type_ptr(ctx, anvil_type_i32(ctx));
    anvil_value_t *number = anvil_const_int_to_ptr(ctx, 0x20000000, pointer);
    CHECK(number && anvil_value_is_const_int_to_ptr(number),
          "an integer address constant should construct");
    CHECK(number && anvil_const_int_to_ptr_address(number) == 0x20000000,
          "the constructor should keep its address");
    CHECK(number && anvil_value_get_type(number) == pointer &&
          !anvil_value_is_const_int(number),
          "the address constant is a pointer, not an integer");

    /* No module: it names no symbol, so it is valid anywhere. */
    CHECK(number && anvil_value_check_constant_dag(number, ctx) ==
               ANVIL_CONST_DAG_VALID,
          "a module-less integer address constant is a valid DAG");
    CHECK(anvil_const_ptr_cast(number, anvil_type_ptr(ctx, anvil_type_i8(ctx))) == number,
          "a pointer cast of a number is the number (no provenance)");
    CHECK(anvil_const_int_to_ptr(ctx, 1, anvil_type_i32(ctx)) == NULL,
          "an integer address needs a pointer type");
    CHECK(anvil_const_int_to_ptr(NULL, 1, pointer) == NULL &&
          anvil_const_int_to_ptr(ctx, 1, NULL) == NULL,
          "missing context or type must be rejected");
    anvil_ctx_destroy(ctx);
}

static void test_owned_value_rollback(void)
{
    bool saw_success = false;
    for (size_t fail_after = 0; fail_after < 4; fail_after++) {
        anvil_ctx_t *ctx = new_ctx(ANVIL_ARCH_X86_64);
        if (!ctx) continue;
        anvil_type_t *pointer = anvil_type_ptr(ctx, anvil_type_i32(ctx));
        size_t before = 0;
        for (const anvil_value_t *v = ctx->owned_values; v; v = v->ctx_next_owned)
            before++;
        anvil_ctx_clear_error(ctx);
        anvil_test_fail_alloc_after(ctx, fail_after);
        anvil_value_t *number = anvil_const_int_to_ptr(ctx, 0x1000, pointer);
        if (number) {
            saw_success = true;
        } else {
            size_t after = 0;
            for (const anvil_value_t *v = ctx->owned_values; v; v = v->ctx_next_owned)
                after++;
            CHECK(anvil_ctx_get_last_error(ctx) == ANVIL_ERR_NOMEM && after == before,
                  "integer address OOM must report NOMEM and roll back ownership");
        }
        anvil_test_disable_alloc_fail(ctx);
        anvil_ctx_destroy(ctx);
    }
    CHECK(saw_success, "fault sweep must reach the successful path");
}

static void test_initializers_and_targets(void)
{
    struct target_case {
        anvil_arch_t arch;
        const char *wide;
        const char *narrow;
    } cases[] = {
        { ANVIL_ARCH_X86, "\t.long 0x20000000\n", "\t.long 0x1000\n" },
        { ANVIL_ARCH_X86_64, "\t.quad 0x20000000\n", "\t.quad 0x1000\n" },
        { ANVIL_ARCH_ARM64, "\t.quad 0x20000000\n", "\t.quad 0x1000\n" },
        { ANVIL_ARCH_PPC32, "\t.long 0x20000000\n", "\t.long 0x1000\n" },
        { ANVIL_ARCH_PPC64LE, "\t.quad 0x20000000\n", "\t.quad 0x1000\n" },
        { ANVIL_ARCH_ZARCH, "DC    XL8'0000000020000000'\n", "DC    XL8'0000000000001000'\n" },
        { ANVIL_ARCH_S390, "DC    XL4'20000000'\n", "DC    XL4'00001000'\n" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        anvil_ctx_t *ctx = new_ctx(cases[i].arch);
        if (!ctx) continue;
        anvil_type_t *pointer = anvil_type_ptr(ctx, anvil_type_i32(ctx));
        CHECK(emits(ctx, pointer, 0x20000000, cases[i].wide),
              "an integer address must emit its value at the pointer width");
        CHECK(emits(ctx, pointer, 0x1000, cases[i].narrow),
              "the emitted address must be the constructor's value");
        anvil_ctx_destroy(ctx);
    }
}

static void test_nested_in_aggregates(void)
{
    anvil_ctx_t *ctx = new_ctx(ANVIL_ARCH_X86_64);
    if (!ctx) return;
    anvil_type_t *pointer = anvil_type_ptr(ctx, anvil_type_i32(ctx));
    anvil_type_t *fields[] = { pointer, anvil_type_i16(ctx) };
    anvil_type_t *record = anvil_type_literal_struct(ctx, fields, 2, false);
    anvil_value_t *values[] = {
        anvil_const_int_to_ptr(ctx, 0x40, pointer), anvil_const_i16(ctx, 7)
    };
    anvil_value_t *initializer = record
        ? anvil_const_struct(ctx, record, values, 2) : NULL;
    anvil_value_t *entries[] = {
        anvil_const_int_to_ptr(ctx, 0x10, pointer),
        anvil_const_int_to_ptr(ctx, 0x20, pointer)
    };
    anvil_value_t *array_init = anvil_const_array(
        ctx, pointer, entries, 2);
    anvil_module_t *mod = anvil_module_create(ctx, "aggregates");
    anvil_value_t *map = initializer
        ? anvil_module_add_global(mod, "map", record, ANVIL_LINK_EXTERNAL) : NULL;
    anvil_value_t *table = array_init
        ? anvil_module_add_global(mod, "table", array_init->type,
                                  ANVIL_LINK_EXTERNAL) : NULL;
    CHECK(map && table &&
          anvil_global_set_initializer(map, initializer) &&
          anvil_global_set_initializer(table, array_init),
          "aggregates of integer addresses should initialize");
    char *text = NULL;
    size_t length = 0;
    CHECK(anvil_module_codegen(mod, &text, &length) == ANVIL_OK && text,
          "aggregates of integer addresses should emit");
    if (text) {
        CHECK(strstr(text, "\t.quad 0x40\n\t.short 0x7\n"),
              "a record field keeps the address before its neighbour");
        CHECK(strstr(text, "\t.quad 0x10\n\t.quad 0x20\n"),
              "an array element keeps its address");
        free(text);
    }
    if (mod) anvil_module_destroy(mod);
    anvil_ctx_destroy(ctx);
}

int main(void)
{
    test_construction_and_dumps();
    test_owned_value_rollback();
    test_initializers_and_targets();
    test_nested_in_aggregates();
    if (failures) {
        fprintf(stderr, "%d integer address constant regression(s) failed\n",
                failures);
        return 1;
    }
    puts("integer address constant regressions passed");
    return 0;
}
