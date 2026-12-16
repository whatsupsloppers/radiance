/* r3d_selftest -- dump the libr3d row table, cross-check it, and prove every row links and runs.
 *
 * A transcription error in a constraint table stays invisible until a model silently picks the
 * wrong kernel, so the table is printed and checked against itself:
 *
 *   - every row's `op` has a schema declared by this plugin;
 *   - every constraint key is a declared parameter of that op (a key renamed in one place only
 *     yields a row that matches nothing);
 *   - names are unique, launches exist, an init has a fini, a tunable's default is one of its
 *     values (the loader refuses a plugin otherwise), and layout hooks appear only on the
 *     joined-weight rows, always with their relayout writer;
 *   - every `opd_shape` describes as many operands as its schema declares, with positive extents.
 *
 * The codecs are checked against the ABI's host versions in `rad_plugin.h`: bf16 and f16 over all
 * 65536 patterns, E4M3 over all 256 codes, the E4M3 encoder over saturating, subnormal,
 * signed-zero and NaN cases, int8 against `rad_round_even_sat` over every tie in its band.
 * rad-kbench compares whole ops, where a codec error appears only as a diffuse percentage.
 * libr3d's codecs are software (its bf16 packing is `v_perm`, not `v_cvt_pk_bf16_f32`), so they
 * are the plugin's own arithmetic.
 *
 * On a device, every launch is called with a minimal valid input built from the row's own
 * `opd_shape`, and every output plane is read back and checked to be finite. That catches what a
 * table check cannot: an untested null operand, a stride from the wrong axis, an operand index off
 * by one, an undefined symbol, a stray write.
 *
 * The numerical oracle is `rad-kbench` (`kernels.rkb` against libref); this program checks that
 * the rows are reachable on this device, from this .so, at the geometry their constraints state.
 * The plugin is dlopened rather than linked, so an undefined symbol in the .so is caught too.
 *
 * One child process per row: a GPU page fault makes ROCr print a line and abort the process, so
 * the parent runs the static phase and then re-execs itself per row with `--case <name>`. A child
 * killed by a signal is a FAIL naming the signal. posix_spawn rather than fork, because the
 * parent's HIP runtime threads are already up and only exec resets them.
 *
 * `--case <name>` also reproduces one row alone in the foreground.
 */

#include "rad_abi.h"
#include "rad_plugin.h"
#include "r3d_codecs.h"
#include "rad_planes.h"   /* the joined scale+zero plane, for the row no shape hook can describe */
#include "r3d_plugin.h"   /* the entry points */
#include "rad_kv_i4r.h"   /* the rotated caches' host codec: the store's bytes and the oracle's reads */
#include "r3dh_args.h"    /* libhalo's moe_gemm_w4a8i8 stored form: kW4nlTable, kW4G64Scale, R3DH_DT_MOEW4 */
#include "../tests/selftest_util.h"

#include <dlfcn.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <cstdarg>
#include <cerrno>
#include <cmath>
#include <csetjmp>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#ifdef RAD_HAVE_HIP
#include <hip/hip_runtime.h>
#endif

#define NELEM(a) ((int)(sizeof(a) / sizeof((a)[0])))
static int g_fail = 0;
static void* g_h = nullptr;      /* the plugin, opened by main */
static void* g_h_gen = nullptr;  /* sibling libgeneric.so, when present */
static void* g_h_ref = nullptr;  /* sibling libref.so, when present (shared op schemas) */
static int g_skip = 0;
static const char* g_case = nullptr;
static const char* g_plugin = nullptr;

/* The plugin's table, through the symbols dlsym'd in main (the program does not link libr3d). */
static int (*P_count)(void) = nullptr;
static const RadKernelInfo* (*P_at)(int) = nullptr;
static int (*P_scount)(void) = nullptr;
static const RadOpSchema* (*P_sat)(int) = nullptr;
static int (*P_gen_count)(void) = nullptr;
static const RadKernelInfo* (*P_gen_at)(int) = nullptr;
static int (*P_ref_scount)(void) = nullptr;
static const RadOpSchema* (*P_ref_sat)(int) = nullptr;

static int rows() { return P_count ? P_count() : 0; }
static const RadKernelInfo* row_at(int i) { return P_at ? P_at(i) : nullptr; }
static int schemas() { return P_scount ? P_scount() : 0; }
static const RadOpSchema* schema_at(int i) { return P_sat ? P_sat(i) : nullptr; }

static void* sym_r3d_or_gen(const char* sym) {
    if (!sym) return nullptr;
    if (void* p = dlsym(g_h, sym)) return p;
    if (g_h_gen && !std::strncmp(sym, "r3d_", 4)) {
        const std::string gsym = std::string("gen_") + (sym + 4);
        if (void* p = dlsym(g_h_gen, gsym.c_str())) return p;
    }
    return nullptr;
}

static const RadKernelInfo* find_row_any(const char* name) {
    if (!name) return nullptr;
    for (int i = 0; i < rows(); ++i) {
        const RadKernelInfo* r = row_at(i);
        if (r && r->name && !std::strcmp(r->name, name)) return r;
    }
    if (P_gen_count && P_gen_at) {
        for (int i = 0; i < P_gen_count(); ++i) {
            const RadKernelInfo* r = P_gen_at(i);
            if (r && r->name && !std::strcmp(r->name, name)) return r;
        }
    }
    return nullptr;
}

/* printf into a string, as the loader builds its messages. */
static std::string fmt(const char* f, ...) {
    va_list ap;
    va_start(ap, f);
    char buf[512];
    std::vsnprintf(buf, sizeof buf, f, ap);
    va_end(ap);
    return std::string(buf);
}

static void say(const char* tag, const char* fmt, va_list ap) {
    std::printf("  %s ", tag);
    std::vprintf(fmt, ap);
    std::printf("\n");
}
static void ok(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt); say("ok  ", fmt, ap); va_end(ap);
}
static void fail(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt); say("FAIL", fmt, ap); va_end(ap); ++g_fail;
}
static void skip(const char* fmt, ...) {
    va_list ap; va_start(ap, fmt); say("skip", fmt, ap); va_end(ap); ++g_skip;
}

static const RadOpSchema* find_schema(const char* op) {
    if (!op) return nullptr;
    for (int i = 0; i < schemas(); ++i) {
        const RadOpSchema* s = schema_at(i);
        if (s && s->op && !std::strcmp(s->op, op)) return s;
    }
    if (P_ref_scount && P_ref_sat) {
        for (int i = 0; i < P_ref_scount(); ++i) {
            const RadOpSchema* s = P_ref_sat(i);
            if (s && s->op && !std::strcmp(s->op, op)) return s;
        }
    }
    return nullptr;
}

static const RadParamSpec* find_param(const RadOpSchema* s, const char* key) {
    if (!s || !key) return nullptr;
    for (int i = 0; i < s->n_params; ++i)
        if (s->params[i].key && !std::strcmp(s->params[i].key, key)) return &s->params[i];
    return nullptr;
}

/* ================================================================== the table's own checks
 *
 * Failure modes: a constraint on an undeclared key (the row silently matches nothing), a tunable
 * default outside its axis (the loader refuses the whole plugin), a row whose `op` names another
 * op's schema, a description whose operand count disagrees with its schema (every case skipped).
 */
static bool is_expert_iqr_row(const char* name) {
    return name && (!std::strcmp(name, "model_moe_iqr_768_512_strict") ||
                    !std::strcmp(name, "model_moe_iqr_512_768_strict") ||
                    !std::strcmp(name, "model_moe_iqr_1280_1280_strict"));
}

/* libhalo's grouped IQR GEMM (31a): canonical expert planes need the row's layout hooks, so the row loop
 * checks the hooks are there and skips the run; check_moe_iqr_numerics() (31a2) runs it by value. */
static bool is_moe_gemm_iqr_row(const char* name) {
    return name && (!std::strcmp(name, "moe_gemm_iqr") || !std::strcmp(name, "moe_gemm_iqr_mod4"));
}

/* The dense IQR rows: libr3d's scalar row and the two lane-layout rows ported from libhalo (20b, 20c). Each carries
 * a layout hook set; none runs on canonical operands. */
static bool is_dense_iqr_row(const char* name) {
    return name && (!std::strcmp(name, "gemm_nt_q_iqr") || !std::strcmp(name, "gemm_nt_q_iqr_m64") ||
                    !std::strcmp(name, "gemm_nt_q_iqr_tiled") ||
                    !std::strcmp(name, "gemm_nt_q_gated_iqr_m16"));
}

static bool is_head_iqr_row(const char* name) {
    return name && (!std::strcmp(name, "embed_lookup_iqr") || !std::strcmp(name, "logits_gemm_vocab_iqr")
                    || !std::strcmp(name, "logits_gemm_iqr"));
}

static bool is_bf16x12_row(const char* name) {
    return name && (!std::strcmp(name, "gemm_bf16x12_nt_m16") ||
                    !std::strcmp(name, "gemm_bf16x12_nt_m64") ||
                    !std::strcmp(name, "gemm_bf16x12_nt_tiled"));
}

static void check_table() {
    const int n = rows();
    std::printf("== rows: %d, schemas: %d\n", n, schemas());

    for (int i = 0; i < n; ++i) {
        const RadKernelInfo* k = row_at(i);
        if (!k) { fail("row %d is null", i); continue; }
        std::printf("%-26s %-18s %-6s %s\n", k->name ? k->name : "(null)",
                    k->op ? k->op : "(null)", k->family ? k->family : "-",
                    k->priority >= 0 ? "" : "no priority");

        if (!k->name || !*k->name) fail("row %d has no name", i);
        else
            for (int j = i + 1; j < n; ++j) {
                const RadKernelInfo* o = row_at(j);
                if (o && o->name && !std::strcmp(o->name, k->name))
                    fail("row '%s' is declared twice", k->name);
            }
        if (!k->launch) fail("row '%s' has no launch", k->name);
        if (k->init && !k->fini) fail("row '%s' inits without a fini", k->name);
        if (k->domain != RAD_DOMAIN_DEVICE) fail("row '%s' is not a device row", k->name);
        /* These rows can read joined weight planes in the container's stored order. */
        const bool joined = 0 == std::strcmp(k->name, "gemm_nt_q_w2a8_m16")
                         || 0 == std::strcmp(k->name, "logits_gemm_bf16")
                         || 0 == std::strcmp(k->name, "logits_gemm_i8")
                         || 0 == std::strcmp(k->name, "gemm_nt_q_fp8a8_tiled")
                         || 0 == std::strcmp(k->name, "gemm_nt_q_w2a8_tiled")
                         || 0 == std::strcmp(k->name, "gemm_nt_q_w4a16asym_m64")
                         || 0 == std::strcmp(k->name, "gemm_nt_q_w5a16_m64")
                         || 0 == std::strcmp(k->name, "moe_gemm_w4nl")
                         || 0 == std::strcmp(k->name, "gemm_nt_q_iq8r_halo_m16")
                         || 0 == std::strcmp(k->name, "gemm_nt_q_iq8r_halo_tiled")
                         || 0 == std::strcmp(k->name, "gemm_nt_q_i8a8_halo_m16")
                         || 0 == std::strcmp(k->name, "gemm_nt_q_i8a8_halo_tiled")
                         || 0 == std::strcmp(k->name, "gemm_i8a8_rb8_tiled")
                         || 0 == std::strcmp(k->name, "gemm_i8a8_rb32_tiled")
                         || 0 == std::strcmp(k->name, "moe_gemm_w4a8_mod4")
                         || 0 == std::strcmp(k->name, "moe_gemm_w4a8i8_mod4")
                         || 0 == std::strcmp(k->name, "gemm_nt_q_w2a8_halo");
        if (0 == std::strcmp(k->name, "prefetch")) {
            /* Reads the stored bytes whatever their form: a layout hook (RAD_LAYOUT_ANY) only. */
            if (!k->layout || k->relayout || k->unrelayout)
                fail("row 'prefetch' should declare only its any-form layout hook");
        } else if (is_moe_gemm_iqr_row(k->name)) {
            if (!k->layout || !k->relayout || !k->unrelayout)
                fail("row '%s' lacks its packed expert hooks", k->name);
        } else if (is_dense_iqr_row(k->name) || is_expert_iqr_row(k->name)) {
            if (!k->layout || !k->relayout || !k->unrelayout || !k->opd_shape)
                fail("row '%s' lacks a packed weight or operand description hook", k->name);
        } else if (is_head_iqr_row(k->name)) {
            /* The two lm-head rows carry the full trio (layout, relayout, unrelayout) as libhalo's
             * do; the embed row carries layout and relayout only. */
            const bool vocab = !std::strcmp(k->name, "logits_gemm_vocab_iqr")
                            || !std::strcmp(k->name, "logits_gemm_iqr");
            if (!k->layout || !k->relayout || vocab != (k->unrelayout != nullptr))
                fail("row '%s' lacks its packed weight hooks", k->name);
        } else if (!std::strcmp(k->name, "hc_read_e4m3") || !std::strcmp(k->name, "mtp_enter_e4m3") ||
                   !std::strcmp(k->name, "hc_write_read_e4m3") ||
                   !std::strcmp(k->name, "conv2d_nhwc_bf16")) {
            /* Reversible layout hooks (libhalo E4M3 mixing / tap-major NHWC conv2d). */
            if (!k->layout || !k->relayout || !k->unrelayout)
                fail("row '%s' lacks its reversible weight hooks", k->name);
        } else if (is_bf16x12_row(k->name)) {
            /* The bf16x12 weight's three hooks as a set: the stored form is the hooks' own, and
             * the inverse must give the planes back (r3dh_bf16x12_layout.cpp). */
            if (!k->layout || !k->relayout || !k->unrelayout)
                fail("row '%s' lacks its bf16x12 weight hooks", k->name);
        } else if (!std::strcmp(k->name, "gemm_i8a8_row")) {
            /* The container-form row: the identity layout hook (r3dh_rad_layout_i8_rowmajor)
             * describes the stored row-major plane as it lies, so there is no relayout and no
             * unrelayout -- the one row whose layout hook is not one of a rewriting set. */
            if (!k->layout || k->relayout || k->unrelayout)
                fail("row '%s' has unexpected container-form hooks", k->name);
        } else if (!std::strcmp(k->name, "gemm_i8a8_multi_m16")) {
            /* The K-parallel multi-slice row: the i8_multi weight hooks as a set -- layout,
             * relayout and its inverse, the thin wrappers over the i8_block hooks (r3dh_i8_layout.cpp)
             * -- like the bf16x12 trio, so it is named here rather than through `joined`. */
            if (!k->layout || !k->relayout || !k->unrelayout)
                fail("row '%s' lacks its i8_multi weight hooks", k->name);
        } else if ((k->layout && !joined) || (k->layout && !k->relayout) || (k->relayout && !joined)
                   || (k->relayout && !k->layout)
                   /* The w4 mod 4 rows carry the same packed-weight hook family moe_gemm_w4nl
                    * does -- the four-class view of one storage -- so the unrelayout exemption
                    * covers them too. */
                   || (k->unrelayout && 0 != std::strcmp(k->name, "moe_gemm_w4nl")
                       && 0 != std::strcmp(k->name, "moe_gemm_w4a8_mod4")
                       && 0 != std::strcmp(k->name, "moe_gemm_w4a8i8_mod4"))) {
            fail("row '%s' declares a layout hook; libr3d stores weights in order", k->name);
        }
        if (!k->computes || !*k->computes || !k->shape || !*k->shape || !k->dtypes ||
            !*k->dtypes)
            fail("row '%s' is missing prose", k->name);

        const RadOpSchema* s = find_schema(k->op);
        if (!s) { fail("row '%s' implements '%s', which no schema declares", k->name, k->op); }
        else {
            for (int c = 0; c < k->n_constraints; ++c) {
                const RadConstraint& x = k->constraints[c];
                /* A "device." key is not a parameter: it is matched against the machine
                 * (rad_types.h, RAD_DEVICE_FACT_PREFIX), as libhalo's and libr4d's loops do. */
                if (x.key &&
                    !std::strncmp(x.key, RAD_DEVICE_FACT_PREFIX, std::strlen(RAD_DEVICE_FACT_PREFIX)))
                    continue;
                const RadParamSpec* p = find_param(s, x.key);
                if (!p) {
                    fail("row '%s' constrains '%s', not a parameter of '%s'", k->name,
                         x.key ? x.key : "(null)", k->op);
                    continue;
                }
                /* String constraints match string parameters and integer ones integers; a mismatch
                 * matches nothing. */
                if (x.op == RAD_C_IN && p->type != RAD_P_STR)
                    fail("row '%s' matches '%s' with a string list on a non-string parameter",
                         k->name, x.key);
                if (x.op == RAD_C_EQ && p->type == RAD_P_STR && !x.sval)
                    fail("row '%s' equals the string parameter '%s' with no string", k->name,
                         x.key);
                if (x.op == RAD_C_IN && p->type == RAD_P_STR && x.sval) {
                    /* The band must name at least one value, and no value may be empty. */
                    int words = 0;
                    for (const char* q = x.sval; *q; ++q)
                        if (*q == ' ') ++words;
                    if (!words && !*x.sval) fail("row '%s' constrains '%s' to nothing", k->name,
                                                 x.key);
                }
                if (x.op == RAD_C_DIV && x.ival <= 0)
                    fail("row '%s' constrains '%s' to divide by %lld", k->name, x.key,
                         (long long)x.ival);
            }
        }

        for (int t = 0; t < k->n_tunables; ++t) {
            const RadTunable& a = k->tunables[t];
            if (!a.key || a.n_values <= 0 || !a.values) {
                fail("row '%s' axis %d is empty", k->name, t);
                continue;
            }
            bool has_default = false, asc = true, desc = true;
            for (int v = 0; v < a.n_values; ++v) {
                /* Distinct and monotone either way: libhalo's ar_rmsnorm_quant_i8_4rank `tail` axis is
                 * {1, 0} on purpose (the two-shot first, the one-shot as the fallback), and the
                 * engine picks a value by linear scan (core/plugin/select.cpp), not by order. */
                if (v && a.values[v] <= a.values[v - 1]) asc = false;
                if (v && a.values[v] >= a.values[v - 1]) desc = false;
                if (a.values[v] == a.deflt) has_default = true;
            }
            if (!has_default)
                fail("row '%s' axis '%s' defaults to %lld, which is not one of its values",
                     k->name, a.key, (long long)a.deflt);
            if (!asc && !desc)
                fail("row '%s' axis '%s' values are not monotone either way", k->name, a.key);
            if (!a.doc || !*a.doc) fail("row '%s' axis '%s' has no description", k->name, a.key);
        }
    }
}

/* ================================================================== the reference library
 *
 * The loader refuses the whole .so when its schema for an op differs from the first declarer's
 * (core/plugin/loader.cpp, `schema_same`). The comparison is positional: parameter count, each
 * parameter's key, type and requiredness; operand count, each operand's role and optionality.
 * Names and doc strings are free. This repeats that comparison against libref, naming the op and
 * the slot, since a mismatch otherwise shows only as one log line at engine load.
 */
static void check_reference_schemas() {
    std::printf("== schemas against the reference\n");

    /* libref.so beside the plugin under test, as the engine's home holds them. */
    std::string path(g_plugin);
    const size_t slash = path.find_last_of('/');
    path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { skip("no reference library at %s (%s)", path.c_str(), dlerror()); return; }
    auto rc = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
    auto ra = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
    if (!rc || !ra) { skip("%s declares no schemas", path.c_str()); return; }

    static const char* kRole[] = { "in", "out", "inout", "weight", "wtab" };
    auto role_name = [](int r) { return (r >= 0 && r <= 4) ? kRole[r] : "?"; };
    int mismatches = 0, compared = 0;
    for (int i = 0; i < schemas(); ++i) {
        const RadOpSchema* mine = schema_at(i);
        if (!mine || !mine->op) continue;
        const RadOpSchema* theirs = nullptr;
        for (int j = 0; j < rc() && !theirs; ++j) {
            const RadOpSchema* o = ra(j);
            if (o && o->op && !std::strcmp(o->op, mine->op)) theirs = o;
        }
        if (!theirs) {
            /* Not a refusal: an op the reference does not declare has nothing to agree with. */
            skip("'%s' has no schema in the reference, so nothing to compare against", mine->op);
            continue;
        }
        ++compared;
        std::string diff;
        if (mine->n_params != theirs->n_params) {
            diff = fmt("%d parameters vs %d", mine->n_params, theirs->n_params);
        } else {
            for (int q = 0; q < mine->n_params && diff.empty(); ++q) {
                const RadParamSpec& x = mine->params[q];
                const RadParamSpec& y = theirs->params[q];
                if (!x.key || std::strcmp(x.key, y.key ? y.key : ""))
                    diff = fmt("parameter %d is '%s' vs '%s'", q, x.key ? x.key : "(null)",
                               y.key ? y.key : "(null)");
                else if (x.type != y.type)
                    diff = fmt("parameter '%s' is %s vs %s", x.key,
                               x.type == RAD_P_STR ? "a string" : "an int",
                               y.type == RAD_P_STR ? "a string" : "an int");
                else if (x.required != y.required)
                    diff = fmt("parameter '%s' is %s in the reference", x.key,
                               y.required ? "required" : "optional");
                else if (x.role != y.role)
                    diff = fmt("parameter '%s' has core role %d vs %d", x.key, x.role, y.role);
            }
            if (diff.empty() && mine->n_operands != theirs->n_operands)
                diff = fmt("%d operands vs %d", mine->n_operands, theirs->n_operands);
            for (int q = 0; q < mine->n_operands && diff.empty(); ++q) {
                const RadOperandSpec& x = mine->operands[q];
                const RadOperandSpec& y = theirs->operands[q];
                /* The name is free; the role and the optionality are the contract. */
                if (x.role != y.role)
                    diff = fmt("operand %d ('%s' / '%s') has a different role: %s vs %s", q,
                               x.name ? x.name : "?", y.name ? y.name : "?",
                               role_name(x.role), role_name(y.role));
                else if (x.optional != y.optional)
                    diff = fmt("operand %d ('%s') is %s in the reference", q,
                               x.name ? x.name : "?", y.optional ? "optional" : "required");
            }
        }
        if (!diff.empty()) {
            fail("'%s' has two schemas: the reference fixed it, libr3d disagrees (%s)", mine->op,
                 diff.c_str());
            ++mismatches;
        }
    }
    if (!mismatches)
        ok("%d of %d schemas match the reference, slot for slot%s", compared, schemas(),
           schemas() == compared ? "" : " (the rest the reference does not declare)");
    dlclose(h);
}

/* ================================================================== the head's layout hook
 * logits_gemm_bf16 reads a joined head whose scale is a 128x128 block. A per-row grid {1,128} is the int8
 * head's; the hook must answer RAD_E_DTYPE for it (the engine and kbench skip a row that does), or this row
 * is picked for the Qwen 27B head and refuses at the launch. Only the answer's DTYPE-ness is checked. */
static void check_logits_head_layout() {
    std::printf("== logits_gemm_bf16: the head's layout hook declines a grid it cannot read\n");
    typedef int (*LayFn)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*,
                         int, RadLayout*);
    auto lay = (LayFn)dlsym(g_h, "r3d_layout_logits_head");
    if (!lay) { fail("r3d_layout_logits_head is not exported"); return; }
    for (const long long br : { 128LL, 1LL }) {
        RadEncoding e;
        std::memset(&e, 0, sizeof e);
        rad_enc_copy_str(e.scheme, "affine");
        e.n_planes = 2;
        rad_enc_copy_str(e.plane[0].role, "codes");
        e.plane[0].dtype = RAD_I8; e.plane[0].kind = RAD_PLANE_TILED;
        e.plane[0].block[0] = 1; e.plane[0].block[1] = 1;
        rad_enc_copy_str(e.plane[1].role, "scale");
        e.plane[1].dtype = RAD_BF16; e.plane[1].kind = RAD_PLANE_TILED;
        e.plane[1].block[0] = br; e.plane[1].block[1] = 128;
        const int sel[2] = { 0, 1 };
        RadTensor pl[2] = {};
        pl[0].dtype = RAD_I8; pl[0].rank = 2; pl[0].shape[0] = 256; pl[0].shape[1] = 256;
        pl[0].stride[0] = 256; pl[0].stride[1] = 1;
        pl[1].dtype = RAD_BF16; pl[1].rank = 2; pl[1].shape[0] = 256 / br; pl[1].shape[1] = 2;
        pl[1].stride[0] = 2; pl[1].stride[1] = 1;
        RadLayout L;
        std::memset(&L, 0, sizeof L);
        const int rc = lay(nullptr, 0, 1, &e, sel, pl, 2, &L);
        const bool declined = rc == RAD_E_DTYPE;
        if (declined == (br == 1)) ok("scale block {%lld,128}: %s", br, declined ? "declined (DTYPE)" : "read");
        else fail("scale block {%lld,128}: hook answered %d, expected %s", br, rc,
                  br == 1 ? "RAD_E_DTYPE" : "anything but RAD_E_DTYPE");
    }
}

/* ================================================================== band reachability
 *
 * A constraint on a key the band's geometry lacks does not hold (core/util/rad_util.cpp,
 * constraint_holds), and bands carry only the parameters their graph set. So a row that constrains
 * an optional parameter serves only graphs that state it. kbench cannot show this, because its
 * fixtures name every parameter. Such a constraint is legitimate but must be deliberate, so each one
 * is listed here.
 */
static void check_band_reach() {
    std::printf("== band reachability\n");
    std::string path(g_plugin);
    const size_t slash = path.find_last_of('/');
    path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { skip("no reference library at %s", path.c_str()); return; }
    auto rc = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
    auto ra = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
    if (!rc || !ra) { skip("%s declares no schemas", path.c_str()); return; }

    int narrowed = 0, checked = 0;
    for (int i = 0; i < rows(); ++i) {
        const RadKernelInfo* k = row_at(i);
        if (!k || !k->op) continue;
        const RadOpSchema* s = nullptr;
        for (int j = 0; j < rc() && !s; ++j) {
            const RadOpSchema* o = ra(j);
            if (o && o->op && !std::strcmp(o->op, k->op)) s = o;
        }
        if (!s) continue;                       /* not in the reference: nothing to compare */
        for (int ci = 0; ci < k->n_constraints; ++ci) {
            const RadConstraint& c = k->constraints[ci];
            if (!c.key) continue;
            ++checked;
            const RadParamSpec* sp = nullptr;
            for (int q = 0; q < s->n_params && !sp; ++q)
                if (s->params[q].key && !std::strcmp(s->params[q].key, c.key)) sp = &s->params[q];
            if (sp && !sp->required) {
                ok("row '%s' constrains '%s', optional on '%s': a band that leaves it out does not "
                   "resolve to this row", k->name, c.key, k->op);
                ++narrowed;
            }
        }
    }
    if (!narrowed) ok("%d constraint(s) over %d rows, every one on a parameter a band always "
                      "carries", checked, rows());
    dlclose(h);
}

/* ================================================================== the operand descriptions
 *
 * Against the schemas, for one geometry per op at real model widths (4096 hidden, 128 head, 11008
 * intermediate, 128256 vocabulary). A wrong operand count, rank or zero extent is a bug in the
 * description or the schema; rad-kbench would only report it as skipped cases.
 */
static void check_shapes() {
    /* RadParam is { key, kind, ival, ihi, sval, dval }. */
#define PI(k, v) { (k), RAD_P_INT, (long long)(v), 0, nullptr, 0.0 }
#define PF(k, v) { (k), RAD_P_F64, 0, 0, nullptr, (double)(v) }
#define PS(k, v) { (k), RAD_P_STR, 0, 0, (v), 0.0 }
    struct Geom { const char* op; std::vector<RadParam> p; };
    const std::vector<Geom> g = {
        { "rmsnorm", { PI("M", 8), PI("n", 4096), PF("eps", 1e-5), PS("dtype", "bf16") } },
        { "layernorm", { PI("M", 8), PI("n", 4096), PF("eps", 1e-5), PS("dtype", "bf16") } },
        { "add", { PI("M", 8), PI("n", 4096), PS("dtype", "bf16") } },
        { "mul", { PI("M", 8), PI("n", 4096), PS("dtype", "bf16") } },
        { "mul_weight", { PI("M", 8), PI("n", 4096), PS("dtype", "bf16"), PI("scalar", 0) } },
        { "mul_weight", { PI("M", 8), PI("n", 4096), PS("dtype", "f32"), PI("scalar", 0) } },
        { "chan_affine", { PI("M", 8), PI("n", 8),
                           PS("mul", "0.5 1.25 -2 0.75 1.5 0.25 -1.5 2"),
                           PS("add", "0 0.125 -0.25 0.5 0.75 -1 0.375 -0.5"),
                           PS("mode", "fma"), PS("dtype", "bf16"), PI("round", 1) } },
        { "chan_affine", { PI("M", 8), PI("n", 8),
                           PS("mul", "0.5 1.25 -2 0.75 1.5 0.25 -1.5 2"),
                           PS("add", "0 0.125 -0.25 0.5 0.75 -1 0.375 -0.5"),
                           PS("mode", "inv"), PS("dtype", "f32"), PI("round", 0) } },
        { "act_mul", { PI("M", 8), PI("n", 11008), PS("act", "silu"), PS("dtype", "bf16") } },
        { "silu", { PI("M", 8), PI("n", 11008), PS("dtype", "bf16") } },
        { "gelu", { PI("M", 8), PI("n", 11008), PS("dtype", "bf16") } },
        { "sigmoid", { PI("M", 8), PI("n", 4096), PS("dtype", "bf16") } },
        { "softmax", { PI("M", 8), PI("n", 4096), PS("dtype", "f32") } },
        { "cast", { PI("M", 8), PI("n", 4096), PS("from", "bf16"), PS("to", "f32") } },
        { "scale", { PI("M", 8), PI("n", 4096), PS("dtype", "bf16") } },
        { "fill", { PI("M", 8), PI("n", 4096), PS("dtype", "bf16"), PF("value", 0.0) } },
        { "qk_norm_rope_gate", { PI("M", 8), PI("head_dim", 256), PI("n_head", 16), PI("n_head_kv", 4),
                                 PI("rot", 64), PS("q_dtype", "bf16") } },
        { "qk_norm_rope_gate", { PI("M", 8), PI("head_dim", 128), PI("n_head", 0), PI("n_head_kv", 4),
                                 PI("rot", 128), PS("q_dtype", "bf16") } },
        { "qk_norm_rope_gate_kv_store", { PI("M", 8), PI("head_dim", 128), PI("n_head", 16),
                                          PI("n_head_kv", 4), PI("rot", 64), PS("q_dtype", "bf16"),
                                          PI("block_size", 16), PS("kv_dtype", "i8") } },
        { "qk_norm_rope_gate_kv_store", { PI("M", 8), PI("head_dim", 256), PI("n_head", 16),
                                          PI("n_head_kv", 4), PI("rot", 64), PS("q_dtype", "bf16"),
                                          PI("block_size", 16), PS("kv_dtype", "bf16") } },
        { "cu_repeat", { PI("M", 300), PI("mult", 1) } },
        { "rope", { PI("M", 8), PI("head_dim", 128), PI("n_head", 32), PI("n_head_kv", 8),
                    PF("theta", 500000.0), PF("scale", 1.0), PS("mode", "neox") } },
        { "rope_table", { PI("M", 8), PI("rot", 64), PF("theta", 500000.0), PF("scale", 1.0),
                          PS("dtype", "f32") } },
        /* The row forms as LFM2 and LFM3 declare them: the q/k head norms over rows of head_dim
         * (64 and 128), and q rotated as a q-only row (n_head_kv 0); LFM3's full layers turn 64 of
         * 128 channels on the proportional ladder. */
        { "rmsnorm_rows", { PI("M", 8 * 32), PI("n", 64), PF("eps", 1e-5), PS("dtype", "bf16") } },
        { "rmsnorm_rows", { PI("M", 8 * 16), PI("n", 128), PF("eps", 1e-5), PS("dtype", "bf16") } },
        { "rope_rows", { PI("M", 8), PI("head_dim", 64), PI("n_head", 32), PI("n_head_kv", 0),
                         PF("theta", 1000000.0), PF("scale", 1.0), PS("mode", "neox") } },
        { "rope_rows", { PI("M", 8), PI("head_dim", 128), PI("n_head", 16), PI("n_head_kv", 0),
                         PF("theta", 1000000.0), PF("scale", 1.0), PS("mode", "neox"),
                         PI("rotary_dim", 64), PS("ladder", "head") } },
        { "kv_store", { PI("M", 8), PI("head_dim", 128), PI("n_head_kv", 8), PI("block_size", 32),
                        PS("kv_dtype", "bf16") } },
        { "kv_store", { PI("M", 8), PI("head_dim", 128), PI("n_head_kv", 8), PI("block_size", 32),
                        PS("kv_dtype", "i8") } },
        { "embed_lookup", { PI("M", 8), PI("n_embd", 4096), PI("n_vocab", 128256),
                            PS("dtype", "bf16") } },
        { "gather_rows", { PI("M", 8), PI("n", 4096), PS("dtype", "bf16") } },
        { "scatter_rows", { PI("M", 8), PI("n", 4096), PS("dtype", "bf16") } },
        { "quant_act_fp8", { PI("M", 8), PI("n", 4096), PI("group", 128), PS("dtype", "bf16") } },
        { "quant_act_i8", { PI("M", 8), PI("n", 4096), PI("group", 128), PS("dtype", "bf16") } },
        { "quant_act_i8g", { PI("M", 8), PI("n", 4096), PI("group", 128), PS("dtype", "bf16") } },
        { "had_quant_act_i8", { PI("M", 8), PI("n", 1024), PI("group", 128), PS("dtype", "bf16") } },
        { "gelu_mul_quant_i8", { PI("M", 8), PI("n", 1024), PS("dtype", "bf16") } },
        { "qsa_tail_store", { PI("M", 16), PI("n", 128), PI("ratio", 4), PI("ring", 8),
                              PI("seqs", 2), PS("dtype", "bf16") } },
        { "gated_had_quant_i8", { PI("M", 8), PI("n", 128), PI("group", 128), PS("dtype", "bf16") } },
        { "had_quant_act_fp8", { PI("M", 8), PI("n", 128), PI("group", 128), PS("dtype", "bf16") } },
        { "gated_had_quant_fp8", { PI("M", 8), PI("n", 128), PI("group", 128), PS("dtype", "bf16") } },
        { "quant_cols_fp8", { PI("M", 32), PI("n", 128), PS("dtype", "bf16") } },
        { "had_quant_act_i8g", { PI("M", 8), PI("n", 128), PI("group", 128), PS("dtype", "bf16") } },
        { "had_quant_act_i8g", { PI("M", 8), PI("n", 7680), PI("group", 128), PS("dtype", "bf16") } },
        { "had_quant_act_i8g", { PI("M", 8), PI("n", 6144), PI("group", 256), PS("dtype", "bf16") } },
        { "gated_had_quant_i8g", { PI("M", 8), PI("n", 128), PI("group", 128), PS("dtype", "bf16") } },
        { "gated_had_quant_i8g", { PI("M", 8), PI("n", 512), PI("group", 256), PS("dtype", "bf16") } },
        { "rmsnorm_quant_i8", { PI("M", 8), PI("n", 128), PF("eps", 1e-6), PS("dtype", "bf16") } },
        { "gate_had_quant_i8g", { PI("M", 8), PI("n", 256), PI("group", 128), PS("dtype", "bf16") } },
        { "gate_had_quant_i8g", { PI("M", 8), PI("n", 512), PI("group", 256), PS("dtype", "bf16") } },
        { "rmsnorm_had_quant_i8g", { PI("M", 8), PI("n", 5120), PF("eps", 1e-6), PI("group", 128),
                                     PS("dtype", "bf16") } },
        { "rmsnorm_had_quant_i8g", { PI("M", 8), PI("n", 5120), PF("eps", 1e-6), PI("group", 256),
                                     PS("dtype", "bf16") } },
        { "norm_add_norm_route_i8g", { PI("M", 8), PI("n", 2816), PF("eps", 1e-6), PS("dtype", "bf16"),
                                      PF("mult", 0.0188445), PI("group", 128) } },
        { "join_add_scale", { PI("M", 8), PI("n", 2816), PF("eps", 1e-6), PS("dtype", "bf16") } },
        { "gated_quant_fp8", { PI("M", 8), PI("n", 11008), PI("group", 128), PS("dtype", "bf16"),
                               PS("act", "silu") } },
        { "dequant", { PI("M", 11008), PI("n", 4096), PI("group", 128),
                       PS("dtype", "fp8_e4m3") } },
        { "rmsnorm_quant_fp8", { PI("M", 1792), PI("n", 5120), PF("eps", 1e-5), PI("group", 128),
                                 PS("dtype", "bf16") } },
        { "gemm_nt", { PI("M", 8), PI("N", 11008), PI("K", 4096), PS("dtype", "bf16") } },
        { "gemm_nt", { PI("M", 64), PI("N", 1), PI("K", 2048), PS("dtype", "bf16") } },
        { "gemm_nt", { PI("M", 130), PI("N", 4), PI("K", 2048), PS("dtype", "bf16") } },
        { "gemm_nt", { PI("M", 8), PI("N", 11008), PI("K", 4096), PS("dtype", "f16") } },
        { "gemm_nt_bias", { PI("M", 8), PI("N", 11008), PI("K", 4096), PS("dtype", "bf16"),
                            PS("act", "gelu") } },
        { "gemm_nt_q", { PI("M", 8), PI("N", 11008), PI("K", 4096), PI("group", 128),
                         PS("dtype", "fp8a16"), PI("pb1", 128), PI("pb2", 128) } },
        /* The rest are MiniCPM5-2B's bands: vocab 130560, MLP 6144 wide, head 128 with 16 heads
         * over 2 KV heads at 16-token blocks. */
        { "silu_mul", { PI("M", 1792), PI("n", 6144), PS("dtype", "bf16") } },
        { "gelu_mul", { PI("M", 8), PI("n", 8192), PS("dtype", "bf16") } },
        { "logit_softcap", { PI("M", 4), PI("n", 262144), PF("cap", 30.0), PS("dtype", "f32") } },
        { "logit_softcap", { PI("M", 4), PI("n", 262144), PF("cap", 30.0), PS("dtype", "bf16") } },
        { "attn_paged", { PI("q_len", 2048), PI("head_dim", 128), PI("gqa", 8), PI("block_size", 16),
                          PI("causal", 1), PI("window", 0), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "bf16"), PI("n_head", 16), PI("max_ctx", 4096),
                          PI("max_seqs", 256) } },
        /* The 27B's band: head_dim 256, six queries per KV head over a bf16 cache. */
        { "attn_paged", { PI("q_len", 8), PI("head_dim", 256), PI("gqa", 6), PI("block_size", 16),
                          PI("causal", 1), PI("window", 0), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "bf16"), PI("n_head", 12), PI("ctx", 4096),
                          PI("max_ctx", 4096), PI("max_seqs", 4) } },
        { "attn_paged", { PI("q_len", 2048), PI("head_dim", 256), PI("gqa", 6), PI("block_size", 16),
                          PI("causal", 1), PI("window", 0), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "bf16"), PI("n_head", 12), PI("ctx", 4096),
                          PI("max_ctx", 4096), PI("max_seqs", 4) } },
        /* The same band over a tree verify: the dense-q attn_paged_tree rows (nine operands,
         * spec_parent last). */
        { "attn_paged_tree", { PI("q_len", 10), PI("head_dim", 256), PI("gqa", 6),
                               PI("block_size", 16), PI("causal", 1), PI("window", 0),
                               PS("q_dtype", "bf16"), PS("kv_dtype", "i8"), PI("n_head", 12),
                               PI("ctx", 4096), PI("max_ctx", 4096), PI("max_seqs", 4) } },
        /* 35B-A3B and Ornith: head_dim 256, eight queries per KV head over a bf16 cache. */
        { "attn_paged", { PI("q_len", 8), PI("head_dim", 256), PI("gqa", 8), PI("block_size", 16),
                          PI("causal", 1), PI("window", 0), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "bf16"), PI("n_head", 16), PI("ctx", 4096),
                          PI("max_ctx", 4096), PI("max_seqs", 4) } },
        { "attn_paged", { PI("q_len", 2048), PI("head_dim", 256), PI("gqa", 8), PI("block_size", 16),
                          PI("causal", 1), PI("window", 0), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "bf16"), PI("n_head", 16), PI("ctx", 4096),
                          PI("max_ctx", 4096), PI("max_seqs", 4) } },
        { "attn_paged", { PI("q_len", 7), PI("head_dim", 128), PI("gqa", 8), PI("block_size", 16),
                          PI("causal", 0), PI("window", 0), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "fp8_e4m3"), PI("n_head", 16), PI("max_ctx", 4096),
                          PI("max_seqs", 256) } },
        /* A context deeper than the query chunk, so the walk covers keys before the chunk; then a
         * window that starts mid-block over an fp8 cache, which exercises tile sharing. */
        { "attn_paged", { PI("q_len", 7), PI("head_dim", 128), PI("gqa", 8), PI("block_size", 16),
                          PI("causal", 0), PI("window", 0), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "bf16"), PI("n_head", 16), PI("ctx", 4096),
                          PI("max_ctx", 4096) } },
        { "attn_paged", { PI("q_len", 7), PI("head_dim", 128), PI("gqa", 8), PI("block_size", 16),
                          PI("causal", 1), PI("window", 37), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "fp8_e4m3"), PI("n_head", 16), PI("ctx", 512),
                          PI("max_ctx", 4096) } },
        /* A 27B model's sliding-window band as the fixture draws it: the descales are absent, so an
         * fp8 cache has no scale plane and the reference reads 1.0. */
        { "attn_paged", { PI("q_len", 1), PI("head_dim", 128), PI("gqa", 4), PI("block_size", 16),
                          PI("causal", 0), PI("window", 2048), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "fp8_e4m3"), PI("n_head", 32), PI("max_seqs", 8),
                          PI("max_ctx", 262144) } },
        /* The same band over the bf16 cache (the default cache): libhalo's windowed decode. */
        { "attn_paged", { PI("q_len", 5), PI("head_dim", 128), PI("gqa", 4), PI("block_size", 16),
                          PI("causal", 0), PI("window", 2048), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "bf16"), PI("n_head", 32), PI("max_seqs", 8),
                          PI("max_ctx", 262144) } },
        /* And over the int8 cache (kv_cache_dtype i8): the same band, row attn_decode_h128_gqa4_i8. */
        { "attn_paged", { PI("q_len", 5), PI("head_dim", 128), PI("gqa", 4), PI("block_size", 16),
                          PI("causal", 0), PI("window", 2048), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "i8"), PI("n_head", 32), PI("max_seqs", 8),
                          PI("max_ctx", 262144) } },
        { "attn_paged", { PI("q_len", 4), PI("head_dim", 128), PI("gqa", 8), PI("block_size", 16),
                  PI("causal", 1), PI("window", 2048), PS("q_dtype", "bf16"),
                  PS("kv_dtype", "i8"), PI("n_head", 16), PI("max_seqs", 1),
                  PI("max_ctx", 132096) } },
        /* The DFlash2 drafter's band: head_dim 128, gqa 8, window 2048 over the int8 cache
         * (rows attn_prefill_h128_gqa8w_i8 / attn_decode_h128_gqa8w_i8). */
        { "attn_paged", { PI("q_len", 8), PI("head_dim", 128), PI("gqa", 8), PI("block_size", 16),
                          PI("causal", 1), PI("window", 2048), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "i8"), PI("n_head", 16), PI("ctx", 4096),
                          PI("max_ctx", 4096), PI("max_seqs", 4) } },
        /* The h128 i8 lattice's other ratios: gqa 1 (Unlimited-OCR's MHA decoder, window 0) and
         * gqa 2 windowed (Qwen3-ASR's decoder family); the gqa 4 windowed band is the geometry
         * above the int8 one. */
        { "attn_paged", { PI("q_len", 1), PI("head_dim", 128), PI("gqa", 1), PI("block_size", 16),
                          PI("causal", 1), PI("window", 0), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "i8"), PI("n_head", 10), PI("max_seqs", 4),
                          PI("max_ctx", 4096) } },
        { "attn_paged", { PI("q_len", 5), PI("head_dim", 128), PI("gqa", 2), PI("block_size", 16),
                          PI("causal", 0), PI("window", 2048), PS("q_dtype", "bf16"),
                          PS("kv_dtype", "i8"), PI("n_head", 16), PI("max_seqs", 8),
                          PI("max_ctx", 262144) } },
        { "row_topk", { PI("M", 1792), PI("N", 130560), PI("R", 16), PS("dtype", "bf16") } },
        { "sample_argmax", { PI("M", 2048), PI("n_vocab", 130560) } },
        { "sample_temp", { PI("M", 2048), PI("n_vocab", 130560) } },
        { "sample_topk", { PI("M", 2048), PI("n_vocab", 130560) } },
        { "sample_topp", { PI("M", 2048), PI("n_cand", 1024) } },
        { "sample_minp", { PI("M", 2048), PI("n_cand", 1024) } },
        { "sample_typical", { PI("M", 2048), PI("n_cand", 1024) } },
        { "sample_xtc", { PI("M", 2048), PI("n_cand", 1024) } },
        { "sample_pick", { PI("M", 2048), PI("n_cand", 1024) } },
        { "sample_penalties", { PI("M", 2048), PI("n_vocab", 130560) } },
        { "sample_dry", { PI("M", 2048), PI("n_vocab", 130560) } },
        { "sample_mask", { PI("M", 2048), PI("n_vocab", 130560) } },
        { "sample_logprobs", { PI("M", 2048), PI("n_vocab", 130560), PI("k", 21) } },
        { "dflash_conv", { PI("T", 64), PI("hidden_size", 5120), PI("taps", 2),
                           PI("group_size", 16), PI("NG", 320), PI("block_size", 8),
                           PS("dtype", "bf16") } },
        /* The same band's full-vocabulary branch: one row per (sequence, step) of the draft head's
         * whole vocabulary, and its f32 base-logit twin. */
        { "dflash_markov_greedy", { PI("M", 256), PI("steps", 7), PI("rank", 256),
                                    PI("n_vocab", 130560), PI("anchor_stride", 7),
                                    PS("dtype", "bf16") } },
        { "dflash_markov_greedy_f32", { PI("M", 256), PI("steps", 7), PI("rank", 256),
                                        PI("n_vocab", 130560), PI("anchor_stride", 7),
                                        PS("dtype", "bf16") } },
        /* The tree over the same lattice: 7 nodes taken from 7 steps of 16 candidates. */
        { "dflash_tree", { PI("M", 256), PI("steps", 7), PI("top_k", 16), PI("rank", 256),
                           PI("n_vocab", 130560), PI("anchor_stride", 7), PI("nodes", 7),
                           PF("temp", 1.0), PS("dtype", "bf16") } },
    };
#undef PI
#undef PF
#undef PS

    /* Shape hooks for ops with no row in the table, found by symbol name in the plugin, so their
     * descriptions are checked even without a kernel. */
    static const struct { const char* op; const char* sym; } kHooks[] = {
        { "silu_mul", "r3d_shape_silu_mul" },           { "attn_paged", "r3d_shape_attn_paged" },
        { "row_topk", "r3d_shape_row_topk" },           { "sample_argmax", "r3d_shape_sample_argmax" },
        { "sample_temp", "r3d_shape_sample_temp" },     { "sample_topk", "r3d_shape_sample_topk" },
        { "sample_topp", "r3d_shape_sample_topp" },     { "sample_minp", "r3d_shape_sample_minp" },
        { "sample_typical", "r3d_shape_sample_typical" },
        { "sample_xtc", "r3d_shape_sample_xtc" },       { "sample_pick", "r3d_shape_sample_pick" },
        { "sample_penalties", "r3d_shape_sample_penalties" },
        { "sample_dry", "r3d_shape_sample_dry" },
        { "sample_mask", "r3d_shape_sample_mask" },     { "sample_logprobs", "r3d_shape_sample_logprobs" },
    };

    for (const Geom& gm : g) {
        const RadOpSchema* s = find_schema(gm.op);
        if (!s) { fail("the geometry for '%s' has no schema", gm.op); continue; }
        const RadKernelInfo* row = nullptr;
        RadShapeFn hook = nullptr;
        for (int i = 0; i < rows() && !row; ++i) {
            const RadKernelInfo* k = row_at(i);
            if (k && k->op && !std::strcmp(k->op, gm.op) && k->opd_shape) row = k;
        }
        if (row) hook = row->opd_shape;
        for (size_t q = 0; q < NELEM(kHooks) && !hook; ++q)
            if (!std::strcmp(kHooks[q].op, gm.op))
                hook = (int (*)(const RadParam*, int, int, RadOpdDesc*))dlsym(g_h, kHooks[q].sym);
        if (!hook) { skip("no operand description for '%s' -- no row and no hook", gm.op);
                     continue; }
        if (!row) std::printf("  --   '%s': operand description from the shape hook (no row)\n", gm.op);

        bool bad = false;
        for (int o = 0; o < s->n_operands && !bad; ++o) {
            RadOpdDesc d{};
            const int st = hook(gm.p.data(), (int)gm.p.size(), o, &d);
            if (st == RAD_E_UNSUPPORTED) { skip("'%s': the description declines this geometry",
                                                gm.op); bad = true; break; }
            if (st != RAD_OK) { fail("'%s' operand %d: the description returns %d", gm.op, o, st);
                                bad = true; break; }
            if (d.flags & RAD_OPD_F_ABSENT) {
                if (!s->operands[o].optional)
                    { fail("'%s' operand %d is required and described absent", gm.op, o); bad = true; }
                continue;
            }
            if (d.rank == 0 || d.rank > RAD_MAX_RANK)
                { fail("'%s' operand %d has rank %u", gm.op, o, d.rank); bad = true; break; }
            for (uint32_t r = 0; r < d.rank && !bad; ++r)
                if (d.shape[r] <= 0)
                    { fail("'%s' operand %d extent %u is %lld", gm.op, o, r,
                           (long long)d.shape[r]); bad = true; }
            if (rad_dtype_bits(d.dtype) <= 0)
                { fail("'%s' operand %d has an unparseable dtype", gm.op, o); bad = true; }
        }
        if (!bad) ok("'%s' described over %d operands", gm.op, s->n_operands);
    }
}

/* Two floats are the same when their bits are: `a == b` is false for two NaNs, and a codec that
 * quiets a NaN the way the ABI's does agrees. */
static bool same_float(float a, float b) {
    return bits_of(a) == bits_of(b);
}

/* ================================================================== the codecs
 *
 * Against the ABI's host implementations, bit for bit: the widenings are exact (seven mantissa bits
 * into ten; four exponent and three mantissa bits into five and ten) and the encoders mirror
 * `rad_plugin.h`.
 */
static void check_codecs() {
    std::printf("== codecs\n");

    /* bf16: every one of the 65536 patterns, both directions. */
    int bad = 0;
    for (uint32_t u = 0; u < 0x10000 && !bad; ++u) {
        const uint16_t b = (uint16_t)u;
        if (!same_float(bf16_to_f32(b), rad_bf16_to_f32(b))) { ++bad; break; }
        /* Encoder against encoder: both quiet a NaN's payload, so a round trip to the original
         * pattern is not the claim. */
        if (f32_to_bf16(bf16_to_f32(b)) != rad_f32_to_bf16(rad_bf16_to_f32(b))) { ++bad; break; }
    }
    if (bad) fail("bf16: the codecs disagree with rad_plugin.h");
    else ok("bf16: 65536 patterns, decode and encode, match rad_plugin.h bit for bit");

    /* f16: the same, subnormals included (a naive shift-and-round loses them). */
    bad = 0;
    for (uint32_t u = 0; u < 0x10000 && !bad; ++u) {
        const uint16_t h = (uint16_t)u;
        const float f = f16_to_f32(h);
        if (!same_float(f, rad_f16_to_f32(h))) { ++bad; break; }
        if (f32_to_f16(f) != rad_f32_to_f16(rad_f16_to_f32(h))) { ++bad; break; }
    }
    if (bad) fail("f16: the codecs disagree with rad_plugin.h");
    else ok("f16: 65536 patterns, both directions, match rad_plugin.h (subnormals included)");

    /* A bf16 pair widened to an f16 pair in one register, which the dot2 path relies on. Exact over
     * f16's normal range [2^-14, 65504] (r3d_codecs.h), which is what is swept. Outside it the
     * widening saturates above 65504 and truncates toward zero below 2^-14, where f16's subnormal
     * grid is coarser than bf16's; those patterns are counted in the message. */
    bad = 0;
    int inside = 0, outside = 0;
    for (uint32_t u = 0; u < 0x10000 && !bad; ++u) {
        const uint16_t b = (uint16_t)u;
        const float v = bf16_to_f32(b);
        const float av = v < 0.0f ? -v : v;
        if (!(av >= 6.103515625e-05f && av <= 65504.0f)) { ++outside; continue; }  /* f16 normals */
        ++inside;
        const uint32_t w = ((uint32_t)(uint16_t)(b ^ 0x8000u) << 16) | b;
        const uint32_t p = bf16x2_to_f16x2(w);
        if (!same_float(f16_to_f32((uint16_t)(p & 0xFFFFu)), v) ||
            !same_float(f16_to_f32((uint16_t)(p >> 16)), -v)) { ++bad; break; }
    }
    if (bad) fail("bf16x2 -> f16x2 is not exact over f16's normal range");
    else ok("bf16 -> f16 exact over the %d patterns in f16's normal range (the other %d saturate "
            "or truncate as the format says they must)", inside, outside);

    /* E4M3, both directions, over every code, and the exact widening to f16 (448 is well inside
     * f16's range). */
    bad = 0;
    for (uint32_t c = 0; c < 256 && !bad; ++c) {
        if (!same_float(e4m3_to_f32((uint8_t)c), rad_fp8e4m3_to_f32((uint8_t)c))) { ++bad; break; }
        if ((c & 0x7Fu) == 0x7Fu) continue;                       /* the code's one NaN */
        if (f32_to_e4m3(e4m3_to_f32((uint8_t)c)) != (uint8_t)c) { ++bad; break; }
        const uint32_t p = e4m3x2_to_f16x2((c << 8) | c);
        const float want = e4m3_to_f32((uint8_t)c);
        if (!same_float(f16_to_f32((uint16_t)(p & 0xFFFFu)), want) ||
            !same_float(f16_to_f32((uint16_t)(p >> 16)), want)) { ++bad; break; }
    }
    if (bad) fail("e4m3: the codecs disagree with rad_plugin.h, or the widening is not exact");
    else ok("e4m3: 256 codes both ways, and the f16 widening exact, match rad_plugin.h");

    /* The encoder over the cases that break a naive one: saturation at 448, subnormals below 2^-6,
     * the sign of zero, NaN, and typical scale values. */
    bad = 0;
    const float sweep[] = { 0.0f, -0.0f, 1.0f / 512, 1.0f / 1024, 1.0f / 6, 0.33f, 1.0f, 1.7f,
                            2.0f, 3.0f, 447.0f, 448.0f, 449.0f, 1024.0f, 1e30f, -1e30f,
                            1.0f / 0.0f, -1.0f / 0.0f, 0.0f / 0.0f, 1.0f / 448, 5.0f / 448,
                            448.0f * 1.0000001f, 447.99f, -0.0f - 0.0f };
    int sbad = 0;
    for (float v : sweep)
        if (f32_to_e4m3(v) != rad_f32_to_fp8e4m3(v)) ++sbad;
    if (sbad) fail("e4m3: %d of %d sweep values disagree with rad_plugin.h", sbad,
                   (int)(sizeof(sweep) / sizeof(sweep[0])));
    else ok("e4m3 encoder: saturating, subnormal, signed-zero and NaN cases match rad_plugin.h");
    (void)bad;

    /* int8: round to nearest, ties to even, saturating, over every tie and past the band. */
    bad = 0;
    for (int i = -600; i <= 600 && !bad; ++i)
        for (int f = 0; f < 4; ++f) {
            const float v = (float)i + 0.25f * (float)f;
            if (f32_to_i8_rtne(v) != (int8_t)rad_round_even_sat(v, -128.0, 127.0)) { ++bad; break; }
        }
    if (bad) fail("int8: the encoder disagrees with rad_round_even_sat");
    else ok("int8 encoder: 4804 values, every tie in the band, match rad_round_even_sat");

    /* dot2's operand order only: the device instruction folds the products with guard bits, so
     * this checks that pairs are read low-then-high; accumulation order is rad-kbench's to check. */
    float acc = 0.0f;
    const uint32_t a = f16x2_pack(1.5f, -2.5f), b = f16x2_pack(4.0f, 4.0f);
    acc = dot2_f16x2(a, b, acc);
    if (acc != 1.5f * 4.0f + -2.5f * 4.0f) fail("dot2: the pair is not read low-then-high");
    else ok("dot2: the pair is read low-then-high, into the accumulator it is handed");

    /* The epilogue's bf16 store: two values, one dword, round to nearest even, the high value in
     * the high half. A `v_perm` picking the wrong bytes shows here; in a kernel's output a swapped
     * pair looks plausible. */
    bad = 0;
    for (int i = -500; i < 500 && !bad; ++i) {
        const float lo = (float)i * 0.001f, hi = (float)i * -0.002f;
        const uint32_t w = bf16x2_rne(lo, hi);
        if (!same_float(bf16w_lo(w), rad_bf16_to_f32(rad_f32_to_bf16(lo))) ||
            !same_float(bf16w_hi(w), rad_bf16_to_f32(rad_f32_to_bf16(hi)))) { ++bad; break; }
    }
    if (bad) fail("bf16x2_rne: the pair is not (low, high) as rad_f32_to_bf16 rounds it");
    else ok("bf16x2_rne: a pair packs as rad_f32_to_bf16 rounds it, low half low");
}

/* ================================================================== a row, run
 *
 * Buffers from the row's own `opd_shape`, filled per the fill code the description carries, the
 * launch called, the outputs read back and checked to be finite.
 */
enum { MAX_OPD = 24 };

struct Case {
    RadTensor t[MAX_OPD];
    RadParam p[32];
    std::vector<void*> dev;
    std::vector<void*> host;       /* pinned operands, read by both host and kernel */
    std::vector<std::string> words;   /* the strings out.sval points into; reserved in make_params */
    int n_p = 0;
};

/* ================================================================== the lane helpers, on the card
 *
 * Every wave-sum in the library is five butterfly rounds over lane shuffles, and an error there is
 * invisible to a codec sweep: `d += (double)f((unsigned long long)d)` moves a value where a bit
 * pattern is wanted, and a wave of fractions sums to an integer. The device runs the butterflies
 * through `r3d_lanes_check` (r3d_sample_pre_f32.hip) and every lane of every wave is compared with
 * a host emulation of the same five rounds in the same order.
 */
static void check_lanes() {
    std::printf("== lane helpers\n");
    auto run = (int (*)(long, long))dlsym(g_h, "r3d_lanes_check");
    if (!run) { skip("r3d_lanes_check is not in this plugin"); return; }
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the lane helpers are not checked");
    return;
#else
    enum { NF = 4, NT = 256, NW = 32 };
    auto seed = [](int l) {
        return l == 6 ? 0.08945 : l == 9 ? 1.0 : l == 19 ? 0.5971 : l == 25 ? 0.9768 : 0.0;
    };
    /* The butterfly the kernel runs, emulated: five rounds, lane l meeting lane l^N. */
    double wd[NW];
    float wf[NW];
    for (int l = 0; l < NW; ++l) { wd[l] = seed(l); wf[l] = (float)seed(l); }
    for (int N = NW / 2; N >= 1; N >>= 1) {
        double t[NW];
        float u[NW];
        for (int l = 0; l < NW; ++l) { t[l] = wd[l ^ N]; u[l] = wf[l ^ N]; }
        for (int l = 0; l < NW; ++l) { wd[l] += t[l]; wf[l] += u[l]; }
    }
    static const char* names[NF] = {
        "f32 butterfly, the shape every wave_sum is",
        "f64 halves (r3d_xor_lane_u64), lane-derived",
        "f64 halves (r3d_xor_lane_u64), loaded from LDS",
        "f64 one 64-bit __shfl_xor_sync, loaded from LDS",
    };
    const size_t bytes = (size_t)NF * NT * sizeof(double);
    StDevBuf d;
    if (!d.alloc(bytes)) { skip("no device for the lane helpers"); return; }
    if (run((long)(uintptr_t)d.p, 0) != 0) {
        fail("r3d_lanes_check refused to launch");
        return;
    }
    if (hipDeviceSynchronize() != hipSuccess) {
        fail("the lane helper kernel faulted");
        return;
    }
    std::vector<double> out((size_t)NF * NT, 0.0);
    if (hipMemcpy(out.data(), d.p, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
        fail("reading the lane helper's plane back failed");
        return;
    }
    for (int f = 0; f < NF; ++f) {
        int bad = 0, first = -1;
        for (int i = 0; i < NT; ++i) {
            const double w = (f == 0) ? (double)wf[i % NW] : wd[i % NW];
            uint64_t a, b;
            std::memcpy(&a, &out[(size_t)f * NT + i], 8);
            std::memcpy(&b, &w, 8);
            if (a != b) { ++bad; if (first < 0) first = i; }
        }
        if (!bad) {
            ok("%s: %d lanes over %d waves, every one exact (wave sums to %.6f)", names[f], NT,
               NT / NW, wd[0]);
            continue;
        }
        const double w = (f == 0) ? (double)wf[first % NW] : wd[first % NW];
        fail("%s: %d of %d lanes disagree; first is lane %d of wave %d: %.17g, want %.17g",
             names[f], bad, NT, first % NW, first / NW, out[(size_t)f * NT + first], w);
    }
#endif
}

static size_t dt_bytes(uint32_t dt) {
    const int bits = rad_dtype_bits(dt);
    return bits > 0 ? (size_t)((bits + 7) / 8) : 1;
}

static uint32_t xorshift(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

/* Fill a host plane per its description. "Normals" are a sum of four uniforms: any non-special
 * value exercises the arithmetic, and special cases are rad-kbench's. */
static void fill_plane(const RadOpdDesc& d, uint8_t* p, size_t nel, uint32_t seed) {
    uint32_t s = seed ? seed : 1u;
    const size_t nbyte = d.dtype == RAD_U2 ? nel / 4
                       : (d.dtype == RAD_U4 || d.dtype == RAD_I4 || d.dtype == RAD_FP4E2M1) ? nel / 2
                       : nel * dt_bytes(d.dtype);
    std::memset(p, 0, nbyte);
    if (d.fill == RAD_FILL_INDEX) {
        const long long mx = d.idx_const >= 0 ? d.idx_const
                           : (d.idx_max > 0 ? d.idx_max : (long long)nel);
        for (size_t i = 0; i < nel; ++i) {
            const long long v = d.idx_const >= 0
                                    ? d.idx_const
                                    : (long long)(xorshift(s) % (uint32_t)(mx > 0 ? mx : 1));
            if (dt_bytes(d.dtype) >= 8) *(int64_t*)(p + i * dt_bytes(d.dtype)) = v;
            else if (dt_bytes(d.dtype) == 4) *(int32_t*)(p + i * 4) = (int32_t)v;
            else p[i] = (uint8_t)v;
        }
        return;
    }
    if (d.dtype == RAD_I4) {
        /* Two signed codes a byte, low nibble first, drawn in -7..7 and stored as the low four bits
         * of two's complement. */
        for (size_t j = 0; j < nel / 2; ++j) {
            double v0 = ((double)xorshift(s) / 4294967296.0) * 2.0 - 1.0;
            double v1 = ((double)xorshift(s) / 4294967296.0) * 2.0 - 1.0;
            const int c0 = (int)(v0 * 7.0);
            const int c1 = (int)(v1 * 7.0);
            p[j] = (uint8_t)(((uint32_t)c0 & 0xFu) | (((uint32_t)c1 & 0xFu) << 4));
        }
        return;
    }
    if (d.dtype == RAD_FP4E2M1) {
        /* Two e2m1 codes a byte over all 16 values, exercising the unpack's magnitude and sign
         * paths. */
        for (size_t j = 0; j < nel / 2; ++j) {
            const uint8_t lo = (uint8_t)(xorshift(s) & 0xFu);
            const uint8_t hi = (uint8_t)(xorshift(s) & 0xFu);
            p[j] = (uint8_t)(lo | (hi << 4));
        }
        return;
    }
    for (size_t i = 0; i < nel; ++i) {
        double v = 0.0;
        for (int k = 0; k < 4; ++k) v += (double)xorshift(s) / 4294967296.0;
        v = v / 4.0 * 2.0 - 1.0;                       /* [-1, 1) */
        if (d.fill == RAD_FILL_SIGMOID) v = 0.05 + 0.9 * (v * 0.5 + 0.5);
        switch (d.dtype) {
            case RAD_F32:    *(float*)(p + i * 4) = (float)v; break;
            case RAD_BF16:   *(uint16_t*)(p + i * 2) = f32_to_bf16((float)v); break;
            case RAD_F16:    *(uint16_t*)(p + i * 2) = f32_to_f16((float)v); break;
            case RAD_F8E4M3: p[i] = f32_to_e4m3((float)v); break;
            case RAD_I8:     *(int8_t*)(p + i) = (int8_t)(v * 100.0); break;
            case RAD_U8:     p[i] = (uint8_t)(v * 100.0 + 128.0); break;
            case RAD_I32:
            case RAD_U32:    *(int32_t*)(p + i * 4) = (int32_t)(v * 1000.0); break;
            case RAD_I64:    *(int64_t*)(p + i * 8) = (int64_t)(v * 1000.0); break;
            default: break;
        }
    }
}

/* The geometry a row runs at: the row's constraint values where it has them, real model widths
 * elsewhere, so the constraint table itself is what is tested. */
static void make_params(Case& c, const RadKernelInfo* k, const RadOpSchema* s) {
    c.words.reserve(32);   /* more parameters than any op declares, so no string ever moves */
    for (int q = 0; q < s->n_params && c.n_p < 32; ++q) {
        const RadParamSpec& sp = s->params[q];
        /* Only required and constrained parameters, as the engine passes them: an optional
         * parameter the graph did not set is absent, and the kernel uses libref's `p_*` default.
         * Filling every optional slot would test geometries no graph produces (for rope, the
         * `sections` string would switch to a mode the row's constraints exclude). */
        bool constrained = false;
        for (int ci = 0; ci < k->n_constraints && !constrained; ++ci)
            if (k->constraints[ci].key && sp.key && !std::strcmp(k->constraints[ci].key, sp.key))
                constrained = true;
        if (!sp.required && !constrained) continue;
        RadParam out{};
        out.key = sp.key;
        out.kind = sp.type;
        out.ival = 8;
        out.dval = 1.0;
        out.sval = "bf16";
        if (sp.key && !std::strcmp(sp.key, "eps")) out.dval = 1e-5;
        if (sp.key && !std::strcmp(sp.key, "theta")) out.dval = 500000.0;
        if (sp.key && !std::strcmp(sp.key, "head_dim")) out.ival = 128;
        if (sp.key && !std::strcmp(sp.key, "n_head")) out.ival = 8;
        if (sp.key && !std::strcmp(sp.key, "n_head_kv")) out.ival = 8;
        if (sp.key && !std::strcmp(sp.key, "block_size")) out.ival = 32;
        if (sp.key && !std::strcmp(sp.key, "gqa")) out.ival = 1;
        if (sp.key && !std::strcmp(sp.key, "q_len")) out.ival = 1;
        if (sp.key && !std::strcmp(sp.key, "causal")) out.ival = 1;
        if (sp.key && !std::strcmp(sp.key, "window")) out.ival = -1;
        if (sp.key && !std::strcmp(sp.key, "n")) out.ival = 4096;
        if (sp.key && !std::strcmp(sp.key, "N")) out.ival = 11008;
        if (sp.key && !std::strcmp(sp.key, "K")) out.ival = 4096;
        if (sp.key && !std::strcmp(sp.key, "n_embd")) out.ival = 4096;
        if (sp.key && !std::strcmp(sp.key, "n_vocab")) out.ival = 128256;
        if (sp.key && !std::strcmp(sp.key, "group")) out.ival = 128;
        if (sp.key && !std::strcmp(sp.key, "pb1")) out.ival = 128;
        if (sp.key && !std::strcmp(sp.key, "pb2")) out.ival = 128;
        if (sp.key && !std::strcmp(sp.key, "from")) out.sval = "bf16";
        if (sp.key && !std::strcmp(sp.key, "to")) out.sval = "f32";
        if (sp.key && !std::strcmp(sp.key, "act")) out.sval = "silu";
        /* A constraint's own value wins; a C_IN list takes its first word. */
        for (int ci = 0; ci < k->n_constraints; ++ci) {
            const RadConstraint& x = k->constraints[ci];
            if (!x.key || !sp.key || std::strcmp(x.key, sp.key)) continue;
            if (x.op == RAD_C_EQ && sp.type == RAD_P_STR && x.sval) out.sval = x.sval;
            if ((x.op == RAD_C_EQ || x.op == RAD_C_GE) && sp.type == RAD_P_INT) out.ival = x.ival;
            if (x.op == RAD_C_IN && sp.type == RAD_P_STR && x.sval && x.sval[0]) {
                /* out.sval must outlive the loop, so the words live in c.words, reserved once so
                 * no reallocation moves them. */
                c.words.emplace_back(x.sval);
                std::string& w = c.words.back();
                const size_t sp0 = w.find(' ');
                if (sp0 != std::string::npos) w.resize(sp0);
                out.sval = w.c_str();
            }
        }
        c.p[c.n_p++] = out;
    }
}

/* ------------------------------------------------------------------ a row with no shape hook
 *
 * `gemm_q_shape` declines w2a8: the container stores scale and zero as two planes behind the one
 * `b_scale` operand, and a RadOpdDesc names one dtype and extent set. A byte-count-only hook would
 * fill a container header with random bytes. So the row's `opd_shape` is null and this builds its
 * case by hand at MiniCPM5-2B's band, with the joined plane built by rad_planes_relayout as
 * r3d_gemm_nt_q_w2a8_driver.cpp builds it. */
static int build_w2a8(Case& c, const RadOpSchema* s) {
#define W_PI(k, v) { (k), RAD_P_INT, (long long)(v), 0, nullptr, 0.0 }
#define W_PS(k, v) { (k), RAD_P_STR, 0, 0, (v), 0.0 }
    const long long M = 16, N = 130560, K = 2048, group = 128, G = K / group;
    if (s->n_operands != 7) { fail("w2a8: the schema has %d operands, not 7", s->n_operands); return 1; }
    c.n_p = 0;                     /* the model's band, not the constraint minimums */
    const RadParam pp[] = { W_PI("M", M), W_PI("N", N), W_PI("K", K), W_PI("group", group),
                            W_PS("dtype", "w2a8") };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    RadEncoding e;
    std::memset(&e, 0, sizeof e);
    rad_enc_copy_str(e.scheme, "affine");
    e.n_planes = 3;
    rad_enc_copy_str(e.plane[0].role, "codes");
    e.plane[0].dtype = RAD_U2; e.plane[0].kind = RAD_PLANE_TILED;
    e.plane[0].block[0] = 1; e.plane[0].block[1] = 1;
    rad_enc_copy_str(e.plane[1].role, "scale");
    e.plane[1].dtype = RAD_F16; e.plane[1].kind = RAD_PLANE_TILED;
    e.plane[1].block[0] = 1; e.plane[1].block[1] = group;
    rad_enc_copy_str(e.plane[2].role, "zero");
    e.plane[2].dtype = RAD_U8; e.plane[2].kind = RAD_PLANE_TILED;
    e.plane[2].block[0] = 1; e.plane[2].block[1] = group;
    const int sel[2] = { 1, 2 };

    std::vector<uint16_t> sc((size_t)N * G), ze((size_t)N * G);
    uint32_t st = 0x1234567u;
    for (size_t i = 0; i < sc.size(); ++i) {
        st = st * 1664525u + 1013904223u;
        sc[i] = f32_to_f16(0.001f + 0.002f * (float)((st >> 8) & 0xffffu) / 65536.0f);
        ze[i] = (uint8_t)((st >> 16) & 3u);
    }
    RadTensor ps[2] = {};      /* zero-initialised: rad_planes_plan reads every field */
    const long long pd[2][2] = { { N, G }, { N, G } };
    const uint32_t pdt[2] = { RAD_F16, RAD_U8 };
    void* pdat[2] = { sc.data(), ze.data() };
    for (int i = 0; i < 2; ++i) {
        ps[i].data = pdat[i]; ps[i].dtype = pdt[i]; ps[i].rank = 2;
        ps[i].shape[0] = pd[i][0]; ps[i].shape[1] = pd[i][1];
        ps[i].stride[1] = 1; ps[i].stride[0] = pd[i][1];
    }
    RadPlanesEntry en[RAD_ENC_MAX_PLANES];
    const long long jb = rad_planes_plan(&e, sel, ps, 2, en);
    if (jb <= 0) { fail("w2a8: rad_planes_plan refused the joined scale+zero"); return 1; }
    std::vector<uint8_t> jbytes((size_t)jb, 0);
    if (rad_planes_relayout(&e, sel, ps, 2, jbytes.data(), jb) != RAD_OK) {
        fail("w2a8: rad_planes_relayout refused"); return 1;
    }

    /* Schema order: a, a_scale, b, b_scale (the joined blob), y, a_sum, b_ref (absent: a null
     * tensor). y is pre-filled with a bf16 NaN, since a shim that returns RAD_OK without launching
     * would otherwise leave finite bytes behind. */
    struct Slot { long long rows, cols; uint32_t dt; int nan; } q[7] = {
        { M, K, RAD_I8, 0 }, { M, 1, RAD_F32, 0 }, { N, K, RAD_U2, 0 },
        { jb, 1, RAD_U8, 0 }, { M, N, RAD_BF16, 1 }, { G, 16, RAD_F32, 0 }, { 0, 0, RAD_F32, 0 } };
    for (int o = 0; o < 7; ++o) {
        if (o == 6) { c.t[o] = RadTensor{}; continue; }
        size_t bytes = o == 3 ? (size_t)jb
                     : q[o].dt == RAD_U2 ? (size_t)(q[o].rows * q[o].cols) / 4
                     : (size_t)(q[o].rows * q[o].cols) * dt_bytes(q[o].dt);
        std::vector<uint8_t> h(bytes, 0);
        if (o == 3) std::memcpy(h.data(), jbytes.data(), bytes);   /* the blob, not a random fill */
        else for (size_t i = 0; i < bytes; ++i) {
            st = st * 1664525u + 1013904223u;
            h[i] = (uint8_t)(st >> 13);
        }
        if (o == 1 || o == 5) {                              /* scales and sums: small and positive */
            float* f = (float*)h.data();
            const size_t n = bytes / 4;
            for (size_t i = 0; i < n; ++i) f[i] = 0.001f + 0.01f * (float)((st = st * 1664525u +
                1013904223u) >> 8 & 0xffffu) / 65536.0f;
        }
        if (q[o].nan) {
            uint16_t* b16 = (uint16_t*)h.data();
            for (size_t i = 0; i < bytes / 2; ++i) b16[i] = 0x7fc0u;
        }
        void* d = nullptr;
        if (o == 3) {
            /* The joined operand is pinned host memory, as the engine's mapped tier holds a joined
             * weight: the shim reads its header on the host and the kernel reads the same bytes.
             * Plain malloc is not device-addressable. */
            if (hipHostMalloc(&d, bytes, 0) != hipSuccess) { fail("w2a8: hipHostMalloc(%zu) failed", bytes); return 1; }
            c.dev.push_back(d);
            c.host.push_back(d);
            std::memcpy(d, h.data(), bytes);
        } else {
            if (hipMalloc(&d, bytes) != hipSuccess) { fail("w2a8: hipMalloc(%zu) failed", bytes); return 1; }
            c.dev.push_back(d);
            if (hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
                fail("w2a8: hipMemcpy in failed"); return 1;
            }
        }
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = q[o].dt;
        t.rank = (o == 3) ? 1 : 2;
        t.shape[0] = q[o].rows; t.shape[1] = q[o].cols;
        t.stride[1] = 1; t.stride[0] = q[o].cols;
        if (o == 3) { t.shape[0] = jb; t.shape[1] = 0; t.stride[0] = 1; }
    }
    return 0;
#undef W_PI
#undef W_PS
}

/* ------------------------------------------------------------------ the halo w2a8 row
 *
 * `gemm_nt_q_w2a8_halo` reads libhalo's stored weight form, not the container's: the u2 codes in
 * fragment order as one stream (`b`) and a tile-major (scale, zero) dword stream (`b_scale`), both
 * written by the row's own r3dh_rad_layout_w2a8 / r3dh_rad_relayout_w2a8 hooks. The canonical
 * planes the hooks take are the ones the container holds, so the same codes also feed libref's
 * gemm_nt_q (its w2a8 path) as the oracle in check_w2a8_halo_numerics. */
struct W2a8Halo {
    long long M = 0, N = 0, K = 0, G = 0, mpad = 0;
    std::vector<uint8_t> codes;     /* [N][K/4] u2, canonical order */
    std::vector<uint16_t> scales;   /* [N][G] f16 */
    std::vector<uint8_t> zeros;     /* [N][G] u8 */
    std::vector<int8_t> a;          /* [M][K] */
    std::vector<float> ascale;      /* [M] */
    std::vector<float> asum;        /* [G][mpad], quant_act_i8's group-major row sums */
    std::vector<uint8_t> frag;      /* the stored `b` stream (RadLayout.bytes) */
    std::vector<uint8_t> sz;        /* the stored `b_scale` stream */
    std::vector<uint8_t> joined;    /* `b_scale` as the container joins it (libref reads this) */
};

static int w2a8_halo_build(W2a8Halo& w, long long M, long long N, long long K, uint32_t seed) {
    if (M < 1 || N < 16 || (N % 16) || (K % 128) || K < 128) return RAD_E_SHAPE;
    w.M = M; w.N = N; w.K = K; w.G = K / 128; w.mpad = (M + 15) / 16 * 16;
    uint32_t st = seed;
    auto next = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };

    w.codes.assign((size_t)(N * (K / 4)), 0);
    for (auto& v : w.codes) v = (uint8_t)next();
    w.scales.resize((size_t)(N * w.G));
    for (auto& v : w.scales) v = f32_to_f16(0.001f + 0.002f * (float)(next() & 0xffffu) / 65536.0f);
    w.zeros.resize((size_t)(N * w.G));
    for (auto& v : w.zeros) v = (uint8_t)(next() & 15u);   /* the fragment fold's 0..15 */
    w.a.resize((size_t)(M * K));
    for (auto& v : w.a) v = (int8_t)((int)(next() % 255u) - 127);
    w.ascale.resize((size_t)M);
    for (auto& v : w.ascale) v = 0.001f + 0.01f * (float)(next() & 0xffffu) / 65536.0f;
    w.asum.assign((size_t)(w.G * w.mpad), 0.0f);
    for (long long r = 0; r < M; ++r)
        for (long long g = 0; g < w.G; ++g) {
            int64_t s = 0;
            for (long long k = g * 128; k < (g + 1) * 128; ++k) s += w.a[(size_t)(r * K + k)];
            w.asum[(size_t)(g * w.mpad + r)] = (float)s;
        }

    RadEncoding e = rad_enc_affine(RAD_U2, RAD_F16, 1, 128);
    rad_enc_add_plane(&e, "zero", RAD_U8, 1, 128);
    const RadParam pp[] = { { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                            { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
                            { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
                            { "group", RAD_P_INT, 128, 0, nullptr, 0.0 },
                            { "dtype", RAD_P_STR, 0, 0, "w2a8", 0.0 } };
    RadTensor pc{}, ps{}, pz{};
    pc.data = w.codes.data(); pc.dtype = RAD_U2; pc.rank = 2;
    pc.shape[0] = N; pc.shape[1] = K; pc.stride[0] = K; pc.stride[1] = 1;
    ps.data = w.scales.data(); ps.dtype = RAD_F16; ps.rank = 2;
    ps.shape[0] = N; ps.shape[1] = w.G; ps.stride[0] = w.G; ps.stride[1] = 1;
    pz.data = w.zeros.data(); pz.dtype = RAD_U8; pz.rank = 2;
    pz.shape[0] = N; pz.shape[1] = w.G; pz.stride[0] = w.G; pz.stride[1] = 1;
    const int sel_b[1] = { 0 }, sel_sz[2] = { 1, 2 };
    const RadTensor pb[1] = { pc }, psz[2] = { ps, pz };

    using LayoutFn = int (*)(const RadParam*, int, int, const RadEncoding*, const int*,
                             const RadTensor*, int, RadLayout*);
    using RelayoutFn = int (*)(const RadParam*, int, int, const RadEncoding*, const int*,
                               const RadTensor*, int, void*, int64_t);
    auto lay = (LayoutFn)dlsym(g_h, "halo_rad_layout_w2a8");
    auto rel = (RelayoutFn)dlsym(g_h, "halo_rad_relayout_w2a8");
    if (!lay || !rel) return RAD_E_UNSUPPORTED;
    RadLayout lb{}, ls{};
    int rc = lay(pp, 5, 2, &e, sel_b, pb, 1, &lb);
    if (rc == RAD_OK) rc = lay(pp, 5, 3, &e, sel_sz, psz, 2, &ls);
    if (rc != RAD_OK || lb.bytes <= 0 || ls.bytes <= 0) return rc == RAD_OK ? RAD_E_SHAPE : rc;
    w.frag.assign((size_t)lb.bytes, 0);
    w.sz.assign((size_t)ls.bytes, 0);
    rc = rel(pp, 5, 2, &e, sel_b, pb, 1, w.frag.data(), lb.bytes);
    if (rc == RAD_OK) rc = rel(pp, 5, 3, &e, sel_sz, psz, 2, w.sz.data(), ls.bytes);
    if (rc != RAD_OK) return rc;

    /* The same (scale, zero) pair through the container's join, which is what libref reads. */
    RadPlanesEntry en[RAD_ENC_MAX_PLANES];
    const long long jb = rad_planes_plan(&e, sel_sz, psz, 2, en);
    if (jb <= 0) return RAD_E_SHAPE;
    w.joined.assign((size_t)jb, 0);
    rc = rad_planes_relayout(&e, sel_sz, psz, 2, w.joined.data(), jb);
    return rc == RAD_OK ? 0 : rc;
}

/* run_row's case: a shape the row's constraints take (N a multiple of 16, K of 128, M <= 64), so
 * the device pass proves the shim runs and writes finite bytes; the numerics are the by-value
 * check's. */
static int build_w2a8_halo(Case& c, const RadOpSchema* s) {
    const long long M = 5, N = 48, K = 640;
    if (s->n_operands != 7) { fail("w2a8_halo: the schema has %d operands, not 7", s->n_operands);
                              return 1; }
    W2a8Halo w;
    const int brc = w2a8_halo_build(w, M, N, K, 0x5A17Au);
    if (brc) { fail("w2a8_halo: the weight build returned %d", brc); return 1; }
    c.n_p = 0;
    const RadParam pp[] = { { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                            { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
                            { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
                            { "group", RAD_P_INT, 128, 0, nullptr, 0.0 },
                            { "dtype", RAD_P_STR, 0, 0, "w2a8", 0.0 } };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;
    auto put = [&](const void* src, size_t bytes) -> void* {
        void* d = nullptr;
        if (hipMalloc(&d, bytes ? bytes : 4) != hipSuccess) return nullptr;
        c.dev.push_back(d);
        if (src) (void)hipMemcpy(d, src, bytes, hipMemcpyHostToDevice);
        else (void)hipMemset(d, 0xff, bytes);   /* 0xffff is a bf16 NaN */
        return d;
    };
    void* da  = put(w.a.data(), w.a.size());
    void* das = put(w.ascale.data(), w.ascale.size() * 4);
    void* db  = put(w.frag.data(), w.frag.size());
    void* dbs = put(w.sz.data(), w.sz.size());
    void* dy  = put(nullptr, (size_t)(M * N * 2));
    void* dsm = put(w.asum.data(), w.asum.size() * 4);
    if (!da || !das || !db || !dbs || !dy || !dsm) { fail("w2a8_halo: hipMalloc failed"); return 1; }
    struct Slot { void* d; uint32_t dt; long long r0, r1; } q[7] = {
        { da, RAD_I8, M, K }, { das, RAD_F32, M, 1 }, { db, RAD_U8, (long long)w.frag.size(), 0 },
        { dbs, RAD_U8, (long long)w.sz.size(), 0 }, { dy, RAD_BF16, M, N },
        { dsm, RAD_F32, w.G, w.mpad }, { nullptr, 0, 0, 0 } };
    for (int o = 0; o < 7; ++o) {
        RadTensor& t = c.t[o];
        t = RadTensor{};
        if (!q[o].d) continue;
        t.data = q[o].d; t.dtype = q[o].dt;
        t.rank = q[o].r1 ? 2 : 1;
        t.shape[0] = q[o].r0;
        if (q[o].r1) t.shape[1] = q[o].r1;
        t.stride[0] = q[o].r1 ? q[o].r1 : 1;
        t.stride[1] = 1;
    }
    return 0;
}

static void case_set_params(Case& c, std::initializer_list<RadParam> pp) {
    c.n_p = 0;
    for (const RadParam& q : pp) c.p[c.n_p++] = q;
}

static int case_put_tensor(Case& c, int o, const char* tag, uint32_t dt,
                           std::initializer_list<long long> shape, const void* src,
                           size_t bytes = 0) {
    if (bytes == 0) {
        long long nel = 1;
        for (long long d : shape) nel *= d;
        bytes = (size_t)nel * dt_bytes(dt);
    }
    void* d = nullptr;
    if (hipMalloc(&d, bytes) != hipSuccess) {
        fail("%s: hipMalloc(%zu) failed", tag, bytes);
        return 1;
    }
    c.dev.push_back(d);
    if (src) std::memcpy(d, src, bytes);
    RadTensor& t = c.t[o];
    t = RadTensor{};
    t.data = d;
    t.dtype = dt;
    t.rank = (uint32_t)shape.size();
    int r = 0;
    for (long long dim : shape) t.shape[r++] = dim;
    rad_tensor_pack(&t);
    return 0;
}

/* ------------------------------------------------------------------ the a16 band
 *
 * The 4-bit (w4a16_asym) and 5-bit (w5a16, adding the fifth-bit plane [N/16][K/2] u32) weights
 * against an f16 activation. The codes are read where the container stores them, and the joined
 * (scale, zero[, hi]) planes reach the row via rad_planes_relayout as pinned memory. y is
 * pre-filled with a bf16 NaN so a skipped launch is caught. */
static int build_wxa16(Case& c, const RadOpSchema* s, bool is_w5) {
    const char* tag = is_w5 ? "w5a16" : "w4a16asym";
    const char* dt_str = is_w5 ? "w5a16" : "w4a16_asym";
    const long long M = 16, N = 11008, K = 4096, group = 128, G = K / group;
    if (s->n_operands != 7) {
        fail("%s: the schema has %d operands, not 7", tag, s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", M), st_pi("N", N), st_pi("K", K), st_pi("group", group),
                         st_ps("dtype", dt_str) });

    RadEncoding e;
    std::memset(&e, 0, sizeof e);
    rad_enc_copy_str(e.scheme, "affine");
    e.n_planes = is_w5 ? 4 : 3;
    rad_enc_copy_str(e.plane[0].role, "codes");
    e.plane[0].dtype = RAD_U4; e.plane[0].kind = RAD_PLANE_TILED;
    e.plane[0].block[0] = 1; e.plane[0].block[1] = 1;
    rad_enc_copy_str(e.plane[1].role, "scale");
    e.plane[1].dtype = RAD_F16; e.plane[1].kind = RAD_PLANE_TILED;
    e.plane[1].block[0] = 1; e.plane[1].block[1] = group;
    rad_enc_copy_str(e.plane[2].role, "zero");
    e.plane[2].dtype = RAD_U8; e.plane[2].kind = RAD_PLANE_TILED;
    e.plane[2].block[0] = 1; e.plane[2].block[1] = group;
    if (is_w5) {
        rad_enc_copy_str(e.plane[3].role, "hi");
        e.plane[3].dtype = RAD_U32; e.plane[3].kind = RAD_PLANE_TILED;
        e.plane[3].block[0] = 1; e.plane[3].block[1] = group / 2;
    }
    const int sel_sz[3] = { 1, 2, 3 };
    const int n_join = is_w5 ? 3 : 2;

    std::vector<uint8_t> cd((size_t)N * K / 2);
    std::vector<uint16_t> sc((size_t)N * G);
    std::vector<uint8_t> ze((size_t)N * G);
    std::vector<uint32_t> hi(is_w5 ? (size_t)(N / 16) * (K / 2) : 0);
    uint32_t st = is_w5 ? 0x5A11CE57u : 0x41A15339u;
    const uint32_t zmask = is_w5 ? 0x1Fu : 0xFu;
    for (size_t i = 0; i < cd.size(); ++i) {
        st = st * 1664525u + 1013904223u;
        cd[i] = (uint8_t)((st & 0xF) | ((st >> 12) & 0xF0));
    }
    for (size_t i = 0; i < sc.size(); ++i) {
        st = st * 1664525u + 1013904223u;
        sc[i] = f32_to_f16(0.001f + 0.01f * (float)((st >> 8) & 0xffffu) / 65536.0f);
        ze[i] = (uint8_t)((st >> 16) & zmask);
    }
    for (size_t i = 0; i < hi.size(); ++i) {
        st = st * 1664525u + 1013904223u;
        hi[i] = st;
    }
    RadTensor ps[3] = {};
    const uint32_t pdt[3] = { RAD_F16, RAD_U8, RAD_U32 };
    void* pdat[3] = { sc.data(), ze.data(), hi.data() };
    for (int i = 0; i < n_join; ++i) {
        ps[i].data = pdat[i]; ps[i].dtype = pdt[i]; ps[i].rank = 2;
        ps[i].shape[0] = (i == 2) ? N / 16 : N;
        ps[i].shape[1] = (i == 2) ? K / 2 : G;
        ps[i].stride[1] = 1; ps[i].stride[0] = ps[i].shape[1];
    }
    RadPlanesEntry en[RAD_ENC_MAX_PLANES];
    const long long jb = rad_planes_plan(&e, sel_sz, ps, n_join, en);
    if (jb <= 0) {
        fail("%s: rad_planes_plan refused the joined %s", tag,
             is_w5 ? "scale+zero+hi" : "scale+zero");
        return 1;
    }
    std::vector<uint8_t> jbytes((size_t)jb, 0);
    if (rad_planes_relayout(&e, sel_sz, ps, n_join, jbytes.data(), jb) != RAD_OK) {
        fail("%s: rad_planes_relayout refused", tag);
        return 1;
    }

    /* Schema order: a, a_scale (absent), b (codes), b_scale (joined), y, a_sum, b_ref. */
    struct Slot { long long rows, cols; uint32_t dt; int nan; } q[7] = {
        { M, K, RAD_F16, 0 }, { 0, 0, RAD_F32, 0 }, { N, K, RAD_U4, 0 },
        { jb, 1, RAD_F16, 0 }, { M, N, RAD_BF16, 1 }, { 0, 0, RAD_F32, 0 },
        { 0, 0, RAD_F32, 0 } };
    for (int o = 0; o < 7; ++o) {
        if (!q[o].rows) { c.t[o] = RadTensor{}; continue; }
        size_t bytes = o == 2 ? (size_t)N * K / 2
                     : o == 3 ? (size_t)jb
                     : (size_t)q[o].rows * q[o].cols * dt_bytes(q[o].dt);
        std::vector<uint8_t> h(bytes, 0);
        if (o == 2) std::memcpy(h.data(), cd.data(), bytes);
        else if (o == 3) std::memcpy(h.data(), jbytes.data(), bytes);
        else if (o == 0) {
            uint16_t* hf = (uint16_t*)h.data();
            for (size_t i = 0; i < bytes / 2; ++i) {
                st = st * 1664525u + 1013904223u;
                hf[i] = f32_to_f16(((float)((st >> 8) & 0xffffu) / 65536.0f - 0.5f) * 4.0f);
            }
        }
        if (q[o].nan) {
            uint16_t* b16 = (uint16_t*)h.data();
            for (size_t i = 0; i < bytes / 2; ++i) b16[i] = 0x7fc0u;
        }
        void* d = nullptr;
        if (o == 3) {
            if (hipHostMalloc(&d, bytes, 0) != hipSuccess) {
                fail("%s: hipHostMalloc(%zu) failed", tag, bytes);
                return 1;
            }
            c.dev.push_back(d); c.host.push_back(d);
            std::memcpy(d, h.data(), bytes);
        } else {
            if (hipMalloc(&d, bytes) != hipSuccess) {
                fail("%s: hipMalloc(%zu) failed", tag, bytes);
                return 1;
            }
            c.dev.push_back(d);
            if (hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
                fail("%s: hipMemcpy in failed", tag);
                return 1;
            }
        }
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = q[o].dt;
        t.rank = (o == 3) ? 1 : 2;
        t.shape[0] = q[o].rows; t.shape[1] = q[o].cols;
        t.stride[1] = 1; t.stride[0] = q[o].cols;
        if (o == 3) { t.shape[1] = 0; t.stride[0] = 1; }
    }
    return 0;
}

static int build_w4a16asym(Case& c, const RadOpSchema* s) { return build_wxa16(c, s, false); }
static int build_w5a16(Case& c, const RadOpSchema* s) { return build_wxa16(c, s, true); }

/* The gated-delta-net preamble: two sequences of 65 tokens each (two chunks apiece, the second
 * partial), four k heads and two v heads each, head_k 128, chunk 64. The gate decreases within a
 * chunk as the kernel assumes; the output starts as NaN, so a row the solve does not write is a
 * failure. */
static int build_gdn_kkt(Case& c, const RadOpSchema* s) {
#define GK_PI(k, v) { (k), RAD_P_INT, (long long)(v), 0, nullptr, 0.0 }
    const long long M = 130, Hg = 4, H = 8, K = 128, C = 64;
    if (s->n_operands != 5) { fail("gdn_kkt: the schema has %d operands, not 5", s->n_operands);
                              return 1; }
    c.n_p = 0;
    const RadParam pp[] = { GK_PI("M", M), GK_PI("head_k", K), GK_PI("chunk", C) };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    uint32_t st = 0x5A11CE57u;
    std::vector<uint16_t> hk((size_t)M * Hg * K);
    for (auto& v : hk) {
        st = st * 1664525u + 1013904223u;
        v = f32_to_bf16(((float)((st >> 8) & 0xffffu) / 65536.0f - 0.5f) * 2.0f);
    }
    std::vector<float> bt((size_t)M * H), gt((size_t)M * H);
    for (size_t m = 0; m < M; ++m)
        for (size_t h = 0; h < H; ++h) {
            st = st * 1664525u + 1013904223u;
            bt[m * H + h] = (float)((st >> 8) & 0xffffu) / 65536.0f;   // 0..1
            gt[m * H + h] = -0.01f * (int)(m % 64);                   // decreasing in the chunk
        }
    const int cuv[3] = { 0, 65, (int)M };
    std::vector<uint16_t> ha((size_t)M * H * C, 0x7fc0u);             // NaN: an unwritten row shows

    struct { uint32_t dt; long long r0, r1; } q[5] = {
        { RAD_BF16, M, Hg * K }, { RAD_F32, M, H }, { RAD_F32, M, H },
        { RAD_I32, 3, 1 }, { RAD_BF16, M, H * C } };
    for (int o = 0; o < 5; ++o) {
        const size_t bytes = (size_t)q[o].r0 * q[o].r1 * dt_bytes(q[o].dt);
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("gdn_kkt: hipMalloc(%zu) failed", bytes);
                                                  return 1; }
        c.dev.push_back(d);
        if (o == 0) std::memcpy(d, hk.data(), bytes);
        else if (o == 1) std::memcpy(d, bt.data(), bytes);
        else if (o == 2) std::memcpy(d, gt.data(), bytes);
        else if (o == 3) std::memcpy(d, cuv, sizeof cuv);
        else std::memcpy(d, ha.data(), bytes);
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = q[o].dt;
        t.rank = (o == 3) ? 1 : (o == 0) ? 3 : 2;
        if (o == 3) { t.shape[0] = 3; t.stride[0] = 1; }
        else if (o == 0) { t.shape[0] = M; t.shape[1] = Hg; t.shape[2] = K;
                           t.stride[2] = 1; t.stride[1] = K; t.stride[0] = Hg * K; }
        else { t.shape[0] = q[o].r0; t.shape[1] = q[o].r1;
               t.stride[1] = 1; t.stride[0] = q[o].r1; }
    }
    return 0;
#undef GK_PI
}

/* The chunked scan: the same geometry as the kkt case, with v and the state cache. The state
 * starts random (an h0 the scan must carry through), ht must come back finite, and the output
 * starts as NaN so an unwritten row is a failure. No state slot index: the cache is row
 * indexed. */
static int build_gdn_chunk_scan(Case& c, const RadOpSchema* s) {
#define GC_PI(k, v) { (k), RAD_P_INT, (long long)(v), 0, nullptr, 0.0 }
    const long long M = 130, Hg = 4, H = 8, K = 128, V = 128, C = 64;
    if (s->n_operands != 11) { fail("gdn_chunk_scan: the schema has %d operands, not 11",
                                     s->n_operands); return 1; }
    c.n_p = 0;
    const RadParam pp[] = { GC_PI("M", M), GC_PI("head_k", K), GC_PI("head_v", V),
                            GC_PI("chunk", C) };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    uint32_t st = 0x51B2CE01u;
    auto rnd16 = [&]() { st = st * 1664525u + 1013904223u; return (st >> 8) & 0xffffu; };
    auto rndf  = [&]() { st = st * 1664525u + 1013904223u;
                         return (float)((st >> 8) & 0xffffu) / 65536.0f; };

    std::vector<uint16_t> hq((size_t)M * Hg * K), hk((size_t)M * Hg * K),
                          hv((size_t)M * H * V), hA((size_t)M * H * C);
    for (auto& x : hq) x = f32_to_bf16((rndf() - 0.5f) * 0.5f);
    for (auto& x : hk) x = f32_to_bf16((rndf() - 0.5f) * 0.5f);
    for (auto& x : hv) x = f32_to_bf16((rndf() - 0.5f) * 0.5f);
    // A: the kkt_solve output's shape -- a unit lower triangular with a small random fill.
    for (size_t m = 0; m < M; ++m)
        for (size_t h = 0; h < H; ++h)
            for (int j = 0; j < C; ++j) {
                const int i = m % C;
                hA[m * H * C + h * C + j] =
                    (j == i) ? f32_to_bf16(1.0f)
                    : (j < i) ? f32_to_bf16((rndf() - 0.5f) * 0.1f)
                              : 0x0000u;
            }
    std::vector<float> gt((size_t)M * H), btt((size_t)M * H);
    for (size_t m = 0; m < M; ++m)
        for (size_t h = 0; h < H; ++h) {
            btt[m * H + h] = rndf();                          // 0..1
            gt[m * H + h] = -0.01f * (int)(m % 64);           // decreasing in the chunk
        }
    std::vector<float> h0((size_t)M * H * V * K);
    for (auto& x : h0) x = (rndf() - 0.5f) * 0.1f;
    const int cuv[3] = { 0, 65, (int)M };
    std::vector<uint16_t> ho((size_t)M * H * V, 0x7fc0u);     // NaN: an unwritten row shows

    struct { uint32_t dt; long long r0, r1, r2; } qd[11] = {
        { RAD_BF16, M, Hg * K, K },   // q
        { RAD_BF16, M, Hg * K, K },   // k
        { RAD_BF16, M, H * V, V },    // v
        { RAD_BF16, M, H * C, C },    // A
        { RAD_F32, M, H, 1 },         // g
        { RAD_F32, M, H, 1 },         // beta
        { RAD_F32, M * H, V * K, V * K },  // h0 [M, H, V*K] dense
        { RAD_I32, 3, 1, 1 },         // cu
        { RAD_BF16, M, H * V, V },    // o
        { RAD_F32, M * H, V * K, V * K },  // ht
        { RAD_I32, 0, 0, 0 }          // state_idx: absent
    };
    for (int o = 0; o < 10; ++o) {
        const long long nel = (o == 6 || o == 9) ? M * H * V * K
                         : (o == 7) ? 3
                         : qd[o].r0 * qd[o].r1 / qd[o].r2 * qd[o].r2;
        const size_t bytes = (size_t)nel * dt_bytes(qd[o].dt);
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("gdn_chunk_scan: hipMalloc(%zu) failed", bytes);
                                                  return 1; }
        c.dev.push_back(d);
        if (o == 0) std::memcpy(d, hq.data(), bytes);
        else if (o == 1) std::memcpy(d, hk.data(), bytes);
        else if (o == 2) std::memcpy(d, hv.data(), bytes);
        else if (o == 3) std::memcpy(d, hA.data(), bytes);
        else if (o == 4) std::memcpy(d, gt.data(), bytes);
        else if (o == 5) std::memcpy(d, btt.data(), bytes);
        else if (o == 6) std::memcpy(d, h0.data(), bytes);
        else if (o == 7) std::memcpy(d, cuv, sizeof cuv);
        else if (o == 8) std::memcpy(d, ho.data(), bytes);
        else std::memcpy(d, h0.data(), bytes);
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = qd[o].dt;
        if (o == 7) { t.rank = 1; t.shape[0] = 3; t.stride[0] = 1; }
        else if (o == 6 || o == 9) {
            t.rank = 3; t.shape[0] = M; t.shape[1] = H; t.shape[2] = V * K;
            t.stride[2] = 1; t.stride[1] = V * K; t.stride[0] = H * V * K;
        } else if (o == 0 || o == 1 || o == 2 || o == 3 || o == 8) {
            t.rank = 3; t.shape[0] = M; t.shape[1] = qd[o].r1 / qd[o].r2; t.shape[2] = qd[o].r2;
            t.stride[2] = 1; t.stride[1] = qd[o].r2; t.stride[0] = qd[o].r1;
        } else {
            t.rank = 2; t.shape[0] = M; t.shape[1] = H;
            t.stride[1] = 1; t.stride[0] = H;
        }
    }
    c.t[10] = RadTensor{};   // state_idx absent
    return 0;
#undef GC_PI
}

static int build_gdn_gated_rmsnorm(Case& c, const RadOpSchema* s) {
#define GR_PI(k, v) { (k), RAD_P_INT, (long long)(v), 0, nullptr, 0.0 }
    const long long M = 130, H = 10, C = 128;
    if (s->n_operands != 4) { fail("gdn_gated_rmsnorm: the schema has %d operands, not 4",
                                    s->n_operands); return 1; }
    c.n_p = 0;
    const RadParam pp[] = { GR_PI("M", M), GR_PI("channels", C) };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    uint32_t st = 0x9E3779B9u;
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return (float)((st >> 8) & 0xffffu) / 65536.0f; };

    std::vector<uint16_t> hx((size_t)M * C), hz((size_t)M * C);
    for (auto& x : hx) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : hz) x = f32_to_bf16((rndf() - 0.5f) * 4.0f);
    std::vector<float> hw(C);
    for (auto& x : hw) x = (rndf() - 0.5f) * 2.0f;
    std::vector<uint16_t> ho((size_t)M * C, 0x7fc0u);   // NaN: an unwritten row shows

    struct { uint32_t dt; long long r0, r1, r2; } qd[4] = {
        { RAD_BF16, M, C, 1 },   // x [M, C]
        { RAD_BF16, M, C, 1 },   // z [M, C]
        { RAD_F32,  C, 1, 1 },   // w [C]
        { RAD_BF16, M, C, 1 }    // o [M, C]
    };
    for (int o = 0; o < 4; ++o) {
        const long long nel = qd[o].r0 * qd[o].r1;
        const size_t bytes = (size_t)nel * dt_bytes(qd[o].dt);
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("gdn_gated_rmsnorm: hipMalloc(%zu) failed", bytes);
                                                  return 1; }
        c.dev.push_back(d);
        if (o == 0) std::memcpy(d, hx.data(), bytes);
        else if (o == 1) std::memcpy(d, hz.data(), bytes);
        else if (o == 2) std::memcpy(d, hw.data(), bytes);
        else std::memcpy(d, ho.data(), bytes);
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = qd[o].dt;
        if (o == 2) { t.rank = 1; t.shape[0] = C; t.stride[0] = 1; }
        else { t.rank = 2; t.shape[0] = M; t.shape[1] = C; t.stride[1] = 1; t.stride[0] = C; }
    }
    return 0;
#undef GR_PI
}

/* dflash_conv: the generic synthesiser cannot build it (hidden_size must be group_size * 8 and NG
 * hidden_size/group_size, neither of which a constraint supplies), so the row-loop case is built
 * here at the drafter's group: T 8 (a block of 4 crosses the tap mask), hidden 256, block 4. */
static int build_dflash_conv(Case& c, const RadOpSchema* s) {
#define DC_PI(k, v) { (k), RAD_P_INT, (long long)(v), 0, nullptr, 0.0 }
#define DC_PS(k, v) { (k), RAD_P_STR, 0, 0, (v), 0.0 }
    const long long T = 8, H = 256, taps = 2, grp = 16, NG = H / grp, dp = 2 * taps * NG;
    if (s->n_operands != 4) { fail("dflash_conv: the schema has %d operands, not 4", s->n_operands);
                              return 1; }
    c.n_p = 0;
    const RadParam pp[] = { DC_PI("T", T), DC_PI("hidden_size", H), DC_PI("taps", taps),
                            DC_PI("group_size", grp), DC_PI("NG", NG), DC_PI("block_size", 4),
                            DC_PS("dtype", "bf16") };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    uint32_t st = 0x51EDu;
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return (float)((st >> 8) & 0xffffu) / 65536.0f; };
    std::vector<uint16_t> hx((size_t)(T * H)), hd((size_t)(T * dp)), hb((size_t)(taps * H)),
                          ho((size_t)(T * H), 0x7fc0u);   /* NaN: an unwritten element shows */
    for (auto& x : hx) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : hd) x = f32_to_bf16((rndf() - 0.5f) * 0.5f);
    for (auto& x : hb) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);

    struct { const void* h; long long r0, r1; } qd[4] = {
        { hx.data(), T, H },      /* x */
        { hd.data(), T, dp },     /* delta: the [T, 2, taps, NG] projection's slice */
        { hb.data(), taps, H },   /* base: the checkpoint weight */
        { ho.data(), T, H }       /* out */
    };
    for (int o = 0; o < 4; ++o) {
        const size_t bytes = (size_t)(qd[o].r0 * qd[o].r1) * 2;
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("dflash_conv: hipMalloc(%zu) failed", bytes);
                                                  return 1; }
        c.dev.push_back(d);
        std::memcpy(d, qd[o].h, bytes);
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = RAD_BF16; t.rank = 2;
        t.shape[0] = qd[o].r0; t.shape[1] = qd[o].r1;
        t.stride[0] = qd[o].r1; t.stride[1] = 1;
    }
    return 0;
#undef DC_PI
#undef DC_PS
}

static int build_gdn_gated_norm_hq(Case& c, const RadOpSchema* s) {
#define GH_PI(k, v) { (k), RAD_P_INT, (long long)(v), 0, nullptr, 0.0 }
    const long long M = 64, H = 8, C = 128, K = H * C;
    if (s->n_operands != 5) { fail("gdn_gated_norm_had_quant_i8: the schema has %d operands, not 5",
                                    s->n_operands); return 1; }
    c.n_p = 0;
    const RadParam pp[] = { GH_PI("M", M), GH_PI("n", K), GH_PI("head_dim", C),
                            GH_PI("group", 128) };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    uint32_t st = 0xC2B2AE35u;
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return (float)((st >> 8) & 0xffffu) / 65536.0f; };

    std::vector<uint16_t> hx((size_t)M * K), hz((size_t)M * K);
    for (auto& x : hx) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : hz) x = f32_to_bf16((rndf() - 0.5f) * 4.0f);
    std::vector<float> hw(C);
    for (auto& x : hw) x = (rndf() - 0.5f) * 2.0f;
    std::vector<int8_t> hq((size_t)M * K, 0);
    std::vector<float> hs(M, 0.0f);

    struct { uint32_t dt; long long r0, r1; } qd[5] = {
        { RAD_BF16, M, K },   // x [M, K]
        { RAD_BF16, M, K },   // z [M, K]
        { RAD_F32,  C, 1 },   // w [C]
        { RAD_I8,   M, K },   // q [M, K]
        { RAD_F32,  M, 1 }    // scale [M]
    };
    for (int o = 0; o < 5; ++o) {
        const long long nel = qd[o].r0 * qd[o].r1;
        const size_t bytes = (size_t)nel * dt_bytes(qd[o].dt);
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("gdn_gated_norm_hq: hipMalloc(%zu) failed", bytes);
                                                  return 1; }
        c.dev.push_back(d);
        if (o == 0) std::memcpy(d, hx.data(), bytes);
        else if (o == 1) std::memcpy(d, hz.data(), bytes);
        else if (o == 2) std::memcpy(d, hw.data(), bytes);
        else if (o == 3) std::memcpy(d, hq.data(), bytes);
        else std::memcpy(d, hs.data(), bytes);
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = qd[o].dt;
        if (o == 2) { t.rank = 1; t.shape[0] = C; t.stride[0] = 1; }
        else if (o == 4) { t.rank = 1; t.shape[0] = M; t.stride[0] = 1; }
        else { t.rank = 2; t.shape[0] = M; t.shape[1] = K; t.stride[1] = 1; t.stride[0] = K; }
    }
    return 0;
#undef GH_PI
}

static int build_gdn_conv_common(Case& c, const RadOpSchema* s, bool is_prep) {
    const char* tag = is_prep ? "gdn_conv_prep" : "gdn_conv_update";
    const int n_opd = is_prep ? 16 : 10;
    const long long T = is_prep ? 64 : 1, Hg = 2, H = 4, K = 128, V = 128, W = 4;
    const long long SL = is_prep ? 3 : 4;
    const long long XD = (2 * Hg + H) * K;
    if (s->n_operands != n_opd) {
        fail("%s: the schema has %d operands, not %d", tag, s->n_operands, n_opd);
        return 1;
    }
    if (is_prep)
        case_set_params(c, { st_pi("M", T), st_pi("head_k", K), st_pi("head_v", V),
                             st_pi("chunk", 64), st_pi("conv_width", W) });
    else
        case_set_params(c, { st_pi("q_len", T), st_pi("head_k", K), st_pi("head_v", V),
                             st_pi("conv_width", W) });

    StLcg32 rng(is_prep ? 0x7E57BD71u : 0x35A7F12Bu);
    auto fill_bf16 = [&](std::vector<uint16_t>& v, float scale) {
        for (auto& x : v) x = rng.next_bf16(scale);
    };
    std::vector<uint16_t> hx((size_t)(T * XD)), hw((size_t)(XD * W)), hb((size_t)XD);
    std::vector<uint16_t> hcs((size_t)(XD * SL), 0);
    fill_bf16(hx, 2.0f); fill_bf16(hw, 0.5f); fill_bf16(hb, 0.2f); fill_bf16(hcs, 2.0f);
    const int cuv[2] = { 0, (int)T };
    const int z1[1] = { 0 }, o1[1] = { 1 };
    std::vector<uint16_t> hq((size_t)(T * Hg * K), 0x7fc0u), hk((size_t)(T * Hg * K), 0x7fc0u),
        hv((size_t)(T * H * V), 0x7fc0u);

    if (is_prep) {
        std::vector<uint16_t> ha((size_t)(T * H)), hbg((size_t)(T * H));
        fill_bf16(ha, 4.0f); fill_bf16(hbg, 4.0f);
        std::vector<float> halog((size_t)H), hdtb((size_t)H), hg((size_t)(T * H), 0.0f),
            hbeta((size_t)(T * H), 0.0f);
        for (auto& x : halog) x = logf(0.1f + (float)rng.next_u16() / 65536.0f);
        for (auto& x : hdtb) x = rng.next_u16_sym(4.0f);
        if (case_put_tensor(c, 0, tag, RAD_BF16, { T, XD }, hx.data()) ||
            case_put_tensor(c, 1, tag, RAD_BF16, { XD, W }, hw.data()) ||
            case_put_tensor(c, 2, tag, RAD_BF16, { XD }, hb.data()) ||
            case_put_tensor(c, 3, tag, RAD_F32, { H }, halog.data()) ||
            case_put_tensor(c, 4, tag, RAD_F32, { H }, hdtb.data()) ||
            case_put_tensor(c, 5, tag, RAD_BF16, { XD, 1, SL }, hcs.data()) ||
            case_put_tensor(c, 6, tag, RAD_I32, { 2 }, cuv) ||
            case_put_tensor(c, 7, tag, RAD_BF16, { T, H }, ha.data()) ||
            case_put_tensor(c, 8, tag, RAD_BF16, { T, H }, hbg.data()) ||
            case_put_tensor(c, 9, tag, RAD_I32, { 1 }, z1) ||
            case_put_tensor(c, 10, tag, RAD_I32, { 1 }, o1) ||
            case_put_tensor(c, 11, tag, RAD_BF16, { T, Hg, K }, hq.data()) ||
            case_put_tensor(c, 12, tag, RAD_BF16, { T, Hg, K }, hk.data()) ||
            case_put_tensor(c, 13, tag, RAD_BF16, { T, H, V }, hv.data()) ||
            case_put_tensor(c, 14, tag, RAD_F32, { T, H }, hg.data()) ||
            case_put_tensor(c, 15, tag, RAD_F32, { T, H }, hbeta.data()))
            return 1;
        return 0;
    }
    if (case_put_tensor(c, 0, tag, RAD_BF16, { T, XD }, hx.data()) ||
        case_put_tensor(c, 1, tag, RAD_BF16, { XD, W }, hw.data()) ||
        case_put_tensor(c, 2, tag, RAD_BF16, { XD }, hb.data()) ||
        case_put_tensor(c, 3, tag, RAD_BF16, { XD, 1, SL }, hcs.data()) ||
        case_put_tensor(c, 4, tag, RAD_I32, { 1 }, z1) ||
        case_put_tensor(c, 5, tag, RAD_I32, { 1 }, z1) ||
        case_put_tensor(c, 6, tag, RAD_I32, { 2 }, cuv) ||
        case_put_tensor(c, 7, tag, RAD_BF16, { T, Hg, K }, hq.data()) ||
        case_put_tensor(c, 8, tag, RAD_BF16, { T, Hg, K }, hk.data()) ||
        case_put_tensor(c, 9, tag, RAD_BF16, { T, H, V }, hv.data()))
        return 1;
    return 0;
}

static int build_gdn_conv_prep(Case& c, const RadOpSchema* s) {
    return build_gdn_conv_common(c, s, true);
}

static int build_gdn_conv_update(Case& c, const RadOpSchema* s) {
    return build_gdn_conv_common(c, s, false);
}

/* causal_conv1d at LFM2's band: two sequences in one prefill chunk (cu 0, 11, 19), width 3 over
 * 2048 channels, each sequence on its own state slot with a history to read (has_init 1), and no
 * num_accepted, so every token commits and the window is rewritten. `cu` and the slots are
 * offsets the kernel follows, so they are built here rather than drawn. */
static int build_causal_conv1d(Case& c, const RadOpSchema* s) {
    const long long T = 19, N = 2, n = 2048, W = 3, SL = W - 1, SLOTS = 2;
    if (s->n_operands != 8) { fail("causal_conv1d: the schema has %d operands, not 8",
                                   s->n_operands); return 1; }
    c.n_p = 0;
    const RadParam pp[] = { { "M", RAD_P_INT, T, 0, nullptr, 0.0 },
                            { "n", RAD_P_INT, n, 0, nullptr, 0.0 },
                            { "width", RAD_P_INT, W, 0, nullptr, 0.0 },
                            { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 } };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    uint32_t st = 0x2C0F1D35u;
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return (float)((st >> 8) & 0xffffu) / 65536.0f; };
    std::vector<uint16_t> hx(T * n), hw(n * W), hcs(SLOTS * n * SL), hy(T * n, 0x7fc0u);
    for (auto& x : hx) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : hw) x = f32_to_bf16((rndf() - 0.5f) * 0.5f);
    for (auto& x : hcs) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    const int cuv[N + 1] = { 0, 11, (int)T };
    const int sidxv[N] = { 1, 0 }, hiv[N] = { 1, 1 };

    struct { uint32_t dt; long long nel; const void* src; } qd[8] = {
        { RAD_BF16, T * n, hx.data() },              // x
        { RAD_BF16, n * W, hw.data() },              // w
        { RAD_BF16, SLOTS * n * SL, hcs.data() },    // conv_state [SLOTS, n, SL]
        { RAD_I32,  N + 1, cuv },                    // cu
        { RAD_I32,  N, sidxv },                      // cache_idx
        { RAD_I32,  N, hiv },                        // has_init
        { RAD_I32,  0, nullptr },                    // num_accepted, absent: a prefill
        { RAD_BF16, T * n, hy.data() }               // y, NaN until written
    };
    for (int o = 0; o < 8; ++o) {
        RadTensor& t = c.t[o];
        t = RadTensor{};
        if (!qd[o].nel) continue;
        const size_t bytes = (size_t)qd[o].nel * dt_bytes(qd[o].dt);
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("causal_conv1d: hipMalloc(%zu) failed", bytes);
                                                  return 1; }
        c.dev.push_back(d);
        if (hipMemcpy(d, qd[o].src, bytes, hipMemcpyHostToDevice) != hipSuccess) {
            fail("causal_conv1d: hipMemcpy in failed"); return 1;
        }
        t.data = d; t.dtype = qd[o].dt;
        switch (o) {
            case 0: case 7: t.rank = 2; t.shape[0] = T; t.shape[1] = n;
                            t.stride[1] = 1; t.stride[0] = n; break;
            case 1: t.rank = 2; t.shape[0] = n; t.shape[1] = W; t.stride[1] = 1; t.stride[0] = W; break;
            case 2: t.rank = 3; t.shape[0] = SLOTS; t.shape[1] = n; t.shape[2] = SL;
                    t.stride[2] = 1; t.stride[1] = SL; t.stride[0] = n * SL; break;
            default: t.rank = 1; t.shape[0] = qd[o].nel; t.stride[0] = 1; break;
        }
    }
    return 0;
}

static int build_expert_scale(Case& c, const RadOpSchema* s) {
    const long long M = 3, K = 4, NE = 8;
    if (s->n_operands != 3) { fail("expert_scale: the schema has %d operands, not 3",
                                    s->n_operands); return 1; }
    c.n_p = 0;
    const RadParam pp[] = { { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                            { "n_expert", RAD_P_INT, NE, 0, nullptr, 0.0 },
                            { "top_k", RAD_P_INT, K, 0, nullptr, 0.0 } };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    uint32_t st = 0xA11CEu;
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return (float)((st >> 8) & 0xffffu) / 65536.0f; };

    std::vector<int32_t> hids(M * K);
    for (auto& x : hids) x = (int32_t)(rndf() * (NE + 2)) - 1;   // includes an out-of-table id
    std::vector<uint16_t> hsc(NE), hew(M * K);
    for (auto& x : hsc) x = f32_to_bf16(0.1f + rndf());
    for (auto& x : hew) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);

    struct { uint32_t dt; long long nel; } qd[3] = {
        { RAD_I32,  M * K },   // ids
        { RAD_BF16, NE },      // w_e
        { RAD_BF16, M * K }    // ew
    };
    for (int o = 0; o < 3; ++o) {
        const size_t bytes = (size_t)qd[o].nel * dt_bytes(qd[o].dt);
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("expert_scale: hipMalloc(%zu) failed", bytes);
                                                  return 1; }
        c.dev.push_back(d);
        switch (o) {
            case 0: std::memcpy(d, hids.data(), bytes); break;
            case 1: std::memcpy(d, hsc.data(), bytes); break;
            default: std::memcpy(d, hew.data(), bytes); break;
        }
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = qd[o].dt;
        if (o == 1) { t.rank = 1; t.shape[0] = NE; t.stride[0] = 1; }
        else { t.rank = 2; t.shape[0] = M; t.shape[1] = K; t.stride[1] = 1; t.stride[0] = K; }
    }
    return 0;
}

/* iota: one output plane, its length the row's M. The check below proves the values. */
static int build_iota(Case& c, const RadOpSchema* s) {
    const long long M = 1000;
    if (s->n_operands != 1) { fail("iota: the schema has %d operands, not 1", s->n_operands);
                              return 1; }
    c.n_p = 0;
    const RadParam pp[] = { { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                            { "start", RAD_P_INT, 5, 0, nullptr, 0.0 },
                            { "step", RAD_P_INT, 3, 0, nullptr, 0.0 },
                            { "period", RAD_P_INT, 7, 0, nullptr, 0.0 } };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;
    const size_t bytes = (size_t)M * dt_bytes(RAD_I32);
    void* d = nullptr;
    if (hipMalloc(&d, bytes) != hipSuccess) { fail("iota: hipMalloc(%zu) failed", bytes);
                                              return 1; }
    c.dev.push_back(d);
    RadTensor& t = c.t[0];
    t = RadTensor{};
    t.data = d; t.dtype = RAD_I32;
    t.rank = 1; t.shape[0] = M; t.stride[0] = 1;
    return 0;
}

static int build_moe_router_topk(Case& c, const RadOpSchema* s) {
    const long long M = 6, NE = 48, TK = 8;
    if (s->n_operands != 3) {
        fail("router_topk: the schema has %d operands, not 3", s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", M), st_pi("n_expert", NE), st_pi("top_k", TK), st_pi("norm", 1) });
    StLcg32 rng(0x7017u);
    std::vector<uint16_t> hlg((size_t)(M * NE)), hw((size_t)(M * TK), 0);
    std::vector<int32_t> hids((size_t)(M * TK), 0);
    for (auto& x : hlg) x = rng.next_bf16(4.0f);
    if (case_put_tensor(c, 0, "router_topk", RAD_BF16, { M, NE }, hlg.data()) ||
        case_put_tensor(c, 1, "router_topk", RAD_I32, { M, TK }, hids.data()) ||
        case_put_tensor(c, 2, "router_topk", RAD_BF16, { M, TK }, hw.data()))
        return 1;
    return 0;
}

static int build_moe_scatter(Case& c, const RadOpSchema* s) {
    const long long M = 16, TK = 8, NE = 32, T = M * TK;
    if (s->n_operands != 4) {
        fail("moe_scatter: the schema has %d operands, not 4", s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", M), st_pi("n_expert", NE), st_pi("top_k", TK) });
    StLcg32 rng(0x5CA7u);
    std::vector<int32_t> hids((size_t)T), hsorted((size_t)T, -1), hoff((size_t)(NE + 1), -1),
        hcnt((size_t)NE, -1);
    for (auto& x : hids) x = (int32_t)(rng.next_u16() % (uint32_t)NE);
    if (case_put_tensor(c, 0, "moe_scatter", RAD_I32, { T }, hids.data()) ||
        case_put_tensor(c, 1, "moe_scatter", RAD_I32, { T }, hsorted.data()) ||
        case_put_tensor(c, 2, "moe_scatter", RAD_I32, { NE + 1 }, hoff.data()) ||
        case_put_tensor(c, 3, "moe_scatter", RAD_I32, { NE }, hcnt.data()))
        return 1;
    return 0;
}

/* moe_scatter_inv: the same sort and the same geometry, and the fifth operand is the inverse
 * table the kernel also writes (-1 for a slot the sort dropped). */
static int build_moe_scatter_inv(Case& c, const RadOpSchema* s) {
    const long long M = 16, TK = 8, NE = 32, T = M * TK;
    if (s->n_operands != 5) {
        fail("moe_scatter_inv: the schema has %d operands, not 5", s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", M), st_pi("n_expert", NE), st_pi("top_k", TK) });
    StLcg32 rng(0x5CA7u);
    std::vector<int32_t> hids((size_t)T), hsorted((size_t)T, -1), hoff((size_t)(NE + 1), -1),
        hcnt((size_t)NE, -1), hinv((size_t)T, -1);
    for (auto& x : hids) x = (int32_t)(rng.next_u16() % (uint32_t)NE);
    if (case_put_tensor(c, 0, "moe_scatter_inv", RAD_I32, { T }, hids.data()) ||
        case_put_tensor(c, 1, "moe_scatter_inv", RAD_I32, { T }, hsorted.data()) ||
        case_put_tensor(c, 2, "moe_scatter_inv", RAD_I32, { NE + 1 }, hoff.data()) ||
        case_put_tensor(c, 3, "moe_scatter_inv", RAD_I32, { NE }, hcnt.data()) ||
        case_put_tensor(c, 4, "moe_scatter_inv", RAD_I32, { T }, hinv.data()))
        return 1;
    return 0;
}

/* gemm_bf16_nt_multi: two slices over one activation (src absent -> both slices read a0), the m64
 * leg's geometry (M = 16, K = 256); the row's own dispatcher splits the slices. The absent third
 * slice stays an empty tensor, as the generic path leaves an absent operand. */
static int build_gemm_nt_multi(Case& c, const RadOpSchema* s) {
    const long long M = 16, K = 256, N0 = 128, N1 = 64;
    if (s->n_operands != 8) {
        fail("gemm_nt_multi: the schema has %d operands, not 8", s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", M), st_pi("K", K), st_pi("N0", N0), st_pi("N1", N1),
                         st_ps("dtype", "bf16") });
    uint32_t st = 0x6A17u;
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return (float)((st >> 8) & 0xffffu) / 65536.0f - 0.5f; };
    std::vector<uint16_t> ha0((size_t)(M * K)), ha1((size_t)(M * K)), hw0((size_t)(N0 * K)),
        hw1((size_t)(N1 * K));
    for (auto& x : ha0) x = f32_to_bf16(rndf());
    for (auto& x : ha1) x = f32_to_bf16(rndf());
    for (auto& x : hw0) x = f32_to_bf16(rndf());
    for (auto& x : hw1) x = f32_to_bf16(rndf());
    if (case_put_tensor(c, 0, "gemm_nt_multi", RAD_BF16, { M, K }, ha0.data()) ||
        case_put_tensor(c, 1, "gemm_nt_multi", RAD_BF16, { N0, K }, hw0.data()) ||
        case_put_tensor(c, 2, "gemm_nt_multi", RAD_BF16, { N1, K }, hw1.data()))
        return 1;
    c.t[3] = RadTensor{};   /* b2: absent */
    if (case_put_tensor(c, 4, "gemm_nt_multi", RAD_BF16, { M, N0 }, nullptr) ||
        case_put_tensor(c, 5, "gemm_nt_multi", RAD_BF16, { M, N1 }, nullptr) ||
        case_put_tensor(c, 7, "gemm_nt_multi", RAD_BF16, { M, K }, ha1.data()))
        return 1;
    c.t[6] = RadTensor{};   /* y2: absent */
    return 0;
}

static void moe_identity_route(long long T, long long NE, std::vector<int32_t>& hs,
                               std::vector<int32_t>& ho) {
    hs.resize((size_t)T);
    ho.resize((size_t)(NE + 1));
    for (long long i = 0; i < T; ++i) hs[(size_t)i] = (int32_t)i;
    for (long long e = 0; e < NE; ++e) ho[(size_t)e] = (int32_t)(e * (T / NE));
    ho[(size_t)NE] = (int32_t)T;
}

/* moe_gemm_q at fp8a8f32 or mxfp4a8: E4M3 activation with an f32 scale per (row, 128 of K);
 * experts are either E4M3 with 128x128 f32 scales (`!is_mxfp4`) or E2M1 with E8M0 per 32 of K
 * (`is_mxfp4`); even/odd weight tables stacked, y bf16. */
static int build_moe_gemm_fp8_common(Case& c, const RadOpSchema* s, bool is_mxfp4) {
    const char* tag = is_mxfp4 ? "moe_gemm_mxfp4a8" : "moe_gemm_q";
    const long long M = 8, N = 128, K = 128, NE = 8, TK = 2;
    const long long T = M * TK, NE0 = (NE + 1) / 2, NE1 = NE / 2, NB = (N + 127) / 128;
    if (s->n_operands != 10) {
        fail("%s: the schema has %d operands, not 10", tag, s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", T), st_pi("N", N), st_pi("K", K), st_pi("n_expert", NE),
                         st_pi("top_k", TK), st_pi("group", 128), st_ps("a_order", "token"),
                         st_ps("dtype", is_mxfp4 ? "mxfp4a8" : "fp8a8f32") });

    StLcg32 rng(is_mxfp4 ? 0x7A6B5C4Du : 0x0E0E5A1Cu);
    auto rnd = [&]() { return rng.next_u8(); };
    auto rndf = [&]() { return 0.5f + (float)rng.next_u8() / 255.0f; };
    auto re4 = [&]() { return (uint8_t)(((rnd() & 0x7) | 1) << 3 | (rnd() & 0x7) | ((rnd() & 1) << 7)); };
    std::vector<uint8_t> ha((size_t)(M * K));
    for (auto& x : ha) x = re4();
    std::vector<float> hA((size_t)(M * (K / 128)));
    for (auto& x : hA) x = rndf();
    std::vector<int32_t> hs, ho;
    moe_identity_route(T, NE, hs, ho);

    if (case_put_tensor(c, 0, tag, RAD_F8E4M3, { M, K }, ha.data(), ha.size()) ||
        case_put_tensor(c, 1, tag, RAD_F32, { M, K / 128 }, hA.data()) ||
        case_put_tensor(c, 4, tag, RAD_I32, { T }, hs.data()) ||
        case_put_tensor(c, 5, tag, RAD_I32, { NE + 1 }, ho.data()) ||
        case_put_tensor(c, 8, tag, RAD_BF16, { T, N }, nullptr))
        return 1;
    if (is_mxfp4) {
        std::vector<uint8_t> hw0((size_t)(NE0 * N * (K / 2))), hw1((size_t)(NE1 * N * (K / 2)));
        std::vector<uint8_t> hW0((size_t)(NE0 * N * (K / 32))), hW1((size_t)(NE1 * N * (K / 32)));
        for (auto& x : hw0) x = (uint8_t)rnd();
        for (auto& x : hw1) x = (uint8_t)rnd();
        for (auto& x : hW0) x = (uint8_t)(120 + (rnd() & 14));
        for (auto& x : hW1) x = (uint8_t)(120 + (rnd() & 14));
        if (case_put_tensor(c, 2, tag, RAD_FP4E2M1, { NE0, N, K }, hw0.data(), hw0.size()) ||
            case_put_tensor(c, 3, tag, RAD_U8, { NE0, N, K / 32 }, hW0.data(), hW0.size()) ||
            case_put_tensor(c, 6, tag, RAD_FP4E2M1, { NE1, N, K }, hw1.data(), hw1.size()) ||
            case_put_tensor(c, 7, tag, RAD_U8, { NE1, N, K / 32 }, hW1.data(), hW1.size()))
            return 1;
    } else {
        std::vector<uint8_t> hw0((size_t)(NE0 * N * K)), hw1((size_t)(NE1 * N * K));
        std::vector<float> hW0((size_t)(NE0 * NB * (K / 128))), hW1((size_t)(NE1 * NB * (K / 128)));
        for (auto& x : hw0) x = re4();
        for (auto& x : hw1) x = re4();
        for (auto& x : hW0) x = rndf();
        for (auto& x : hW1) x = rndf();
        if (case_put_tensor(c, 2, tag, RAD_F8E4M3, { NE0, N, K }, hw0.data(), hw0.size()) ||
            case_put_tensor(c, 3, tag, RAD_F32, { NE0, NB, K / 128 }, hW0.data()) ||
            case_put_tensor(c, 6, tag, RAD_F8E4M3, { NE1, N, K }, hw1.data(), hw1.size()) ||
            case_put_tensor(c, 7, tag, RAD_F32, { NE1, NB, K / 128 }, hW1.data()))
            return 1;
    }
    c.t[9] = RadTensor{};
    return 0;
}

static int build_moe_gemm_q(Case& c, const RadOpSchema* s) {
    return build_moe_gemm_fp8_common(c, s, false);
}

static int build_moe_gemm_mxfp4a8(Case& c, const RadOpSchema* s) {
    return build_moe_gemm_fp8_common(c, s, true);
}

static int build_moe_gemm_bf16(Case& c, const RadOpSchema* s) {
    const long long M = 8, N = 128, K = 64, NE = 8, TK = 2, T = M * TK;
    if (s->n_operands != 5) {
        fail("moe_gemm_bf16: the schema has %d operands, not 5", s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", T), st_pi("N", N), st_pi("K", K), st_pi("n_expert", NE),
                         st_pi("top_k", TK), st_ps("a_order", "token"), st_ps("dtype", "bf16") });
    StLcg32 rng(0x1A2B3C4Du);
    std::vector<uint16_t> ha((size_t)(M * K)), hw((size_t)(NE * N * K));
    for (auto& x : ha) x = rng.next_bf16(2.0f);
    for (auto& x : hw) x = rng.next_bf16(2.0f);
    std::vector<int32_t> hs, ho;
    moe_identity_route(T, NE, hs, ho);
    if (case_put_tensor(c, 0, "moe_gemm_bf16", RAD_BF16, { M, K }, ha.data()) ||
        case_put_tensor(c, 1, "moe_gemm_bf16", RAD_BF16, { NE, N, K }, hw.data()) ||
        case_put_tensor(c, 2, "moe_gemm_bf16", RAD_I32, { T }, hs.data()) ||
        case_put_tensor(c, 3, "moe_gemm_bf16", RAD_I32, { NE + 1 }, ho.data()) ||
        case_put_tensor(c, 4, "moe_gemm_bf16", RAD_BF16, { T, N }, nullptr))
        return 1;
    return 0;
}

/* moe_gemm_q dtype w4a8 / i8a8: int8 activation (f32 scale per 128 of K) and either int4 (`!is_i8`,
 * N=96) or int8 (`is_i8`, N=128) experts (bf16 scale per (row, 128 of K)), parity-split stacked
 * tables, token-order a, y bf16 prefilled with NaN. */
static int build_moe_gemm_int_common(Case& c, const RadOpSchema* s, bool is_i8) {
    const char* tag = is_i8 ? "moe_gemm_i8a8" : "moe_gemm_w4a8";
    const long long M = 6, N = is_i8 ? 128 : 96, K = 256, NE = 4, TK = 4;
    const long long T = M * TK, ne0 = (NE + 1) / 2, ne1 = NE / 2;
    const long long w_row_b = is_i8 ? K : K / 2;
    if (s->n_operands != 10) {
        fail("%s: the schema has %d operands, not 10", tag, s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", M), st_pi("N", N), st_pi("K", K), st_pi("n_expert", NE),
                         st_pi("top_k", TK), st_pi("group", 128), st_ps("a_order", "token"),
                         st_ps("dtype", is_i8 ? "i8a8" : "w4a8"), st_pi("N_odd", N),
                         st_pi("K_odd", K), st_pi("parts", 1) });
    if (is_i8) c.p[c.n_p++] = st_pi("a_group", 128);

    StLcg32 rng(0x74A8C0Deu);
    auto rndf = [&]() { return 0.5f + (float)rng.next_u8() / 255.0f; };
    auto to_bf16 = [](float f) { return (uint16_t)(__builtin_bit_cast(uint32_t, f) >> 16); };
    std::vector<int8_t> ha((size_t)(M * K));
    for (auto& x : ha) x = (int8_t)((rng.next_u8() & 7) - 4);
    std::vector<float> hA((size_t)(M * (K / 128)));
    for (auto& x : hA) x = rndf();
    std::vector<uint8_t> hw((size_t)(NE * N * w_row_b));
    for (auto& x : hw) x = (uint8_t)rng.next_u8();
    std::vector<uint16_t> hsce((size_t)(NE * N * (K / 128)));
    for (auto& x : hsce) x = to_bf16(rndf());
    std::vector<int32_t> hs, ho;
    moe_identity_route(T, NE, hs, ho);
    std::vector<uint16_t> hy((size_t)(T * N), 0x7fc0u);
    std::vector<uint8_t> hwe((size_t)(ne0 * N * w_row_b)), hwo((size_t)(ne1 * N * w_row_b));
    std::vector<uint16_t> hse((size_t)(ne0 * N * (K / 128))), hso((size_t)(ne1 * N * (K / 128)));
    for (long long e = 0; e < NE; ++e) {
        const bool odd = e & 1;
        const long long ix = e >> 1;
        std::memcpy((odd ? hwo.data() : hwe.data()) + (size_t)(ix * N * w_row_b),
                    hw.data() + (size_t)(e * N * w_row_b), (size_t)(N * w_row_b));
        std::memcpy((odd ? hso.data() : hse.data()) + (size_t)(ix * N * (K / 128)),
                    hsce.data() + (size_t)(e * N * (K / 128)), (size_t)(N * (K / 128)) * 2);
    }
    const uint32_t wdt = is_i8 ? RAD_I8 : RAD_I4;
    if (case_put_tensor(c, 0, tag, RAD_I8, { M, K }, ha.data(), ha.size()) ||
        case_put_tensor(c, 1, tag, RAD_F32, { M, K / 128 }, hA.data()) ||
        case_put_tensor(c, 2, tag, wdt, { ne0, N, K }, hwe.data(), hwe.size()) ||
        case_put_tensor(c, 3, tag, RAD_BF16, { ne0, N, K / 128 }, hse.data()) ||
        case_put_tensor(c, 4, tag, RAD_I32, { T }, hs.data()) ||
        case_put_tensor(c, 5, tag, RAD_I32, { NE + 1 }, ho.data()) ||
        case_put_tensor(c, 6, tag, wdt, { ne1, N, K }, hwo.data(), hwo.size()) ||
        case_put_tensor(c, 7, tag, RAD_BF16, { ne1, N, K / 128 }, hso.data()) ||
        case_put_tensor(c, 8, tag, RAD_BF16, { T, N }, hy.data()))
        return 1;
    c.t[9] = RadTensor{};
    return 0;
}

static int build_moe_gemm_w4a8(Case& c, const RadOpSchema* s) {
    return build_moe_gemm_int_common(c, s, false);
}

static int build_moe_gemm_i8a8(Case& c, const RadOpSchema* s) {
    return build_moe_gemm_int_common(c, s, true);
}

/* moe_gemm_w4nl: codebook-int4 experts as the engine hands them. The case is shared by the row loop
 * (hand 28) and check_moe_w4nl_numerics(): `h`, when given, receives the host data for a mirror.
 * Routing is the identity: sorted[i] = i, expert e owns rows [e * T/NE, (e+1) * T/NE). */
struct W4nlSpec { long long M, N, K, NE, TK, G, AG; const char* order; uint32_t seed; bool stacked = false; };
struct W4nlHost {
    std::vector<int8_t> a;                       /* [AR, K] */
    std::vector<float> asc;                      /* [AR, K / AG] */
    std::vector<std::vector<uint8_t>> codes, sc; /* per expert: [N * K / 2] nibbles, [N * K / G] e4m3 */
    std::vector<std::vector<float>> tab;         /* per expert: 16 levels */
    std::vector<float> lvl;                      /* per expert: scale.1 (libhalo's fixed 2^-13) */
    std::vector<int32_t> sorted, off;
};

static int build_w4nl_case(Case& c, const RadOpSchema* s, const W4nlSpec& sp, W4nlHost* h)
{
    const long long M = sp.M, N = sp.N, K = sp.K, NE = sp.NE, TK = sp.TK, G = sp.G, AG = sp.AG;
    const long long T = M * TK, NG = K / G, ne0 = (NE + 1) / 2, ne1 = NE / 2;
    const bool sorted_a = std::strcmp(sp.order, "sorted") == 0;
    const long long AR = sorted_a ? T : M;
    if (s->n_operands != 10) { fail("moe_gemm_w4nl: the schema has %d operands, not 10",
                                    s->n_operands); return 1; }
    if (NE < 1 || T % NE || K % AG || K % 128 || N % 64) {
        fail("moe_gemm_w4nl: bad geometry T %lld NE %lld K %lld AG %lld N %lld", T, NE, K, AG, N);
        return 1;
    }
    c.n_p = 0;
    const RadParam pp[] = { { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                            { "N", RAD_P_INT, N, 0, nullptr, 0.0 },
                            { "K", RAD_P_INT, K, 0, nullptr, 0.0 },
                            { "n_expert", RAD_P_INT, NE, 0, nullptr, 0.0 },
                            { "top_k", RAD_P_INT, TK, 0, nullptr, 0.0 },
                            { "group", RAD_P_INT, 128, 0, nullptr, 0.0 },
                            { "a_order", RAD_P_STR, 0, 0, sp.order, 0.0 },
                            { "dtype", RAD_P_STR, 0, 0,
                              (const char*)(G == 64 ? "w4nl64a8i8h" : "w4nl32a8i8h"), 0.0 },
                            { "N_odd", RAD_P_INT, N, 0, nullptr, 0.0 },
                            { "K_odd", RAD_P_INT, K, 0, nullptr, 0.0 },
                            { "parts", RAD_P_INT, 1, 0, nullptr, 0.0 },
                            { "a_group", RAD_P_INT, AG, 0, nullptr, 0.0 } };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    RadEncoding enc;
    std::memset(&enc, 0, sizeof enc);
    rad_enc_copy_str(enc.scheme, "affine");
    rad_enc_copy_str(enc.transform, "fwht128");
    enc.n_planes = 4;
    rad_enc_copy_str(enc.plane[0].role, "codes");
    enc.plane[0].dtype = RAD_U4; enc.plane[0].kind = RAD_PLANE_TILED;
    enc.plane[0].block[0] = 1; enc.plane[0].block[1] = 1;
    rad_enc_copy_str(enc.plane[1].role, "scale");
    enc.plane[1].dtype = RAD_F8E4M3; enc.plane[1].kind = RAD_PLANE_TILED;
    enc.plane[1].block[0] = 1; enc.plane[1].block[1] = G;
    rad_enc_copy_str(enc.plane[2].role, "scale.1");
    enc.plane[2].dtype = RAD_F32; enc.plane[2].kind = RAD_PLANE_TILED;
    enc.plane[2].block[0] = 0; enc.plane[2].block[1] = 0;
    rad_enc_copy_str(enc.plane[3].role, "table");
    enc.plane[3].dtype = RAD_F32; enc.plane[3].kind = RAD_PLANE_TABLE;
    enc.plane[3].extent[0] = 1; enc.plane[3].extent[1] = 16;
    const int sel_w[2] = { 0, 3 }, sel_s[2] = { 1, 2 };

    W4nlHost loc;
    W4nlHost& H = h ? *h : loc;
    uint32_t st = sp.seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (st >> 8) & 0xffffu; };
    H.a.resize((size_t)(AR * K));
    for (auto& x : H.a) x = (int8_t)((int)(rnd() % 255u) - 127);
    H.asc.resize((size_t)(AR * (K / AG)));
    for (auto& x : H.asc) x = 0.002f + (float)rnd() / 65536.0f * 0.01f;
    H.codes.assign((size_t)NE, std::vector<uint8_t>((size_t)(N * K / 2)));
    H.sc.assign((size_t)NE, std::vector<uint8_t>((size_t)(N * NG)));
    H.tab.assign((size_t)NE, std::vector<float>(16));
    H.lvl.assign((size_t)NE, 0.f);
    for (long long e = 0; e < NE; ++e) {
        for (auto& x : H.codes[e]) x = (uint8_t)rnd();
        /* A normal E4M3 code (exponent field 4..11), either sign. */
        for (auto& x : H.sc[e]) x = (uint8_t)((((rnd() % 8u) + 4u) << 3) | (rnd() & 7u) | ((rnd() & 1u) << 7));
        for (int i = 0; i < 16; ++i) H.tab[e][i] = kW4nlTable[i];   /* the kernel's own table: the hook refuses another */
        H.lvl[e] = kW4G64Scale;
    }
    H.sorted.resize((size_t)T);
    for (long long i = 0; i < T; ++i) H.sorted[i] = (int32_t)i;
    H.off.resize((size_t)NE + 1);
    for (long long e = 0; e <= NE; ++e) H.off[e] = (int32_t)(e * (T / NE));

    /* Each expert's stored planes: the row's own layout and relayout hooks, as the loader calls them. */
    using LayoutFn = int (*)(const RadParam*, int, int, const RadEncoding*, const int*,
                             const RadTensor*, int, RadLayout*);
    using RelayoutFn = int (*)(const RadParam*, int, int, const RadEncoding*, const int*,
                               const RadTensor*, int, void*, int64_t);
    const LayoutFn lay = (LayoutFn)dlsym(g_h, "halo_rad_layout_moe_w4");
    const RelayoutFn rel = (RelayoutFn)dlsym(g_h, "halo_rad_relayout_moe_w4");
    if (!lay || !rel) { fail("moe_gemm_w4nl: the layout hooks are not exported"); return 1; }
    auto plane = [](RadTensor& t, void* d, uint32_t dt, long long r, long long cc) {
        t = RadTensor{};
        t.data = d; t.dtype = dt; t.rank = 2;
        t.shape[0] = r; t.shape[1] = cc; t.stride[1] = 1; t.stride[0] = cc;
    };
    std::vector<std::vector<uint8_t>> wj((size_t)NE), sj((size_t)NE);
    uint32_t wdt = R3DH_DT_MOEW4;   /* the codes plane's dtype, as the hook laid it out */
    for (long long e = 0; e < NE; ++e) {
        RadTensor pw[2], ps2[2];
        plane(pw[0], H.codes[e].data(), RAD_U4, N, K);
        plane(pw[1], H.tab[e].data(), RAD_F32, 1, 16);
        plane(ps2[0], H.sc[e].data(), RAD_F8E4M3, N, NG);
        plane(ps2[1], &H.lvl[e], RAD_F32, 1, 1);
        RadLayout lw{}, ls{};
        if (lay(c.p, c.n_p, 2, &enc, sel_w, pw, 2, &lw) != RAD_OK ||
            lay(c.p, c.n_p, 3, &enc, sel_s, ps2, 2, &ls) != RAD_OK || lw.bytes <= 0 || ls.bytes <= 0) {
            fail("moe_gemm_w4nl: the layout hook refused"); return 1;
        }
        wdt = (uint32_t)lw.dtype;
        wj[e].assign((size_t)lw.bytes, 0);
        sj[e].assign((size_t)ls.bytes, 0);
        if (rel(c.p, c.n_p, 2, &enc, sel_w, pw, 2, wj[e].data(), lw.bytes) != RAD_OK ||
            rel(c.p, c.n_p, 3, &enc, sel_s, ps2, 2, sj[e].data(), ls.bytes) != RAD_OK) {
            fail("moe_gemm_w4nl: the relayout hook refused"); return 1;
        }
    }

    auto put = [&](const void* src, size_t n) -> void* {
        void* d = nullptr;
        if (hipMalloc(&d, n ? n : 4) != hipSuccess) return nullptr;
        c.dev.push_back(d);
        if (src && n) (void)hipMemcpy(d, src, n, hipMemcpyHostToDevice);
        else (void)hipMemset(d, 0, n ? n : 4);
        return d;
    };
    /* A weight table of `n` entries of parity `par`, as the loader's tiers hand it: a device array
     * of pointers (stride[0] 0, the mapped tier's shape), or one stacked buffer entry after entry
     * (the harness's form, stride[0] the entry's element count). Logical shape [n, rows, cols]. */
    auto tabt = [&](const std::vector<std::vector<uint8_t>>& all, int par, uint32_t dt,
                    long long n, long long rows, long long cols) -> RadTensor {
        RadTensor t{};
        t.dtype = dt; t.rank = 3;
        t.shape[0] = n; t.shape[1] = rows; t.shape[2] = cols;
        t.stride[1] = cols; t.stride[2] = 1;
        if (sp.stacked) {
            const size_t eb = all[0].size();
            std::vector<uint8_t> flat((size_t)n * eb);
            for (long long x = 0; x < n; ++x)
                std::memcpy(flat.data() + (size_t)x * eb, all[2 * x + par].data(), eb);
            t.data = put(flat.data(), flat.size());
            t.stride[0] = (long long)(eb * 8) / ((dt == R3DH_DT_MOEW4 || dt == R3DH_DT_MOEW4K) ? 4 : 8);   /* elements */
            return t;
        }
        std::vector<void*> ptr;
        for (long long x = 0; x < n; ++x)
            ptr.push_back(put(all[2 * x + par].data(), all[2 * x + par].size()));
        void* d = nullptr;
        if (hipHostMalloc(&d, ptr.size() * sizeof(void*), 0) != hipSuccess) return RadTensor{};
        c.dev.push_back(d); c.host.push_back(d);
        std::memcpy(d, ptr.data(), ptr.size() * sizeof(void*));
        t.data = d;
        t.stride[0] = 0;
        return t;
    };
    auto dense2 = [&](const void* src, size_t n, uint32_t dt, long long r, long long cc) {
        RadTensor t{};
        t.data = put(src, n); t.dtype = dt; t.rank = 2;
        t.shape[0] = r; t.shape[1] = cc; t.stride[0] = cc; t.stride[1] = 1;
        return t;
    };
    auto vec1 = [&](const void* src, size_t n, uint32_t dt, long long cnt) {
        RadTensor t{};
        t.data = put(src, n); t.dtype = dt; t.rank = 1; t.shape[0] = cnt; t.stride[0] = 1;
        return t;
    };
    std::vector<uint16_t> hy((size_t)(T * N), 0x7fc0u);   /* bf16 NaN prefill: an unwritten row fails */
    // The contract's order: a, a_scale, w, w_scale, sorted_tok, expert_offset, w_odd, w_odd_scale, y, split.
    c.t[0] = dense2(H.a.data(), H.a.size(), RAD_I8, AR, K);
    c.t[1] = dense2(H.asc.data(), H.asc.size() * 4, RAD_F32, AR, K / AG);
    c.t[2] = tabt(wj, 0, wdt, ne0, N, K);
    c.t[3] = tabt(sj, 0, RAD_F8E4M3, ne0, N, NG);
    c.t[4] = vec1(H.sorted.data(), (size_t)T * 4, RAD_I32, T);
    c.t[5] = vec1(H.off.data(), (size_t)(NE + 1) * 4, RAD_I32, NE + 1);
    c.t[6] = tabt(wj, 1, wdt, ne1, N, K);
    c.t[7] = tabt(sj, 1, RAD_F8E4M3, ne1, N, NG);
    c.t[8] = dense2(hy.data(), hy.size() * 2, RAD_BF16, T, N);
    c.t[9] = RadTensor{};   // split absent
    return 0;
}

/* The row loop's case: Ornith-shaped but small: 4 experts, 6 tokens x top_k 4, N 128, K 256. */
static int build_moe_gemm_w4nl(Case& c, const RadOpSchema* s)
{
    const W4nlSpec sp = { 6, 128, 256, 4, 4, 64, 128, "token", 0x4E4C0C0Du };
    return build_w4nl_case(c, s, sp, nullptr);
}

static int build_moe_router_scatter(Case& c, const RadOpSchema* s) {
    const long long M = 6, NE = 48, TK = 8, T = M * TK;
    if (s->n_operands != 6) {
        fail("router_topk_scatter: the schema has %d operands, not 6", s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", M), st_pi("n_expert", NE), st_pi("top_k", TK),
                         st_pi("n_local", NE), st_pi("norm", 1), st_ps("dtype", "bf16"),
                         st_pi("expert_base", 0) });
    StLcg32 rng(0x8070u);
    std::vector<uint16_t> hlg((size_t)(M * NE));
    for (auto& x : hlg) x = rng.next_bf16(4.0f);
    if (case_put_tensor(c, 0, "router_topk_scatter", RAD_BF16, { M, NE }, hlg.data()) ||
        case_put_tensor(c, 1, "router_topk_scatter", RAD_I32, { M, TK }, nullptr) ||
        case_put_tensor(c, 2, "router_topk_scatter", RAD_BF16, { M, TK }, nullptr) ||
        case_put_tensor(c, 3, "router_topk_scatter", RAD_I32, { T }, nullptr) ||
        case_put_tensor(c, 4, "router_topk_scatter", RAD_I32, { NE + 1 }, nullptr) ||
        case_put_tensor(c, 5, "router_topk_scatter", RAD_I32, { NE }, nullptr))
        return 1;
    return 0;
}

static int build_moe_router_sigmoid(Case& c, const RadOpSchema* s) {
    const long long M = 6, NE = 48, TK = 8;
    if (s->n_operands != 4) {
        fail("router_sigmoid_topk: the schema has %d operands, not 4", s->n_operands);
        return 1;
    }
    case_set_params(c, { st_pi("M", M), st_pi("n_expert", NE), st_pi("top_k", TK), st_pi("norm", 1),
                         st_pf("route_scale", 1.0), st_ps("dtype", "bf16") });
    StLcg32 rng(0x51A2u);
    std::vector<uint16_t> hlg((size_t)(M * NE));
    std::vector<float> hbi((size_t)NE);
    for (auto& x : hlg) x = rng.next_bf16(4.0f);
    for (auto& x : hbi) x = rng.next_u16_sym(0.1f);
    if (case_put_tensor(c, 0, "router_sigmoid_topk", RAD_BF16, { M, NE }, hlg.data()) ||
        case_put_tensor(c, 1, "router_sigmoid_topk", RAD_F32, { NE }, hbi.data()) ||
        case_put_tensor(c, 2, "router_sigmoid_topk", RAD_I32, { M, TK }, nullptr) ||
        case_put_tensor(c, 3, "router_sigmoid_topk", RAD_BF16, { M, TK }, nullptr))
        return 1;
    return 0;
}


/* inv: operand 2 is moe_gather_inv's inverse table rather than moe_gather's sorted_tok.
 * act: the shared arm's activation; the r3dh gather serves "none" and "sigmoid" and declines
 * anything else, so the inverse row's hand build passes "none" and its launch runs. */
static int build_moe_gather(Case& c, const RadOpSchema* s, int inv, const char* act = "silu") {
    const long long M = 8, n = 128, TK = 2;   // T = 16
    const long long T = M * TK;
    if (s->n_operands != 6) { fail("moe_gather%s: the schema has %d operands, not 6",
                                   inv ? "_inv" : "", s->n_operands); return 1; }
    c.n_p = 0;
    const RadParam pp[] = { { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                            { "n", RAD_P_INT, n, 0, nullptr, 0.0 },
                            { "top_k", RAD_P_INT, TK, 0, nullptr, 0.0 },
                            { "dtype", RAD_P_STR, 0, 0, (const char*)"bf16", 0.0 },
                            { "act", RAD_P_STR, 0, 0, act, 0.0 } };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    uint32_t st = 0x0B0C0Du;
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return (float)((st >> 8) & 0xffffu) / 65536.0f; };
    std::vector<uint16_t> hye((size_t)T * n), hew(M * TK), hsh((size_t)M * n), hsg(M);
    for (auto& x : hye) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : hew) x = f32_to_bf16(rndf());
    for (auto& x : hsh) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : hsg) x = f32_to_bf16(rndf() * 4.0f);
    std::vector<int32_t> hslot(T);
    for (long long i = 0; i < T; ++i) hslot[i] = (int32_t)(i % M);

    struct { uint32_t dt; int rank; long long sh[2]; long long nel; } qd[6] = {
        { RAD_BF16, 2, { T, n }, T * n },   // y_expert
        { RAD_BF16, 2, { M, TK }, M * TK }, // expert_w
        { RAD_I32,  1, { T, 1 }, T },       // sorted_tok / inverse
        { RAD_BF16, 2, { M, n }, M * n },   // shared
        { RAD_BF16, 1, { M, 1 }, M },       // shared_gate
        { RAD_BF16, 2, { M, n }, M * n }    // y
    };
    const uint32_t bytes_of[] = { 2, 2, 4, 2, 2, 2 };
    const void* src[] = { hye.data(), hew.data(), hslot.data(), hsh.data(), hsg.data(), nullptr };
    for (int o = 0; o < 6; ++o) {
        const size_t bytes = (size_t)qd[o].nel * bytes_of[o];
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("moe_gather: hipMalloc(%zu) failed", bytes);
                                                  return 1; }
        c.dev.push_back(d);
        if (src[o]) std::memcpy(d, src[o], bytes);
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = qd[o].dt; t.rank = qd[o].rank;
        for (int r = 0; r < qd[o].rank; ++r) { t.shape[r] = qd[o].sh[r]; t.stride[r] = 1; }
        rad_tensor_pack(&t);   /* dense row-major: the ascending form computes stride[0] before stride[1] */
    }
    return 0;
}


static int build_gdn_recurrent(Case& c, const RadOpSchema* s) {
    const long long T = 4, Hg = 2, H = 4, K = 128, V = 128, SLOTS = 2;
    if (s->n_operands != 16) { fail("gdn_recurrent_update: the schema has %d operands, not 16",
                                     s->n_operands); return 1; }
    c.n_p = 0;
    const RadParam pp[] = { { "q_len", RAD_P_INT, T, 0, nullptr, 0.0 },
                            { "head_k", RAD_P_INT, K, 0, nullptr, 0.0 },
                            { "head_v", RAD_P_INT, V, 0, nullptr, 0.0 },
                            { "eps", RAD_P_F64, 0, 0, nullptr, 1e-6 } };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;

    uint32_t st = 0x4A7B2C9Du;
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return (float)((st >> 8) & 0xffffu) / 65536.0f; };

    std::vector<uint16_t> hq(T*Hg*K), hk(T*Hg*K), hv(T*H*V), ha(T*H), hb(T*H), hz(T*H*V);
    for (auto& x : hq) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : hk) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : hv) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : ha) x = f32_to_bf16((rndf() - 0.5f) * 4.0f);
    for (auto& x : hb) x = f32_to_bf16((rndf() - 0.5f) * 4.0f);
    for (auto& x : hz) x = f32_to_bf16((rndf() - 0.5f) * 4.0f);
    std::vector<float> halog(H), hdtb(H), hstate(SLOTS*H*V*K), hnw(V);
    for (auto& x : halog) x = logf(0.1f + rndf());
    for (auto& x : hdtb)  x = (rndf() - 0.5f) * 4.0f;
    for (auto& x : hstate) x = (rndf() - 0.5f) * 0.1f;
    for (auto& x : hnw)    x = (rndf() - 0.5f) * 2.0f;
    std::vector<uint16_t> ho(T*H*V, 0x7fc0u);
    const int sidxv[T] = { 0, 0, 1, 1 };
    /* num_accepted counts from 1 (docs/OPS.md): the window's history is read at column
     * num_accepted - 1, so 1 is the handover out of a prefill. */
    const int nav[1] = { 1 };
    const int cuv[2] = { 0, (int)T };

    struct { uint32_t dt; long long nel; } qd[16] = {
        { RAD_BF16, T*Hg*K },   // q
        { RAD_BF16, T*Hg*K },   // k
        { RAD_BF16, T*H*V },    // v
        { RAD_BF16, T*H },      // a
        { RAD_BF16, T*H },      // b
        { RAD_F32,  H },        // A_log
        { RAD_F32,  H },        // dt_bias
        { RAD_F32,  SLOTS*H*V*K },  // state
        { RAD_I32,  T },        // state_idx [1, T]
        { RAD_I32,  1 },        // num_accepted
        { RAD_I32,  2 },        // cu
        { RAD_BF16, T*H*V },    // z
        { RAD_F32,  V },        // norm_w
        { RAD_BF16, T*H*V },    // o
        { RAD_I8,   0 },        // o_q: absent
        { RAD_F32,  0 }         // o_scale: absent
    };
    for (int o = 0; o < 14; ++o) {
        const size_t bytes = (size_t)qd[o].nel * dt_bytes(qd[o].dt);
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("gdn_recurrent: hipMalloc(%zu) failed", bytes);
                                                  return 1; }
        c.dev.push_back(d);
        switch (o) {
            case 0: std::memcpy(d, hq.data(), bytes); break;
            case 1: std::memcpy(d, hk.data(), bytes); break;
            case 2: std::memcpy(d, hv.data(), bytes); break;
            case 3: std::memcpy(d, ha.data(), bytes); break;
            case 4: std::memcpy(d, hb.data(), bytes); break;
            case 5: std::memcpy(d, halog.data(), bytes); break;
            case 6: std::memcpy(d, hdtb.data(), bytes); break;
            case 7: std::memcpy(d, hstate.data(), bytes); break;
            case 8: std::memcpy(d, sidxv, sizeof sidxv); break;
            case 9: std::memcpy(d, nav, sizeof nav); break;
            case 10: std::memcpy(d, cuv, sizeof cuv); break;
            case 11: std::memcpy(d, hz.data(), bytes); break;
            case 12: std::memcpy(d, hnw.data(), bytes); break;
            default: std::memcpy(d, ho.data(), bytes); break;
        }
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = qd[o].dt;
        switch (o) {
            case 0: case 1: t.rank = 3; t.shape[0]=T; t.shape[1]=Hg; t.shape[2]=K;
                    t.stride[2]=1; t.stride[1]=K; t.stride[0]=Hg*K; break;
            case 2: t.rank = 3; t.shape[0]=T; t.shape[1]=H; t.shape[2]=V;
                    t.stride[2]=1; t.stride[1]=V; t.stride[0]=H*V; break;
            case 3: case 4: t.rank = 2; t.shape[0]=T; t.shape[1]=H; t.stride[1]=1; t.stride[0]=H; break;
            case 5: case 6: t.rank = 1; t.shape[0]=H; t.stride[0]=1; break;
            case 7: t.rank = 4; t.shape[0]=SLOTS; t.shape[1]=H; t.shape[2]=V; t.shape[3]=K;
                    t.stride[3]=1; t.stride[2]=K; t.stride[1]=V*K; t.stride[0]=H*V*K; break;
            case 8: t.rank = 2; t.shape[0]=1; t.shape[1]=T; t.stride[1]=1; t.stride[0]=T; break;
            case 9: t.rank = 1; t.shape[0]=1; t.stride[0]=1; break;
            case 10: t.rank = 1; t.shape[0]=2; t.stride[0]=1; break;
            case 11: t.rank = 3; t.shape[0]=T; t.shape[1]=H; t.shape[2]=V;
                    t.stride[2]=1; t.stride[1]=V; t.stride[0]=H*V; break;
            case 12: t.rank = 1; t.shape[0]=V; t.stride[0]=1; break;
            default: t.rank = 3; t.shape[0]=T; t.shape[1]=H; t.shape[2]=V;
                     t.stride[2]=1; t.stride[1]=V; t.stride[0]=H*V; break;
        }
    }
    c.t[14] = RadTensor{};   // o_q absent
    c.t[15] = RadTensor{};   // o_scale absent
    return 0;
}

/* gdn_conv_recurrent_update: the conv's inputs (as build_gdn_conv_update) then the recurrence's
 * minus q, k and v (as build_gdn_recurrent), one geometry across both halves.
 * SL = T + W - 2: the op needs SL - (W - 2) >= tokens per sequence; SL = 4 overflowed the
 * rolling window into the next channel and made conv_state race (found 2026-11-29). */
static int build_gdn_conv_recurrent(Case& c, const RadOpSchema* s) {
    const long long T = 4, Hg = 2, H = 4, K = 128, V = 128, W = 4, SL = 6, SLOTS = 2;
    const long long units = 2 * Hg + H, XD = units * K;
    const bool tree = s->n_operands == 19;
    if (s->n_operands != 18 && !tree) {
        fail("gdn_conv_recurrent_update: the schema has %d operands, not 18 or 19", s->n_operands);
        return 1;
    }
    c.n_p = 0;
    const RadParam pp[] = { { "q_len", RAD_P_INT, T, 0, nullptr, 0.0 },
                            { "head_k", RAD_P_INT, K, 0, nullptr, 0.0 },
                            { "head_v", RAD_P_INT, V, 0, nullptr, 0.0 },
                            { "conv_width", RAD_P_INT, W, 0, nullptr, 0.0 },
                            { "eps", RAD_P_F64, 0, 0, nullptr, 1e-6 } };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;
    /* The tree form is anchor-only: the state cache holds the committed state and the replay
     * factors this step's rows write. */
    if (tree) c.p[c.n_p++] = RadParam{ "state_form", RAD_P_STR, 0, 0, "anchor", 0.0 };

    uint32_t st = 0x5C1D8E3Fu;
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return (float)((st >> 8) & 0xffffu) / 65536.0f; };

    std::vector<uint16_t> hx(T * XD), hw(XD * W), hb(XD);
    for (auto& x : hx) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    for (auto& x : hw) x = f32_to_bf16((rndf() - 0.5f) * 0.5f);
    for (auto& x : hb) x = f32_to_bf16((rndf() - 0.5f) * 0.2f);
    std::vector<uint16_t> hcs(XD * SL, 0);
    for (auto& x : hcs) x = f32_to_bf16((rndf() - 0.5f) * 2.0f);
    std::vector<uint16_t> ha(T * H), hbb(T * H), hz(T * H * V);
    for (auto& x : ha) x = f32_to_bf16((rndf() - 0.5f) * 4.0f);
    for (auto& x : hbb) x = f32_to_bf16((rndf() - 0.5f) * 4.0f);
    for (auto& x : hz) x = f32_to_bf16((rndf() - 0.5f) * 4.0f);
    std::vector<float> halog(H), hdtb(H), hstate(SLOTS * H * V * K), hnw(V);
    for (auto& x : halog) x = logf(0.1f + rndf());
    for (auto& x : hdtb)  x = (rndf() - 0.5f) * 4.0f;
    for (auto& x : hstate) x = (rndf() - 0.5f) * 0.1f;
    /* The tree form is anchor: slot 0 is the committed state, slot 1 the records the step's
     * num_accepted = 1 replay. Zero the records, so the replay is the handover out of an empty
     * prefill and both sides start from slot 0 exactly. */
    if (tree)
        for (size_t i = (size_t)(H * V * K); i < hstate.size(); ++i) hstate[i] = 0.0f;
    for (auto& x : hnw)    x = (rndf() - 0.5f) * 2.0f;
    std::vector<uint16_t> ho(T * H * V, 0x7fc0u);
    const int cidxv[1] = { 0 }, sidxv[T] = { 0, 0, 1, 1 };
    /* The anchor form names six columns a sequence: three anchor pages and three factor copies
     * (one slot each here), so its state index carries six entries a sequence. */
    const int sidxt[6] = { 0, 0, 0, 1, 1, 1 };
    /* num_accepted counts from 1 (docs/OPS.md): the window's history is read at column
     * num_accepted - 1, so 1 is the handover out of a prefill. */
    const int nav[1] = { 1 };
    const int cuv[2] = { 0, (int)T };

    struct { uint32_t dt; long long nel; } qd[18] = {
        { RAD_BF16, T * XD },        // x
        { RAD_BF16, XD * W },        // conv_w
        { RAD_BF16, XD },            // conv_b
        { RAD_BF16, XD * SL },       // conv_state [XD, 1, SL]
        { RAD_I32,  1 },             // conv_idx
        { RAD_BF16, T * H },         // a
        { RAD_BF16, T * H },         // b
        { RAD_F32,  H },             // A_log
        { RAD_F32,  H },             // dt_bias
        { RAD_F32,  SLOTS * H * V * K },  // state
        { RAD_I32,  tree ? 6 : T },  // state_idx [1, T], or [1, 6] under the tree's anchor form
        { RAD_I32,  1 },             // num_accepted
        { RAD_I32,  2 },             // cu
        { RAD_BF16, T * H * V },     // z
        { RAD_F32,  V },             // norm_w
        { RAD_BF16, T * H * V },     // o
        { RAD_I8,   0 },             // o_q: absent
        { RAD_F32,  0 }              // o_scale: absent
    };
    for (int o = 0; o < 16; ++o) {
        const size_t bytes = (size_t)qd[o].nel * dt_bytes(qd[o].dt);
        void* d = nullptr;
        if (hipMalloc(&d, bytes) != hipSuccess) { fail("gdn_conv_recurrent: hipMalloc(%zu) failed",
                                                       bytes); return 1; }
        c.dev.push_back(d);
        switch (o) {
            case 0: std::memcpy(d, hx.data(), bytes); break;
            case 1: std::memcpy(d, hw.data(), bytes); break;
            case 2: std::memcpy(d, hb.data(), bytes); break;
            case 3: std::memcpy(d, hcs.data(), bytes); break;
            case 4: std::memcpy(d, cidxv, sizeof cidxv); break;
            case 5: std::memcpy(d, ha.data(), bytes); break;
            case 6: std::memcpy(d, hbb.data(), bytes); break;
            case 7: std::memcpy(d, halog.data(), bytes); break;
            case 8: std::memcpy(d, hdtb.data(), bytes); break;
            case 9: std::memcpy(d, hstate.data(), bytes); break;
            case 10: std::memcpy(d, tree ? (const void*)sidxt : (const void*)sidxv,
                                 sizeof(int) * (size_t)(tree ? 6 : T)); break;
            case 11: std::memcpy(d, nav, sizeof nav); break;
            case 12: std::memcpy(d, cuv, sizeof cuv); break;
            case 13: std::memcpy(d, hz.data(), bytes); break;
            case 14: std::memcpy(d, hnw.data(), bytes); break;
            default: std::memcpy(d, ho.data(), bytes); break;
        }
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.dtype = qd[o].dt;
        switch (o) {
            case 0: t.rank = 2; t.shape[0] = T; t.shape[1] = XD; t.stride[1] = 1; t.stride[0] = XD; break;
            case 1: t.rank = 2; t.shape[0] = XD; t.shape[1] = W; t.stride[1] = 1; t.stride[0] = W; break;
            case 2: t.rank = 1; t.shape[0] = XD; t.stride[0] = 1; break;
            case 3: t.rank = 3; t.shape[0] = XD; t.shape[1] = 1; t.shape[2] = SL;
                    t.stride[2] = 1; t.stride[1] = SL; t.stride[0] = SL; break;
            case 4: t.rank = 1; t.shape[0] = 1; t.stride[0] = 1; break;
            case 5: case 6: t.rank = 2; t.shape[0] = T; t.shape[1] = H; t.stride[1] = 1; t.stride[0] = H; break;
            case 7: case 8: t.rank = 1; t.shape[0] = H; t.stride[0] = 1; break;
            case 9: t.rank = 4; t.shape[0] = SLOTS; t.shape[1] = H; t.shape[2] = V; t.shape[3] = K;
                    t.stride[3] = 1; t.stride[2] = K; t.stride[1] = V * K; t.stride[0] = H * V * K; break;
            case 10: t.rank = 2; t.shape[0] = 1; t.shape[1] = tree ? 6 : T;
                     t.stride[1] = 1; t.stride[0] = t.shape[1]; break;
            case 11: t.rank = 1; t.shape[0] = 1; t.stride[0] = 1; break;
            case 12: t.rank = 1; t.shape[0] = 2; t.stride[0] = 1; break;
            case 13: t.rank = 3; t.shape[0] = T; t.shape[1] = H; t.shape[2] = V;
                     t.stride[2] = 1; t.stride[1] = V; t.stride[0] = H * V; break;
            case 14: t.rank = 1; t.shape[0] = V; t.stride[0] = 1; break;
            default: t.rank = 3; t.shape[0] = T; t.shape[1] = H; t.shape[2] = V;
                     t.stride[2] = 1; t.stride[1] = V; t.stride[0] = H * V; break;
        }
    }
    c.t[16] = RadTensor{};   // o_q absent
    c.t[17] = RadTensor{};   // o_scale absent
    /* The had schema requires the codes and their per-128 group scale. Build them only for it,
     * so the unfused schema keeps its optional slots absent. */
    if (s->op && std::strstr(s->op, "_had")) {
        const long long qn = T * H * V, sn = T * H * V / 128;
        void* dq = nullptr;
        void* ds = nullptr;
        if (hipMalloc(&dq, (size_t)qn) != hipSuccess ||
            hipMalloc(&ds, (size_t)sn * sizeof(float)) != hipSuccess) {
            fail("gdn_conv_recurrent had: hipMalloc failed"); return 1;
        }
        std::vector<uint8_t> hq((size_t)qn, 0);
        std::vector<float> hs((size_t)sn, 0.0f);
        if (hipMemcpy(dq, hq.data(), (size_t)qn, hipMemcpyHostToDevice) != hipSuccess ||
            hipMemcpy(ds, hs.data(), (size_t)sn * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            fail("gdn_conv_recurrent had: hipMemcpy failed"); return 1;
        }
        c.dev.push_back(dq);
        c.dev.push_back(ds);
        c.t[16] = RadTensor{};
        c.t[16].data = dq; c.t[16].dtype = RAD_I8;
        c.t[16].rank = 2; c.t[16].shape[0] = T; c.t[16].shape[1] = H * V;
        c.t[16].stride[1] = 1; c.t[16].stride[0] = H * V;
        c.t[17] = RadTensor{};
        c.t[17].data = ds; c.t[17].dtype = RAD_F32;
        c.t[17].rank = 2; c.t[17].shape[0] = T; c.t[17].shape[1] = H * V / 128;
        c.t[17].stride[1] = 1; c.t[17].stride[0] = H * V / 128;
    }
    /* The tree schema's last operand: a 16-node heap tree's first T rows, parent[t] = (t-1)/2
     * with row 0 at the committed state (-1). */
    if (tree) {
        int par[16];
        for (int t = 0; t < 16; ++t) par[t] = t == 0 ? -1 : (t - 1) / 2;
        void* dpar = nullptr;
        if (hipMalloc(&dpar, sizeof par) != hipSuccess) {
            fail("gdn_conv_recurrent tree: hipMalloc(spec_parent) failed"); return 1;
        }
        c.dev.push_back(dpar);
        if (hipMemcpy(dpar, par, sizeof par, hipMemcpyHostToDevice) != hipSuccess) {
            fail("gdn_conv_recurrent tree: hipMemcpy(spec_parent) failed"); return 1;
        }
        c.t[18] = RadTensor{};
        c.t[18].data = dpar; c.t[18].dtype = RAD_I32;
        c.t[18].rank = 1; c.t[18].shape[0] = T; c.t[18].stride[0] = 1;
    }
    return 0;
}

/* ---- logits_gemm_i8: the head and its case ---------------------------------------------------
 * A random int8 head, [N, K] codes in -127..127 and a bf16 scale per row per 128 columns, put
 * through the row's own layout and relayout hooks (dlsym'd: the plugin exports them) into the
 * stored form the kernel reads: each row is K codes, K/128 scales, zeros to a 16-byte multiple. */
static int i8_head(long long N, long long K, uint32_t seed, std::vector<int8_t>& codes,
                   std::vector<uint16_t>& scales, std::vector<uint8_t>& stored) {
    const long long G = K / 128;
    codes.assign((size_t)(N * K), 0);
    scales.assign((size_t)(N * G), 0);
    uint32_t st = seed;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return (st >> 8) & 0xffffu; };
    for (auto& q : codes) q = (int8_t)((int)(rnd() % 255u) - 127);
    for (auto& v : scales) v = f32_to_bf16(0.002f + 0.004f * (float)rnd() / 65536.0f);

    RadEncoding e;
    std::memset(&e, 0, sizeof e);
    rad_enc_copy_str(e.scheme, "affine");
    e.n_planes = 2;
    rad_enc_copy_str(e.plane[0].role, "codes");
    e.plane[0].dtype = RAD_I8; e.plane[0].kind = RAD_PLANE_TILED;
    e.plane[0].block[0] = 1; e.plane[0].block[1] = 1;
    rad_enc_copy_str(e.plane[1].role, "scale");
    e.plane[1].dtype = RAD_BF16; e.plane[1].kind = RAD_PLANE_TILED;
    e.plane[1].block[0] = 1; e.plane[1].block[1] = 128;
    const int sel[2] = { 0, 1 };
    RadTensor pl[2] = {};
    pl[0].data = codes.data(); pl[0].dtype = RAD_I8; pl[0].rank = 2;
    pl[0].shape[0] = N; pl[0].shape[1] = K; pl[0].stride[0] = K; pl[0].stride[1] = 1;
    pl[1].data = scales.data(); pl[1].dtype = RAD_BF16; pl[1].rank = 2;
    pl[1].shape[0] = N; pl[1].shape[1] = G; pl[1].stride[0] = G; pl[1].stride[1] = 1;
    const RadParam pp[] = { { "n_vocab", RAD_P_INT, N, 0, nullptr, 0.0 },
                            { "n_embd", RAD_P_INT, K, 0, nullptr, 0.0 } };

    typedef int (*LayFn)(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, RadLayout*);
    typedef int (*RelFn)(const RadParam*, int, int, const RadEncoding*, const int*,
                         const RadTensor*, int, void*, int64_t);
    auto lay = (LayFn)dlsym(g_h, "r3d_layout_i8_logits");
    auto rel = (RelFn)dlsym(g_h, "r3d_relayout_i8_logits");
    if (!lay || !rel) { fail("logits_gemm_i8: the layout hooks are not exported"); return 1; }
    RadLayout L;
    std::memset(&L, 0, sizeof L);
    int rc = lay(pp, 2, 1, &e, sel, pl, 2, &L);
    if (rc != RAD_OK) { fail("logits_gemm_i8: the layout hook returned %d at N=%lld K=%lld", rc, N, K); return 1; }
    const long long rb = ((K + 2 * G) + 15) & ~15LL;
    if (L.bytes != N * rb) { fail("logits_gemm_i8: the layout says %lld bytes, the row form is %lld",
                                 (long long)L.bytes, N * rb); return 1; }
    stored.assign((size_t)L.bytes, 0xEE);
    rc = rel(pp, 2, 1, &e, sel, pl, 2, stored.data(), L.bytes);
    if (rc != RAD_OK) { fail("logits_gemm_i8: the relayout returned %d", rc); return 1; }
    return 0;
}

static int build_logits_i8(Case& c, const RadOpSchema* s) {
    const long long M = 8, N = 1000, K = 640;
    if (s->n_operands != 3) { fail("logits_gemm_i8: the schema has %d operands, not 3", s->n_operands); return 1; }
    c.n_p = 0;
    const RadParam pp[] = { { "M", RAD_P_INT, M, 0, nullptr, 0.0 },
                            { "n_vocab", RAD_P_INT, N, 0, nullptr, 0.0 },
                            { "n_embd", RAD_P_INT, K, 0, nullptr, 0.0 },
                            { "dtype", RAD_P_STR, 0, 0, "bf16", 0.0 } };
    for (const RadParam& q : pp) c.p[c.n_p++] = q;
    std::vector<int8_t> codes;
    std::vector<uint16_t> scales;
    std::vector<uint8_t> stored;
    if (i8_head(N, K, 0x07D8u, codes, scales, stored)) return 1;
    const long long rb = (long long)(stored.size() / (size_t)N);
    std::vector<uint16_t> hx((size_t)(M * K));
    uint32_t st = 0x07D9u;
    for (auto& v : hx) { st = st * 1664525u + 1013904223u;
                         v = f32_to_bf16((float)((st >> 8) & 0xffffu) / 65536.0f - 0.5f); }
    std::vector<uint8_t> hy((size_t)(M * N * 4), 0xFF);   /* f32 NaN: an unlaunched shim shows */
    const void* src[3] = { hx.data(), stored.data(), hy.data() };
    const size_t nb[3] = { hx.size() * 2, stored.size(), hy.size() };
    for (int o = 0; o < 3; ++o) {
        void* d = nullptr;
        if (hipMalloc(&d, nb[o]) != hipSuccess) { fail("logits_gemm_i8: hipMalloc(%zu) failed", nb[o]); return 1; }
        c.dev.push_back(d);
        if (hipMemcpy(d, src[o], nb[o], hipMemcpyHostToDevice) != hipSuccess) { fail("logits_gemm_i8: hipMemcpy failed"); return 1; }
        RadTensor& t = c.t[o];
        t = RadTensor{};
        t.data = d; t.rank = 2; t.stride[1] = 1;
        if (o == 0) { t.dtype = RAD_BF16; t.shape[0] = M; t.shape[1] = K; t.stride[0] = K; }
        if (o == 1) { t.dtype = RAD_I8;   t.shape[0] = N; t.shape[1] = rb; t.stride[0] = rb; }
        if (o == 2) { t.dtype = RAD_F32;  t.shape[0] = M; t.shape[1] = N; t.stride[0] = N; }
    }
    return 0;
}

static int run_row(int i) {
    const RadKernelInfo* k = row_at(i);
    if (!k) return 1;
    std::printf("== %s (%s)\n", k->name, k->op);
    if (is_expert_iqr_row(k->name)) {
        skip("packed expert tables require the r3d_moe_iqr_host and r3d_moe_iqr_gpu fixtures");
        return 0;
    }
    if (is_moe_gemm_iqr_row(k->name)) {
        if (!std::strcmp(k->name, "moe_gemm_iqr_mod4"))
            skip("IQR expert tables need the row's relayout hooks; run by value in check_moe_mod4_numerics()");
        else
            skip("IQR expert tables need the row's relayout hooks; run by value in check_moe_iqr_numerics()");
        return 0;
    }
    if (is_head_iqr_row(k->name)) {
        skip(std::strcmp(k->name, "logits_gemm_iqr")
                 ? "packed tables need the IQR relayout; covered by r3dh_iqr_head_device_test_card"
                 : "packed codes need the IQR relayout; run by value in check_gemm_logits_numerics()");
        return 0;
    }
#ifndef RAD_HAVE_HIP
    (void)i;
    skip("built without the HIP runtime: no device run");
    return 0;
#else
    /* No device is a skip, not a failure: build machines and CI run the static phase alone. */
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        skip("no device visible");
        return 0;
    }
    if (is_dense_iqr_row(k->name)) {
        skip("canonical operands require trellis relayout; covered by r3d_iqr_device_test_card and r3dh_iqr_layout_test");
        return 0;
    }
    const int hand = k->opd_shape && 0 != std::strcmp(k->name, "dflash_conv_t2_g16_bf16") ? 0
        : (0 == std::strcmp(k->name, "gemm_nt_q_w2a8_m16")) ? 1
        : (0 == std::strcmp(k->name, "gemm_nt_q_w4a16asym_m64")) ? 3
        : (0 == std::strcmp(k->name, "gemm_nt_q_w5a16_m64")) ? 4
        : (0 == std::strcmp(k->name, "gdn_kkt_solve_c64")) ? 5
        : (0 == std::strcmp(k->name, "gdn_chunk_scan_k128_v128_c64")) ? 6
        : (0 == std::strcmp(k->name, "gdn_gated_rmsnorm_h128")) ? 7
        : (0 == std::strcmp(k->name, "gdn_gated_norm_had_quant_i8")) ? 8
        : (0 == std::strcmp(k->name, "gdn_conv_prep_w4_h128")) ? 9
        : (0 == std::strcmp(k->name, "gdn_conv_update_w4_h128")) ? 10
        : (0 == std::strcmp(k->name, "causal_conv1d_bf16")) ? 24
        : (0 == std::strcmp(k->name, "gdn_recurrent_update_k128_v128")) ? 11
        : (0 == std::strcmp(k->name, "gdn_conv_recurrent_update_k128_v128")) ? 23
        : (0 == std::strcmp(k->name, "gdn_conv_recurrent_update_had_k128_v128_bf16")) ? 23
        : (0 == std::strcmp(k->name, "gdn_conv_recurrent_update_tree_k128_v128_bf16")) ? 23
        : (0 == std::strcmp(k->name, "gdn_conv_recurrent_update_had_tree_k128_v128_bf16")) ? 23
        : (0 == std::strcmp(k->name, "expert_scale_bf16")) ? 12
        : (0 == std::strcmp(k->name, "moe_router_topk_bf16")) ? 13
        : (0 == std::strcmp(k->name, "moe_scatter_small")) ? 14
        : (0 == std::strcmp(k->name, "moe_scatter_halo")) ? 14
        : (0 == std::strcmp(k->name, "moe_gemm_q_e4m3")) ? 15
        : (0 == std::strcmp(k->name, "moe_gemm_bf16")) ? 16
        : (0 == std::strcmp(k->name, "moe_gemm_mxfp4a8")) ? 17
        : (0 == std::strcmp(k->name, "moe_router_topk_scatter")) ? 18
        : (0 == std::strcmp(k->name, "moe_router_sigmoid_topk")) ? 19
        : (0 == std::strcmp(k->name, "moe_gather")) ? 21
        : (0 == std::strcmp(k->name, "moe_gather_halo")) ? 21
        : (0 == std::strcmp(k->name, "moe_gemm_w4a8")) ? 22
        : (0 == std::strcmp(k->name, "logits_gemm_i8")) ? 25
        : (0 == std::strcmp(k->name, "moe_gemm_i8a8")) ? 26
        : (0 == std::strcmp(k->name, "iota")) ? 27
        : (0 == std::strcmp(k->name, "moe_gemm_w4nl")) ? 28
        : (0 == std::strcmp(k->name, "dflash_conv_t2_g16_bf16")) ? 29
        : (0 == std::strcmp(k->name, "gemm_nt_q_w2a8_halo")) ? 30
        : (0 == std::strcmp(k->name, "mla_expand_paged_bf16")) ? 31
        : (0 == std::strcmp(k->name, "dsa_token_score_fp8")) ? 32
        : (0 == std::strcmp(k->name, "mla_attn_sparse_i8")) ? 33
        : (0 == std::strcmp(k->name, "moe_scatter_inv_i32")) ? 34
        : (0 == std::strcmp(k->name, "moe_gather_inv_bf16")) ? 35
        : (0 == std::strcmp(k->name, "gemm_bf16_nt_multi")) ? 36
        : 2;
    if (hand == 2) { skip("no operand description, so no buffers to build"); return 0; }
    const RadOpSchema* s = find_schema(k->op);
    if (!s) { fail("no schema for '%s'", k->op); return 1; }

    Case c;
    make_params(c, k, s);
    RadArgs a{};
    a.p = c.p;
    a.n_p = c.n_p;

    if (hand) {
        const int rc = hand == 1 ? build_w2a8(c, s)
                        : hand == 3 ? build_w4a16asym(c, s)
                        : hand == 4 ? build_w5a16(c, s)
                        : hand == 5 ? build_gdn_kkt(c, s)
                        : hand == 7 ? build_gdn_gated_rmsnorm(c, s)
                        : hand == 8 ? build_gdn_gated_norm_hq(c, s)
                        : hand == 9 ? build_gdn_conv_prep(c, s)
                        : hand == 10 ? build_gdn_conv_update(c, s)
                        : hand == 24 ? build_causal_conv1d(c, s)
                        : hand == 11 ? build_gdn_recurrent(c, s)
                        : hand == 23 ? build_gdn_conv_recurrent(c, s)
                        : hand == 12 ? build_expert_scale(c, s)
                        : hand == 13 ? build_moe_router_topk(c, s)
                        : hand == 14 ? build_moe_scatter(c, s)
                        : hand == 15 ? build_moe_gemm_q(c, s)
                        : hand == 16 ? build_moe_gemm_bf16(c, s)
                        : hand == 17 ? build_moe_gemm_mxfp4a8(c, s)
                        : hand == 18 ? build_moe_router_scatter(c, s)
                        : hand == 19 ? build_moe_router_sigmoid(c, s)
                        : hand == 21 ? build_moe_gather(c, s, 0)
                        : hand == 22 ? build_moe_gemm_w4a8(c, s)
                        : hand == 25 ? build_logits_i8(c, s)
                        : hand == 26 ? build_moe_gemm_i8a8(c, s)
                        : hand == 27 ? build_iota(c, s)
                        : hand == 28 ? build_moe_gemm_w4nl(c, s)
                        : hand == 29 ? build_dflash_conv(c, s)
                        : hand == 30 ? build_w2a8_halo(c, s)
                        : hand == 34 ? build_moe_scatter_inv(c, s)
                        : hand == 35 ? build_moe_gather(c, s, 1, "none")
                        : hand == 36 ? build_gemm_nt_multi(c, s)
                        : build_gdn_chunk_scan(c, s);
        if (rc) return 1;
        /* A hand builder sets its own parameter list (the model's band, or a form the row
         * needs); that list is the one the launch must see. */
        a.n_p = c.n_p;
        goto launched;
    }
    for (int o = 0; o < s->n_operands && o < MAX_OPD; ++o) {
        RadOpdDesc d{};
        const int st = k->opd_shape(c.p, c.n_p, o, &d);
        if (st != RAD_OK) { skip("operand %d: the description declines this geometry (%d)", o, st);
                            return 0; }
        RadTensor t{};
        if (d.flags & RAD_OPD_F_ABSENT) { c.t[o] = t; continue; }
        long long nel = 1;
        for (uint32_t r = 0; r < d.rank; ++r) nel *= d.shape[r];
        t.dtype = d.dtype;
        t.rank = d.rank;
        for (uint32_t r = 0; r < d.rank; ++r) t.shape[r] = d.shape[r];
        /* Sub-byte dtypes count elements, not bytes: fp4_e2m1 packs two a byte. */
        const size_t bytes = d.dtype == RAD_U2 ? (size_t)(nel / 4)
                         : (d.dtype == RAD_U4 || d.dtype == RAD_I4 || d.dtype == RAD_FP4E2M1)
                             ? (size_t)(nel / 2)
                         : (size_t)nel * dt_bytes(d.dtype);
        std::vector<uint8_t> h(bytes ? bytes : 1);
        fill_plane(d, h.data(), (size_t)nel, 0x9E3779B9u + (uint32_t)o * 7919u);
        /* TODO: pre-fill output planes with the dtype's NaN, to catch a shim that returns RAD_OK
         * without launching. Doing so makes `quant_act_i8_bf16` and `sample_logprobs_f32` die on
         * signal 11 in the spawned child (both pass with `--case`); both write planes the
         * reference pads. build_w2a8 already NaN-fills its output. */
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) { fail("hipMalloc(%zu) failed", bytes); return 1; }
        c.dev.push_back(p);
        if (hipMemcpy(p, h.data(), bytes, hipMemcpyHostToDevice) != hipSuccess) {
            fail("hipMemcpy in failed"); return 1;
        }
        t.data = p;
        long long acc = 1;
        for (int r = (int)t.rank - 1; r >= 0; --r) { t.stride[r] = acc; acc *= t.shape[r]; }
        c.t[o] = t;
    }
launched:
    a.t = c.t;
    a.n_t = s->n_operands;

    /* The scratch the row asked for, at this geometry, if it asks for any. */
    void* scratch = nullptr;
    if (k->scratch) {
        const int64_t bytes = k->scratch(&a);
        if (bytes > 0 && hipMalloc(&scratch, (size_t)bytes) == hipSuccess) {
            (void)hipMemset(scratch, 0, (size_t)bytes);
            a.scratch = scratch;
            a.scratch_bytes = bytes;
        } else if (bytes > 0) {
            fail("the row wants %lld scratch bytes and none could be allocated",
                 (long long)bytes);
            return 1;
        }
    }

    const int rc = k->launch(&a, nullptr);
    const hipError_t le = hipGetLastError();
    const int sync = (int)hipDeviceSynchronize();
    int ret = 0;
    if (rc == RAD_E_UNSUPPORTED || rc == RAD_E_INVAL || rc == RAD_E_SHAPE ||
        rc == RAD_E_DTYPE) {
        skip("the shim declines this geometry (%d)", rc);
    } else if (rc != RAD_OK) {
        fail("launch returned %d", rc);
        /* Print the geometry, since the return code alone does not say what the shim was given. */
        for (int i = 0; i < c.n_p; ++i)
            if (c.p[i].kind == RAD_P_STR)
                std::printf("   param %s = %s\n", c.p[i].key, c.p[i].sval ? c.p[i].sval : "(null)");
            else
                std::printf("   param %s = %lld\n", c.p[i].key, c.p[i].ival);
        for (int o = 0; o < s->n_operands; ++o) {
            const RadTensor& t = c.t[o];
            std::printf("   operand %d '%s' dt=%u rank=%u data=%p", o, s->operands[o].name,
                        t.dtype, t.rank, t.data);
            for (uint32_t r = 0; r < t.rank; ++r) std::printf(" %lld/%lld", (long long)t.shape[r], (long long)t.stride[r]);
            std::printf("\n");
        }
        ret = 1;
    } else if (le != hipSuccess || sync != hipSuccess) {
        fail("the kernel faulted (last error %d, sync %d)", (int)le, sync);
        ret = 1;
    } else {
        int outs = 0;
        for (int o = 0; o < s->n_operands && !ret; ++o) {
            if (s->operands[o].role == RAD_OPD_IN) continue;
            const RadTensor& t = c.t[o];
            if (!t.data) continue;
            /* A joined plane is pinned host memory holding the container's bytes, not the row's
             * output: nothing to read back. */
            if (std::find(c.host.begin(), c.host.end(), t.data) != c.host.end()) continue;
            ++outs;
            long long nel = 1;
            for (uint32_t r = 0; r < t.rank; ++r) nel *= t.shape[r];
            /* Sub-byte planes are counted in codes, not bytes (a U2 code is a quarter byte). */
            const size_t bytes = t.dtype == RAD_U2 ? (size_t)(nel / 4)
                             : (t.dtype == RAD_U4 || t.dtype == RAD_I4 || t.dtype == RAD_FP4E2M1)
                                 ? (size_t)(nel / 2)
                             : (size_t)nel * dt_bytes(t.dtype);
            std::vector<uint8_t> h(bytes);
            if (hipMemcpy(h.data(), t.data, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                fail("hipMemcpy out failed: operand %d ('%s'), %zu bytes", o, s->operands[o].name,
                     bytes); ret = 1; break;
            }
            int nan = 0, big = 0;
            for (long long e = 0; e < nel; ++e) {
                float v;
                switch (t.dtype) {
                    case RAD_F32:   v = *(const float*)(h.data() + e * 4); break;
                    case RAD_BF16:  v = bf16_to_f32(*(const uint16_t*)(h.data() + e * 2)); break;
                    case RAD_F16:   v = f16_to_f32(*(const uint16_t*)(h.data() + e * 2)); break;
                    case RAD_F8E4M3: v = e4m3_to_f32(h.data()[e]); break;
                    default: continue;
                }
                if (v != v) ++nan;
                else if (!(v > -1e31f && v < 1e31f)) ++big;
            }
            /* -infinity is the sampler's contract (a dropped or unfilled candidate, a masked or
             * banned logit, an unfilled row_topk slot); a NaN is always a failure. */
            const bool sentinel = (k->family && 0 == std::strcmp(k->family, "sample")) ||
                                  (k->op && 0 == std::strcmp(k->op, "row_topk"));
            /* Two planes are padded to the reference's grid: `asum`, the int8 activation's row sums on
             * a 16-row grid, and `stats`. The row leaves the pad unwritten, so a NaN there is not
             * the row's work. Named planes only; NaN anywhere else is a failure. */
            const bool padded = s->operands[o].name &&
                (0 == std::strcmp(s->operands[o].name, "asum") ||
                 0 == std::strcmp(s->operands[o].name, "stats"));
            if (nan && padded) {
                ok("ran, %d output plane%s read back with %d pad NaN of %lld on '%s' (the "
                   "reference's grid, not the row's work)", outs, outs == 1 ? "" : "s", nan,
                   nel, s->operands[o].name);
            } else if (nan) { fail("operand %d ('%s'): %d NaN of %lld", o, s->operands[o].name, nan,
                            nel); ret = 1; }
            else if (big && !sentinel) {
                fail("operand %d ('%s'): %d non-finite of %lld", o, s->operands[o].name, big, nel);
                ret = 1;
            } else if (big) {
                ok("ran, %d output plane%s read back with %d sentinel%s of %lld on '%s' (the "
                   "contract's -inf)", outs, outs == 1 ? "" : "s", big, big == 1 ? "" : "s", nel,
                   s->operands[o].name);
            }
        }
        if (!ret) ok("ran, %d output plane%s read back finite", outs, outs == 1 ? "" : "s");

        /* The implementation arms. A row that declared an `impl` axis has a second kernel the
         * default run never touches, and the engine's own way of reaching it is to append the
         * chosen point to RadArgs::p -- which is what this pass does: the same buffers, the same
         * fill, the arm's launch, the same finiteness read-back. An arm that faults, declines a
         * geometry the dot2 arm serves, or leaves a NaN is a failure here, not at a tune run. */
        for (int t = 0; t < k->n_tunables && !ret; ++t) {
            if (!k->tunables[t].key || std::strcmp(k->tunables[t].key, "impl")) continue;
            // impl=1, and sk=1 where the row has a split-K axis: the WMMA arm's ladder would
            // pick a wide sk that needs a scratch buffer, which this probe does not carry.
            // sk=1 is a valid point on every axis that has one. The original parameters are
            // kept: a shim that reads N / K from them must see the same geometry.
            RadParam extra = { "impl", RAD_P_INT, 1, 0, nullptr, 0.0 };
            RadArgs a2 = a;
            static RadParam extra_p[64];
            int np = 0;
            for (int u = 0; u < a.n_p && np < 60; ++u) extra_p[np++] = a.p[u];
            extra_p[np++] = extra;
            for (int u = 0; u < k->n_tunables; ++u)
                if (k->tunables[u].key && !std::strcmp(k->tunables[u].key, "sk"))
                    extra_p[np++] = (RadParam){ "sk", RAD_P_INT, 1, 0, nullptr, 0.0 };
            a2.p = extra_p;
            a2.n_p = np;
            const int rc2 = k->launch(&a2, nullptr);
            if (rc2 != RAD_OK) {
                fail("the impl=1 arm declined the geometry the default serves (%d)", rc2);
                ret = 1;
            } else {
                const hipError_t le2 = hipGetLastError();
                const int sync2 = (int)hipDeviceSynchronize();
                if (le2 != hipSuccess || sync2 != hipSuccess) {
                    fail("the impl=1 arm faulted (last error %d, sync %d)", (int)le2, (int)sync2);
                    ret = 1;
                } else {
                    int nan = 0, big = 0, outs2 = 0;
                    for (int o = 0; o < s->n_operands && !ret; ++o) {
                        if (s->operands[o].role == RAD_OPD_IN) continue;
                        const RadTensor& t2 = c.t[o];
                        if (!t2.data) continue;
                        if (std::find(c.host.begin(), c.host.end(), t2.data) != c.host.end())
                            continue;
                        ++outs2;
                        long long nel = 1;
                        for (uint32_t r = 0; r < t2.rank; ++r) nel *= t2.shape[r];
                        const size_t bytes = t2.dtype == RAD_U2 ? (size_t)(nel / 4)
                                       : (t2.dtype == RAD_U4 || t2.dtype == RAD_I4 ||
                                          t2.dtype == RAD_FP4E2M1)
                                           ? (size_t)(nel / 2)
                                           : (size_t)nel * dt_bytes(t2.dtype);
                        std::vector<uint8_t> h(bytes);
                        if (hipMemcpy(h.data(), t2.data, bytes, hipMemcpyDeviceToHost) !=
                            hipSuccess) {
                            fail("impl=1 read-back failed on operand %d", o);
                            ret = 1;
                            break;
                        }
                        for (long long e = 0; e < nel; ++e) {
                            float v = 0.f;
                            switch (t2.dtype) {
                                case RAD_F32:   v = *(const float*)(h.data() + e * 4); break;
                                case RAD_BF16:  v = bf16_to_f32(*(const uint16_t*)(h.data() + e * 2)); break;
                                case RAD_F16:   v = f16_to_f32(*(const uint16_t*)(h.data() + e * 2)); break;
                                case RAD_F8E4M3: v = e4m3_to_f32(h.data()[e]); break;
                                default: continue;
                            }
                            if (v != v) ++nan;
                            else if (!(v > -1e31f && v < 1e31f)) ++big;
                        }
                        if (nan) { fail("impl=1 arm, operand %d: %d NaN of %lld", o, nan, nel);
                                   ret = 1; }
                    }
                    if (!ret)
                        ok("impl=1 arm ran, %d output plane%s read back finite", outs2,
                           outs2 == 1 ? "" : "s");
                }
            }
        }
    }

    if (scratch) (void)hipFree(scratch);
    for (void* p : c.dev) {
        if (std::find(c.host.begin(), c.host.end(), p) != c.host.end()) (void)hipHostFree(p);
        else (void)hipFree(p);
    }
    return ret;
#endif
}

/* ================================================================== main */
/* ================================================================== the grouped GEMMs, by value
 *
 * The row cases above check that each MoE GEMM runs and writes finite planes; this checks what it
 * writes. A routed batch (random ids, some outside the local slice and so dropped, stably sorted
 * by expert as moe_scatter sorts them) runs through moe_gemm at bf16 and moe_gemm_q at fp8a8f32
 * (every impl arm) and mxfp4a8, in both a_orders, with the experts as the engine hands them: a
 * device table of one pointer per expert (stride[0] 0), even and odd experts in separate classes.
 * N is not a multiple of the 128-column block, so the tail block is checked too. The reference is
 * libref's arithmetic on the host (the products exact, the sums in double); a dropped row must be
 * zero. Agreement is the relative L2 error over y, as rad-kbench measures it.
 */
#ifdef RAD_HAVE_HIP
namespace moenum {

using Dev = StDevScope;

RadTensor dense(void* d, uint32_t dt, long long r, long long c) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 2;
    t.shape[0] = r; t.shape[1] = c; t.stride[0] = c; t.stride[1] = 1;
    return t;
}
RadTensor vec(void* d, uint32_t dt, long long n) {
    RadTensor t{};
    t.data = d; t.dtype = dt; t.rank = 1; t.shape[0] = n; t.stride[0] = 1;
    return t;
}
/* A weight table of `n` entries, each [rows, cols] (cols in elements): the device array of
 * pointers the core builds for a run of separately placed experts. */
RadTensor table(Dev& dv, const std::vector<std::vector<uint8_t>>& ent, uint32_t dt, long long rows,
                long long cols) {
    std::vector<void*> ptr;
    for (const auto& e : ent) ptr.push_back(dv.put_vec(e));
    if (ptr.empty()) ptr.push_back(dv.put(nullptr, 64));
    RadTensor t{};
    t.data = dv.put_vec(ptr);
    t.dtype = dt; t.rank = 3;
    t.shape[0] = (long long)ent.size(); t.shape[1] = rows; t.shape[2] = cols;
    t.stride[0] = 0; t.stride[1] = cols; t.stride[2] = 1;
    return t;
}

struct Route {
    std::vector<int32_t> sorted, off;
    long long T = 0;
};
/* Each token picks top_k distinct experts out of ne + 1, the last meaning "not on this rank":
 * those slots are dropped, sorted to the tail as -1. */
Route route(long long M, long long top_k, long long ne, uint32_t& st) {
    StLcg32 rng(st);
    Route r;
    r.T = M * top_k;
    std::vector<int32_t> ids(r.T);
    for (long long t = 0; t < M; ++t)
        for (long long j = 0; j < top_k; ++j) {
            int32_t e;
            bool dup;
            do {
                e = (int32_t)(rng.next_hi24() % (uint32_t)(ne + 1));
                dup = false;
                for (long long q = 0; q < j; ++q) dup |= ids[t * top_k + q] == e;
            } while (dup);
            ids[t * top_k + j] = e;
        }
    st = rng.s;
    r.off.assign(ne + 1, 0);
    for (int32_t e = 0; e < ne; ++e) {
        r.off[e] = (int32_t)r.sorted.size();
        for (long long i = 0; i < r.T; ++i) if (ids[i] == e) r.sorted.push_back((int32_t)i);
    }
    r.off[ne] = (int32_t)r.sorted.size();
    while ((long long)r.sorted.size() < r.T) r.sorted.push_back(-1);
    return r;
}

int expert_of(const Route& r, long long i, long long ne) {
    for (long long e = 0; e < ne; ++e) if (r.off[e] <= i && i < r.off[e + 1]) return (int)e;
    return -1;
}

void compare(const char* what, const std::vector<double>& ref, const std::vector<uint16_t>& y,
             double tol) {
    const StL2Stats s = st_l2_rel_bf16(ref, y);
    if (s.rel <= tol && s.worst_zero == 0.0) ok("%s: rel_l2 %.2e", what, s.rel);
    else fail("%s: rel_l2 %.2e (tolerance %.0e), a dropped row's largest |y| %.3g", what, s.rel, tol,
              s.worst_zero);
}

inline RadParam pi(const char* k, long long v) { return st_pi(k, v); }
inline RadParam ps(const char* k, const char* v) { return st_ps(k, v); }

typedef int (*Launch)(const RadArgs*, RadStream);

using R3dDevBuf = StDevBuf;

struct CaseGuard {
    Case c;
    ~CaseGuard() { for (void* p : c.dev) (void)hipFree(p); }
    operator Case&() { return c; }
};

inline int launch_nosync(Launch fn, const RadTensor* t, int nt, const RadParam* p, int np,
                         void* scratch = nullptr, int64_t scratch_bytes = 0,
                         RadStream s = nullptr) {
    RadArgs a{};
    a.t = t; a.n_t = nt; a.p = p; a.n_p = np;
    a.scratch = scratch; a.scratch_bytes = scratch_bytes; a.world_size = 1;
    return fn(&a, s);
}
inline int launch_nosync(Launch fn, const RadTensor* t, int nt, const std::vector<RadParam>& p,
                         void* scratch = nullptr, int64_t scratch_bytes = 0,
                         RadStream s = nullptr) {
    return launch_nosync(fn, t, nt, p.data(), (int)p.size(), scratch, scratch_bytes, s);
}
inline int launch_sync(Launch fn, const RadTensor* t, int nt, const RadParam* p, int np,
                       void* scratch = nullptr, int64_t scratch_bytes = 0) {
    const int rc = launch_nosync(fn, t, nt, p, np, scratch, scratch_bytes);
    (void)hipDeviceSynchronize();
    return rc;
}
inline int launch_sync(Launch fn, const RadTensor* t, int nt, const std::vector<RadParam>& p,
                       void* scratch = nullptr, int64_t scratch_bytes = 0) {
    return launch_sync(fn, t, nt, p.data(), (int)p.size(), scratch, scratch_bytes);
}

inline long long dev_byte_diffs(const void* a0, const void* a1, size_t bytes,
                                bool log_first = false) {
    std::vector<uint8_t> h0(bytes), h1(bytes);
    if (hipMemcpy(h0.data(), a0, bytes, hipMemcpyDeviceToHost) != hipSuccess ||
        hipMemcpy(h1.data(), a1, bytes, hipMemcpyDeviceToHost) != hipSuccess) return -1;
    long long d = 0;
    for (size_t i = 0; i < bytes; ++i)
        if (h0[i] != h1[i]) {
            if (log_first && !d)
                std::printf("   first byte %zu (element %zu): %02x vs %02x\n", i, i / 2,
                            h0[i], h1[i]);
            ++d;
        }
    return d;
}

inline size_t tensor_bytes(const RadTensor& t) {
    size_t n = 1;
    for (uint32_t r = 0; r < t.rank; ++r) n *= (size_t)t.shape[r];
    return n * dt_bytes(t.dtype);
}

}  // namespace moenum
#endif

/* Shared harness for the three fused router GEMM byte-identity checks (M <= 16 vs composed,
 * M = 17..64 vs unfused m64 chain, M <= 16 r3dh row vs libhalo row). Launches the fused row twice
 * on one instance (exercising arrival-counter reuse) and checks every output plane byte-for-byte. */
#ifdef RAD_HAVE_HIP
struct RouterGemmCheckCfg {
    const char* banner;
    const char* row_name;
    moenum::Launch comp;
    long long Ms[4];
    int nq;
    long long NEs[3], TKs[3], Ks[3];
    const char* lhs_tag;
    const char* rhs_tag;
    const char* summary_tag;
};

static void check_router_gemm_common(const RouterGemmCheckCfg& cfg) {
    std::printf("%s\n", cfg.banner);
    using namespace moenum;
    const RadKernelInfo* k = nullptr;
    for (int i = 0; i < rows() && !k; ++i) {
        const RadKernelInfo* r = row_at(i);
        if (r && r->name && !std::strcmp(r->name, cfg.row_name)) k = r;
    }
    if (!k || !k->init || !k->fini || !k->launch || !cfg.comp) {
        fail("the fused router row or its composition is missing");
        return;
    }
    int nc = 0, nfail = 0;
    for (int mi = 0; mi < 4; ++mi)
        for (int g = 0; g < 2; ++g)
            for (int q = 0; q < cfg.nq; ++q) {
                const long long M = cfg.Ms[mi], ne = cfg.NEs[q], tk = cfg.TKs[q], K = cfg.Ks[q];
                const long long T = M * tk;
                const bool prot = (q == 1 && g == 1);
                const long long nl = prot ? ne - 8 : ne, base = prot ? 4 : 0;
                const int norm = (mi == 2) ? 0 : 1;
                char name[160];
                std::snprintf(name, sizeof name,
                              "M %lld, n_expert %lld, top_k %lld, K %lld, gate %d, protect %d, "
                              "norm %d", M, ne, tk, K, g, (int)prot, norm);
                StLcg32 rng(0x5EED0000u + (uint32_t)(mi * 97 + g * 31 + q * 7));
                Dev dv;
                std::vector<uint16_t> ha((size_t)(M * K)), hb((size_t)(ne * K)), hgb((size_t)K);
                for (auto& v : ha) v = rng.next_bf16(2.0f);
                for (auto& v : hb) v = rng.next_bf16(2.0f);
                for (auto& v : hgb) v = rng.next_bf16(2.0f);
                /* Ties: three more experts identical to expert 0, so a row's logits carry three
                 * equal maxima (the selection's tie rule) and the sort sees one expert twice. */
                if (mi == 1 && g == 0 && q == 0)
                    for (long long e = 1; e < 4; ++e)
                        std::memcpy(&hb[(size_t)e * K], &hb[0], (size_t)K * 2);

                const size_t nb_l = (size_t)(M * ne) * 2, nb_t = (size_t)T * 4, nb_w = (size_t)T * 2,
                             nb_off = (size_t)(nl + 1) * 4, nb_cnt = (size_t)nl * 4,
                             nb_g = (size_t)M * 2;
                void* aA = dv.put_vec(ha);
                void* aB = dv.put_vec(hb);
                void* aGB = g ? dv.put_vec(hgb) : nullptr;
                void* fL = dv.put(nullptr, nb_l);   void* cL = dv.put(nullptr, nb_l);
                void* fI = dv.put(nullptr, nb_t);   void* cI = dv.put(nullptr, nb_t);
                void* fW = dv.put(nullptr, nb_w);   void* cW = dv.put(nullptr, nb_w);
                void* fST = dv.put(nullptr, nb_t);  void* cST = dv.put(nullptr, nb_t);
                void* fOF = dv.put(nullptr, nb_off); void* cOF = dv.put(nullptr, nb_off);
                void* fCN = dv.put(nullptr, nb_cnt); void* cCN = dv.put(nullptr, nb_cnt);
                void* fG = g ? dv.put(nullptr, nb_g) : nullptr;
                void* cG = g ? dv.put(nullptr, nb_g) : nullptr;

                RadTensor tf[10], tc[10];
                auto fill = [&](RadTensor* t, void* L, void* I, void* Wp, void* ST, void* OF,
                                void* CN, void* G) {
                    t[0] = dense(aA, RAD_BF16, M, K);
                    t[1] = dense(aB, RAD_BF16, ne, K);
                    t[2] = g ? dense(aGB, RAD_BF16, K, 1) : RadTensor{};
                    t[3] = dense(L, RAD_BF16, M, ne);
                    t[4] = vec(I, RAD_I32, T);
                    t[5] = vec(Wp, RAD_BF16, T);
                    t[6] = vec(ST, RAD_I32, T);
                    t[7] = vec(OF, RAD_I32, nl + 1);
                    t[8] = vec(CN, RAD_I32, nl);
                    t[9] = g ? vec(G, RAD_BF16, M) : RadTensor{};
                };
                fill(tf, fL, fI, fW, fST, fOF, fCN, fG);
                fill(tc, cL, cI, cW, cST, cOF, cCN, cG);

                const RadParam p[] = { pi("M", M), pi("K", K), pi("n_expert", ne),
                                       pi("n_local", nl), pi("top_k", tk), pi("norm", norm),
                                       ps("dtype", "bf16"), pi("expert_base", base),
                                       ps("protect", prot ? "3,7" : "") };
                const int np = (int)(sizeof(p) / sizeof(p[0]));
                RadArgs fa{};
                fa.t = tf; fa.n_t = 10; fa.p = p; fa.n_p = np;
                const int64_t sbytes = k->scratch ? k->scratch(&fa) : 0;
                void* sc1 = sbytes > 0 ? dv.put(nullptr, (size_t)sbytes) : nullptr;
                void* sc2 = sbytes > 0 ? dv.put(nullptr, (size_t)sbytes) : nullptr;

                void* inst = nullptr;
                int rc = k->init(p, np, 1, 1, &inst);
                if (rc != RAD_OK) {
                    fail("%s: init returned %d", name, rc);
                    ++nfail;
                    continue;
                }
                RadArgs ca{};
                ca.t = tc; ca.n_t = 10; ca.p = p; ca.n_p = np;
                ca.scratch = sc2; ca.scratch_bytes = sbytes;
                const int rc0 = cfg.comp(&ca, nullptr);
                fa.scratch = sc1; fa.scratch_bytes = sbytes; fa.instance = inst;
                const int rc1 = k->launch(&fa, nullptr);
                const int rc2 = k->launch(&fa, nullptr);   /* the counter must be reusable */
                const int sy = (int)hipDeviceSynchronize();
                k->fini(inst);

                int bad = 0;
                if (rc0 != 0 || rc1 != 0 || rc2 != 0 || sy != 0) {
                    fail("%s: launches returned %d (composed), %d, %d (fused), sync %d", name, rc0,
                         rc1, rc2, sy);
                    ++bad;
                }
                auto cmp = [&](const char* what, void* x, void* y, size_t bytes) {
                    std::vector<uint8_t> hx(bytes), hy(bytes);
                    if (hipMemcpy(hx.data(), x, bytes, hipMemcpyDeviceToHost) != hipSuccess ||
                        hipMemcpy(hy.data(), y, bytes, hipMemcpyDeviceToHost) != hipSuccess) {
                        fail("%s: %s could not be read back", name, what);
                        return 1;
                    }
                    size_t i = 0;
                    while (i < bytes && hx[i] == hy[i]) ++i;
                    if (i == bytes) return 0;
                    fail("%s: %s differs at byte %zu of %zu (%s 0x%02x, %s 0x%02x)", name,
                         what, i, bytes, cfg.lhs_tag, hx[i], cfg.rhs_tag, hy[i]);
                    return 1;
                };
                bad += cmp("logits", fL, cL, nb_l);
                bad += cmp("expert_ids", fI, cI, nb_t);
                bad += cmp("expert_w", fW, cW, nb_w);
                bad += cmp("sorted_tok", fST, cST, nb_t);
                bad += cmp("expert_offset", fOF, cOF, nb_off);
                bad += cmp("expert_count", fCN, cCN, nb_cnt);
                if (g) bad += cmp("gate", fG, cG, nb_g);
                if (bad) ++nfail;
                else ++nc;
            }
    if (nfail) fail("%s: %d of %d cases differ", cfg.summary_tag, nfail, nc + nfail);
    else ok("%s: %d cases byte-identical", cfg.summary_tag, nc);
}
#endif

static void check_router_gemm_numerics() {
#ifndef RAD_HAVE_HIP
    std::printf("== router_gemm_topk_scatter: the fused launch against the composition\n");
    skip("built without HIP: the router GEMM is not run");
#else
    const RouterGemmCheckCfg cfg = {
        "== router_gemm_topk_scatter: the fused launch against the composition",
        "moe_router_gemm_topk_scatter",
        (moenum::Launch)dlsym(g_h, "r3d_rad_router_gemm_topk_scatter_composed"),
        { 1, 3, 8, 16 }, 2, { 64, 512, 0 }, { 8, 10, 0 }, { 256, 2560, 0 },
        "fused", "composed", "router_gemm numerics"
    };
    check_router_gemm_common(cfg);
#endif
}

/* The unfused chain for M = 17..64 at the fused row's own split: libr3d's m64 wave-matrix GEMM
 * (r3d_gemm_nt_bf16_m64_wmma, same split-K, f32 partials summed ascending, one narrowing) for the
 * router and, when present, the gate (N = 1), then router_topk_scatter over the logits. The fused
 * row must match this byte for byte. */
static int router_m64_composed(const RadArgs* a, RadStream s)
{
    typedef int (*GemmFn)(long, long, long, int, int, int, int, int, int, int, int, long, long, int);
    typedef int (*SkFn)(long long, long long);
    auto gemm = (GemmFn)dlsym(g_h, "r3d_gemm_nt_bf16_m64_wmma");
    auto sk_of = (SkFn)dlsym(g_h, "r3dh_router_m64_sk");
    auto topk = (moenum::Launch)dlsym(g_h, "r3d_rad_router_topk_scatter");
    if (!gemm || !sk_of || !topk || !a || a->n_t < 10) return -1;
    const RadTensor& A = a->t[0];
    const RadTensor& B = a->t[1];
    const RadTensor& GB = a->t[2];
    const RadTensor& L = a->t[3];
    const RadTensor& G = a->t[9];
    const int M = (int)A.shape[0], K = (int)A.shape[1], ne = (int)B.shape[0];
    const int sk = sk_of(K, ne);
    moenum::R3dDevBuf sc;
    if (!sc.alloc((size_t)sk * M * ne * 4, false)) return -2;
    int rc = gemm((long)(uintptr_t)A.data, (long)(uintptr_t)B.data, (long)(uintptr_t)L.data, M, ne,
                  K, 0, 0, sk, 8, 0, (long)(uintptr_t)sc.p, (long)(uintptr_t)s, 0);
    if (rc == 0 && GB.data) {
        const int skg = sk_of(K, 1);
        moenum::R3dDevBuf sg;
        if (!sg.alloc((size_t)skg * M * 4, false)) rc = -2;
        else {
            rc = gemm((long)(uintptr_t)A.data, (long)(uintptr_t)GB.data, (long)(uintptr_t)G.data, M,
                      1, K, 0, 1, skg, 8, 0, (long)(uintptr_t)sg.p, (long)(uintptr_t)s, 0);
            hipDeviceSynchronize();
        }
    }
    hipDeviceSynchronize();
    if (rc != 0) return rc;
    const RadTensor t6[6] = { a->t[3], a->t[4], a->t[5], a->t[6], a->t[7], a->t[8] };
    return moenum::launch_nosync(topk, t6, 6, a->p, a->n_p, nullptr, 0, s);
}

static void check_router_gemm_m64_numerics() {
#ifndef RAD_HAVE_HIP
    std::printf("== router_gemm_topk_scatter M = 17..64: the fused launch against the unfused m64 chain\n");
    skip("built without HIP: the router GEMM is not run");
#else
    const RouterGemmCheckCfg cfg = {
        "== router_gemm_topk_scatter M = 17..64: the fused launch against the unfused m64 chain",
        "moe_router_gemm_topk_scatter_upto64",
        router_m64_composed,
        { 17, 32, 33, 64 }, 2, { 64, 512, 0 }, { 8, 10, 0 }, { 256, 2560, 0 },
        "fused", "composed", "router_gemm_m64 numerics"
    };
    check_router_gemm_common(cfg);
#endif
}

/* The oracle for the fused row at M <= 16: libhalo's own router_gemm_topk_scatter_bf16 (the unit
 * r3dh_router_gemm_scatter.hip was copied from) on the same operands. libr3d's unfused chain is NOT
 * the oracle here: gemm_nt_bf16_m16 is a different reduction (a lane an output, serial dot2 chain),
 * so the two differ in the last bit of about one logit in two thousand. libhalo's plugin is looked
 * for beside libr3d.so (build it with `cmake --build build --target libhalo`); absent, the check
 * skips. */
static void* r16_halo_plugin()
{
    static void* h = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        std::string p(g_plugin ? g_plugin : "");
        const size_t sl = p.rfind('/');
        p = (sl == std::string::npos ? std::string() : p.substr(0, sl + 1)) + "libhalo.so";
        h = dlopen(p.c_str(), RTLD_NOW | RTLD_LOCAL);
    }
    return h;
}

static int router_m16_halo(const RadArgs* a, RadStream s)
{
    void* h = r16_halo_plugin();
    if (!h || !a) return -1;
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return -1;
    const RadKernelInfo* k = nullptr;
    for (int i = 0; i < cnt() && !k; ++i) {
        const RadKernelInfo* r = at(i);
        if (r && r->name && !std::strcmp(r->name, "router_gemm_topk_scatter_bf16")) k = r;
    }
    if (!k || !k->init || !k->fini || !k->launch) return -1;
    void* inst = nullptr;
    if (k->init(a->p, a->n_p, 0, 1, &inst) != RAD_OK) return -2;
    RadArgs fa = *a;
    fa.instance = inst;
    const int rc = k->launch(&fa, s);
    hipDeviceSynchronize();
    k->fini(inst);
    return rc;
}

static void check_router_gemm_m16_body() {
#ifndef RAD_HAVE_HIP
    std::printf("== router_gemm_topk_scatter M <= 16: the r3dh row against libhalo's own row\n");
    skip("built without HIP: the router GEMM is not run");
#else
    const RouterGemmCheckCfg cfg = {
        "== router_gemm_topk_scatter M <= 16: the r3dh row against libhalo's own row",
        "moe_router_gemm_topk_scatter_upto64",
        router_m16_halo,
        { 1, 3, 8, 16 }, 3, { 64, 512, 64 }, { 8, 10, 8 }, { 256, 2560, 9616 },
        "r3dh", "libhalo", "router_gemm_m16 numerics (r3dh row vs libhalo row)"
    };
    check_router_gemm_common(cfg);
#endif
}

/* Skips (does not fail) when libhalo.so is not beside the plugin. */
static void check_router_gemm_m16_numerics()
{
    if (!r16_halo_plugin()) {
        std::printf("== router_gemm_topk_scatter M <= 16\n");
        skip("router_gemm_m16 numerics: libhalo.so not beside the plugin (cmake --build build --target libhalo)");
        return;
    }
    check_router_gemm_m16_body();
}

static void check_moe_band_overrun() {
    std::printf("== moe router/gather: runtime row count vs band upper bound\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: moe band-bound check is not run");
#else
    using namespace moenum;
    auto topk_fn    = (Launch)dlsym(g_h, "r3d_rad_moe_router_topk_bf16");
    auto scatter_fn = (Launch)dlsym(g_h, "r3d_rad_router_topk_scatter");
    auto gather_fn  = (Launch)dlsym(g_h, "r3d_rad_moe_gather");
    if (!topk_fn || !scatter_fn || !gather_fn) {
        fail("moe band-bound check: router/gather entry point missing");
        return;
    }

    const long long M = 12, M_band = 64, NE = 48, TK = 8;
    const long long T = M * TK, T_band = M_band * TK;
    const int32_t kCanaryI32 = 0x5A5A5A5A;
    const uint16_t kCanaryU16 = 0xA5A5u;
    Dev dv;

    StLcg32 rng(0x9050u);
    std::vector<uint16_t> hlg((size_t)(M_band * NE));
    for (auto& x : hlg) x = rng.next_bf16(4.0f);
    void* dL = dv.put_vec(hlg);

    /* 1. router_topk: M_band > M must launch M rows and leave tail canaries untouched. */
    {
        void* dI_ref = dv.alloc((size_t)T * sizeof(int32_t));
        void* dW_ref = dv.alloc((size_t)T * sizeof(uint16_t));
        std::vector<int32_t> hI_init((size_t)T_band, kCanaryI32);
        std::vector<uint16_t> hW_init((size_t)T_band, kCanaryU16);
        void* dI = dv.put_vec(hI_init);
        void* dW = dv.put_vec(hW_init);

        const RadTensor t_ref[3] = { dense(dL, RAD_BF16, M, NE),
                                     dense(dI_ref, RAD_I32, M, TK),
                                     dense(dW_ref, RAD_BF16, M, TK) };
        const RadTensor t_bnd[3] = { dense(dL, RAD_BF16, M, NE),
                                     dense(dI, RAD_I32, M, TK),
                                     dense(dW, RAD_BF16, M, TK) };
        const std::vector<RadParam> p_ref = { pi("M", M), pi("n_expert", NE),
                                              pi("top_k", TK), pi("norm", 1) };
        const std::vector<RadParam> p_bnd = { pi("M", M_band), pi("n_expert", NE),
                                              pi("top_k", TK), pi("norm", 1) };
        const std::vector<RadParam> p_bad = { pi("M", M - 1), pi("n_expert", NE),
                                              pi("top_k", TK), pi("norm", 1) };

        const int rc_ref = launch_sync(topk_fn, t_ref, 3, p_ref);
        const int rc_bnd = launch_sync(topk_fn, t_bnd, 3, p_bnd);
        const int rc_bad = launch_sync(topk_fn, t_bnd, 3, p_bad);
        const long long d_i = dev_byte_diffs(dI, dI_ref, (size_t)T * sizeof(int32_t));
        const long long d_w = dev_byte_diffs(dW, dW_ref, (size_t)T * sizeof(uint16_t));
        auto gI = Dev::get_vec<int32_t>(dI, (size_t)T_band);
        auto gW = Dev::get_vec<uint16_t>(dW, (size_t)T_band);
        long long clobber = 0;
        for (long long i = T; i < T_band; ++i) {
            if (gI[(size_t)i] != kCanaryI32) ++clobber;
            if (gW[(size_t)i] != kCanaryU16) ++clobber;
        }
        if (rc_ref == RAD_OK && rc_bnd == RAD_OK && rc_bad == RAD_E_SHAPE &&
            d_i == 0 && d_w == 0 && clobber == 0)
            ok("moe_router_topk_bf16: M=%lld under band M=%lld wrote exact rows, 0 tail clobbers",
               M, M_band);
        else
            fail("moe_router_topk_bf16: rc=(%d,%d,%d) diff=(%lld,%lld) tail_clobber=%lld",
                 rc_ref, rc_bnd, rc_bad, d_i, d_w, clobber);
    }

    /* 2. router_topk_scatter: same band-vs-runtime check across ids, weights, and sorted_tok. */
    {
        void* dI_ref   = dv.alloc((size_t)T * sizeof(int32_t));
        void* dW_ref   = dv.alloc((size_t)T * sizeof(uint16_t));
        void* dST_ref  = dv.alloc((size_t)T * sizeof(int32_t));
        void* dOFF_ref = dv.alloc((size_t)(NE + 1) * sizeof(int32_t));
        void* dCNT_ref = dv.alloc((size_t)NE * sizeof(int32_t));

        std::vector<int32_t> hI_init((size_t)T_band, kCanaryI32);
        std::vector<uint16_t> hW_init((size_t)T_band, kCanaryU16);
        std::vector<int32_t> hST_init((size_t)T_band, kCanaryI32);
        void* dI   = dv.put_vec(hI_init);
        void* dW   = dv.put_vec(hW_init);
        void* dST  = dv.put_vec(hST_init);
        void* dOFF = dv.alloc((size_t)(NE + 1) * sizeof(int32_t));
        void* dCNT = dv.alloc((size_t)NE * sizeof(int32_t));

        const RadTensor t_ref[6] = { dense(dL, RAD_BF16, M, NE),
                                     dense(dI_ref, RAD_I32, M, TK),
                                     dense(dW_ref, RAD_BF16, M, TK),
                                     vec(dST_ref, RAD_I32, T),
                                     vec(dOFF_ref, RAD_I32, NE + 1),
                                     vec(dCNT_ref, RAD_I32, NE) };
        const RadTensor t_bnd[6] = { dense(dL, RAD_BF16, M, NE),
                                     dense(dI, RAD_I32, M, TK),
                                     dense(dW, RAD_BF16, M, TK),
                                     vec(dST, RAD_I32, T),
                                     vec(dOFF, RAD_I32, NE + 1),
                                     vec(dCNT, RAD_I32, NE) };
        const std::vector<RadParam> p_ref = { pi("M", M), pi("n_expert", NE), pi("n_local", NE),
                                              pi("top_k", TK), pi("norm", 1),
                                              pi("expert_base", 0) };
        const std::vector<RadParam> p_bnd = { pi("M", M_band), pi("n_expert", NE),
                                              pi("n_local", NE), pi("top_k", TK), pi("norm", 1),
                                              pi("expert_base", 0) };
        const std::vector<RadParam> p_bad = { pi("M", M - 1), pi("n_expert", NE),
                                              pi("n_local", NE), pi("top_k", TK), pi("norm", 1),
                                              pi("expert_base", 0) };

        const int rc_ref = launch_sync(scatter_fn, t_ref, 6, p_ref);
        const int rc_bnd = launch_sync(scatter_fn, t_bnd, 6, p_bnd);
        const int rc_bad = launch_sync(scatter_fn, t_bnd, 6, p_bad);
        const long long diffs =
            dev_byte_diffs(dI, dI_ref, (size_t)T * sizeof(int32_t)) +
            dev_byte_diffs(dW, dW_ref, (size_t)T * sizeof(uint16_t)) +
            dev_byte_diffs(dST, dST_ref, (size_t)T * sizeof(int32_t)) +
            dev_byte_diffs(dOFF, dOFF_ref, (size_t)(NE + 1) * sizeof(int32_t)) +
            dev_byte_diffs(dCNT, dCNT_ref, (size_t)NE * sizeof(int32_t));
        auto gI  = Dev::get_vec<int32_t>(dI, (size_t)T_band);
        auto gW  = Dev::get_vec<uint16_t>(dW, (size_t)T_band);
        auto gST = Dev::get_vec<int32_t>(dST, (size_t)T_band);
        long long clobber = 0;
        for (long long i = T; i < T_band; ++i) {
            if (gI[(size_t)i] != kCanaryI32) ++clobber;
            if (gW[(size_t)i] != kCanaryU16) ++clobber;
            if (gST[(size_t)i] != kCanaryI32) ++clobber;
        }
        if (rc_ref == RAD_OK && rc_bnd == RAD_OK && rc_bad == RAD_E_SHAPE &&
            diffs == 0 && clobber == 0)
            ok("moe_router_topk_scatter: M=%lld under band M=%lld wrote exact rows, 0 tail clobbers",
               M, M_band);
        else
            fail("moe_router_topk_scatter: rc=(%d,%d,%d) diffs=%lld tail_clobber=%lld",
                 rc_ref, rc_bnd, rc_bad, diffs, clobber);
    }

    /* 3. moe_gather: M_band > M must write only M rows of y and leave tail canaries untouched. */
    {
        const long long gN = 128, gTK = 2, gT = M * gTK;
        std::vector<uint16_t> hye((size_t)(gT * gN)), hew((size_t)gT);
        std::vector<int32_t> hsorted((size_t)gT);
        for (auto& x : hye) x = rng.next_bf16(2.0f);
        for (auto& x : hew) x = rng.next_bf16(1.0f);
        for (long long i = 0; i < gT; ++i) hsorted[(size_t)i] = (int32_t)i;
        void* dYE = dv.put_vec(hye);
        void* dEW = dv.put_vec(hew);
        void* dSO = dv.put_vec(hsorted);
        void* dY_ref = dv.alloc((size_t)(M * gN) * sizeof(uint16_t));
        std::vector<uint16_t> hY_init((size_t)(M_band * gN), kCanaryU16);
        void* dY = dv.put_vec(hY_init);

        RadTensor absent{};
        const RadTensor t_ref[6] = { dense(dYE, RAD_BF16, gT, gN),
                                     dense(dEW, RAD_BF16, M, gTK),
                                     vec(dSO, RAD_I32, gT),
                                     absent, absent,
                                     dense(dY_ref, RAD_BF16, M, gN) };
        const RadTensor t_bnd[6] = { dense(dYE, RAD_BF16, gT, gN),
                                     dense(dEW, RAD_BF16, M, gTK),
                                     vec(dSO, RAD_I32, gT),
                                     absent, absent,
                                     dense(dY, RAD_BF16, M, gN) };
        const std::vector<RadParam> p_ref = { pi("M", M), pi("n", gN), pi("top_k", gTK),
                                              ps("dtype", "bf16"), ps("act", "none") };
        const std::vector<RadParam> p_bnd = { pi("M", M_band), pi("n", gN), pi("top_k", gTK),
                                              ps("dtype", "bf16"), ps("act", "none") };
        const std::vector<RadParam> p_bad = { pi("M", M - 1), pi("n", gN), pi("top_k", gTK),
                                              ps("dtype", "bf16"), ps("act", "none") };

        const int rc_ref = launch_sync(gather_fn, t_ref, 6, p_ref);
        const int rc_bnd = launch_sync(gather_fn, t_bnd, 6, p_bnd);
        const int rc_bad = launch_sync(gather_fn, t_bnd, 6, p_bad);
        const long long d_y = dev_byte_diffs(dY, dY_ref, (size_t)(M * gN) * sizeof(uint16_t));
        auto gY = Dev::get_vec<uint16_t>(dY, (size_t)(M_band * gN));
        long long clobber = 0;
        for (long long i = M * gN; i < M_band * gN; ++i)
            if (gY[(size_t)i] != kCanaryU16) ++clobber;
        if (rc_ref == RAD_OK && rc_bnd == RAD_OK && rc_bad == RAD_E_SHAPE &&
            d_y == 0 && clobber == 0)
            ok("moe_gather: M=%lld under band M=%lld wrote exact rows, 0 tail clobbers",
               M, M_band);
        else
            fail("moe_gather: rc=(%d,%d,%d) diff=%lld tail_clobber=%lld",
                 rc_ref, rc_bnd, rc_bad, d_y, clobber);
    }
#endif
}

static void check_moe_numerics() {
    std::printf("== the grouped GEMMs, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the grouped GEMMs are not run");
#else
    using namespace moenum;
    auto bf16_launch = (Launch)dlsym(g_h, "r3d_rad_moe_gemm_bf16");
    auto q_launch    = (Launch)dlsym(g_h, "r3d_rad_moe_gemm_q");
    auto mx_launch   = (Launch)dlsym(g_h, "r3d_rad_moe_gemm_mxfp4a8");
    if (!bf16_launch || !q_launch || !mx_launch) {
        fail("a grouped GEMM entry point is missing");
        return;
    }

    const long long M = 12, TK = 2, NE = 6, N = 192;
    for (int sorted_a = 0; sorted_a < 2; ++sorted_a) {
        const char* order = sorted_a ? "sorted" : "token";
        uint32_t st = 0x5EED0000u + (uint32_t)sorted_a;
        const Route r = route(M, TK, NE, st);
        const long long T = r.T, AR = sorted_a ? T : M;
        auto rndf = [&]() {
            st = st * 1664525u + 1013904223u;
            return ((st >> 8) & 0xffffu) / 65536.0f - 0.5f;
        };
        auto rnd8 = [&]() { st = st * 1664525u + 1013904223u; return (uint8_t)(st >> 16); };
        /* An E4M3 code in the normal range (exponent 1..14), either sign. */
        auto e4 = [&]() {
            return (uint8_t)(((rnd8() & 0x7) | 1) << 3 | (rnd8() & 0x7) | ((rnd8() & 1) << 7));
        };
        auto tok_of = [&](long long i) { return sorted_a ? i : r.sorted[i] / TK; };

        /* ---- moe_gemm, bf16 experts in one class. */
        {
            const long long K = 128;
            Dev dv;
            std::vector<uint16_t> ha(AR * K);
            for (auto& x : ha) x = f32_to_bf16(rndf());
            std::vector<std::vector<uint8_t>> we(NE, std::vector<uint8_t>(N * K * 2));
            for (auto& e : we) for (long long q = 0; q < N * K; ++q) {
                const uint16_t b = f32_to_bf16(rndf());
                std::memcpy(&e[q * 2], &b, 2);
            }
            RadTensor t[5] = { dense(dv.put_vec(ha), RAD_BF16, AR, K),
                               table(dv, we, RAD_BF16, N, K),
                               vec(dv.put(r.sorted.data(), T * 4), RAD_I32, T),
                               vec(dv.put(r.off.data(), (NE + 1) * 4), RAD_I32, NE + 1),
                               dense(dv.put(nullptr, T * N * 2), RAD_BF16, T, N) };
            const RadParam p[] = { pi("M", T), pi("N", N), pi("K", K), pi("n_expert", NE),
                                   pi("top_k", TK), ps("a_order", order), ps("dtype", "bf16") };
            const int rc = launch_nosync(bf16_launch, t, 5, p, (int)(sizeof(p) / sizeof(p[0])));
            std::vector<uint16_t> y(T * N);
            hipDeviceSynchronize();
            StDevScope::get_into(t[4].data, y);
            std::vector<double> ref(T * N, 0.0);
            for (long long i = 0; i < T; ++i) {
                const int e = expert_of(r, i, NE);
                if (e < 0) continue;
                for (long long n = 0; n < N; ++n) {
                    double acc = 0;
                    for (long long k = 0; k < K; ++k) {
                        uint16_t w; std::memcpy(&w, &we[e][(n * K + k) * 2], 2);
                        acc += (double)bf16_to_f32(ha[tok_of(i) * K + k]) * bf16_to_f32(w);
                    }
                    ref[i * N + n] = acc;
                }
            }
            std::string what = std::string("moe_gemm bf16, a_order ") + order;
            if (rc != 0) fail("%s: the launch returned %d", what.c_str(), rc);
            else compare(what.c_str(), ref, y, 1e-2);
        }

        /* ---- moe_gemm_q at fp8a8f32 (every impl arm) and mxfp4a8: the even and odd classes. */
        for (int mx = 0; mx < 2; ++mx) {
            const long long K = 256, NB = (N + 127) / 128;
            Dev dv;
            std::vector<uint8_t> ha(AR * K);
            std::vector<float> has(AR * (K / 128));
            for (auto& x : ha) x = e4();
            for (auto& x : has) x = 0.25f + std::fabs(rndf());
            /* Expert e's codes and scales, and their values for the reference. */
            const long long wbytes = mx ? N * K / 2 : N * K;
            const long long scols = mx ? K / 32 : K / 128, srows = mx ? N : NB;
            std::vector<std::vector<uint8_t>> wc(NE, std::vector<uint8_t>(wbytes)),
                ws(NE, std::vector<uint8_t>(srows * scols * (mx ? 1 : 4)));
            for (long long e = 0; e < NE; ++e) {
                for (auto& x : wc[e]) x = mx ? rnd8() : e4();
                for (long long q = 0; q < srows * scols; ++q) {
                    if (mx) {
                        ws[e][q] = (uint8_t)(120 + (rnd8() & 15));
                    } else {
                        const float f = 0.25f + std::fabs(rndf());
                        std::memcpy(&ws[e][q * 4], &f, 4);
                    }
                }
            }
            auto wval = [&](int e, long long n, long long k) -> double {
                if (!mx) {
                    float sc; std::memcpy(&sc, &ws[e][((n / 128) * scols + k / 128) * 4], 4);
                    return (double)e4m3_to_f32(wc[e][n * K + k]) * sc;
                }
                static const float kMag[8] = { 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f };
                const uint8_t b = wc[e][(n * K + k) / 2];
                const uint8_t nib = (k & 1) ? (uint8_t)(b >> 4) : (uint8_t)(b & 0xf);
                const double v = (nib & 8) ? -kMag[nib & 7] : kMag[nib & 7];
                return v * std::ldexp(1.0, (int)ws[e][n * scols + k / 32] - 127);
            };
            std::vector<double> ref(T * N, 0.0);
            for (long long i = 0; i < T; ++i) {
                const int e = expert_of(r, i, NE);
                if (e < 0) continue;
                const long long tk = tok_of(i);
                for (long long n = 0; n < N; ++n) {
                    double acc = 0;
                    for (long long k = 0; k < K; ++k)
                        acc += (double)e4m3_to_f32(ha[tk * K + k]) * has[tk * (K / 128) + k / 128] *
                               wval(e, n, k);
                    ref[i * N + n] = acc;
                }
            }
            std::vector<std::vector<uint8_t>> wc0, wc1, ws0, ws1;
            for (long long e = 0; e < NE; ++e) {
                (e % 2 ? wc1 : wc0).push_back(wc[e]);
                (e % 2 ? ws1 : ws0).push_back(ws[e]);
            }
            const uint32_t wdt = mx ? (uint32_t)RAD_FP4E2M1 : (uint32_t)RAD_F8E4M3;
            const uint32_t sdt = mx ? (uint32_t)RAD_U8 : (uint32_t)RAD_F32;
            RadTensor t[9] = { dense(dv.put_vec(ha), RAD_F8E4M3, AR, K),
                               dense(dv.put_vec(has), RAD_F32, AR, K / 128),
                               table(dv, wc0, wdt, N, K), table(dv, ws0, sdt, srows, scols),
                               vec(dv.put(r.sorted.data(), T * 4), RAD_I32, T),
                               vec(dv.put(r.off.data(), (NE + 1) * 4), RAD_I32, NE + 1),
                               table(dv, wc1, wdt, N, K), table(dv, ws1, sdt, srows, scols),
                               dense(dv.put(nullptr, T * N * 2), RAD_BF16, T, N) };
            for (int impl = 0; impl < (mx ? 1 : 3); ++impl) {
                /* Stale bytes, which a dropped row must not keep. */
                hipMemset(t[8].data, 0xff, T * N * 2);
                const RadParam p[] = { pi("M", T), pi("N", N), pi("K", K), pi("n_expert", NE),
                                       pi("top_k", TK), pi("group", 128), ps("a_order", order),
                                       ps("dtype", mx ? "mxfp4a8" : "fp8a8f32"), pi("impl", impl),
                                       pi("vgpr", 128), pi("acc", 0) };
                RadArgs a{ t, 9, p, (int)(sizeof(p) / sizeof(p[0])), nullptr, 0, nullptr, 0, 1 };
                const int rc = (mx ? mx_launch : q_launch)(&a, nullptr);
                std::vector<uint16_t> y(T * N);
                hipDeviceSynchronize();
                StDevScope::get_into(t[8].data, y);
                char what[96];
                std::snprintf(what, sizeof what, "moe_gemm_q %s%s, a_order %s",
                              mx ? "mxfp4a8" : "fp8a8f32",
                              mx ? "" : (impl == 0 ? " impl 0" : impl == 1 ? " impl 1" : " impl 2"),
                              order);
                if (rc != 0) fail("%s: the launch returned %d", what, rc);
                else compare(what, ref, y, 1e-2);
            }
        }

    }
#endif
}

/* ================================================================== causal_conv1d, by value
 *
 * LFM2's and LFM3's short convolution against a host mirror of libref/ref_ple.cpp's depthwise
 * causal convolution (ported from libhalo's causal_conv1d_cases): the taps summed in f64 in ref's
 * order over the same bf16 bytes, the store narrowed to bf16, and the window rewritten by ref's
 * rule -- `num_accepted` present shifts the read down by one and puts the step's inputs behind it,
 * absent keeps the last width-1 inputs at offset zero. y is compared to a relative L2 (the kernel
 * accumulates in f32); the window, a copy of input bytes, byte for byte; and the rows of a
 * sequence that writes nothing (empty, or on slot -1) must keep their NaN fill.
 */
namespace convnum {
using namespace moenum;

struct ConvCase {
    long long n = 0, wid = 0, slots = 1, state_len = 0;
    std::vector<int32_t> cu, sidx, hini, nacc;           /* sidx/hini/nacc empty: absent */
    std::vector<uint16_t> x, w, st;                       /* x [T, n], w [n, wid], st [slots, n, state_len] */
    std::vector<double> y;                                /* the answer, [T, n] */
    std::vector<char> live;
    long long T() const { return cu.empty() ? 0 : cu.back(); }
};

void model(ConvCase& c) {
    const long long hist = c.wid - 1, N = (long long)c.cu.size() - 1, T = c.T();
    c.y.assign((size_t)(T * c.n), 0.0);
    c.live.assign((size_t)T, 0);
    for (long long s = 0; s < N; ++s) {
        const long long bos = c.cu[s], slen = c.cu[s + 1] - bos;
        if (slen <= 0) continue;
        const long long slot = c.sidx.empty() ? s : c.sidx[s];
        if (slot < 0) continue;
        const bool warm = c.hini.empty() || c.hini[s] != 0;
        const long long off = c.nacc.empty() ? 0 : (long long)c.nacc[s] - 1;
        for (long long ch = 0; ch < c.n; ++ch) {
            const long long base = (slot * c.n + ch) * c.state_len;
            float h[8] = {};
            for (long long i = 0; i < hist; ++i) h[i] = warm ? bf16_to_f32(c.st[base + off + i]) : 0.0f;
            for (long long t = 0; t < slen; ++t) {
                c.live[bos + t] = 1;
                double acc = 0.0;
                for (long long j = 0; j < c.wid; ++j) {
                    const long long src = t - hist + j;
                    const double v = src >= 0 ? (double)bf16_to_f32(c.x[(bos + src) * c.n + ch])
                                              : (double)h[src + hist];
                    acc += v * (double)bf16_to_f32(c.w[ch * c.wid + j]);
                }
                c.y[(bos + t) * c.n + ch] = acc;
            }
            if (!c.nacc.empty()) {
                uint16_t keep[8] = {};
                for (long long i = 0; i + 1 < hist; ++i) keep[i] = warm ? c.st[base + off + i + 1] : 0;
                for (long long i = 0; i + 1 < hist; ++i) c.st[base + i] = keep[i];
                for (long long t = 0; t < slen && hist - 1 + t < c.state_len; ++t)
                    c.st[base + hist - 1 + t] = c.x[(bos + t) * c.n + ch];
            } else {
                uint16_t keep[8] = {};
                for (long long i = 0; i < hist; ++i) {
                    const long long src = slen - hist + i;
                    keep[i] = src >= 0 ? c.x[(bos + src) * c.n + ch]
                                       : (warm ? c.st[base + off + src + hist] : (uint16_t)0);
                }
                for (long long i = 0; i < hist; ++i) c.st[base + i] = keep[i];
            }
        }
    }
}

/* Upload, launch, model, compare. `dil` > 0 adds a `dilation` parameter (a refusal case). */
int run(Launch fn, ConvCase& c, const char* what, long long dil = 0, bool report = true) {
    const long long T = c.T();
    Dev dv;
    std::vector<uint16_t> ynan((size_t)(T * c.n), 0x7fc0u);
    RadTensor cs{};
    cs.data = dv.put(c.st.data(), c.st.size() * 2); cs.dtype = RAD_BF16; cs.rank = 3;
    cs.shape[0] = c.slots; cs.shape[1] = c.n; cs.shape[2] = c.state_len;
    cs.stride[2] = 1; cs.stride[1] = c.state_len; cs.stride[0] = c.n * c.state_len;
    auto opt = [&](const std::vector<int32_t>& v) {
        return v.empty() ? RadTensor{} : vec(dv.put_vec(v), RAD_I32, (long long)v.size());
    };
    RadTensor t[8] = { dense(dv.put(c.x.data(), c.x.size() * 2), RAD_BF16, T, c.n),
                       dense(dv.put(c.w.data(), c.w.size() * 2), RAD_BF16, c.n, c.wid),
                       cs,
                       vec(dv.put(c.cu.data(), c.cu.size() * 4), RAD_I32, (long long)c.cu.size()),
                       opt(c.sidx), opt(c.hini), opt(c.nacc),
                       dense(dv.put_vec(ynan), RAD_BF16, T, c.n) };
    std::vector<RadParam> p = { pi("M", T), pi("n", c.n), pi("width", c.wid), ps("dtype", "bf16") };
    if (dil) p.push_back(pi("dilation", dil));
    const int rc = launch_sync(fn, t, 8, p);
    if (!report) return rc;
    if (rc != 0) { fail("%s: the launch returned %d", what, rc); return rc; }
    std::vector<uint16_t> y((size_t)(T * c.n)), st(c.st.size());
    StDevScope::get_into(t[7].data, y);
    StDevScope::get_into(cs.data, st);
    model(c);
    std::vector<double> ref;
    std::vector<uint16_t> got;
    long long dead_moved = 0;
    for (long long r = 0; r < T; ++r)
        for (long long ch = 0; ch < c.n; ++ch) {
            const uint16_t g = y[r * c.n + ch];
            if (c.live[r]) { ref.push_back(c.y[r * c.n + ch]); got.push_back(g); }
            else dead_moved += g != 0x7fc0u;
        }
    compare(what, ref, got, 2e-3);
    long long sdiff = 0;
    for (size_t i = 0; i < st.size(); ++i) sdiff += st[i] != c.st[i];
    if (sdiff) fail("%s: the window after the step: %lld of %zu values differ", what, sdiff, st.size());
    else ok("%s: the window after the step, byte for byte", what);
    if (dead_moved) fail("%s: %lld values written in rows no sequence commits", what, dead_moved);
    return 0;
}

}  // namespace convnum

static void check_conv_numerics() {
    std::printf("== causal_conv1d, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: causal_conv1d is not run");
#else
    using namespace convnum;
    auto fn = (Launch)dlsym(g_h, "r3d_rad_causal_conv1d");
    if (!fn) { skip("causal_conv1d moved to libgeneric"); return; }
    /* No device is a skip, as in run_row: a build machine runs the static phase alone. */
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0xC0417D1u); auto rnd = [&](float sc) { return rng.next_bf16(sc); };
    auto fill = [&](ConvCase& c, int with_state) {
        const long long T = c.T();
        c.x.resize((size_t)(T * c.n)); c.w.resize((size_t)(c.n * c.wid));
        c.st.resize((size_t)(c.slots * c.n * c.state_len));
        for (auto& v : c.x) v = rnd(2.0f);
        for (auto& v : c.w) v = rnd(1.0f);
        for (auto& v : c.st) v = with_state ? rnd(2.0f) : 0;
    };
    {   /* LFM2's band at prefill: an empty sequence, a cold window over stale bytes, a slot of -1. */
        ConvCase c; c.n = 2048; c.wid = 3; c.slots = 3; c.state_len = 2;
        c.cu = { 0, 0, 3, 12, 15 }; c.sidx = { 0, 2, 0, -1 }; c.hini = { 1, 0, 1, 1 };
        fill(c, 1);
        run(fn, c, "causal_conv1d prefill, width 3: empty, cold, warm and slot -1 sequences");
    }
    {   /* A decode step with drafts (num_accepted) over a window of width - 1 + 3. */
        ConvCase c; c.n = 1024; c.wid = 3; c.slots = 2; c.state_len = 2 + 3;
        c.cu = { 0, 4, 8 }; c.sidx = { 1, 0 }; c.hini = { 1, 1 }; c.nacc = { 2, 4 };
        fill(c, 1);
        run(fn, c, "causal_conv1d decode, width 3, num_accepted 2 and 4, a window of 5");
    }
    {   /* The widest and narrowest the row takes. */
        ConvCase c; c.n = 512; c.wid = 8; c.slots = 1; c.state_len = 7; c.cu = { 0, 10 };
        fill(c, 1);
        run(fn, c, "causal_conv1d prefill, width 8, 7 values of history");
        ConvCase d; d.n = 512; d.wid = 2; d.slots = 1; d.state_len = 1; d.cu = { 0, 5 };
        fill(d, 1);
        run(fn, d, "causal_conv1d prefill, width 2, one value of history");
    }
    {   /* The refusals: a dilation is not this op's; a window shallower than width - 1. */
        ConvCase c; c.n = 256; c.wid = 3; c.slots = 1; c.state_len = 2; c.cu = { 0, 4 };
        fill(c, 1);
        const int r1 = run(fn, c, "", 2, false);
        if (r1 == RAD_E_INVAL) ok("causal_conv1d refuses a dilation of 2");
        else fail("causal_conv1d: a dilation of 2 returned %d, not RAD_E_INVAL", r1);
        ConvCase d = c; d.state_len = 1; fill(d, 1);
        const int r2 = run(fn, d, "", 0, false);
        if (r2 == RAD_E_SHAPE) ok("causal_conv1d refuses a window shallower than width - 1");
        else fail("causal_conv1d: a window of 1 at width 3 returned %d, not RAD_E_SHAPE", r2);
    }
#endif
}

/* ---- rope, by value -----------------------------------------------------------------------------
 * run_row launches the rope rows with their required params only and checks that the output is
 * finite, so neither `ladder` nor a partial `rotary_dim` is exercised there. This case is libhalo's
 * (rope_ladder_case): an f32 mirror of libref's rotation at the three ladders. `head` is the
 * proportional ladder: pair i is (i, i + head_dim/2), the exponent's divisor is head_dim, and the
 * pairs from rotary_dim/2 on do not turn. Q and K heads rotate; the V head must come back byte
 * for byte. */
static void check_rope_numerics() {
    std::printf("== rope, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: rope is not run");
#else
    using namespace moenum;
    auto fn = (Launch)sym_r3d_or_gen("r3d_rad_rope");
    if (!fn) { fail("r3d_rad_rope is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    const long long M = 5, hd = 64, rot = 32, n_head = 2, nkv = 1, n_rope = n_head + nkv;
    const long long row = (n_head + 2 * nkv) * hd;
    const float theta = 10000.0f;
    const std::vector<int32_t> pos = { 0, 1, 7, 128, 4096 };
    for (const char* lad : { (const char*)nullptr, "rotary", "head" }) {
        const bool head = lad && !std::strcmp(lad, "head");
        const long long den = head ? hd : rot, off = head ? hd / 2 : rot / 2;
        char what[96];
        std::snprintf(what, sizeof(what), "rope neox, head_dim 64, rotary_dim 32, ladder %s",
                      lad ? lad : "absent");
        std::vector<uint16_t> x((size_t)(M * row));
        for (long long i = 0; i < M * row; ++i) {
            float v = (float)(((i * 5) % 17) - 8) / 9.0f;
            if (i % 13 == 0) v *= 4.0f;                        /* a few big channels */
            x[(size_t)i] = f32_to_bf16(v);
        }
        Dev dv;
        RadTensor t[2] = { dense(dv.put_vec(x), RAD_BF16, M, row),
                           vec(dv.put_vec(pos), RAD_I32, M) };
        std::vector<RadParam> p = { pi("M", M), pi("head_dim", hd), pi("n_head", n_head),
                                    pi("n_head_kv", nkv),
                                    RadParam{ "theta", RAD_P_F64, 0, 0, nullptr, (double)theta },
                                    RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, 1.0 },
                                    ps("mode", "neox"), pi("rotary_dim", rot) };
        if (lad) p.push_back(ps("ladder", lad));
        void* rsc = dv.put(nullptr, 4096);
        const int rc = launch_sync(fn, t, 2, p, rsc, 4096);
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        auto got = StDevScope::get_vec<uint16_t>(t[0].data, x.size());
        std::vector<double> ref;
        std::vector<uint16_t> y;
        long long v_moved = 0;
        for (long long m = 0; m < M; ++m) {
            const size_t base = (size_t)(m * row);
            for (long long h = 0; h < n_rope; ++h) {
                std::vector<double> w((size_t)hd);
                for (long long e = 0; e < hd; ++e) w[(size_t)e] = bf16_to_f32(x[base + h * hd + e]);
                for (long long i = 0; i < rot / 2; ++i) {
                    const float x0 = bf16_to_f32(x[base + h * hd + i]);
                    const float x1 = bf16_to_f32(x[base + h * hd + i + off]);
                    const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
                    const float sn = sinf((float)pos[(size_t)m] * inv);
                    const float cs = cosf((float)pos[(size_t)m] * inv);
                    w[(size_t)i] = x0 * cs - x1 * sn;
                    w[(size_t)(i + off)] = x0 * sn + x1 * cs;
                }
                for (long long e = 0; e < hd; ++e) {
                    ref.push_back(w[(size_t)e]); y.push_back(got[base + h * hd + e]);
                }
            }
            for (long long e = 0; e < hd; ++e)
                v_moved += got[base + n_rope * hd + e] != x[base + n_rope * hd + e];
        }
        compare(what, ref, y, 2e-3);
        if (v_moved) fail("%s: %lld values of the V head moved", what, v_moved);
        else ok("%s: the V head byte for byte", what);
    }
#endif
}

/* ---- rope, the per-instance ladder: a launch that reads the table init built must write the very
 * bytes of a launch that builds the ladder into scratch (instance null). Same operands, same
 * params; neox and gptj, the three ladders, a partial rotary_dim, and the multi-component row. A
 * row whose init returns no instance (nothing cached) fails here, since the point is the cache. */
static void check_rope_cache_numerics() {
    std::printf("== rope, cached ladder against the per-launch ladder\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: rope is not run");
#else
    using namespace moenum;
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    struct Case { const char* row; const char* mode; const char* lad; long long rot; };
    const Case cases[] = {
        { "rope_bf16", "neox", nullptr, 64 },     { "rope_bf16", "neox", "rotary", 32 },
        { "rope_bf16", "neox", "head", 32 },      { "rope_bf16", "gptj", nullptr, 64 },
        { "rope_bf16", "gptj", "head", 32 },      { "rope_rows_bf16", "neox", "head", 32 },
        { "rope_mc_bf16", "mrope", nullptr, 64 }, { "rope_mc_bf16", "imrope", "head", 32 },
    };
    const long long M = 37, hd = 64, n_head = 4, nkv = 2;
    const long long width = (n_head + 2 * nkv) * hd;
    int nc = 0, nfail = 0;
    for (const Case& c : cases) {
        const RadKernelInfo* k = find_row_any(c.row);
        char what[128];
        std::snprintf(what, sizeof(what), "%s %s ladder %s rotary_dim %lld", c.row, c.mode,
                      c.lad ? c.lad : "absent", c.rot);
        if (!k || !k->init || !k->fini || !k->launch) { fail("%s: row or its init is missing", what); ++nfail; continue; }
        std::vector<uint16_t> x((size_t)(M * width));
        for (size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16((float)(((long long)(i * 7) % 23) - 11) / 5.0f);
        std::vector<int32_t> pos((size_t)M);
        for (long long m = 0; m < M; ++m) pos[(size_t)m] = (int32_t)(m * 131 % 4093);
        std::vector<RadParam> p = { pi("M", M), pi("head_dim", hd), pi("n_head", n_head),
                                    pi("n_head_kv", nkv),
                                    RadParam{ "theta", RAD_P_F64, 0, 0, nullptr, 10000.0 },
                                    RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, 1.0 },
                                    ps("mode", c.mode), pi("rotary_dim", c.rot) };
        if (c.lad) p.push_back(ps("ladder", c.lad));
        Dev dv;
        void* dx[2] = { dv.put_vec(x), dv.put_vec(x) };
        void* dp = dv.put_vec(pos);
        void* rsc = dv.put(nullptr, 4096);
        void* inst = nullptr;
        const int irc = k->init(p.data(), (int)p.size(), 0, 1, &inst);
        int rc[2] = { 1, 1 };
        for (int w = 0; w < 2; ++w) {   /* 0: no instance (scratch ladder), 1: the cached ladder */
            RadTensor t[2] = { dense(dx[w], RAD_BF16, M, width), vec(dp, RAD_I32, M) };
            RadArgs a{ t, 2, p.data(), (int)p.size(), rsc, 4096, w ? inst : nullptr, 0, 1 };
            rc[w] = k->launch(&a, nullptr);
            hipDeviceSynchronize();
        }
        std::vector<uint16_t> g0(x.size()), g1(x.size());
        StDevScope::get_into(dx[0], g0);
        StDevScope::get_into(dx[1], g1);
        k->fini(inst);
        if (irc != RAD_OK || !inst) fail("%s: init returned %d, instance %s", what, irc, inst ? "set" : "null");
        else if (rc[0] != 0 || rc[1] != 0) fail("%s: launches returned %d, %d", what, rc[0], rc[1]);
        else if (std::memcmp(g0.data(), g1.data(), g0.size() * 2) != 0) fail("%s: cached and per-launch bytes differ", what);
        else { ++nc; continue; }
        ++nfail;
    }
    if (nfail) fail("rope cache: %d of %d cases failed", nfail, nc + nfail);
    else ok("rope cache: %d cases byte-identical to the per-launch ladder", nc);
#endif
}

/* ---- rope, YaRN --------------------------------------------------------------------------------
 * Gemma 4's global layers (head_dim 512, factor 1e30: the pairs past `high` do not turn) and a
 * mild YaRN with a magnitude other than 1. The row's launch must match libref within the rope
 * tolerance, and its cached instance -- and a stale instance keyed on other YaRN coefficients --
 * must reproduce the scratch launch byte for byte. */
static void check_rope_yarn_numerics() {
    std::printf("== rope, YaRN, by value against libref\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: rope YaRN is not run");
#else
    using namespace moenum;
    const RadKernelInfo* k = find_row_any("rope_bf16");
    if (!k || !k->launch || !k->init || !k->fini) { fail("rope_bf16 or its init is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    std::string path(g_plugin);
    const size_t slash = path.find_last_of('/');
    path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { skip("no reference library at %s (%s)", path.c_str(), dlerror()); return; }
    auto rc = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto ra = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    const RadKernelInfo* rk = nullptr;
    for (int i = 0; rc && ra && i < rc() && !rk; ++i) {
        const RadKernelInfo* q = ra(i);
        if (q && q->op && !std::strcmp(q->op, "rope") && q->launch) rk = q;
    }
    if (!rk) { skip("the reference declares no rope launch"); dlclose(h); return; }

    struct Case { long long hd, rot, n_head, nkv; double theta, yf, yl, yh, ym; };
    const Case cases[] = {
        { 512, 512, 4, 0, 1e6, 1e30, 63.5, 64.0, 1.0 },   /* Gemma 4's global layer */
        { 128, 128, 4, 2, 1e4, 4.0, 1.0, 32.0, 1.1 },     /* a mild YaRN with a magnitude */
    };
    const int32_t posv[9] = { 0, 1, 7, 128, 4096, 20000, 3, 99, 513 };
    const long long M = 9;
    int nc = 0, nfail = 0;
    for (const Case& c : cases) {
        const long long row = (c.n_head + 2 * c.nkv) * c.hd;
        const long long n_rope = c.n_head + c.nkv;
        char what[192];
        std::snprintf(what, sizeof(what),
                      "rope_bf16 YaRN head_dim %lld rotary_dim %lld n_head %lld n_head_kv %lld "
                      "factor %g low %g high %g magnitude %g",
                      c.hd, c.rot, c.n_head, c.nkv, c.yf, c.yl, c.yh, c.ym);
        std::vector<uint16_t> x((size_t)(M * row));
        for (long long i = 0; i < M * row; ++i) {
            float v = (float)(((i * 5) % 17) - 8) / 9.0f;
            if (i % 13 == 0) v *= 4.0f;
            x[(size_t)i] = f32_to_bf16(v);
        }
        std::vector<int32_t> pos(posv, posv + M);
        std::vector<RadParam> p = { pi("M", M), pi("head_dim", c.hd), pi("n_head", c.n_head),
                                    pi("n_head_kv", c.nkv),
                                    RadParam{ "theta", RAD_P_F64, 0, 0, nullptr, c.theta },
                                    RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, 1.0 },
                                    ps("mode", "neox"), pi("rotary_dim", c.rot),
                                    RadParam{ "yarn_factor", RAD_P_F64, 0, 0, nullptr, c.yf },
                                    RadParam{ "yarn_low", RAD_P_F64, 0, 0, nullptr, c.yl },
                                    RadParam{ "yarn_high", RAD_P_F64, 0, 0, nullptr, c.yh },
                                    RadParam{ "yarn_magnitude", RAD_P_F64, 0, 0, nullptr, c.ym } };
        /* 0: the row without an instance, 1: libref, 2: the row's own instance, 3: a stale one. */
        Dev d[4];
        void* dx[4];
        void* rsc[4];
        for (int w = 0; w < 4; ++w) {
            dx[w] = d[w].put(x.data(), x.size() * 2);
            rsc[w] = d[w].put(nullptr, 4096);
        }
        void* dp = d[1].put(pos.data(), pos.size() * 4);
        /* the same positions buffer on every device copy: one more per copy */
        void* dpx[4];
        for (int w = 0; w < 4; ++w) dpx[w] = w == 1 ? dp : d[w].put(pos.data(), pos.size() * 4);
        RadTensor t[4][2];
        for (int w = 0; w < 4; ++w) {
            t[w][0] = dense(dx[w], RAD_BF16, M, row);
            t[w][1] = vec(dpx[w], RAD_I32, M);
        }
        void* inst = nullptr;
        const int irc = k->init(p.data(), (int)p.size(), 0, 1, &inst);
        RadArgs a0{ t[0], 2, p.data(), (int)p.size(), rsc[0], 4096, nullptr, 0, 1 };
        const int r0 = k->launch(&a0, nullptr);
        RadArgs a1{ t[1], 2, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const int r1 = rk->launch(&a1, nullptr);
        RadArgs a2{ t[2], 2, p.data(), (int)p.size(), rsc[2], 4096, inst, 0, 1 };
        const int r2 = k->launch(&a2, nullptr);
        std::vector<RadParam> sp = p;
        for (RadParam& q : sp) {
            if (!q.key) continue;
            if (!std::strcmp(q.key, "yarn_factor")) q.dval = 8.0;
            if (!std::strcmp(q.key, "yarn_low")) q.dval = 2.0;
        }
        void* stale = nullptr;
        const int src = k->init(sp.data(), (int)sp.size(), 0, 1, &stale);
        RadArgs a3{ t[3], 2, p.data(), (int)p.size(), rsc[3], 4096, stale, 0, 1 };
        const int r3 = k->launch(&a3, nullptr);
        hipDeviceSynchronize();
        k->fini(inst);
        k->fini(stale);
        if (irc != RAD_OK || !inst) { fail("%s: init returned %d, instance %s", what, irc, inst ? "set" : "null"); ++nfail; continue; }
        if (src != RAD_OK || !stale) { fail("%s: the stale init returned %d, instance %s", what, src, stale ? "set" : "null"); ++nfail; continue; }
        if (r0 != 0 || r1 != 0 || r2 != 0 || r3 != 0) {
            fail("%s: launches returned %d, %d, %d, %d", what, r0, r1, r2, r3);
            ++nfail;
            continue;
        }
        std::vector<uint16_t> got((size_t)(M * row)), want((size_t)(M * row));
        std::vector<uint16_t> g2((size_t)(M * row)), g3((size_t)(M * row));
        StDevScope::get_into(dx[0], got);
        StDevScope::get_into(dx[1], want);
        StDevScope::get_into(dx[2], g2);
        StDevScope::get_into(dx[3], g3);
        std::vector<double> ref;
        std::vector<uint16_t> y;
        for (long long m = 0; m < M; ++m) {
            const size_t base = (size_t)(m * row);
            for (long long e = 0; e < n_rope * c.hd; ++e) {
                ref.push_back(bf16_to_f32(want[base + e]));
                y.push_back(got[base + e]);
            }
        }
        compare(what, ref, y, 2e-3);
        long long v_moved = 0;
        for (long long m = 0; m < M; ++m) {
            const size_t base = (size_t)(m * row + n_rope * c.hd);
            for (long long e = 0; e < c.nkv * c.hd; ++e) v_moved += got[base + e] != x[base + e];
        }
        if (v_moved) fail("%s: %lld values of the V heads moved", what, v_moved);
        else ok("%s: the V heads byte for byte", what);
        if (std::memcmp(got.data(), g2.data(), got.size() * 2) != 0) {
            fail("%s: the cached ladder's bytes differ from the scratch ladder's", what);
            ++nfail;
        } else if (std::memcmp(got.data(), g3.data(), got.size() * 2) != 0) {
            fail("%s: the stale instance's table was read (its bytes differ)", what);
            ++nfail;
        } else ++nc;
    }
    if (nfail) fail("rope YaRN: %d of %d cases failed", nfail, nc + nfail);
    else ok("rope YaRN: %d cases, instance and stale-instance bytes equal the scratch launch", nc);
#endif
}

/* ---- rope_table, by value ----------------------------------------------------------------------
 * The cos/sin plane each position writes at its own row. A host mirror evaluates the same f32
 * ladder and sincos; a position outside the table writes nothing, so those rows keep a sentinel.
 * Both table dtypes and both position widths are exercised, under the absent and the proportional
 * ladder. */
static void check_rope_table_numerics() {
    std::printf("== rope_table, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: rope_table is not run");
#else
    using namespace moenum;
    auto fn = (Launch)sym_r3d_or_gen("r3d_rad_rope_table");
    if (!fn) { fail("r3d_rad_rope_table is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    const long long M = 8, R = 16, rot = 32, half = rot / 2;
    const float theta = 10000.0f;
    const int32_t pos32[M] = { 0, 9, 15, 3, -1, 16, 12, 2 };   /* 9, 15, 12 are at or past M but inside the table; 16 is past the table */
    const int64_t pos64[M] = { 0, 9, 15, 3, -1, 16, 12, 2 };
    for (int it = 0; it < 3; ++it) {
        const bool bf = it == 1;
        const bool i64 = it == 2;
        const uint32_t dt = bf ? RAD_BF16 : RAD_F32;
        const long long es = bf ? 2 : 4;
        const float sentinel = 42.0f;
        for (const char* lad : { (const char*)nullptr, "head" }) {
            const long long den = lad ? 64 : rot;
            char what[128];
            std::snprintf(what, sizeof(what), "rope_table %s, %s positions, ladder %s",
                          bf ? "bf16" : "f32", i64 ? "i64" : "i32", lad ? lad : "absent");
            Dev dv;
            std::vector<uint8_t> init((size_t)(R * rot) * es), got(init.size());
            for (long long i = 0; i < R * rot; ++i) {
                if (bf) { const uint16_t h = f32_to_bf16(sentinel); std::memcpy(&init[(size_t)i * 2], &h, 2); }
                else std::memcpy(&init[(size_t)i * 4], &sentinel, 4);
            }
            RadTensor t[2] = {
                i64 ? vec(dv.put(pos64, sizeof(pos64)), RAD_I64, M)
                    : vec(dv.put(pos32, sizeof(pos32)), RAD_I32, M),
                dense(dv.put_vec(init), dt, R, rot) };
            std::vector<RadParam> p = { pi("M", M), pi("rot", rot),
                                        RadParam{ "theta", RAD_P_F64, 0, 0, nullptr, (double)theta },
                                        RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, 1.0 },
                                        ps("dtype", bf ? "bf16" : "f32") };
            if (lad) { p.push_back(pi("head_dim", 64)); p.push_back(ps("ladder", lad)); }
            const int rc = launch_sync(fn, t, 2, p);
            if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
            StDevScope::get_into(t[1].data, got);
            long long bad = 0, moved = 0;
            std::vector<int> named((size_t)R, 0);
            for (long long m = 0; m < M; ++m) {
                const long long pp = i64 ? pos64[m] : (long long)pos32[m];
                if (pp >= 0 && pp < R) named[(size_t)pp] = 1;
            }
            for (long long r = 0; r < R; ++r) {
                for (long long i = 0; i < rot; ++i) {
                    const size_t at = (size_t)(r * rot + i);
                    if (!named[(size_t)r]) {
                        const float g = bf ? bf16_to_f32([&] {
                            uint16_t h; std::memcpy(&h, &got[at * 2], 2); return h; }())
                                           : [&] { float f; std::memcpy(&f, &got[at * 4], 4); return f; }();
                        moved += g != sentinel;   /* an unnamed row must keep the sentinel */
                        continue;
                    }
                    const float p = (float)r;
                    const float inv = 1.0f / powf(theta, (float)(2 * (i < half ? i : i - half)) /
                                                             (float)den);
                    float sn, cs;
                    sincosf(p * inv, &sn, &cs);
                    const float ref = i < half ? cs : sn;
                    if (bf) {
                        uint16_t h; std::memcpy(&h, &got[at * 2], 2);
                        bad += h != f32_to_bf16(ref);
                    } else {
                        float g; std::memcpy(&g, &got[at * 4], 4);
                        bad += fabsf(g - ref) > 1e-4f * (1.0f + fabsf(ref));
                    }
                }
            }
            if (bad) fail("%s: %lld values differ from the host mirror", what, bad);
            else ok("%s: every named row matches", what);
            if (moved) fail("%s: %lld values of unnamed rows moved", what, moved);
            else ok("%s: unnamed rows kept, byte for byte", what);
        }
    }
#endif
}

/* ---- qk_norm_rope, the per-head kernel against libref, by value --------------------------------
 * The row is libgeneric's neox body on a per-head grid. On 2.6.0 there is no libr3d unfused chain
 * for it (rmsnorm and rope live in libgeneric), so the oracle is libref.so's own qk_norm_rope row,
 * the same reference the row loop checks every row against. Gemma 4's shapes at 256 and 512
 * (v_norm 1) sit beside the smaller bands and the partial-rotary band. */
static void check_qk_norm_rope_head_numerics() {
    std::printf("== qk_norm_rope: the per-head kernel against libref, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: qk_norm_rope is not run");
#else
    using namespace moenum;
    const RadKernelInfo* k = nullptr;
    for (int i = 0; i < rows() && !k; ++i) {
        const RadKernelInfo* r = row_at(i);
        if (r && r->name && !std::strcmp(r->name, "qk_norm_rope_bf16")) k = r;
    }
    if (!k || !k->launch) { fail("qk_norm_rope_bf16 or its launch is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    std::string path(g_plugin);
    const size_t slash = path.find_last_of('/');
    path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { skip("no reference library at %s (%s)", path.c_str(), dlerror()); return; }
    auto rc = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto ra = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    const RadKernelInfo* rk = nullptr;
    for (int i = 0; rc && ra && i < rc() && !rk; ++i) {
        const RadKernelInfo* q = ra(i);
        if (q && q->op && !std::strcmp(q->op, "qk_norm_rope") && q->launch) rk = q;
    }
    if (!rk) { skip("the reference declares no qk_norm_rope launch"); dlclose(h); return; }

    const long long M = 5;
    uint32_t st = 0x9E37u;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u;
                       return ((st >> 8) & 0xffffu) / 65536.0f - 0.5f; };
    auto pf = [](const char* key, double v) { return RadParam{ key, RAD_P_F64, 0, 0, nullptr, v }; };

    struct Case { long long hd, rot, nh, nkv; int vn; bool bf16w; };
    const Case cases[] = {
        {  64,  64,  4, 2, 0, false }, { 128, 128,  4, 2, 0, true  },
        { 256, 256, 16, 8, 1, false }, { 512, 512, 16, 8, 1, false },
        { 256, 128, 16, 8, 0, false }, { 512, 128, 16, 8, 0, false },
    };
    const int ncase = (int)(sizeof(cases) / sizeof(cases[0]));
    int ncmp = 0, nfail = 0;
    for (const Case& c : cases) {
        const long long width = (c.nh + 2 * c.nkv) * c.hd;
        std::vector<uint16_t> x((size_t)(M * width));
        for (auto& v : x) v = f32_to_bf16(rnd() * 6.0f);
        std::vector<float> wf((size_t)c.hd);
        std::vector<uint16_t> wb((size_t)c.hd);
        for (long long i = 0; i < c.hd; ++i) {
            wf[(size_t)i] = rnd();
            wb[(size_t)i] = f32_to_bf16(rnd());
        }
        std::vector<int32_t> posv((size_t)M);
        for (long long m = 0; m < M; ++m) posv[(size_t)m] = (int32_t)(m * 37);

        char what[160];
        std::snprintf(what, sizeof what,
                      "qk_norm_rope head_dim %lld rotary_dim %lld v_norm %d %s gain",
                      c.hd, c.rot, c.vn, c.bf16w ? "bf16" : "f32");
        Dev dv;
        void* qa = dv.put(x.data(), x.size() * 2);
        void* qb = dv.put(x.data(), x.size() * 2);
        void* pd = dv.put(posv.data(), posv.size() * 4);
        void* gd = c.bf16w ? dv.put(wb.data(), wb.size() * 2)
                           : dv.put(wf.data(), wf.size() * 4);
        const uint32_t gdt = c.bf16w ? RAD_BF16 : RAD_F32;
        const std::vector<RadParam> pp = {
            pi("M", M), pi("head_dim", c.hd), pi("n_head", c.nh), pi("n_head_kv", c.nkv),
            pi("rotary_dim", c.rot), pi("v_norm", c.vn), ps("mode", "neox"),
            pf("theta", 10000.0), pf("eps", 1e-6), pf("scale", 1.0), pf("wadd", 0.0),
        };
        auto call = [&](const RadKernelInfo* row, void* qd) -> int {
            RadTensor t[4] = {};
            t[0] = dense(qd, RAD_BF16, M, width);
            t[1] = vec(pd, RAD_I32, M);
            t[2] = vec(gd, gdt, c.hd);
            t[3] = vec(gd, gdt, c.hd);
            RadArgs a{ t, 4, pp.data(), (int)pp.size(), nullptr, 0, nullptr, 0, 1 };
            return row->launch(&a, nullptr);
        };
        const int rc0 = call(k, qa);
        const int rc1 = call(rk, qb);
        hipDeviceSynchronize();
        if (rc0 || rc1) { fail("%s: launches returned %d, %d", what, rc0, rc1); ++nfail; continue; }

        std::vector<uint16_t> ha(x.size()), hb(x.size());
        hipMemcpy(ha.data(), qa, x.size() * 2, hipMemcpyDeviceToHost);
        hipMemcpy(hb.data(), qb, x.size() * 2, hipMemcpyDeviceToHost);
        std::vector<double> ref;
        std::vector<uint16_t> y;
        ref.reserve(x.size());
        y.reserve(x.size());
        for (size_t i = 0; i < x.size(); ++i) { ref.push_back(bf16_to_f32(hb[i])); y.push_back(ha[i]); }
        compare(what, ref, y, 2e-3);
        long long nd = 0;
        for (size_t i = 0; i < x.size(); ++i) nd += ha[i] != hb[i];
        if (nd == 0) { ok("%s: byte-exact against libref", what); ++ncmp; }
        else std::printf("   (%s: %lld of %zu bf16 values differ; tolerance-limited)\n", what,
                         nd, x.size());
    }
    if (nfail) fail("qk_norm_rope: %d of %d cases failed", nfail, ncase);
    else ok("qk_norm_rope: %d geometries, %d byte-exact", ncase, ncmp);
    dlclose(h);
#endif
}

/* ---- qk_norm_rope_gate, byte for byte against the unfused chain ------------------------------
 * The oracle is libr3d's own rmsnorm row on the device (the gain is `w + wadd`, f32) for the q and k
 * heads, then the rotation on the host from the norm's bf16 output and the same f32 cos/sin table
 * (the file is built -ffp-contract=off, so each product rounds as the kernel's does), then a copy
 * of the gate half of the projection. head_dim 64/128/256, n_head 0 (K-only) and 24, M 1 and 64. */
static void check_qk_norm_rope_gate_numerics() {
    std::printf("== qk_norm_rope_gate against rmsnorm + rotation + gate copy, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: qk_norm_rope_gate is not run");
#else
    using namespace moenum;
    auto fn   = (Launch)dlsym(g_h, "r3d_rad_qk_norm_rope_gate");
    auto norm = (Launch)dlsym(g_h, "r3d_rad_rmsnorm");
    if (!fn || !norm) { skip("r3d_rad_qk_norm_rope_gate or r3d_rad_rmsnorm moved to libgeneric"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    const long long nkv = 2, rows_tab = 128;
    const float eps = 1e-6f, wadd = 1.0f;
    StLcg32 rng(0x51F3u); auto rnd = [&]() { return rng.next_u16_sym(); };
    for (const long long hd : { 64LL, 128LL, 256LL })
    for (const long long nq : { 0LL, 24LL })
    for (const long long M : { 1LL, 64LL }) {
        const long long rot = hd / 2, half = rot / 2, qgw = nq * 2 * hd, kw = nkv * hd;
        char what[96];
        std::snprintf(what, sizeof(what), "qk_norm_rope_gate head_dim %lld, n_head %lld, M %lld",
                      hd, nq, M);
        std::vector<uint16_t> qg((size_t)(M * qgw)), k((size_t)(M * kw));
        for (auto& x : qg) x = f32_to_bf16(rnd() * 6.0f);
        for (auto& x : k)  x = f32_to_bf16(rnd() * 6.0f);
        std::vector<float> wq((size_t)hd), wk((size_t)hd), tab((size_t)(rows_tab * rot));
        for (auto& x : wq) x = rnd();
        for (auto& x : wk) x = rnd();
        for (long long r = 0; r < rows_tab; ++r)
            for (long long i = 0; i < half; ++i) {
                const float ang = (float)(r + 1) * (0.37f / (float)(i + 1));
                tab[(size_t)(r * rot + i)] = cosf(ang);
                tab[(size_t)(r * rot + half + i)] = sinf(ang);
            }
        std::vector<int32_t> pos((size_t)M);
        for (long long m = 0; m < M; ++m) pos[(size_t)m] = (int32_t)((m * 37 + 5) % rows_tab);

        /* The fused launch. Absent operands stay as zero-initialised (null-data) tensors. */
        Dev dv;
        RadTensor t[9] = {};
        if (nq) {
            t[0] = dense(dv.put_vec(qg), RAD_BF16, M, qgw);
            t[4] = vec(dv.put_vec(wq), RAD_F32, hd);
            t[6] = dense(dv.put(nullptr, (size_t)(M * nq * hd) * 2), RAD_BF16, M, nq * hd);
            t[8] = dense(dv.put(nullptr, (size_t)(M * nq * hd) * 2), RAD_BF16, M, nq * hd);
        }
        t[1] = dense(dv.put_vec(k), RAD_BF16, M, kw);
        t[2] = dense(dv.put_vec(tab), RAD_F32, rows_tab, rot);
        t[3] = vec(dv.put_vec(pos), RAD_I32, M);
        t[5] = vec(dv.put_vec(wk), RAD_F32, hd);
        t[7] = dense(dv.put(nullptr, (size_t)(M * kw) * 2), RAD_BF16, M, kw);
        const RadParam p[] = { pi("M", M), pi("head_dim", hd), pi("n_head", nq),
                               pi("n_head_kv", nkv), pi("rot", rot), ps("q_dtype", "bf16"),
                               RadParam{ "eps", RAD_P_F64, 0, 0, nullptr, (double)eps },
                               RadParam{ "wadd", RAD_P_F64, 0, 0, nullptr, (double)wadd } };
        const int rc = launch_sync(fn, t, 9, p, (int)(sizeof(p) / sizeof(p[0])));
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        std::vector<uint16_t> gk((size_t)(M * kw)), gq((size_t)(M * nq * hd)), gg((size_t)(M * nq * hd));
        StDevScope::get_into(t[7].data, gk);
        if (nq) {
            StDevScope::get_into(t[6].data, gq);
            StDevScope::get_into(t[8].data, gg);
        }

        /* The chain: libr3d's rmsnorm over [rows, head_dim] on the device ... */
        auto run_norm = [&](const std::vector<uint16_t>& x, long long nrow,
                            const std::vector<float>& w, std::vector<uint16_t>& y) -> int {
            Dev d2;
            RadTensor nt[3] = { dense(d2.put(x.data(), x.size() * 2), RAD_BF16, nrow, hd),
                                vec(d2.put(w.data(), w.size() * 4), RAD_F32, hd),
                                dense(d2.put(nullptr, (size_t)(nrow * hd) * 2), RAD_BF16, nrow, hd) };
            const RadParam np[] = { pi("M", nrow), pi("n", hd),
                                    RadParam{ "eps", RAD_P_F64, 0, 0, nullptr, (double)eps },
                                    RadParam{ "wadd", RAD_P_F64, 0, 0, nullptr, (double)wadd },
                                    ps("dtype", "bf16") };
            const int r = launch_sync(norm, nt, 3, np, 5);
            y.assign(x.size(), 0);
            if (r == 0) hipMemcpy(y.data(), nt[2].data, y.size() * 2, hipMemcpyDeviceToHost);
            return r;
        };
        /* ... then the rotation of head `hh` of token `m` on the host. Pair (i, i + half) turns
         * for i < half; the rest of the head is copied. */
        auto rotate = [&](const std::vector<uint16_t>& y, long long m, long long hh, long long nh,
                          std::vector<uint16_t>& o) {
            const size_t b = (size_t)((m * nh + hh) * hd);
            const float* c = &tab[(size_t)pos[(size_t)m] * (size_t)rot];
            for (long long d = 0; d < hd; ++d) o[b + (size_t)d] = y[b + (size_t)d];
            for (long long i = 0; i < half; ++i) {
                const float x0 = bf16_to_f32(y[b + (size_t)i]);
                const float x1 = bf16_to_f32(y[b + (size_t)(i + half)]);
                const float cs = c[i], sn = c[half + i];
                o[b + (size_t)i] = f32_to_bf16(x0 * cs - x1 * sn);
                o[b + (size_t)(i + half)] = f32_to_bf16(x1 * cs + x0 * sn);
            }
        };
        std::vector<uint16_t> yk, ek((size_t)(M * kw));
        if (run_norm(k, M * nkv, wk, yk)) { fail("%s: the reference rmsnorm failed", what); continue; }
        for (long long m = 0; m < M; ++m)
            for (long long h = 0; h < nkv; ++h) rotate(yk, m, h, nkv, ek);
        long long bad_k = 0, bad_q = 0, bad_g = 0;
        for (size_t i = 0; i < gk.size(); ++i) bad_k += gk[i] != ek[i];
        if (nq) {
            std::vector<uint16_t> xq((size_t)(M * nq * hd)), yq, eq((size_t)(M * nq * hd));
            for (long long m = 0; m < M; ++m)
                for (long long h = 0; h < nq; ++h)
                    for (long long d = 0; d < hd; ++d)
                        xq[(size_t)((m * nq + h) * hd + d)] = qg[(size_t)(m * qgw + h * 2 * hd + d)];
            if (run_norm(xq, M * nq, wq, yq)) { fail("%s: the reference rmsnorm failed", what); continue; }
            for (long long m = 0; m < M; ++m)
                for (long long h = 0; h < nq; ++h) rotate(yq, m, h, nq, eq);
            for (size_t i = 0; i < gq.size(); ++i) bad_q += gq[i] != eq[i];
            for (long long m = 0; m < M; ++m)
                for (long long h = 0; h < nq; ++h)
                    for (long long d = 0; d < hd; ++d)
                        bad_g += gg[(size_t)((m * nq + h) * hd + d)] !=
                                 qg[(size_t)(m * qgw + h * 2 * hd + hd + d)];
        }
        if (bad_k || bad_q || bad_g)
            fail("%s: %lld k, %lld q and %lld gate values differ from the chain", what, bad_k, bad_q,
                 bad_g);
        else ok("%s: q, k and gate byte for byte", what);
    }
#endif
}

/* ---- qk_norm_rope_gate_kv_store_i8, byte for byte against the two-launch chain ---------------
 * The fused row against qk_norm_rope_gate and then kv_store_i8 on its k_out, both on the device:
 * q, k, the gate and the whole cache must agree to the byte. The slots include a negative one, one
 * past the cache (stores nothing) and the head of token 3 is all zeros (scale 0). The cache starts
 * as 0xA5 so a byte nobody writes is checked too. head_dim 64/128/256, n_head 0 and 8. */
static void check_qk_norm_rope_gate_kv_store_common(bool is_bf16) {
    const char* kv_str = is_bf16 ? "bf16" : "i8";
    const char* row_tag = is_bf16 ? "qk_norm_rope_gate_kv_store_bf16"
                                  : "qk_norm_rope_gate_kv_store_i8";
    const char* fused_sym = is_bf16 ? "r3d_rad_qk_norm_rope_gate_kv_store_bf16"
                                    : "r3d_rad_qk_norm_rope_gate_kv_store_i8";
    const char* store_sym = is_bf16 ? "r3d_rad_kv_store" : "r3d_rad_kv_store_i8";
    std::printf("== %s against qk_norm_rope_gate then kv_store_%s, by value\n", row_tag, kv_str);
#ifndef RAD_HAVE_HIP
    skip("built without HIP: %s is not run", row_tag);
#else
    using namespace moenum;
    auto fused = (Launch)dlsym(g_h, fused_sym);
    auto pro   = (Launch)dlsym(g_h, "r3d_rad_qk_norm_rope_gate");
    auto store = (Launch)dlsym(g_h, store_sym);
    if (!fused || !pro || !store) {
        skip("%s, r3d_rad_qk_norm_rope_gate or %s moved to libgeneric", fused_sym, store_sym);
        return;
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    const long long nkv = 2, bs = 8, nb = 3, M = 8, rows_tab = 128;
    const int32_t slots[8] = { 0, 9, -1, 23, 5, 100, 2, 17 };
    const float eps = 1e-6f, wadd = 1.0f;
    StLcg32 rng(0x7A11u); auto rnd = [&]() { return rng.next_u16_sym(); };
    for (const long long hd : { 64LL, 128LL, 256LL })
    for (const long long nq : { 0LL, 8LL }) {
        const long long rot = hd / 2, half = rot / 2, qgw = nq * 2 * hd, kw = nkv * hd;
        const long long row = is_bf16 ? 2 * hd : 2 * hd + 4;
        const long long row_bytes = is_bf16 ? 2 * row : row;
        const size_t nbytes = (size_t)(nb * nkv * bs * row_bytes);
        char what[96];
        std::snprintf(what, sizeof(what), "%s head_dim %lld, n_head %lld", row_tag, hd, nq);
        std::vector<uint16_t> qg((size_t)(M * qgw)), k((size_t)(M * kw)), v((size_t)(M * kw));
        for (auto& x : qg) x = f32_to_bf16(rnd() * 6.0f);
        for (auto& x : k)  x = f32_to_bf16(rnd() * 6.0f);
        for (auto& x : v)  x = f32_to_bf16(rnd() * 4.0f);
        for (long long d = 0; d < hd; ++d) { k[(size_t)(3 * kw + d)] = 0; v[(size_t)(3 * kw + d)] = 0; }
        std::vector<float> wq((size_t)hd), wk((size_t)hd), tab((size_t)(rows_tab * rot));
        for (auto& x : wq) x = rnd();
        for (auto& x : wk) x = rnd();
        for (long long r = 0; r < rows_tab; ++r)
            for (long long i = 0; i < half; ++i) {
                const float ang = (float)(r + 1) * (0.37f / (float)(i + 1));
                tab[(size_t)(r * rot + i)] = cosf(ang);
                tab[(size_t)(r * rot + half + i)] = sinf(ang);
            }
        std::vector<int32_t> pos((size_t)M);
        for (long long m = 0; m < M; ++m) pos[(size_t)m] = (int32_t)((m * 37 + 5) % rows_tab);

        struct Out { std::vector<uint16_t> q, k, g; std::vector<uint8_t> cache; };
        auto run = [&](bool one, Out& o) -> int {
            Dev dv;
            RadTensor t[12] = {};
            if (nq) {
                t[0] = dense(dv.put_vec(qg), RAD_BF16, M, qgw);
                t[4] = vec(dv.put_vec(wq), RAD_F32, hd);
                t[6] = dense(dv.put(nullptr, (size_t)(M * nq * hd) * 2), RAD_BF16, M, nq * hd);
                t[8] = dense(dv.put(nullptr, (size_t)(M * nq * hd) * 2), RAD_BF16, M, nq * hd);
            }
            t[1] = dense(dv.put_vec(k), RAD_BF16, M, kw);
            t[2] = dense(dv.put_vec(tab), RAD_F32, rows_tab, rot);
            t[3] = vec(dv.put_vec(pos), RAD_I32, M);
            t[5] = vec(dv.put_vec(wk), RAD_F32, hd);
            t[7] = dense(dv.put(nullptr, (size_t)(M * kw) * 2), RAD_BF16, M, kw);
            t[9]  = dense(dv.put_vec(v), RAD_BF16, M, kw);
            t[10] = vec(dv.put(slots, sizeof slots), RAD_I32, M);
            const std::vector<uint8_t> init(nbytes, 0xA5);
            t[11].data = dv.put(init.data(), nbytes);
            t[11].dtype = is_bf16 ? RAD_BF16 : RAD_I8; t[11].rank = 4;
            t[11].shape[0] = nb; t[11].shape[1] = nkv; t[11].shape[2] = bs; t[11].shape[3] = row;
            t[11].stride[0] = nkv * bs * row; t[11].stride[1] = bs * row; t[11].stride[2] = row;
            t[11].stride[3] = 1;
            const RadParam p[] = { pi("M", M), pi("head_dim", hd), pi("n_head", nq),
                                   pi("n_head_kv", nkv), pi("rot", rot), ps("q_dtype", "bf16"),
                                   st_pf("eps", (double)eps), st_pf("wadd", (double)wadd),
                                   pi("block_size", bs), ps("kv_dtype", kv_str) };
            int rc;
            if (one) {
                RadArgs a{ t, 12, p, 10, nullptr, 0, nullptr, 0, 1 };
                rc = fused(&a, nullptr);
            } else {
                rc = launch_nosync(pro, t, 9, p, 8);
                if (rc == 0) {
                    RadTensor s[4] = { t[7], t[9], t[10], t[11] };
                    const RadParam sp[] = { pi("M", M), pi("head_dim", hd), pi("n_head_kv", nkv),
                                            pi("block_size", bs), ps("kv_dtype", kv_str) };
                    rc = launch_nosync(store, s, 4, sp, 5);
                }
            }
            hipDeviceSynchronize();
            o.k.assign((size_t)(M * kw), 0);
            o.q.assign((size_t)(M * nq * hd), 0);
            o.g.assign((size_t)(M * nq * hd), 0);
            o.cache.assign(nbytes, 0);
            hipMemcpy(o.k.data(), t[7].data, o.k.size() * 2, hipMemcpyDeviceToHost);
            if (nq) {
                hipMemcpy(o.q.data(), t[6].data, o.q.size() * 2, hipMemcpyDeviceToHost);
                hipMemcpy(o.g.data(), t[8].data, o.g.size() * 2, hipMemcpyDeviceToHost);
            }
            hipMemcpy(o.cache.data(), t[11].data, nbytes, hipMemcpyDeviceToHost);
            return rc;
        };
        Out a1, a2;
        const int r1 = run(true, a1), r2 = run(false, a2);
        if (r1 || r2) { fail("%s: launches returned %d (fused) and %d (chain)", what, r1, r2); continue; }
        long long bad_k = 0, bad_q = 0, bad_g = 0, bad_c = 0, first = -1;
        for (size_t i = 0; i < a1.k.size(); ++i) bad_k += a1.k[i] != a2.k[i];
        for (size_t i = 0; i < a1.q.size(); ++i) bad_q += a1.q[i] != a2.q[i];
        for (size_t i = 0; i < a1.g.size(); ++i) bad_g += a1.g[i] != a2.g[i];
        for (size_t i = 0; i < nbytes; ++i)
            if (a1.cache[i] != a2.cache[i]) { ++bad_c; if (first < 0) first = (long long)i; }
        if (bad_k || bad_q || bad_g || bad_c)
            fail("%s: %lld k, %lld q, %lld gate values and %lld cache bytes differ (first cache byte %lld, "
                 "row offset %lld of %lld)", what, bad_k, bad_q, bad_g, bad_c, first,
                 first < 0 ? -1LL : first % row_bytes, row_bytes);
        else ok("%s: q, k, gate and the cache byte for byte", what);
    }
#endif
}

static void check_qk_norm_rope_gate_kv_store_i8_numerics() {
    check_qk_norm_rope_gate_kv_store_common(false);
}

static void check_qk_norm_rope_gate_kv_store_bf16_numerics() {
    check_qk_norm_rope_gate_kv_store_common(true);
}

/* ---- rope mrope / imrope, by value ---------------------------------------------------------------
 * [3, M] component-major positions (the three rows differ at every token), `sections`, neox pairing
 * (i, i + rot/2), one ladder in `den`. The mirror picks each frequency's component as libref's
 * rope_freqs: imrope 1 where i % 3 == 1 && i < 3*s1, 2 where i % 3 == 2 && i < 3*s2, else 0; mrope
 * contiguous sections. The last case is [M] positions with imrope: every component is that one. */
static void check_rope_mc_numerics() {
    std::printf("== rope mrope / imrope, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: rope_mc is not run");
#else
    using namespace moenum;
    auto fn = (Launch)sym_r3d_or_gen("r3d_rad_rope_mc");
    if (!fn) { fail("r3d_rad_rope_mc is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    struct Case { const char* mode; const char* sec; long long rot; const char* ladder; bool multi; };
    const Case cases[] = {
        { "imrope", "11 11 10", 64, nullptr, true },
        { "imrope", "6 5 5",    32, "head",  true },
        { "mrope",  "16 8 8",   64, nullptr, true },
        { "mrope",  "8 4 4",    32, "rotary", true },
        { "imrope", "11 11 10", 64, nullptr, false },
    };
    const long long M = 5, hd = 64, n_head = 2, nkv = 1, n_rope = n_head + nkv;
    const long long row = (n_head + 2 * nkv) * hd;
    const float theta = 10000.0f;
    const std::vector<int32_t> pos = { 0, 1, 7, 128, 4096,     /* component 0 */
                                       3, 9, 2, 50, 100,       /* component 1 */
                                       5, 5, 60, 1, 7 };       /* component 2 */
    for (const Case& cs : cases) {
        const bool imr = !std::strcmp(cs.mode, "imrope");
        const long long half = cs.rot / 2;
        const bool head = cs.ladder && !std::strcmp(cs.ladder, "head");
        const long long den = head ? hd : cs.rot;
        int sec[3] = { 0, 0, 0 };
        std::sscanf(cs.sec, "%d %d %d", &sec[0], &sec[1], &sec[2]);
        char what[128];
        std::snprintf(what, sizeof(what), "rope %s sections \"%s\" rotary_dim %lld ladder %s, %s",
                      cs.mode, cs.sec, cs.rot, cs.ladder ? cs.ladder : "absent",
                      cs.multi ? "[3, M] positions" : "[M] positions");
        std::vector<uint16_t> x((size_t)(M * row));
        for (long long i = 0; i < M * row; ++i) {
            float v = (float)(((i * 5) % 17) - 8) / 9.0f;
            if (i % 13 == 0) v *= 4.0f;
            x[(size_t)i] = f32_to_bf16(v);
        }
        Dev dv;
        RadTensor t[2] = { dense(dv.put_vec(x), RAD_BF16, M, row),
                           cs.multi ? dense(dv.put_vec(pos), RAD_I32, 3, M)
                                    : vec(dv.put(pos.data(), (size_t)M * 4), RAD_I32, M) };
        std::vector<RadParam> p = { pi("M", M), pi("head_dim", hd), pi("n_head", n_head),
                                    pi("n_head_kv", nkv),
                                    RadParam{ "theta", RAD_P_F64, 0, 0, nullptr, (double)theta },
                                    RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, 1.0 },
                                    ps("mode", cs.mode), ps("sections", cs.sec),
                                    pi("rotary_dim", cs.rot) };
        if (cs.ladder) p.push_back(ps("ladder", cs.ladder));
        void* rsc = dv.put(nullptr, 4096);
        const int rc = launch_sync(fn, t, 2, p, rsc, 4096);
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        auto got = StDevScope::get_vec<uint16_t>(t[0].data, x.size());
        std::vector<double> ref;
        std::vector<uint16_t> y;
        long long v_moved = 0;
        for (long long m = 0; m < M; ++m) {
            const size_t base = (size_t)(m * row);
            for (long long h = 0; h < n_rope; ++h) {
                std::vector<double> w((size_t)hd);
                for (long long e = 0; e < hd; ++e) w[(size_t)e] = bf16_to_f32(x[base + h * hd + e]);
                for (long long i = 0; i < half; ++i) {
                    int c = 0;
                    if (cs.multi) {
                        if (imr) {
                            if (i % 3 == 1 && i < 3 * sec[1]) c = 1;
                            else if (i % 3 == 2 && i < 3 * sec[2]) c = 2;
                        } else if (i >= sec[0]) {
                            c = (i >= sec[0] + sec[1]) ? 2 : 1;
                        }
                    }
                    const float pp = (float)pos[(size_t)(c * M + m)];
                    const float x0 = bf16_to_f32(x[base + h * hd + i]);
                    const float x1 = bf16_to_f32(x[base + h * hd + i + half]);
                    const float inv = 1.0f / powf(theta, (float)(2 * i) / (float)den);
                    const float sn = sinf(pp * inv), cos_ = cosf(pp * inv);
                    w[(size_t)i] = x0 * cos_ - x1 * sn;
                    w[(size_t)(i + half)] = x0 * sn + x1 * cos_;
                }
                for (long long e = 0; e < hd; ++e) {
                    ref.push_back(w[(size_t)e]); y.push_back(got[base + h * hd + e]);
                }
            }
            for (long long e = 0; e < hd; ++e)
                v_moved += got[base + n_rope * hd + e] != x[base + n_rope * hd + e];
        }
        compare(what, ref, y, 2e-3);
        if (v_moved) fail("%s: %lld values of the V head moved", what, v_moved);
        else ok("%s: the V head byte for byte", what);
    }
#endif
}

/* ---- the rotated int8 quantisers over a head-shaped x --------------------------------------------
 * The step hands had_quant_act_i8g an x of [M, heads, head_dim] (a gdn / attention output): the row
 * is the `n` parameter, not the last axis. At M=60 n=4096 group=256 (qwen3.5-35b-a3b-w4a8, step 0)
 * the row had_quant_act_iq8r used to refuse at issue (K = 128, 128 % 256 != 0); the rank-3 launch
 * must give the rank-2 launch's codes and scales byte for byte. */
static void check_had_quant_head_shaped() {
    std::printf("== had_quant_act_iq8r over a rank-3 x [M, heads, head_dim], M=60 n=4096 group=256\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace convnum;
    const RadKernelInfo* k = nullptr;
    for (int i = 0; i < rows() && !k; ++i) {
        const RadKernelInfo* r = row_at(i);
        if (r && r->name && !std::strcmp(r->name, "had_quant_act_iq8r")) k = r;
    }
    if (!k || !k->launch) { fail("the row had_quant_act_iq8r is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x51A7u); auto rnd = [&]() { return rng.next_u16_sym(); };
    const long long M = 60, n = 4096, G = n / 256;
    std::vector<uint16_t> x((size_t)(M * n));
    for (auto& v : x) v = f32_to_bf16(rnd() * 8.0f);
    Dev dv;
    void* dx = dv.put_vec(x);
    void* dq[2] = { dv.put(nullptr, (size_t)(M * n)), dv.put(nullptr, (size_t)(M * n)) };
    void* ds[2] = { dv.put(nullptr, (size_t)(M * G) * 4), dv.put(nullptr, (size_t)(M * G) * 4) };
    int rc[2] = { -99, -99 };
    for (int v = 0; v < 2; ++v) {
        RadTensor xt = dense(dx, RAD_BF16, M, n);
        if (v) {   /* [M, 32, 128] */
            xt.rank = 3; xt.shape[0] = M; xt.shape[1] = 32; xt.shape[2] = 128;
            xt.stride[0] = n; xt.stride[1] = 128; xt.stride[2] = 1;
        }
        RadTensor t[3] = { xt, dense(dq[v], RAD_I8, M, n), dense(ds[v], RAD_F32, M, G) };
        std::vector<RadParam> p = { pi("M", M), pi("n", n), pi("group", 256), ps("dtype", "bf16") };
        RadArgs a{ t, 3, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        rc[v] = k->launch(&a, nullptr);
    }
    hipDeviceSynchronize();
    if (rc[0] != 0 || rc[1] != 0) { fail("had_quant_act_iq8r M=60 n=4096: launches returned %d / %d", rc[0], rc[1]); return; }
    std::vector<uint8_t> q0((size_t)(M * n)), q1((size_t)(M * n)), s0((size_t)(M * G) * 4), s1((size_t)(M * G) * 4);
    StDevScope::get_into(dq[0], q0);
    StDevScope::get_into(dq[1], q1);
    StDevScope::get_into(ds[0], s0);
    StDevScope::get_into(ds[1], s1);
    if (q0 != q1 || s0 != s1) fail("had_quant_act_iq8r M=60 n=4096: rank-3 x differs from rank-2 x");
    else ok("had_quant_act_iq8r M=60 n=4096 group=256: rank-3 [60,32,128] x byte-identical to rank-2");
#endif
}

/* ---- gated_had_quant_i8g at group 128 through the row, any n % 128 from 256 ---------------------
 * The row gated_had_quant_i8g_g128_bf16 (r3dh_rad_gated_had_quant_i8g) against libr3d's own chain:
 * silu_mul's product within one bf16 ulp (libref's silu differs in the last bit sometimes), then
 * had_quant_act_i8g at group 128 over the ROW's product must give its codes and scales byte for byte,
 * tying the codes to the quantiser's rotation without depending on the silu ulp. */
static void check_gated_had_g128_numerics() {
    std::printf("== gated_had_quant_i8g_g128_bf16 against libref silu_mul + had_quant_act_i8g, "
                "by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    const RadKernelInfo* k = nullptr;
    for (int i = 0; i < rows() && !k; ++i) {
        const RadKernelInfo* r = row_at(i);
        if (r && r->name && !std::strcmp(r->name, "gated_had_quant_i8g_g128_bf16")) k = r;
    }
    if (!k || !k->launch) { fail("the row gated_had_quant_i8g_g128_bf16 is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    auto sfn = (Launch)sym_r3d_or_gen("r3d_rad_silu_mul");
    auto qfn = (Launch)dlsym(g_h, "r3d_rad_had_quant_act_i8g");
    if (!sfn || !qfn) { fail("r3d_rad_silu_mul / r3d_rad_had_quant_act_i8g is missing"); return; }
    StLcg32 rng(0x9E37u); auto rnd = [&]() { return rng.next_u16_sym(); };
    const long long M = 37;
    for (long long n : { 256LL, 384LL, 512LL, 4352LL, 17408LL }) {
        const long long G = n / 128;
        char what[128];
        std::snprintf(what, sizeof(what), "row gated_had_quant_i8g_g128_bf16 n %lld", n);
        std::vector<uint16_t> gu((size_t)(M * 2 * n));
        for (long long r = 0; r < M; ++r)
            for (long long c = 0; c < 2 * n; ++c) {
                const bool gate = c < n;
                float val = gate ? rnd() * 12.0f : rnd() * ((c % 71) == 0 ? 25.0f : 3.0f);
                if (!gate && r == 3 && c - n < 128) val = 0.0f;   /* row 3, group 0: all zero */
                gu[(size_t)(r * 2 * n + c)] = f32_to_bf16(val);
            }
        Dev dv;
        void* dgu = dv.put_vec(gu);
        void* dq = dv.put(nullptr, (size_t)(M * n));
        void* dsc = dv.put(nullptr, (size_t)(M * G) * 4);
        void* dy = dv.put(nullptr, (size_t)(M * n) * 2);
        void* dyref = dv.put(nullptr, (size_t)(M * n) * 2);
        void* dqref = dv.put(nullptr, (size_t)(M * n));
        void* dscref = dv.put(nullptr, (size_t)(M * G) * 4);
        int lrc;
        {
            RadTensor t[4] = { dense(dgu, RAD_BF16, M, 2 * n), dense(dq, RAD_I8, M, n),
                               dense(dsc, RAD_F32, M, G), dense(dy, RAD_BF16, M, n) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pi("group", 128), ps("dtype", "bf16"),
                                        ps("act", "silu") };
            RadArgs a{ t, 4, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            lrc = k->launch(&a, nullptr);
        }
        if (lrc == 0) {
            RadTensor t[2] = { dense(dgu, RAD_BF16, M, 2 * n), dense(dyref, RAD_BF16, M, n) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), ps("dtype", "bf16") };
            RadArgs a{ t, 2, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            lrc = sfn(&a, nullptr);
        }
        if (lrc == 0) {
            RadTensor t[3] = { dense(dy, RAD_BF16, M, n), dense(dqref, RAD_I8, M, n),
                               dense(dscref, RAD_F32, M, G) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pi("group", 128), ps("dtype", "bf16") };
            RadArgs a{ t, 3, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            lrc = qfn(&a, nullptr);
        }
        hipDeviceSynchronize();
        if (lrc != 0) { fail("%s: a launch returned %d", what, lrc); continue; }
        auto differ = [&](void* a0, void* a1, size_t bytes, long long* first) {
            std::vector<uint8_t> h0(bytes), h1(bytes);
            hipMemcpy(h0.data(), a0, bytes, hipMemcpyDeviceToHost);
            hipMemcpy(h1.data(), a1, bytes, hipMemcpyDeviceToHost);
            long long d = 0;
            *first = -1;
            for (size_t i = 0; i < bytes; ++i)
                if (h0[i] != h1[i]) { if (*first < 0) *first = (long long)i; ++d; }
            return d;
        };
        long long fq = -1, fsc = -1, fy = -1;
        const long long nq = differ(dq, dqref, (size_t)(M * n), &fq);
        const long long nsc = differ(dsc, dscref, (size_t)(M * G) * 4, &fsc);
        std::vector<uint16_t> y0((size_t)(M * n)), y1((size_t)(M * n));
        hipMemcpy(y0.data(), dy, (size_t)(M * n) * 2, hipMemcpyDeviceToHost);
        hipMemcpy(y1.data(), dyref, (size_t)(M * n) * 2, hipMemcpyDeviceToHost);
        long long dyb = 0;
        for (size_t i = 0; i < y0.size(); ++i)
            if (y0[i] != y1[i] && std::abs((int)y0[i] - (int)y1[i]) > 1) {
                if (fy < 0) fy = (long long)i;
                ++dyb;
            }
        if (nq || nsc || dyb)
            fail("%s: product %lld off > 1 ulp (first %lld), codes %lld (first %lld), scales %lld "
                 "(first %lld)", what, dyb, fy, nq, fq, nsc, fsc);
        else ok("%s: product within 1 ulp of libr3d silu_mul, codes and scales byte-identical to "
                "libr3d had_quant_act_i8g", what);
    }
    {   /* the 128 row takes n == 128; group 256 is gated_had_quant_iq8r's, so this row refuses it */
        const long long m2 = 2, n2 = 256;
        Dev dv;
        void* dgu = dv.put(nullptr, (size_t)(m2 * 2 * n2) * 2);
        void* dq = dv.put(nullptr, (size_t)(m2 * n2));
        void* dsc = dv.put(nullptr, (size_t)m2 * 4);
        RadTensor t[3] = { dense(dgu, RAD_BF16, m2, 2 * n2), dense(dq, RAD_I8, m2, n2),
                           dense(dsc, RAD_F32, m2, 1) };
        std::vector<RadParam> p = { pi("M", m2), pi("n", n2), pi("group", 256), ps("dtype", "bf16"),
                                    ps("act", "silu") };
        RadArgs a{ t, 3, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const int rret = k->launch(&a, nullptr);
        if (rret == 0) fail("group 256 was accepted");
        else ok("group 256 refused");
    }
#endif
}

/* ---- rope at mode axial (the vision tower's 2-D rotary, head_dim 72), by value ---------------------
 * The row rope_axial_bf16 against libref's `rope` at mode axial: [2, M] component-major positions
 * (row m / 7, column m % 7 + m * 3 % 11), `sections` "18 18" contiguous, each section on its own
 * ladder theta^(-2j/(2*s_c)), neox pairing over the full 72-wide heads. The row takes the ladder
 * from powf per pair, the reference from its host ladder, so the tolerance is 2e-3 (rope's bench
 * tolerance). The V heads must not move. The last case is [M] positions: every component is that
 * one, and the unit reads it as neox. */
static void check_rope_axial_numerics() {
    std::printf("== rope, mode axial, by value against libref\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: rope axial is not run");
#else
    using namespace moenum;
    const RadKernelInfo* k = find_row_any("rope_axial_bf16");
    if (!k || !k->launch) { fail("rope_axial_bf16 is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    std::string path(g_plugin);
    const size_t slash = path.find_last_of('/');
    path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { skip("no reference library at %s (%s)", path.c_str(), dlerror()); return; }
    auto rc = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto ra = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    const RadKernelInfo* rk = nullptr;
    for (int i = 0; rc && ra && i < rc() && !rk; ++i) {
        const RadKernelInfo* q = ra(i);
        if (q && q->op && !std::strcmp(q->op, "rope") && q->launch) rk = q;
    }
    if (!rk) { skip("the reference declares no rope launch"); dlclose(h); return; }

    struct Case { long long M, n_head, nkv; bool multi; };
    const Case cases[] = { { 37, 16, 16, true }, { 2049, 16, 16, true },
                           { 37, 4, 2, true },    { 37, 16, 16, false } };
    const long long hd = 72, rot = 72;
    for (const Case& c : cases) {
        const long long row = (c.n_head + 2 * c.nkv) * hd;
        const long long n_rope = c.n_head + c.nkv;
        char what[160];
        std::snprintf(what, sizeof(what),
                      "rope_axial_bf16 M %lld head_dim 72 n_head %lld n_head_kv %lld sections "
                      "\"18 18\", %s", c.M, c.n_head, c.nkv,
                      c.multi ? "[2, M] positions" : "[M] positions");
        std::vector<uint16_t> x((size_t)(c.M * row));
        for (long long i = 0; i < c.M * row; ++i) {
            float v = (float)(((i * 5) % 17) - 8) / 9.0f;
            if (i % 13 == 0) v *= 4.0f;
            x[(size_t)i] = f32_to_bf16(v);
        }
        std::vector<int32_t> pos((size_t)(c.multi ? 2 * c.M : c.M));
        for (long long m = 0; m < c.M; ++m) {
            if (c.multi) {
                pos[(size_t)m] = (int32_t)(m / 7);
                pos[(size_t)(c.M + m)] = (int32_t)(m % 7 + (m * 3) % 11);
            } else {
                pos[(size_t)m] = (int32_t)(m / 7);
            }
        }
        std::vector<RadParam> p = { pi("M", c.M), pi("head_dim", hd), pi("n_head", c.n_head),
                                    pi("n_head_kv", c.nkv),
                                    RadParam{ "theta", RAD_P_F64, 0, 0, nullptr, 10000.0 },
                                    RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, 1.0 },
                                    ps("mode", "axial"), ps("sections", "18 18"),
                                    pi("rotary_dim", rot) };
        Dev d1, d2;
        RadTensor t1[2] = { dense(d1.put(x.data(), x.size() * 2), RAD_BF16, c.M, row),
                            c.multi ? dense(d1.put(pos.data(), pos.size() * 4), RAD_I32, 2, c.M)
                                    : vec(d1.put(pos.data(), pos.size() * 4), RAD_I32, c.M) };
        RadTensor t2[2] = { dense(d2.put(x.data(), x.size() * 2), RAD_BF16, c.M, row),
                            c.multi ? dense(d2.put(pos.data(), pos.size() * 4), RAD_I32, 2, c.M)
                                    : vec(d2.put(pos.data(), pos.size() * 4), RAD_I32, c.M) };
        RadArgs a1{ t1, 2, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const int ret = k->launch(&a1, nullptr);
        hipDeviceSynchronize();
        if (ret != 0) { fail("%s: the row returned %d", what, ret); continue; }
        RadArgs a2{ t2, 2, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const int rret = rk->launch(&a2, nullptr);
        if (rret != 0) { fail("%s: the reference returned %d", what, rret); break; }
        std::vector<uint16_t> got(x.size()), want(x.size());
        StDevScope::get_into(t1[0].data, got);
        StDevScope::get_into(t2[0].data, want);
        std::vector<double> ref;
        std::vector<uint16_t> y;
        for (long long m = 0; m < c.M; ++m) {
            const size_t base = (size_t)(m * row);
            for (long long e = 0; e < n_rope * hd; ++e) {
                ref.push_back(bf16_to_f32(want[base + e]));
                y.push_back(got[base + e]);
            }
        }
        compare(what, ref, y, 2e-3);
        long long v_moved = 0;
        for (long long m = 0; m < c.M; ++m) {
            const size_t base = (size_t)(m * row + n_rope * hd);
            for (long long e = 0; e < c.nkv * hd; ++e) v_moved += got[base + e] != x[base + e];
        }
        if (v_moved) fail("%s: %lld values of the V heads moved", what, v_moved);
        else ok("%s: the V heads byte for byte", what);
    }
    dlclose(h);
#endif
}

/* ---- attn_dense at head_dim 72 (the vision tower), by value against libref -------------------------
 * The row attn_vit_h72_bf16 (r3dh_attn_vit_h72.hip, libhalo's f16 WMMA kernel) against libref's
 * `attn_dense`. That reference is a HOST-domain kernel: it reads and writes the operand buffers
 * itself, so it gets its own host copy of every operand while the row runs on device copies of the
 * same values. Cases: a segment under max_seqlen 768 (the small query-block arm), one over it (the
 * tall arm), and the M <= 512 geometry the vision tower declares. bf16 operands with fp32
 * accumulation, so the attention tolerance of tools/kbench_core.cpp:85 (2e-2). */
static void check_attn_vit_h72_numerics() {
    std::printf("== attn_dense at head_dim 72 (attn_vit_h72_bf16), by value against libref\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: attn_dense at head_dim 72 is not run");
#else
    using namespace moenum;
    const RadKernelInfo* k = nullptr;
    for (int i = 0; i < rows() && !k; ++i) {
        const RadKernelInfo* r = row_at(i);
        if (r && r->name && !std::strcmp(r->name, "attn_vit_h72_bf16")) k = r;
    }
    if (!k || !k->launch) { fail("attn_vit_h72_bf16: the row or its launch is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    std::string path(g_plugin);
    const size_t slash = path.find_last_of('/');
    path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { skip("no reference library at %s (%s)", path.c_str(), dlerror()); return; }
    auto rc = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto ra = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    const RadKernelInfo* rk = nullptr;
    for (int i = 0; rc && ra && i < rc() && !rk; ++i) {
        const RadKernelInfo* r = ra(i);
        if (r && r->op && !std::strcmp(r->op, "attn_dense") && r->launch) rk = r;
    }
    if (!rk) { skip("the reference declares no attn_dense launch"); dlclose(h); return; }

    struct Case { long long T, H; long long seg[2]; int nseg; long long qpad; };
    const Case cases[] = { { 300, 16, { 96, 204 }, 2, 0 },     /* small query blocks */
                           { 1800, 2, { 900, 900 }, 2, 0 },    /* max_seqlen over 768 */
                           { 512, 16, { 512, 0 }, 1, 0 },      /* M <= 512 of the gap */
                           { 300, 4, { 96, 204 }, 2, 144 } };  /* q a column slice: pitch past heads * 72 */
    const long long hd = 72;
    for (const Case& c : cases) {
        std::vector<int32_t> cu((size_t)c.nseg + 1);
        cu[0] = 0;
        for (int s = 0; s < c.nseg; ++s) cu[(size_t)s + 1] = cu[(size_t)s] + (int32_t)c.seg[s];
        long long msl = 0;
        for (int s = 0; s < c.nseg; ++s) msl = std::max(msl, c.seg[s]);
        const long long n = c.T * c.H * hd;
        std::vector<uint16_t> q((size_t)n), kk((size_t)n), vv((size_t)n), got((size_t)n);
        for (long long i = 0; i < n; ++i) {
            q[(size_t)i]  = f32_to_bf16((float)(((i * 37) % 101) - 50) / 37.0f);
            kk[(size_t)i] = f32_to_bf16((float)(((i * 37) % 101) - 50) / 37.0f);
            vv[(size_t)i] = f32_to_bf16((float)(((i * 53) % 67) - 33) / 41.0f);
        }
        std::vector<RadParam> p = { pi("M", c.T), pi("head_dim", hd), pi("gqa", 1),
                                    pi("causal", 0), ps("dtype", "bf16"),
                                    pi("max_seqlen", msl) };
        /* [tokens, heads, head_dim], contiguous. The same geometry serves the host operands. */
        auto tok = [&](void* d) {
            RadTensor t{};
            t.data = d; t.dtype = RAD_BF16; t.rank = 3;
            t.shape[0] = c.T; t.shape[1] = c.H; t.shape[2] = hd;
            t.stride[0] = c.H * hd; t.stride[1] = hd; t.stride[2] = 1;
            return t;
        };
        /* q at a token pitch of heads * 72 + qpad elements (the pad is junk the kernel must skip) */
        const long long qld = c.H * hd + c.qpad;
        std::vector<uint16_t> qp((size_t)(c.T * qld), f32_to_bf16(99.0f));
        for (long long t = 0; t < c.T; ++t)
            std::memcpy(&qp[(size_t)(t * qld)], &q[(size_t)(t * c.H * hd)], (size_t)(c.H * hd) * 2);
        Dev dv;
        RadTensor tq = tok(dv.put_vec(qp));
        tq.stride[0] = qld;
        RadTensor td[5] = { tq, tok(dv.put_vec(kk)),
                            tok(dv.put_vec(vv)), vec(dv.put_vec(cu), RAD_I32, c.nseg + 1),
                            tok(dv.put(nullptr, got.size() * 2)) };
        std::vector<uint16_t> hq = q, hk = kk, hv = vv, hout((size_t)n, 0);
        RadTensor th[5] = { tok(hq.data()), tok(hk.data()), tok(hv.data()),
                            vec(cu.data(), RAD_I32, c.nseg + 1), tok(hout.data()) };
        char what[160];
        std::snprintf(what, sizeof(what),
                      "attn_vit_h72_bf16 T %lld H %lld %d segment%s (max_seqlen %lld)", c.T, c.H,
                      c.nseg, c.nseg == 1 ? "" : "s", msl);
        RadArgs a1{ td, 5, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const int ret = k->launch(&a1, nullptr);
        hipDeviceSynchronize();
        if (ret != 0) { fail("%s: the row returned %d", what, ret); continue; }
        RadArgs a2{ th, 5, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const int rret = rk->launch(&a2, nullptr);
        if (rret != 0) { fail("%s: the reference returned %d", what, rret); continue; }
        StDevScope::get_into(td[4].data, got);
        std::vector<double> ref;
        ref.reserve((size_t)n);
        for (long long i = 0; i < n; ++i) ref.push_back(bf16_to_f32(hout[(size_t)i]));
        compare(what, ref, got, 2e-2);
        long long bad = 0, zero_rows = 0;
        for (long long t = 0; t < c.T; ++t) {
            for (long long hh = 0; hh < c.H; ++hh) {
                bool nonzero = false;
                for (long long d = 0; d < hd; ++d) {
                    const float y = bf16_to_f32(got[(size_t)((t * c.H + hh) * hd + d)]);
                    if (!std::isfinite(y)) ++bad;
                    if (y != 0.0f) nonzero = true;
                }
                if (!nonzero) ++zero_rows;
            }
        }
        if (bad) fail("%s: %lld non-finite outputs", what, bad);
        else if (zero_rows) fail("%s: %lld rows left all zero", what, zero_rows);
    }
    dlclose(h);
#endif
}

/* ---- moe_gemm_q dtype i8a8, bit for bit against a host mirror --------------------------------------
 * int8 activation (an f32 scale per (row, 128 of K), or per 256 at a_group 256: IQ8R's activation,
 * where 128-block b folds with scale b / 2) against int8 experts (a bf16 scale per (row, 128 of K)), forty sorted rows over four experts whose runs are 7, 12, 0 and 21 rows long, so runs cross
 * the 16-row block edge and one expert is empty. Each 128-block of K sums exactly in i32 (at most
 * 127 * 127 * 128 < 2^24), then folds as ((sub * scale_a) * scale_w) in f32, blocks ascending, and
 * one bf16 store: the mirror does the same in the same order, so every output element must match
 * exactly. Both `a_order`s, both a_groups (K 384 at 128, 512 at 256), and the four block shapes the
 * tune can pick (mrows 16/8, wv 8/4); a_group 256 over a K that is not whole 256s must be refused. */
static void check_moe_i8a8_numerics() {
    std::printf("== moe_gemm_q dtype i8a8, against a host mirror, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the grouped GEMMs are not run");
#else
    using namespace moenum;
    auto fn = (Launch)dlsym(g_h, "r3d_rad_moe_gemm_i8a8");
    if (!fn) { fail("r3d_rad_moe_gemm_i8a8 is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    for (const long long AG : { 128LL, 256LL }) {
    const long long M = 10, TK = 4, T = M * TK, N = 192, K = AG == 128 ? 384 : 512, NE = 4,
                    G = K / 128, GA = K / AG;
    const int32_t off[NE + 1] = { 0, 7, 19, 19, 40 };
    const long long ne0 = (NE + 1) / 2, ne1 = NE / 2;
    uint32_t st = 0x18A8F00Du;
    auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
    auto code = [&]() { return (int8_t)((int)(rnd() % 255u) - 127); };
    auto scale = [&]() { return 0.001f + 0.02f * (float)(rnd() & 0xff) / 255.0f; };

    std::vector<int8_t> w((size_t)(NE * N * K));
    for (auto& x : w) x = code();
    std::vector<uint16_t> ws((size_t)(NE * N * G));
    for (auto& x : ws) x = f32_to_bf16(scale());
    std::vector<int32_t> sorted((size_t)T), offv(off, off + NE + 1);
    for (long long i = 0; i < T; ++i) sorted[(size_t)i] = (int32_t)((i * 7) % T);   /* a permutation: 7 and 40 are coprime */
    /* The two classes: expert e is entry e/2 of class e%2. */
    std::vector<int8_t> we((size_t)(ne0 * N * K)), wo((size_t)(ne1 * N * K));
    std::vector<uint16_t> wse((size_t)(ne0 * N * G)), wso((size_t)(ne1 * N * G));
    for (long long e = 0; e < NE; ++e) {
        std::memcpy((e & 1 ? wo.data() : we.data()) + (size_t)((e >> 1) * N * K), w.data() + (size_t)(e * N * K), (size_t)(N * K));
        std::memcpy((e & 1 ? wso.data() : wse.data()) + (size_t)((e >> 1) * N * G), ws.data() + (size_t)(e * N * G), (size_t)(N * G) * 2);
    }
    auto t3 = [](void* d, uint32_t dt, long long e, long long r, long long c) {
        RadTensor t{};
        t.data = d; t.dtype = dt; t.rank = 3;
        t.shape[0] = e; t.shape[1] = r; t.shape[2] = c;
        t.stride[0] = r * c; t.stride[1] = c; t.stride[2] = 1;
        return t;
    };
    for (int sorted_a = 0; sorted_a < 2; ++sorted_a) {
        const long long AR = sorted_a ? T : M;
        std::vector<int8_t> a((size_t)(AR * K));
        for (auto& x : a) x = code();
        std::vector<float> as((size_t)(AR * GA));
        for (auto& x : as) x = scale();
        /* The mirror: row i is owned by the expert whose span holds it. */
        std::vector<uint16_t> want((size_t)(T * N), 0x7fc0u);
        for (long long i = 0; i < T; ++i) {
            int e = -1;
            for (int x = 0; x < NE; ++x) if (off[x] <= i && i < off[x + 1]) e = x;
            if (e < 0) continue;
            const long long src = sorted_a ? i : sorted[(size_t)i] / TK;
            for (long long n = 0; n < N; ++n) {
                float acc = 0.0f;
                for (long long b = 0; b < G; ++b) {
                    int sub = 0;
                    for (long long k = 0; k < 128; ++k)
                        sub += (int)a[(size_t)(src * K + b * 128 + k)] * (int)w[(size_t)((e * N + n) * K + b * 128 + k)];
                    float t = (float)sub;
                    t = t * as[(size_t)(src * GA + b * 128 / AG)];
                    t = t * bf16_to_f32(ws[(size_t)((e * N + n) * G + b)]);
                    acc = acc + t;
                }
                want[(size_t)(i * N + n)] = f32_to_bf16(acc);
            }
        }
        for (const int mrows : { 16, 8 })
        for (const int wv : { 8, 4 }) {
            char what[112];
            std::snprintf(what, sizeof(what), "moe_gemm_i8a8, a_group %lld, a_order %s, mrows %d, wv %d",
                          AG, sorted_a ? "sorted" : "token", mrows, wv);
            Dev dv;
            RadTensor t[9] = {};
            t[0] = dense(dv.put_vec(a), RAD_I8, AR, K);
            t[1] = dense(dv.put_vec(as), RAD_F32, AR, GA);
            t[2] = t3(dv.put_vec(we), RAD_I8, ne0, N, K);
            t[3] = t3(dv.put_vec(wse), RAD_BF16, ne0, N, G);
            t[4] = vec(dv.put_vec(sorted), RAD_I32, T);
            t[5] = vec(dv.put_vec(offv), RAD_I32, NE + 1);
            t[6] = t3(dv.put_vec(wo), RAD_I8, ne1, N, K);
            t[7] = t3(dv.put_vec(wso), RAD_BF16, ne1, N, G);
            std::vector<uint16_t> nan((size_t)(T * N), 0x7fc0u);
            t[8] = dense(dv.put_vec(nan), RAD_BF16, T, N);
            const RadParam p[] = { pi("M", M), pi("N", N), pi("K", K), pi("n_expert", NE),
                                   pi("top_k", TK), pi("group", 128), ps("a_order", sorted_a ? "sorted" : "token"),
                                   ps("dtype", "i8a8"), pi("N_odd", N), pi("K_odd", K), pi("parts", 1),
                                   pi("a_group", AG), pi("mrows", mrows), pi("wv", wv) };
            const int rc = launch_sync(fn, t, 9, p, (int)(sizeof(p) / sizeof(p[0])));
            if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
            auto got = StDevScope::get_vec<uint16_t>(t[8].data, (size_t)(T * N));
            long long bad = 0, first = -1;
            for (size_t i = 0; i < got.size(); ++i)
                if (got[i] != want[i]) { if (first < 0) first = (long long)i; ++bad; }
            if (bad) fail("%s: %lld of %zu values differ; first at row %lld column %lld, got 0x%04x, want 0x%04x",
                          what, bad, got.size(), first / N, first % N, got[(size_t)first], want[(size_t)first]);
            else ok("%s: %zu values, bit for bit", what, got.size());
        }
    }
    }
    {   /* a_group 256 needs whole 256s of K: K 384 is refused, not folded short */
        const long long M = 2, TK = 1, T = 2, N = 64, K = 384, NE = 2;
        Dev dv;
        std::vector<int8_t> a((size_t)(M * K), 1), we((size_t)(N * K), 1), wo((size_t)(N * K), 1);
        std::vector<float> as((size_t)(M * 2), 1.0f);
        std::vector<uint16_t> ws((size_t)(N * 3), f32_to_bf16(1.0f)), y((size_t)(T * N), 0);
        std::vector<int32_t> sorted = { 0, 1 }, offv = { 0, 1, 2 };
        RadTensor t[9] = {};
        auto t3 = [](void* d, uint32_t dt, long long e, long long r, long long c) {
            RadTensor x{};
            x.data = d; x.dtype = dt; x.rank = 3;
            x.shape[0] = e; x.shape[1] = r; x.shape[2] = c;
            x.stride[0] = r * c; x.stride[1] = c; x.stride[2] = 1;
            return x;
        };
        t[0] = dense(dv.put_vec(a), RAD_I8, M, K);
        t[1] = dense(dv.put_vec(as), RAD_F32, M, 2);
        t[2] = t3(dv.put_vec(we), RAD_I8, 1, N, K);
        t[3] = t3(dv.put_vec(ws), RAD_BF16, 1, N, 3);
        t[4] = vec(dv.put_vec(sorted), RAD_I32, T);
        t[5] = vec(dv.put_vec(offv), RAD_I32, NE + 1);
        t[6] = t3(dv.put_vec(wo), RAD_I8, 1, N, K);
        t[7] = t3(dv.put_vec(ws), RAD_BF16, 1, N, 3);
        t[8] = dense(dv.put_vec(y), RAD_BF16, T, N);
        const RadParam p[] = { pi("M", M), pi("N", N), pi("K", K), pi("n_expert", NE),
                               pi("top_k", TK), pi("group", 128), ps("a_order", "token"),
                               ps("dtype", "i8a8h"), pi("N_odd", N), pi("K_odd", K), pi("parts", 1),
                               pi("a_group", 256) };
        const int rc = launch_sync(fn, t, 9, p, (int)(sizeof(p) / sizeof(p[0])));
        if (rc == 0) fail("moe_gemm_i8a8, a_group 256 at K 384: launched, want a refusal");
        else ok("moe_gemm_i8a8, a_group 256 at K 384: refused (%d)", rc);
    }
#endif
}

/* ---- moe_gemm_q dtype i8a8 / i8a8h at a_group 256, against a host mirror -----------------------
 * The a_group=256 band on the r3dh two-class launch (the row moe_gemm_i8a8_ag256): int8 experts
 * with one f32 activation scale per 256 of K -- two of the kernel's 128-blocks under one scale.
 * The kernel stages both operands as 2^-8 times each code and folds each 128-block of K as
 * (block_sum * w_scale) * a_scale in f32, the block sums exact (at most 127 * 127 * 128 < 2^24);
 * the mirror does the same, in the same order. The kernel visits the blocks from a rotated start
 * (its DRAM stagger) and its forms agree with each other bit for bit, so a reassociated block sum
 * lands inside one bf16 ulp: at least 99% of the outputs must be bit-identical and the rest one
 * ulp off, as check_moe_w4nl_numerics holds the same kernels. */
static void check_moe_i8a8_ag256_numerics() {
    std::printf("== moe_gemm_q dtype i8a8/i8a8h at a_group 256, against a host mirror, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the grouped GEMMs are not run");
#else
    using namespace moenum;
    auto fn = (Launch)dlsym(g_h, "r3dh_rad_moe_gemm_i8a8");
    if (!fn) { fail("r3dh_rad_moe_gemm_i8a8 is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    struct Ag2Spec { long long M, N, K, NE, TK, parts; bool sorted_a; const char* dtype; uint32_t seed; };
            /* M  N     K     NE  TK parts order   dtype   seed */
    const Ag2Spec cs[] = {
        {  2, 1024,  512,   8,  8, 1, false, "i8a8h", 0xA201u },
        {  6,  256,  512,   4,  4, 1, true,  "i8a8h", 0xA202u },
        { 40,  128,  256,   4,  8, 1, false, "i8a8",  0xA203u },
        {  4,  256,  512,   8,  4, 2, false, "i8a8h", 0xA204u },
        /* Ling-3.0-Tiny's served band's shape at a small M: N 1024, K 1536, 128 experts, top_k 8. */
        {  2, 1024, 1536, 128,  8, 2, false, "i8a8h", 0xA205u },
        /* The sorted decode band: eight rows over eight experts, one block a run. */
        {  2,  128,  256,   8,  4, 1, true,  "i8a8h", 0xA206u },
    };
    for (const Ag2Spec& sp : cs) {
        char what[160];
        std::snprintf(what, sizeof(what), "moe_gemm_i8a8_ag256 N %lld K %lld NE %lld TK %lld parts %lld %s %s",
                      sp.N, sp.K, sp.NE, sp.TK, sp.parts, sp.dtype, sp.sorted_a ? "sorted" : "token");
        const long long M = sp.M, N = sp.N, K = sp.K, NE = sp.NE, TK = sp.TK;
        const long long T = M * TK, G = K / 128, GAS = K / 256;
        const long long ne0 = (NE + 1) / 2, ne1 = NE / 2;
        uint32_t st = sp.seed;
        auto rnd = [&]() { st = st * 1664525u + 1013904223u; return st >> 8; };
        auto code = [&]() { return (int8_t)((int)(rnd() % 255u) - 127); };
        auto scale = [&]() { return 0.001f + 0.02f * (float)(rnd() & 0xff) / 255.0f; };

        /* The runs: T rows shared over the NE experts as evenly as they divide. */
        std::vector<int32_t> offv((size_t)(NE + 1));
        for (long long x = 0; x <= NE; ++x) offv[(size_t)x] = (int32_t)(x < NE ? (x * T) / NE : T);
        const long long AR = sp.sorted_a ? T : M;
        std::vector<int8_t> a((size_t)(AR * K));
        for (auto& x : a) x = code();
        std::vector<float> as((size_t)(AR * GAS));
        for (auto& x : as) x = scale();
        std::vector<int32_t> sorted((size_t)T);
        for (long long i = 0; i < T; ++i) sorted[(size_t)i] = (int32_t)((i * 7) % T);  /* coprime */
        /* The two classes, filled straight: expert e is entry e/2 of class e%2. */
        std::vector<int8_t> we((size_t)(ne0 * N * K)), wo((size_t)(ne1 * N * K));
        std::vector<uint16_t> wse((size_t)(ne0 * N * G)), wso((size_t)(ne1 * N * G));
        for (long long e = 0; e < NE; ++e) {
            const bool odd = e & 1;
            const long long ix = e >> 1;
            int8_t* wd = (odd ? wo : we).data() + (size_t)(ix * N * K);
            uint16_t* wsd = (odd ? wso : wse).data() + (size_t)(ix * N * G);
            for (long long n = 0; n < N; ++n)
                for (long long k = 0; k < K; ++k) wd[(size_t)(n * K + k)] = code();
            for (long long n = 0; n < N; ++n)
                for (long long g = 0; g < G; ++g) wsd[(size_t)(n * G + g)] = f32_to_bf16(scale());
        }
        /* The mirror: row i is owned by the expert whose span holds it; each 128-block of K sums
         * exactly, then folds as (raw * w_scale) * a_scale in f32, the activation scale shared by
         * its pair of blocks. */
        std::vector<uint16_t> want((size_t)(T * N), 0x7fc0u);
        for (long long i = 0; i < T; ++i) {
            int e = -1;
            for (long long x = 0; x < NE; ++x) if (offv[(size_t)x] <= i && i < offv[(size_t)(x + 1)]) e = (int)x;
            if (e < 0) continue;
            const long long src = sp.sorted_a ? i : sorted[(size_t)i] / TK;
            const long long ix = e >> 1;
            const int8_t* wbase = (e & 1 ? wo.data() : we.data()) + (size_t)(ix * N * K);
            const uint16_t* sbase = (e & 1 ? wso.data() : wse.data()) + (size_t)(ix * N * G);
            for (long long n = 0; n < N; ++n) {
                const int8_t* wrow = wbase + (size_t)(n * K);
                const uint16_t* srow = sbase + (size_t)(n * G);
                float acc = 0.0f;
                for (long long b = 0; b < G; ++b) {
                    int sub = 0;
                    for (long long k = 0; k < 128; ++k)
                        sub += (int)a[(size_t)(src * K + b * 128 + k)] * (int)wrow[b * 128 + k];
                    const float raw = (float)sub * (1.0f / 65536.0f);       /* the staging's 2^-8 pair */
                    const float wsf = bf16_to_f32(srow[b]) * 65536.0f;      /* the fold's 2^16 fix */
                    acc = acc + (raw * wsf) * as[(size_t)(src * GAS + (b >> 1))];
                }
                want[(size_t)(i * N + n)] = f32_to_bf16(acc);
            }
        }
        auto t3 = [](void* d, uint32_t dt, long long e, long long r, long long c) {
            RadTensor t{};
            t.data = d; t.dtype = dt; t.rank = 3;
            t.shape[0] = e; t.shape[1] = r; t.shape[2] = c;
            t.stride[0] = r * c; t.stride[1] = c; t.stride[2] = 1;
            return t;
        };
        Dev dv;
        RadTensor t[9] = {};
        t[0] = dense(dv.put_vec(a), RAD_I8, AR, K);
        t[1] = dense(dv.put_vec(as), RAD_F32, AR, GAS);
        t[2] = t3(dv.put_vec(we), RAD_I8, ne0, N, K);
        t[3] = t3(dv.put_vec(wse), RAD_BF16, ne0, N, G);
        t[4] = vec(dv.put_vec(sorted), RAD_I32, T);
        t[5] = vec(dv.put_vec(offv), RAD_I32, NE + 1);
        t[6] = t3(dv.put_vec(wo), RAD_I8, ne1, N, K);
        t[7] = t3(dv.put_vec(wso), RAD_BF16, ne1, N, G);
        std::vector<uint16_t> nan((size_t)(T * N), 0x7fc0u);
        t[8] = dense(dv.put_vec(nan), RAD_BF16, T, N);
        const RadParam p[] = { pi("M", M), pi("N", N), pi("K", K), pi("n_expert", NE),
                               pi("top_k", TK), pi("group", 128), ps("a_order", sp.sorted_a ? "sorted" : "token"),
                               ps("dtype", sp.dtype), pi("N_odd", N), pi("K_odd", K), pi("parts", sp.parts),
                               pi("a_group", 256) };
        const int rc = launch_sync(fn, t, 9, p, (int)(sizeof(p) / sizeof(p[0])));
        auto got = StDevScope::get_vec<uint16_t>(t[8].data, (size_t)(T * N));
        long long exact = 0, off1 = 0, worse = 0, first = -1;
        for (size_t j = 0; j < got.size(); ++j) {
            const long long d = (long long)(int)got[j] - (long long)(int)want[j];
            if (d == 0) ++exact;
            else if (d == 1 || d == -1) ++off1;
            else { ++worse; if (first < 0) first = (long long)j; }
        }
        const long long tot = T * N;
        if (rc != RAD_OK) {
            fail("%s: the launch returned %d", what, rc);
        } else if (worse == 0 && exact * 100 >= tot * 99) {
            ok("%s: %lld/%lld bit-identical, %lld one ulp off", what, exact, tot, off1);
        } else {
            fail("%s: %lld/%lld bit-identical, %lld one ulp off, %lld worse; first at row %lld column %lld, got 0x%04x, want 0x%04x",
                 what, exact, tot, off1, worse, first < 0 ? -1 : first / N, first < 0 ? -1 : first % N,
                 first < 0 ? 0 : got[(size_t)first], first < 0 ? 0 : want[(size_t)first]);
        }
    }
#endif
}


/* ---- mul_weight, by value ---------------------------------------------------------------------
 * Two rows, y = x * w with w one element or one row. The product is f32 rounded once, so libref's
 * `mul_weight` on the same operands is the oracle and the output must be byte for byte equal: every
 * shape (M, n), the scalar and one-row weight, a bf16 and an f32 weight, bf16 y from bf16 x, and
 * f32 y from bf16 and f32 x. The row's own params choose the shape; the entry reads the operand
 * dtypes, so both rows' accepted dtype pairs are covered here. */
#ifdef RAD_HAVE_HIP
struct RefOpGuard {
    void* h = nullptr;
    const RadKernelInfo* rk = nullptr;
    ~RefOpGuard() { if (h) dlclose(h); }
    bool open(const char* op) {
        std::string path(g_plugin);
        const size_t slash = path.find_last_of('/');
        path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
        h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!h) { skip("no reference library at %s (%s)", path.c_str(), dlerror()); return false; }
        auto rc = (int (*)(void))dlsym(h, "rad_kernel_count");
        auto ra = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
        for (int i = 0; rc && ra && i < rc() && !rk; ++i) {
            const RadKernelInfo* k = ra(i);
            if (k && k->op && !std::strcmp(k->op, op) && k->launch) rk = k;
        }
        if (!rk) { skip("the reference declares no %s launch", op); return false; }
        return true;
    }
};

static void compare_vs_ref_exact(const char* what, moenum::Launch fn, const RadKernelInfo* rk,
                                 RadTensor* t1, RadTensor* t2, int nt, int out_idx,
                                 const std::vector<RadParam>& p, long long xn, bool is_f32) {
    const int ret = moenum::launch_sync(fn, t1, nt, p);
    if (ret != 0) { fail("%s: the launch returned %d", what, ret); return; }
    RadArgs a2{ t2, nt, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
    const int rret = rk->launch(&a2, nullptr);
    if (rret != 0) { fail("%s: the reference returned %d", what, rret); return; }
    const size_t ybytes = (size_t)xn * (is_f32 ? 4 : 2);
    std::vector<uint8_t> got(ybytes), want(ybytes);
    hipMemcpy(got.data(), t1[out_idx].data, ybytes, hipMemcpyDeviceToHost);
    hipMemcpy(want.data(), t2[out_idx].data, ybytes, hipMemcpyDeviceToHost);
    if (!std::memcmp(got.data(), want.data(), ybytes)) { ok("%s: exact", what); return; }
    long long first = -1;
    for (long long i = 0; i < xn && first < 0; ++i) {
        const uint32_t a = is_f32 ? ((const uint32_t*)got.data())[i] : ((const uint16_t*)got.data())[i];
        const uint32_t b = is_f32 ? ((const uint32_t*)want.data())[i] : ((const uint16_t*)want.data())[i];
        if (a != b) first = i;
    }
    fail("%s: the first of %lld differs at %lld", what, xn, first);
}
#endif

static void check_mul_weight_numerics() {
    std::printf("== mul_weight, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: mul_weight is not run");
#else
    using namespace moenum;
    auto fn = (Launch)sym_r3d_or_gen("r3d_rad_mul_weight");
    if (!fn) { fail("r3d_rad_mul_weight is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    RefOpGuard ref;
    if (!ref.open("mul_weight")) return;

    struct C { long long M, n; bool scalar, wf, yf, xf; };
    for (const C& c : { C{ 1, 64, false, false, false, false }, C{ 1, 64, true, false, false, false },
                        C{ 1, 64, false, true, false, false },  C{ 1, 64, true, true, false, false },
                        C{ 5, 129, false, false, false, false }, C{ 5, 129, true, false, false, false },
                        C{ 5, 129, false, true, false, false },  C{ 5, 129, true, true, false, false },
                        C{ 3, 1000, false, false, false, false }, C{ 3, 1000, true, false, false, false },
                        C{ 3, 1000, false, true, false, false },  C{ 3, 1000, true, true, false, false },
                        C{ 1, 64, false, false, true, false }, C{ 1, 64, true, true, true, false },
                        C{ 1, 64, false, false, true, true },  C{ 5, 129, true, false, true, false },
                        C{ 5, 129, false, true, true, true },  C{ 3, 1000, true, true, true, false },
                        C{ 3, 1000, false, false, true, true } }) {
        char what[128];
        std::snprintf(what, sizeof(what), "mul_weight M %lld n %lld, %s weight %s, %s x, %s y",
                      c.M, c.n, c.scalar ? "scalar" : "row", c.wf ? "f32" : "bf16",
                      c.xf ? "f32" : "bf16", c.yf ? "f32" : "bf16");
        const long long xn = c.M * c.n, wn = c.scalar ? 1 : c.n;
        const size_t xeb = c.xf ? 4 : 2, web = c.wf ? 4 : 2, yeb = c.yf ? 4 : 2;
        std::vector<uint8_t> xh((size_t)xn * xeb), wh((size_t)wn * web);
        for (long long i = 0; i < xn; ++i) {
            const float v = (float)(((i * 37) % 101) - 50) / 37.0f;
            if (c.xf) ((float*)xh.data())[i] = v;
            else      ((uint16_t*)xh.data())[i] = f32_to_bf16(v);
        }
        for (long long i = 0; i < wn; ++i) {
            const float v = (float)(((i * 53) % 67) - 33) / 41.0f;
            if (c.wf) ((float*)wh.data())[i] = v;
            else      ((uint16_t*)wh.data())[i] = f32_to_bf16(v);
        }
        std::vector<RadParam> p = { pi("M", c.M), pi("n", c.n), ps("dtype", c.yf ? "f32" : "bf16"),
                                    pi("scalar", c.scalar ? 1 : 0) };
        auto make = [&](Dev& dv, RadTensor* t) {
            t[0] = dense(dv.put_vec(xh), c.xf ? RAD_F32 : RAD_BF16, c.M, c.n);
            t[1] = vec(dv.put_vec(wh), c.wf ? RAD_F32 : RAD_BF16, c.scalar ? 1 : c.n);
            std::vector<uint8_t> yh((size_t)xn * yeb, 0x5a);
            t[2] = dense(dv.put_vec(yh), c.yf ? RAD_F32 : RAD_BF16, c.M, c.n);
        };
        Dev d1, d2;
        RadTensor t1[3], t2[3];
        make(d1, t1); make(d2, t2);
        compare_vs_ref_exact(what, fn, ref.rk, t1, t2, 3, 2, p, xn, c.yf);
    }
#endif
}

/* ---- chan_affine, by value --------------------------------------------------------------------
 * Two rows, y = x*mul[c] + add[c] (`fma`) or (x - add[c])/mul[c] (`inv`), the lists parsed from
 * string params into up to 64 channels. libref's `chan_affine` parses the same strings and does the
 * same roundings (the lists and the first result in bf16 with `round` 1, all f32 with 0), so its
 * output on the same operands is the oracle: byte for byte over n = 1, 16, 64, M = 1, 5, 33, both
 * modes, both `round` settings and both rows. */
static void check_chan_affine_numerics() {
    std::printf("== chan_affine, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: chan_affine is not run");
#else
    using namespace moenum;
    auto fn = (Launch)dlsym(g_h, "r3d_rad_chan_affine");
    if (!fn) { skip("chan_affine moved to libgeneric"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    RefOpGuard ref;
    if (!ref.open("chan_affine")) return;

    struct C { long long M, n; const char* mode; int rnd; bool f32; };
    for (const C& c : { C{ 1, 1, "fma", 1, false },   C{ 1, 1, "inv", 1, false },
                        C{ 1, 16, "fma", 1, false },  C{ 1, 16, "inv", 0, false },
                        C{ 5, 16, "fma", 0, false },  C{ 5, 16, "inv", 1, false },
                        C{ 5, 64, "fma", 1, false },  C{ 33, 64, "inv", 0, false },
                        C{ 33, 64, "fma", 0, false }, C{ 33, 1, "inv", 1, false },
                        C{ 1, 1, "fma", 1, true },    C{ 1, 1, "inv", 0, true },
                        C{ 1, 16, "fma", 0, true },   C{ 1, 16, "inv", 1, true },
                        C{ 5, 16, "fma", 1, true },   C{ 5, 16, "inv", 0, true },
                        C{ 5, 64, "fma", 0, true },   C{ 33, 64, "inv", 1, true },
                        C{ 33, 64, "fma", 1, true },  C{ 33, 1, "inv", 0, true } }) {
        char what[128];
        std::snprintf(what, sizeof(what), "chan_affine M %lld n %lld, %s, round %d, %s",
                      c.M, c.n, c.mode, c.rnd, c.f32 ? "f32" : "bf16");
        const long long xn = c.M * c.n;
        const size_t eb = c.f32 ? 4 : 2;
        std::vector<uint8_t> xh((size_t)xn * eb);
        for (long long i = 0; i < xn; ++i) {
            const float v = (float)(((i * 37) % 101) - 50) / 37.0f;
            if (c.f32) ((float*)xh.data())[i] = v;
            else       ((uint16_t*)xh.data())[i] = f32_to_bf16(v);
        }
        /* Fixed decimals, the mul never zero so `inv` divides. */
        std::string mul, add;
        char buf[32];
        for (long long ch = 0; ch < c.n; ++ch) {
            const double mv = ch % 7 == 3 ? -2.0 : 0.5 + (double)(ch % 5) * 0.25;
            std::snprintf(buf, sizeof(buf), "%s%.4f", ch ? " " : "", mv);
            mul += buf;
            std::snprintf(buf, sizeof(buf), "%s%.4f", ch ? " " : "",
                          (double)(((ch * 3) % 11) - 5) * 0.125);
            add += buf;
        }
        std::vector<RadParam> p = { pi("M", c.M), pi("n", c.n), ps("mul", mul.c_str()),
                                    ps("add", add.c_str()), ps("mode", c.mode),
                                    ps("dtype", c.f32 ? "f32" : "bf16"), pi("round", c.rnd) };
        const uint32_t dt = c.f32 ? RAD_F32 : RAD_BF16;
        auto make = [&](Dev& dv, RadTensor* t) {
            t[0] = dense(dv.put_vec(xh), dt, c.M, c.n);
            std::vector<uint8_t> yh((size_t)xn * eb, 0x5a);
            t[1] = dense(dv.put_vec(yh), dt, c.M, c.n);
        };
        Dev d1, d2;
        RadTensor t1[2], t2[2];
        make(d1, t1); make(d2, t2);
        compare_vs_ref_exact(what, fn, ref.rk, t1, t2, 2, 1, p, xn, c.f32);
    }
#endif
}

/* ---- iota, by value ----------------------------------------------------------------------------
 * The row writes an i32 range. libref's iota is the oracle: the same params, its host kernel, and
 * the two vectors compared byte for byte (the op has no rounding), over n at one element, a
 * partial workgroup and several workgroups, with and without the periodical restart. */
static void check_index_ops_numerics() {
    std::printf("== iota, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: iota is not run");
#else
    using namespace moenum;
    auto fn = (Launch)dlsym(g_h, "r3d_rad_iota");
    if (!fn) { fail("r3d_rad_iota is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    RefOpGuard ref_iota, ref_cur;
    if (!ref_iota.open("iota")) return;

    auto verify_i32 = [&](const char* what, const std::vector<int32_t>& got,
                          const std::vector<int32_t>& want) {
        if (got == want) { ok("%s: exact", what); return; }
        long long first = -1;
        for (size_t i = 0; i < got.size() && first < 0; ++i)
            if (got[i] != want[i]) first = (long long)i;
        fail("%s: the first of %zu differs at %lld (%d vs %d)", what, got.size(), first,
             (int)got[(size_t)first], (int)want[(size_t)first]);
    };

    struct C { long long start, step, period; };
    for (long long n : { 1LL, 7LL, 1000LL })
        for (const C& c : { C{ 0, 1, 0 }, C{ 5, 3, 0 }, C{ -4, 2, 7 }, C{ 10, -1, 4 } }) {
            char what[96];
            std::snprintf(what, sizeof(what), "iota n %lld, start %lld, step %lld, period %lld", n,
                          c.start, c.step, c.period);
            const std::vector<RadParam> p = { pi("M", n), pi("start", c.start), pi("step", c.step),
                                              pi("period", c.period) };
            R3dDevBuf d;
            if (!d.alloc((size_t)n * sizeof(int32_t), false)) { fail("%s: hipMalloc failed", what); continue; }
            const RadTensor t = vec(d.p, RAD_I32, n);
            const int ret = launch_sync(fn, &t, 1, p);
            if (ret != 0) { fail("%s: the launch returned %d", what, ret); continue; }
            std::vector<int32_t> got((size_t)n), want((size_t)n, 0x5A5A5A5A);
            d.get_into(got);
            const RadTensor rt = vec(want.data(), RAD_I32, n);
            const int rret = launch_nosync(ref_iota.rk->launch, &rt, 1, p);
            if (rret != 0) { fail("%s: the reference returned %d", what, rret); continue; }
            verify_i32(what, got, want);
        }

    /* cu_repeat: y[j] = j * len[0] * mult, the sequence length on the device. The same launch
     * against both implementations, n at one element, a partial workgroup and several. */
    auto fn2 = (Launch)dlsym(g_h, "r3d_rad_cu_repeat");
    if (!fn2) { fail("r3d_rad_cu_repeat is missing"); return; }
    if (!ref_cur.open("cu_repeat")) return;
    for (long long n : { 1LL, 9LL, 300LL })
        for (long long len0 : { 1LL, 7LL, 64LL })
            for (long long mult : { 1LL, 3LL }) {
                char what[96];
                std::snprintf(what, sizeof(what), "cu_repeat n %lld, len %lld, mult %lld", n, len0,
                              mult);
                const std::vector<RadParam> p = { pi("M", n), pi("mult", mult) };
                const int32_t lv = (int32_t)len0;
                R3dDevBuf dl, dy;
                if (!dl.put(&lv, sizeof(lv)) || !dy.alloc((size_t)n * sizeof(int32_t), false)) {
                    fail("%s: hipMalloc failed", what); continue;
                }
                hipMemset(dy.p, 0x5A, (size_t)n * sizeof(int32_t));
                const RadTensor ts[2] = { vec(dl.p, RAD_I32, 1), vec(dy.p, RAD_I32, n) };
                const int ret = launch_sync(fn2, ts, 2, p);
                if (ret != 0) { fail("%s: the launch returned %d", what, ret); continue; }
                std::vector<int32_t> got((size_t)n), want((size_t)n, 0x5A5A5A5A);
                dy.get_into(got);
                const RadTensor rts[2] = { vec((void*)&lv, RAD_I32, 1), vec(want.data(), RAD_I32, n) };
                const int rret = launch_nosync(ref_cur.rk->launch, rts, 2, p);
                if (rret != 0) { fail("%s: the reference returned %d", what, rret); continue; }
                verify_i32(what, got, want);
            }
#endif
}

/* ---- attn_paged decode at depth, by value --------------------------------------------------------
 * One query row over a 4,096-key context, the shape a decode step has and rad-kbench's attention
 * shape (context = q_len) does not. The row's scratch hook is called the way the builder calls it,
 * with the params and no tensors, and must size the split-KV partials: a hook that returns 0 makes
 * the shim fall back to one slice, which is correct and several times slower, so nothing else
 * notices. The launch is then checked against a host mirror of the reference (scores and sums in
 * double), with the partials and without (one slice), full causal and under a window.
 * The window is chosen so that its first three keys are the last three of a slice, at any slice
 * count from 2 to 32: the real row sees three keys of that slice and the idle row slots, which sit
 * at later positions, see none, the case in which every lane must still stage the tile. */
static void check_attn_depth() {
    std::printf("== attn_paged decode at depth, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: attention is not run");
#else
    using namespace moenum;
    const RadKernelInfo* k = nullptr;
    for (int i = 0; i < rows(); ++i)
        if (row_at(i) && !std::strcmp(row_at(i)->name, "attn_paged_bf16_decode")) k = row_at(i);
    if (!k || !k->launch) { fail("attn_paged_bf16_decode is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    const long long hd = 128, nh = 16, gqa = 4, kvh = nh / gqa, bs = 16, ctx = 4096 - 9;
    const long long nb = (ctx + bs - 1) / bs;
    const float scale = 1.0f / std::sqrt((float)hd);
    std::vector<uint16_t> q((size_t)(nh * hd)), kv((size_t)(nb * kvh * bs * 2 * hd));
    uint32_t seed = 0x1234567u;
    auto draw = [&](float amp) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        return amp * ((float)(seed & 0xffff) / 32768.0f - 1.0f);
    };
    for (auto& v : q) v = f32_to_bf16(draw(1.5f));
    std::vector<int32_t> bt((size_t)nb), su = { (int32_t)ctx };
    for (long long b = 0; b < nb; ++b) bt[(size_t)b] = (int32_t)((b * 37 + 5) % nb);   /* a permutation */
    for (long long i = 0; i < (long long)kv.size(); ++i)
        kv[(size_t)i] = f32_to_bf16(draw((i / hd) % 2 ? 2.0f : 1.5f));                 /* K then V a slot */
    const long long edge = (nb / 2) * bs - 3;          /* three keys under a slice boundary */
    for (long long window : { 0LL, ctx - edge }) {
        std::vector<RadParam> p = { pi("q_len", 1), pi("head_dim", hd), pi("gqa", gqa),
                                    pi("block_size", bs), pi("causal", 1), pi("window", window),
                                    pi("n_head", nh), pi("max_seqs", 1), pi("max_ctx", nb * bs),
                                    ps("q_dtype", "bf16"), ps("kv_dtype", "bf16"),
                                    RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, (double)scale } };
        /* The builder's call: params, no tensors. */
        RadArgs pa{ nullptr, 0, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const long long bytes = k->scratch ? (long long)k->scratch(&pa) : 0;
        const long long need = nh * 8 * 132 * 4;     /* eight slices of one row's partials */
        if (bytes < need)
            fail("attn_paged decode, window %lld: the scratch hook gives %lld bytes from the params "
                 "alone, eight slices need %lld", window, bytes, need);
        else ok("attn_paged decode, window %lld: the scratch hook gives %lld bytes from the params "
                "alone", window, bytes);
        /* The host mirror. */
        std::vector<double> ref((size_t)(nh * hd));
        const long long pos = ctx - 1, j0 = window > 0 && pos - window + 1 > 0 ? pos - window + 1 : 0;
        for (long long h = 0; h < nh; ++h) {
            const long long kh = h / gqa;
            std::vector<double> sc((size_t)ctx, 0.0);
            double mx = -1e300;
            for (long long j = j0; j < ctx; ++j) {
                const uint16_t* slot = kv.data() + ((bt[(size_t)(j / bs)] * kvh + kh) * bs + j % bs) * 2 * hd;
                double d = 0;
                for (long long e = 0; e < hd; ++e)
                    d += (double)bf16_to_f32(q[(size_t)(h * hd + e)]) * (double)bf16_to_f32(slot[e]);
                sc[(size_t)j] = d * (double)scale;
                mx = std::max(mx, sc[(size_t)j]);
            }
            double sum = 0;
            std::vector<double> acc((size_t)hd, 0.0);
            for (long long j = j0; j < ctx; ++j) {
                const uint16_t* slot = kv.data() + ((bt[(size_t)(j / bs)] * kvh + kh) * bs + j % bs) * 2 * hd;
                const double w = std::exp(sc[(size_t)j] - mx);
                sum += w;
                for (long long e = 0; e < hd; ++e) acc[(size_t)e] += w * (double)bf16_to_f32(slot[hd + e]);
            }
            for (long long e = 0; e < hd; ++e) ref[(size_t)(h * hd + e)] = acc[(size_t)e] / sum;
        }
        std::vector<uint16_t> first;
        for (int split : { 1, 0 }) {
            Dev dv;
            RadTensor t[8] = {};
            t[0].data = dv.put_vec(q); t[0].dtype = RAD_BF16; t[0].rank = 3;
            t[0].shape[0] = 1; t[0].shape[1] = nh; t[0].shape[2] = hd;
            t[0].stride[0] = nh * hd; t[0].stride[1] = hd; t[0].stride[2] = 1;
            t[7] = t[0]; t[7].data = dv.put(nullptr, q.size() * 2);
            t[1].data = dv.put_vec(kv); t[1].dtype = RAD_BF16; t[1].rank = 4;
            t[1].shape[0] = nb; t[1].shape[1] = kvh; t[1].shape[2] = bs; t[1].shape[3] = 2 * hd;
            t[1].stride[0] = kvh * bs * 2 * hd; t[1].stride[1] = bs * 2 * hd; t[1].stride[2] = 2 * hd;
            t[1].stride[3] = 1;
            t[2] = dense(dv.put_vec(bt), RAD_I32, 1, nb);
            t[3] = vec(dv.put(su.data(), 4), RAD_I32, 1);
            RadArgs a{ t, 8, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            if (split && bytes > 0) {
                a.scratch = dv.put(nullptr, (size_t)bytes);
                a.scratch_bytes = bytes;
            }
            char what[112];
            std::snprintf(what, sizeof(what), "attn_paged decode, context %lld, window %lld, %s", ctx,
                          window, split ? "with the partials" : "one slice (no scratch)");
            const int rc = k->launch(&a, nullptr);
            hipDeviceSynchronize();
            if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
            auto got = StDevScope::get_vec<uint16_t>(t[7].data, q.size());
            compare(what, ref, got, 2e-3);
            if (split) first = got;
            else if (!first.empty()) {
                long long far = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    const double a0 = bf16_to_f32(first[i]), a1 = bf16_to_f32(got[i]);
                    if (!(std::fabs(a0 - a1) <= 0.02 * std::fabs(a1) + 1e-4)) ++far;
                }
                if (far) fail("attn_paged decode, window %lld: %lld values far apart between the split "
                              "launch and one slice", window, far);
                else ok("attn_paged decode, window %lld: the split launch and one slice agree", window);
            }
        }
    }
#endif
}

/* ---- gate_had_quant_i8g, by value -------------------------------------------------------------
 * act(gate) * x + the rotated quantiser against libr3d's sigmoid (or silu), mul and
 * had_quant_act_i8g. The fused form reads the gate as a column view of a [rows, 2n] projection,
 * the gate half second, as gated attention hands it over; the chain reads a contiguous copy. */
static void check_gate_had_numerics() {
    std::printf("== gate_had_quant_i8g against act + mul + had_quant_act_i8g, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto ffn = (Launch)dlsym(g_h, "r3d_rad_gate_had_quant_i8g");
    auto sfn = (Launch)dlsym(g_h, "r3d_rad_sigmoid");
    auto lfn = (Launch)dlsym(g_h, "r3d_rad_silu");
    auto mfn = (Launch)dlsym(g_h, "r3d_rad_mul");
    auto qfn = (Launch)dlsym(g_h, "r3d_rad_had_quant_act_i8g");
    if (!lfn) { skip("silu moved to libgeneric"); return; }
    if (!ffn || !sfn || !mfn || !qfn) { fail("a gate / int8 entry point is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x6A7Eu); auto rnd = [&]() { return rng.next_u16_sym(); };

    struct GN { long long n, grp; };
    for (const GN& gn : { GN{128, 128}, GN{256, 128}, GN{512, 128}, GN{256, 256}, GN{512, 256},
                          GN{1024, 256} })
    for (const char* act : { "sigmoid", "silu" }) {
        const long long n = gn.n, GW = gn.grp;
        const long long M = 37, G = n / GW;   /* (token, head) rows; 37 leaves a part workgroup */
        char what[96];
        std::snprintf(what, sizeof(what), "n %lld, group %lld, %s, gate a column view", n, GW, act);
        std::vector<uint16_t> x((size_t)(M * n)), g((size_t)(M * n)), qg((size_t)(M * 2 * n));
        for (size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(rnd() * ((i % 71) == 0 ? 25.0f : 3.0f));
        for (size_t i = 0; i < g.size(); ++i) g[i] = f32_to_bf16(rnd() * 12.0f);
        for (long long i = 0; i < GW; ++i) x[(size_t)(3 * n + i)] = 0;   /* row 3, group 0: all zero */
        for (long long r = 0; r < M; ++r)
            for (long long c = 0; c < 2 * n; ++c)
                qg[(size_t)(r * 2 * n + c)] = c < n ? f32_to_bf16(rnd()) : g[(size_t)(r * n + c - n)];
        Dev dv;
        void* dx = dv.put_vec(x);
        void* dg = dv.put_vec(g);
        void* dqg = dv.put_vec(qg);
        void* da = dv.put(nullptr, x.size() * 2);
        void* dy0 = dv.put(nullptr, x.size() * 2);
        void* dy1 = dv.put(nullptr, x.size() * 2);
        void* dq0 = dv.put(nullptr, x.size());
        void* dq1 = dv.put(nullptr, x.size());
        void* ds0 = dv.put(nullptr, (size_t)(M * G) * 4);
        void* ds1 = dv.put(nullptr, (size_t)(M * G) * 4);
        int rc;
        {
            RadTensor t[2] = { dense(dg, RAD_BF16, M, n), dense(da, RAD_BF16, M, n) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), ps("dtype", "bf16") };
            RadArgs a{ t, 2, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            rc = (std::strcmp(act, "silu") ? sfn : lfn)(&a, nullptr);
        }
        if (rc == 0) {
            RadTensor t[3] = { dense(da, RAD_BF16, M, n), dense(dx, RAD_BF16, M, n),
                               dense(dy0, RAD_BF16, M, n) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), ps("dtype", "bf16") };
            RadArgs a{ t, 3, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            rc = mfn(&a, nullptr);
        }
        if (rc == 0) {
            RadTensor t[3] = { dense(dy0, RAD_BF16, M, n), dense(dq0, RAD_I8, M, n),
                               dense(ds0, RAD_F32, M, G) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pi("group", GW), ps("dtype", "bf16") };
            rc = launch_nosync(qfn, t, 3, p);
        }
        if (rc == 0) {
            RadTensor gv = dense((uint16_t*)dqg + n, RAD_BF16, M, n);
            gv.stride[0] = 2 * n;   /* the gate half of [q | gate] */
            RadTensor t[5] = { gv, dense(dx, RAD_BF16, M, n), dense(dq1, RAD_I8, M, n),
                               dense(ds1, RAD_F32, M, G), dense(dy1, RAD_BF16, M, n) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pi("group", GW), ps("dtype", "bf16"),
                                        ps("act", act) };
            RadArgs a{ t, 5, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            rc = ffn(&a, nullptr);
        }
        hipDeviceSynchronize();
        if (rc != 0) { fail("%s: a launch returned %d", what, rc); continue; }
        auto differ = [&](void* a0, void* a1, size_t bytes) {
            std::vector<uint8_t> h0(bytes), h1(bytes);
            hipMemcpy(h0.data(), a0, bytes, hipMemcpyDeviceToHost);
            hipMemcpy(h1.data(), a1, bytes, hipMemcpyDeviceToHost);
            long long d = 0;
            for (size_t i = 0; i < bytes; ++i) d += h0[i] != h1[i];
            return d;
        };
        const long long dq = differ(dq0, dq1, x.size()), dsc = differ(ds0, ds1, (size_t)(M * G) * 4);
        const long long dy = differ(dy0, dy1, x.size() * 2);
        if (dq || dsc || dy)
            fail("%s: bytes differ (codes %lld, scales %lld, product %lld)", what, dq, dsc, dy);
        else ok("%s: byte-identical", what);
    }
#endif
}

/* ---- gated_had_quant_i8g at group 128 and group 256 (IQ8R), by value ----------------------------
 * The fused kernel against the chain it replaces: the gated product rounded to bf16 (silu_mul for
 * silu; for sigmoid, f32 sigmoid * up rounded once, as libhalo's halo_fused_quant_fp8 does -- the
 * sigmoid + mul rows would round the activation to bf16 first), and had_quant_act_i8g at the same
 * group over that product. The product is compared byte for byte too, so the codes must be the quantiser's own
 * rotation of the unrotated bf16 product. */
/* ---- dflash_conv: the fused drafter convolution against its arithmetic, by value ---------------
 * No unfused libr3d chain exists for this op, so the oracle is the reference arithmetic itself
 * (libref's ref_dflash_conv, ref_qsa.cpp): tap 0 always, tap `k` only where the block position is
 * >= k. Inputs are quarters and eighths, so every product and both sums are exact in f32 and the
 * only rounding is the store's -- the kernel must match the oracle byte for byte, including the
 * rows before `taps - 1` where a shifted tap has no source. Also checks the two refusals the shim
 * owns: a delta row pitch that is not 2*taps*NG, and out aliasing x. */
static void check_dflash_conv_numerics() {
    std::printf("== dflash_conv against the reference arithmetic, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto cfn = (Launch)dlsym(g_h, "r3d_rad_dflash_conv");
    if (!cfn) { skip("dflash_conv moved to libgeneric"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    struct DC { long long T, H, bsz; long long chain; };
    /* 5120 is the 31B drafter's hidden size; 128 the smallest group-aligned row; block 1 shuts the
     * shifted tap off entirely (t & 0 == 0); 63 and 17 leaves partial workgroups in rows. */
    for (const DC& c : { DC{ 64,  256, 16, 0 }, DC{ 32, 5120,  8, 1 }, DC{ 63,  128,  1, 0 },
                         DC{ 17,  512,  4, 0 } }) {
        const long long T = c.T, H = c.H, bsz = c.bsz, taps = 2, grp = 16;
        const long long NG = H / grp, dp = 2 * taps * NG;
        char what[128];
        std::snprintf(what, sizeof(what), "T %lld, hidden %lld, block %lld%s", T, H, bsz,
                      c.chain ? ", chained form" : "");
        std::vector<uint16_t> hx((size_t)(T * H)), hd((size_t)(T * dp)),
                              hb((size_t)(taps * H));
        for (long long t = 0; t < T; ++t)
            for (long long h = 0; h < H; ++h)
                hx[(size_t)(t * H + h)] = f32_to_bf16((float)(((t * 5 + h * 3) % 17) - 8) * 0.25f);
        for (long long t = 0; t < T; ++t)
            for (long long j = 0; j < dp; ++j)
                hd[(size_t)(t * dp + j)] = f32_to_bf16((float)(((t * 3 + j * 7) % 9) - 4) * 0.125f);
        for (long long k = 0; k < taps; ++k)
            for (long long h = 0; h < H; ++h)
                hb[(size_t)(k * H + h)] = f32_to_bf16((float)(((k * 11 + h) % 13) - 6) * 0.25f);

        Dev dv;
        void* dx = dv.put_vec(hx);
        void* dd = dv.put_vec(hd);
        void* db = dv.put_vec(hb);
        void* dy = dv.put(nullptr, hx.size() * 2);
        if (!dx || !dd || !db || !dy) { fail("%s: hipMalloc failed", what); continue; }
        std::vector<RadParam> p = { pi("T", T), pi("hidden_size", H), pi("taps", taps),
                                    pi("group_size", grp), pi("NG", NG), pi("block_size", bsz),
                                    ps("dtype", "bf16") };
        if (c.chain) p.push_back(pi("chain", 1));
        RadTensor t[4] = { dense(dx, RAD_BF16, T, H), dense(dd, RAD_BF16, T, dp),
                           dense(db, RAD_BF16, taps, H), dense(dy, RAD_BF16, T, H) };
        const int rc = launch_sync(cfn, t, 4, p);
        if (rc != 0) { fail("%s: launch returned %d", what, rc); continue; }

        auto hy = StDevScope::get_vec<uint16_t>(dy, hx.size());
        long long bad = 0;
        std::string first;
        for (long long tt = 0; tt < T; ++tt)
            for (long long h = 0; h < H; ++h) {
                /* The kernel assigns tap 0's product and adds the later taps, so a zero
                 * coefficient times a negative x is -0 there and the oracle must not fold it into
                 * +0 (the store keeps the sign of zero, and the comparison is byte-wise). */
                float want = 0;
                int nt = 0;
                for (long long k = 0; k < taps; ++k) {
                    if ((tt & (bsz - 1)) < k || tt - k < 0) continue;
                    const float term = (bf16_to_f32(hb[(size_t)(k * H + h)]) +
                                        bf16_to_f32(hd[(size_t)(tt * dp + k * NG + h / grp)])) *
                                       bf16_to_f32(hx[(size_t)((tt - k) * H + h)]);
                    if (!nt) want = term;
                    else want += term;
                    ++nt;
                }
                const uint16_t got = hy[(size_t)(tt * H + h)];
                if (got != f32_to_bf16(want)) {
                    if (!bad)
                        first = " first at t=" + std::to_string(tt) + " h=" + std::to_string(h);
                    ++bad;
                }
            }
        if (bad) fail("%s: %lld of %lld differ%s", what, bad, T * H, first.c_str());
        else ok("%s: byte-identical", what);
    }

    /* The shim's own refusals: `delta` whose row pitch is not the projection's, and out aliasing x. */
    {
        Dev dv;
        const long long T = 8, H = 128, dp = 2 * 2 * (H / 16);
        void* dx = dv.put(nullptr, (size_t)(T * H) * 2);
        void* dd = dv.put(nullptr, (size_t)(T * (dp + 1)) * 2);
        void* db = dv.put(nullptr, (size_t)(2 * H) * 2);
        void* dy = dv.put(nullptr, (size_t)(T * H) * 2);
        std::vector<RadParam> p = { pi("T", T), pi("hidden_size", H), pi("taps", 2),
                                    pi("group_size", 16), pi("NG", H / 16), pi("block_size", 2),
                                    ps("dtype", "bf16") };
        RadTensor bad[4] = { dense(dx, RAD_BF16, T, H), dense(dd, RAD_BF16, T, dp + 1),
                             dense(db, RAD_BF16, 2, H), dense(dy, RAD_BF16, T, H) };
        RadArgs a{ bad, 4, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const int r1 = cfn(&a, nullptr);
        RadTensor alias[4] = { dense(dx, RAD_BF16, T, H), dense(dx, RAD_BF16, T, dp),
                               dense(db, RAD_BF16, 2, H), dense(dx, RAD_BF16, T, H) };
        const int r2 = launch_nosync(cfn, alias, 4, p);
        if (r1 == 0 || r2 == 0)
            fail("dflash_conv served a packed delta pitch (%d) or aliased out (%d)", r1, r2);
        else ok("dflash_conv refuses a packed delta pitch and an out aliasing x");
    }
#endif
}

/* ---- dflash_markov_greedy (bf16 and f32): the whole-vocabulary walk against its arithmetic, by
 * ---- value -------------------------------------------------------------------------------------
 * No unfused libr3d chain exists for this op, so the oracle is the reference arithmetic itself
 * (libref's ref_markov_greedy, ref_quant.cpp): per 64-id tile a strict-max scan of
 * logits[row, token] + sum_r pred[prev][r] * succ[token][r], the exact tile winner written to
 * tile_scores/tile_tokens, then the same strict-max reduction over the tiles; `prev` is the anchor
 * at m * anchor_stride at step 0 and the walk's own pick of step l-1 after that, and a predecessor
 * outside the vocabulary contributes a zero bias.
 *
 * Inputs are halves and quarters, so every product and every partial sum is exact in f32 whatever
 * order the wave reduction, the tile scan and the tile reduction sum them in: the kernel must match
 * the oracle bit for bit, including the part-filled last tile and the anchor outside the
 * vocabulary. The geometries put a 200-id vocabulary (three full tiles and an 8-id tail), a 129-id
 * one (a one-id tail), a strided anchor plane and both logits dtypes on the device. */
static void check_dflash_markov_numerics() {
    std::printf("== dflash_markov_greedy bf16 / f32 against the reference arithmetic, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto bfn = (Launch)dlsym(g_h, "r3d_rad_dflash_markov_greedy");
    auto ffn = (Launch)dlsym(g_h, "r3d_rad_dflash_markov_greedy_f32");
    if (!bfn || !ffn) { skip("dflash_markov_greedy moved to libgeneric"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    struct MG { long long M, steps, R, V, astr; bool f32; };
    for (const MG& g : { MG{ 2, 3, 32, 200, 3, false }, MG{ 1, 2, 64, 129, 1, true },
                         MG{ 3, 1, 32, 64, 1, false } }) {
        const long long tiles = (g.V + 63) / 64;
        const long long rows = g.M * g.steps;
        char what[128];
        std::snprintf(what, sizeof(what), "%s logits, M %lld, steps %lld, rank %lld, vocab %lld",
                      g.f32 ? "f32" : "bf16", g.M, g.steps, g.R, g.V);
        std::vector<uint16_t> hpred((size_t)(g.V * g.R)), hsucc((size_t)(g.V * g.R));
        for (long long i = 0; i < g.V * g.R; ++i) {
            hpred[(size_t)i] = f32_to_bf16((float)((i * 7) % 5 - 2) * 0.5f);
            hsucc[(size_t)i] = f32_to_bf16((float)((i * 3 + i / g.R) % 7 - 3) * 0.25f);
        }
        std::vector<float> hlogf((size_t)(rows * g.V));
        std::vector<uint16_t> hlogb((size_t)(rows * g.V));
        for (long long i = 0; i < rows * g.V; ++i) {
            const float v = (float)((i * 13 + (i / g.V) * 5) % 17 - 8) * 0.25f;
            hlogf[(size_t)i] = v;
            hlogb[(size_t)i] = f32_to_bf16(v);
        }
        std::vector<int32_t> hanc((size_t)(g.M * g.astr));
        for (long long m = 0; m < g.M; ++m) hanc[(size_t)(m * g.astr)] = (int32_t)((m * 37) % g.V);
        /* One anchor outside the vocabulary: the reference's `pid >= 0 && pid < V` contributes a
         * zero bias, so the step is scored by the logits alone. */
        if (g.M > 1) hanc[(size_t)((g.M - 1) * g.astr)] = -1;

        Dev dv;
        void* dl = dv.put(g.f32 ? (const void*)hlogf.data() : (const void*)hlogb.data(),
                          (size_t)(rows * g.V) * (g.f32 ? 4u : 2u));
        void* da = dv.put_vec(hanc);
        void* dp = dv.put_vec(hpred);
        void* ds = dv.put_vec(hsucc);
        void* dsc = dv.put(nullptr, (size_t)(g.M * tiles) * 4);
        void* dti = dv.put(nullptr, (size_t)(g.M * tiles) * 4);
        void* dto = dv.put(nullptr, (size_t)(g.M * g.steps) * 4);
        if (!dl || !da || !dp || !ds || !dsc || !dti || !dto) {
            fail("%s: hipMalloc failed", what); continue;
        }
        std::vector<RadParam> p = { pi("M", g.M), pi("steps", g.steps), pi("rank", g.R),
                                    pi("n_vocab", g.V), pi("anchor_stride", g.astr),
                                    ps("dtype", "bf16") };
        RadTensor t[7] = { dense(dl, g.f32 ? RAD_F32 : RAD_BF16, rows, g.V), vec(da, RAD_I32, g.M * g.astr),
                           dense(dp, RAD_BF16, g.V, g.R), dense(ds, RAD_BF16, g.V, g.R),
                           dense(dsc, RAD_F32, g.M, tiles), dense(dti, RAD_I32, g.M, tiles),
                           dense(dto, RAD_I32, g.M, g.steps) };
        RadArgs a{ t, 7, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const int rc = (g.f32 ? ffn : bfn)(&a, nullptr);
        hipDeviceSynchronize();
        if (rc != 0) { fail("%s: launch returned %d", what, rc); continue; }

        std::vector<float> got_s((size_t)(g.M * tiles));
        std::vector<int32_t> got_t((size_t)(g.M * tiles)), got_tok((size_t)(g.M * g.steps));
        StDevScope::get_into(dsc, got_s);
        StDevScope::get_into(dti, got_t);
        StDevScope::get_into(dto, got_tok);

        /* The reference, in its own order: the bias accumulates from zero and the base logit is
         * added last for f32 and first for bf16 -- the same value here, since all are exact. */
        long long bad_s = 0, bad_t = 0, bad_tok = 0;
        std::string first;
        for (long long m = 0; m < g.M; ++m) {
            for (long long l = 0; l < g.steps; ++l) {
                const long long row = m * g.steps + l;
                const long long prev = l == 0 ? hanc[(size_t)(m * g.astr)]
                                              : got_tok[(size_t)(row - 1)];
                const bool prev_ok = prev >= 0 && prev < g.V;
                float global_best = -INFINITY;
                long long global_token = 0;
                for (long long tile = 0; tile < tiles; ++tile) {
                    const long long first_id = tile * 64;
                    const long long end = std::min<long long>(first_id + 64, g.V);
                    float best = -INFINITY;
                    long long best_token = first_id;
                    for (long long token = first_id; token < end; ++token) {
                        float dot = 0.0f;
                        if (prev_ok)
                            for (long long r = 0; r < g.R; ++r)
                                dot += bf16_to_f32(hpred[(size_t)(prev * g.R + r)]) *
                                       bf16_to_f32(hsucc[(size_t)(token * g.R + r)]);
                        const float base = g.f32 ? hlogf[(size_t)(row * g.V + token)]
                                                 : bf16_to_f32(hlogb[(size_t)(row * g.V + token)]);
                        const float score = base + dot;
                        if (score > best || (score == best && token < best_token)) {
                            best = score;
                            best_token = token;
                        }
                    }
                    /* The tile planes are the scratch of one step, so the last step's winners
                     * are what stays in them. */
                    if (l == g.steps - 1) {
                        if (got_s[(size_t)(m * tiles + tile)] != best) {
                            if (!bad_s) first = " first tile score at m=" + std::to_string(m) +
                                                " l=" + std::to_string(l);
                            ++bad_s;
                        }
                        if (got_t[(size_t)(m * tiles + tile)] != (int32_t)best_token) ++bad_t;
                    }
                    if (best > global_best || (best == global_best && best_token < global_token)) {
                        global_best = best;
                        global_token = best_token;
                    }
                }
                if (got_tok[(size_t)row] != (int32_t)global_token) {
                    if (!bad_tok) first = " first token at m=" + std::to_string(m) +
                                          " l=" + std::to_string(l);
                    ++bad_tok;
                }
            }
        }
        if (bad_s || bad_t || bad_tok)
            fail("%s: %lld tile scores, %lld tile tokens, %lld tokens differ%s", what, bad_s, bad_t,
                 bad_tok, first.c_str());
        else ok("%s: tile scores, tile tokens and tokens byte-identical", what);
    }

    /* The shim's own refusals: a rank that is not a whole number of waves, and logits whose dtype
     * is not the entry point's. */
    {
        Dev dv;
        const long long M = 1, steps = 1, R = 48, V = 64, tiles = 1;
        void* dl = dv.put(nullptr, (size_t)(M * steps * V) * 4);
        void* da = dv.put(nullptr, (size_t)(M) * 4);
        void* dp = dv.put(nullptr, (size_t)(V * R) * 2);
        void* dsc = dv.put(nullptr, (size_t)tiles * 4);
        void* dti = dv.put(nullptr, (size_t)tiles * 4);
        void* dto = dv.put(nullptr, (size_t)(M * steps) * 4);
        std::vector<RadParam> p = { pi("M", M), pi("steps", steps), pi("rank", R),
                                    pi("n_vocab", V), ps("dtype", "bf16") };
        RadTensor bad[7] = { dense(dl, RAD_BF16, M * steps, V), vec(da, RAD_I32, M),
                             dense(dp, RAD_BF16, V, R), dense(dp, RAD_BF16, V, R),
                             dense(dsc, RAD_F32, M, tiles), dense(dti, RAD_I32, M, tiles),
                             dense(dto, RAD_I32, M, steps) };
        const int r1 = launch_nosync(bfn, bad, 7, p);
        std::vector<RadParam> q = { pi("M", M), pi("steps", steps), pi("rank", 32),
                                    pi("n_vocab", V), ps("dtype", "bf16") };
        RadTensor dt[7] = { dense(dl, RAD_F32, M * steps, V), vec(da, RAD_I32, M),
                            dense(dp, RAD_BF16, V, 32), dense(dp, RAD_BF16, V, 32),
                            dense(dsc, RAD_F32, M, tiles), dense(dti, RAD_I32, M, tiles),
                            dense(dto, RAD_I32, M, steps) };
        const int r2 = launch_nosync(bfn, dt, 7, q);
        if (r1 == 0 || r2 == 0)
            fail("dflash_markov_greedy served rank 48 (%d) or bf16 logits of f32 dtype (%d)", r1, r2);
        else ok("dflash_markov_greedy refuses a rank that is not a whole wave and the other "
                "logits dtype");
    }
#endif
}

/* ---- dflash_tree: the best-first frontier against the reference arithmetic, by value -------------
 * No unfused libr3d chain exists, so the oracle is libref's ref_dflash_tree (ref_quant.cpp): node 0
 * is the anchor; a taken node's children are the valid candidates at the next position with log
 * probability parent + log_softmax(score / temp) over them; each round takes the largest untaken
 * log probability, ties to the one pushed first. Tokens and parents are integers, so agreement is
 * exact once every round's decision is either an exact tie (the push order decides, identically on
 * both sides) or separated by more than the host/device expf/logf round-off; the oracle measures
 * each round's gap and the check refuses a gap that is nonzero but under 1e-3, so the case cannot
 * silently be decided by a last-bit difference. Codebooks and unary are
 * halves and quarters and temp is 1 or 0.5, so `(acc + unary) * inv_temp` and the reference's
 * `score / temp` are the same f32 value. */
static void check_dflash_tree_numerics() {
    std::printf("== dflash_tree against the reference arithmetic, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto tfn = (Launch)dlsym(g_h, "r3d_rad_dflash_tree");
    if (!tfn) { skip("dflash_tree moved to libgeneric"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    struct TR { long long M, steps, K, R, V, N, astr; bool hp; double temp; };
    /* K = 1 chains one way forward with an exactly zero log-softmax term (mx + log(1) = mx), so the
     * chosen nodes are forced and only the parents are at issue; K = 3 with hp shows the frontier
     * choosing between siblings of one node and of two. */
    for (const TR& g : { TR{ 2, 5, 1, 32, 32, 5, 1, true, 0.5 },
                         TR{ 2, 3, 3, 32, 48, 6, 1, false, 1.0 },
                         TR{ 1, 3, 3, 32, 40, 5, 2, true, 1.0 } }) {
        const bool chained = g.M <= 64;
        char what[144];
        std::snprintf(what, sizeof(what),
                      "M %lld, steps %lld, top_k %lld, rank %lld, vocab %lld, nodes %lld, temp %g%s%s",
                      g.M, g.steps, g.K, g.R, g.V, g.N, g.temp, g.hp ? ", hp" : "",
                      chained ? ", chained form" : "");
        std::vector<uint16_t> hpred((size_t)(g.V * g.R)), hsucc((size_t)(g.V * g.R)),
                              hhp((size_t)(g.M * g.steps * g.R));
        for (long long i = 0; i < g.V * g.R; ++i) {
            hpred[(size_t)i] = f32_to_bf16((float)((i * 5) % 5 - 2) * 0.5f);
            hsucc[(size_t)i] = f32_to_bf16((float)((i * 3 + i / g.R) % 5 - 2) * 0.25f);
        }
        for (long long i = 0; i < g.M * g.steps * g.R; ++i)
            hhp[(size_t)i] = f32_to_bf16((float)((i * 11) % 5 - 2) * 0.5f);
        std::vector<int32_t> hcand((size_t)(g.M * g.steps * g.K));
        std::vector<float> hun((size_t)(g.M * g.steps * g.K));
        for (long long row = 0; row < g.M * g.steps; ++row)
            for (long long c = 0; c < g.K; ++c) {
                const long long at = row * g.K + c;
                hcand[(size_t)at] = (int32_t)((row * 7 + c * 3 + 1) % g.V);
                /* Two units between candidates: 2 * inv_temp separates the siblings' log
                 * probabilities far beyond the exp/log round-off. */
                hun[(size_t)at] = (float)(((row + c * 2) % 5) - 2) * 2.0f;
            }
        /* One wholly invalid candidate row (every id outside the vocabulary): taking its parent
         * finds a dry frontier, and the pad rule (token 0 under the last node, never expanded) is
         * what both sides must follow. */
        if (g.M * g.steps > 2)
            for (long long c = 0; c < g.K; ++c) hcand[(size_t)((g.M * g.steps - 1) * g.K + c)] = -1;
        std::vector<int32_t> hanc((size_t)(g.M * g.astr));
        for (long long m = 0; m < g.M; ++m) hanc[(size_t)(m * g.astr)] = (int32_t)((m * 11) % g.V);

        Dev dv;
        void* dc = dv.put_vec(hcand);
        void* du = dv.put_vec(hun);
        void* dh = g.hp ? dv.put_vec(hhp) : nullptr;
        void* da = dv.put_vec(hanc);
        void* dp = dv.put_vec(hpred);
        void* ds = dv.put_vec(hsucc);
        void* dto = dv.put(nullptr, (size_t)(g.M * g.N) * 4);
        void* dpa = dv.put(nullptr, (size_t)(g.M * g.N) * 4);
        if (!dc || !du || !da || !dp || !ds || !dto || !dpa || (g.hp && !dh)) {
            fail("%s: hipMalloc failed", what); continue;
        }
        std::vector<RadParam> p = { pi("M", g.M), pi("steps", g.steps), pi("top_k", g.K),
                                    pi("rank", g.R), pi("n_vocab", g.V), pi("nodes", g.N),
                                    ps("dtype", "bf16") };
        RadParam tp{ "temp", RAD_P_F64, 0, 0, nullptr, g.temp };
        p.push_back(tp);
        p.push_back(pi("chain", chained ? 1 : 0));
        RadTensor t[8] = { dense(dc, RAD_I32, g.M * g.steps, g.K),
                           dense(du, RAD_F32, g.M * g.steps, g.K),
                           dense(dh, RAD_BF16, g.M * g.steps, g.R), vec(da, RAD_I32, g.M * g.astr),
                           dense(dp, RAD_BF16, g.V, g.R), dense(ds, RAD_BF16, g.V, g.R),
                           dense(dto, RAD_I32, g.M, g.N), dense(dpa, RAD_I32, g.M, g.N) };
        if (!g.hp) t[2] = RadTensor{};             /* OPD_O: absent hp is the plane of ones */
        const int rc = launch_sync(tfn, t, 8, p);
        if (rc != 0) { fail("%s: launch returned %d", what, rc); continue; }

        std::vector<int32_t> got_tok((size_t)(g.M * g.N)), got_par((size_t)(g.M * g.N));
        StDevScope::get_into(dto, got_tok);
        StDevScope::get_into(dpa, got_par);

        const float inv_temp = (float)(1.0 / g.temp);
        long long bad_tok = 0, bad_par = 0;
        float min_gap = INFINITY;
        std::string first;
        for (long long m = 0; m < g.M; ++m) {
            struct Node { long long l, tok, parent; float lp; };
            struct Kid { float lp; long long parent, l, tok; bool taken; };
            std::vector<Node> sel;
            std::vector<Kid> front;
            std::vector<float> ax((size_t)g.R);
            sel.push_back({ -1, hanc[(size_t)(m * g.astr)], -1, 0.0f });
            auto expand = [&](long long n) {
                const Node nd = sel[(size_t)n];
                const long long l = nd.l + 1;
                if (l >= g.steps) return;
                const long long row = m * g.steps + l;
                const bool ok = nd.tok >= 0 && nd.tok < g.V;
                for (long long r = 0; r < g.R; ++r)
                    ax[(size_t)r] = (ok ? bf16_to_f32(hpred[(size_t)(nd.tok * g.R + r)]) : 0.0f) *
                                    (g.hp ? bf16_to_f32(hhp[(size_t)(row * g.R + r)]) : 1.0f);
                float mx = -INFINITY;
                std::vector<float> x((size_t)g.K);
                for (long long c = 0; c < g.K; ++c) {
                    const long long tok = hcand[(size_t)(row * g.K + c)];
                    float sc = hun[(size_t)(row * g.K + c)];
                    const bool valid = tok >= 0 && tok < g.V;
                    if (valid)
                        for (long long r = 0; r < g.R; ++r)
                            sc += ax[(size_t)r] * bf16_to_f32(hsucc[(size_t)(tok * g.R + r)]);
                    x[(size_t)c] = valid ? sc * inv_temp : -INFINITY;
                    if (x[(size_t)c] > mx) mx = x[(size_t)c];
                }
                if (!(mx > -INFINITY)) return;
                float sum = 0.0f;
                for (long long c = 0; c < g.K; ++c)
                    if (x[(size_t)c] > -INFINITY) sum += std::exp(x[(size_t)c] - mx);
                const float lse = mx + std::log(sum);
                for (long long c = 0; c < g.K; ++c) {
                    if (!(x[(size_t)c] > -INFINITY)) continue;
                    front.push_back({ nd.lp + (x[(size_t)c] - lse), n, l,
                                      hcand[(size_t)(row * g.K + c)], false });
                }
            };
            expand(0);
            for (long long j = 1; j <= g.N; ++j) {
                long long best = -1;
                float bestv = -INFINITY, second = -INFINITY;
                for (size_t f = 0; f < front.size(); ++f) {
                    if (front[f].taken) continue;
                    if (best < 0 || front[f].lp > bestv) { best = (long long)f; bestv = front[f].lp; }
                }
                for (size_t f = 0; f < front.size(); ++f) {
                    if (front[f].taken || (long long)f == best) continue;
                    if (front[f].lp > second) second = front[f].lp;
                }
                if (best >= 0 && second > -INFINITY && bestv - second < min_gap)
                    min_gap = bestv - second;
                long long tok, par;
                if (best < 0) {
                    tok = 0; par = j - 1;
                    sel.push_back({ g.steps, 0, par, -INFINITY });
                } else {
                    Kid& k = front[(size_t)best];
                    k.taken = true;
                    tok = k.tok; par = k.parent;
                    sel.push_back({ k.l, k.tok, k.parent, k.lp });
                }
                if (got_tok[(size_t)(m * g.N + j - 1)] != (int32_t)tok) {
                    if (!bad_tok) first = " first token at m=" + std::to_string(m) +
                                          " j=" + std::to_string(j);
                    ++bad_tok;
                }
                if (got_par[(size_t)(m * g.N + j - 1)] != (int32_t)par) ++bad_par;
                if (best >= 0 && j < g.N) expand((long long)sel.size() - 1);
            }
        }
        if (min_gap > 0.0f && min_gap < 1e-3f)
            fail("%s: the case degenerated to a near-tie (best gap %g)", what, (double)min_gap);
        else if (bad_tok || bad_par)
            fail("%s: %lld tokens and %lld parents differ%s", what, bad_tok, bad_par, first.c_str());
        else ok("%s: tokens and parents identical (min round gap %g)", what, (double)min_gap);
    }

    /* The shim's own refusals: top_k above the LDS extent, and steps (the node table's) above 63. */
    {
        Dev dv;
        const long long M = 1, steps = 1, K = 33, R = 32, V = 64, N = 1;
        void* dc = dv.put(nullptr, (size_t)(M * steps * K) * 4);
        void* du = dv.put(nullptr, (size_t)(M * steps * K) * 4);
        void* da = dv.put(nullptr, (size_t)M * 4);
        void* dq = dv.put(nullptr, (size_t)(V * R) * 2);
        void* dto = dv.put(nullptr, (size_t)(M * N) * 4);
        std::vector<RadParam> p = { pi("M", M), pi("steps", steps), pi("top_k", K), pi("rank", R),
                                    pi("n_vocab", V), pi("nodes", N), ps("dtype", "bf16") };
        RadTensor bad[8] = { dense(dc, RAD_I32, M * steps, K), dense(du, RAD_F32, M * steps, K),
                             RadTensor{}, vec(da, RAD_I32, M), dense(dq, RAD_BF16, V, R),
                             dense(dq, RAD_BF16, V, R), dense(dto, RAD_I32, M, N),
                             dense(dto, RAD_I32, M, N) };
        const int r1 = launch_nosync(tfn, bad, 8, p);
        std::vector<RadParam> q = { pi("M", M), pi("steps", 64), pi("top_k", 4), pi("rank", R),
                                    pi("n_vocab", V), pi("nodes", N), ps("dtype", "bf16") };
        RadTensor dq2[8] = { dense(dc, RAD_I32, 1, 4), dense(du, RAD_F32, 1, 4), RadTensor{},
                             vec(da, RAD_I32, M), dense(dq, RAD_BF16, V, R),
                             dense(dq, RAD_BF16, V, R), dense(dto, RAD_I32, M, N),
                             dense(dto, RAD_I32, M, N) };
        const int r2 = launch_nosync(tfn, dq2, 8, q);
        if (r1 == 0 || r2 == 0)
            fail("dflash_tree served top_k 33 (%d) or steps 64 (%d)", r1, r2);
        else ok("dflash_tree refuses top_k above 32 and steps above 63");
    }
#endif
}

#ifdef RAD_HAVE_HIP
static void run_gated_had_case(moenum::Launch ffn, moenum::Launch sfn, moenum::Launch qfn,
                               StLcg32& rng, long long M, long long n, long long group,
                               const char* act, bool check_sig_host, bool prod_ulp1) {
    using namespace moenum;
    const long long G = n / group;
    const bool is_silu = !std::strcmp(act, "silu");
    char what[96];
    std::snprintf(what, sizeof(what), "n %lld, %s, group %lld", n, act, group);
    std::vector<uint16_t> gu((size_t)(M * 2 * n));
    for (long long r = 0; r < M; ++r)
        for (long long c = 0; c < 2 * n; ++c) {
            const bool gate = c < n;
            float val = gate ? rng.next_u16_sym() * 12.0f
                             : rng.next_u16_sym() * ((c % 71) == 0 ? 25.0f : 3.0f);
            if (!gate && r == 3 && c - n < group) val = 0.0f;   /* row 3, group 0: all zero */
            gu[(size_t)(r * 2 * n + c)] = f32_to_bf16(val);
        }
    std::vector<uint16_t> ref0;
    if (!is_silu && check_sig_host) {
        ref0.resize((size_t)(M * n));
        for (long long r = 0; r < M; ++r)
            for (long long c = 0; c < n; ++c) {
                const float g = bf16_to_f32(gu[(size_t)(r * 2 * n + c)]);
                const float u = bf16_to_f32(gu[(size_t)(r * 2 * n + n + c)]);
                ref0[(size_t)(r * n + c)] = f32_to_bf16((1.0f / (1.0f + expf(-g))) * u);
            }
    }
    Dev dv;
    void* dgu = dv.put_vec(gu);
    void* dq1 = dv.alloc((size_t)(M * n));
    void* ds1 = dv.alloc((size_t)(M * G) * 4);
    void* dy1 = dv.alloc((size_t)(M * n) * 2);
    void* dq0 = dv.alloc((size_t)(M * n));
    void* ds0 = dv.alloc((size_t)(M * G) * 4);
    void* dy0 = (!is_silu && check_sig_host) ? dv.put_vec(ref0) : dv.alloc((size_t)(M * n) * 2);
    const RadTensor tf[4] = { dense(dgu, RAD_BF16, M, 2 * n), dense(dq1, RAD_I8, M, n),
                              dense(ds1, RAD_F32, M, G), dense(dy1, RAD_BF16, M, n) };
    const RadTensor tq[3] = { dense(dy1, RAD_BF16, M, n), dense(dq0, RAD_I8, M, n),
                              dense(ds0, RAD_F32, M, G) };
    const RadTensor ts[2] = { dense(dgu, RAD_BF16, M, 2 * n), dense(dy0, RAD_BF16, M, n) };
    int rc = launch_nosync(ffn, tf, 4, { pi("M", M), pi("n", n), pi("group", group),
                                         ps("dtype", "bf16"), ps("act", act) });
    if (rc == 0)
        rc = launch_nosync(qfn, tq, 3, { pi("M", M), pi("n", n), pi("group", group),
                                         ps("dtype", "bf16") });
    if (rc == 0 && is_silu)
        rc = launch_nosync(sfn, ts, 2, { pi("M", M), pi("n", n), ps("dtype", "bf16") });
    hipDeviceSynchronize();
    if (rc != 0) { fail("%s: a launch returned %d", what, rc); return; }
    const long long dq = dev_byte_diffs(dq0, dq1, (size_t)(M * n), prod_ulp1);
    const long long dsc = dev_byte_diffs(ds0, ds1, (size_t)(M * G) * 4, prod_ulp1);
    long long dy = 0;
    if (is_silu && prod_ulp1) {
        const size_t n16 = (size_t)(M * n);
        std::vector<uint16_t> h0 = Dev::get_vec<uint16_t>(dy0, n16);
        std::vector<uint16_t> h1 = Dev::get_vec<uint16_t>(dy1, n16);
        for (size_t i = 0; i < n16; ++i)
            if (h0[i] != h1[i] && std::abs((int)h0[i] - (int)h1[i]) > 1) ++dy;
    } else if (is_silu || check_sig_host) {
        dy = dev_byte_diffs(dy0, dy1, (size_t)(M * n) * 2);
    }
    if (dq || dsc || dy)
        fail("%s: bytes differ (codes %lld, scales %lld, product %lld)", what, dq, dsc, dy);
    else if (prod_ulp1)
        ok("%s: codes and scales byte-identical, product within 1 bf16 ulp", what);
    else
        ok("%s: byte-identical", what);
}
#endif

static void check_gated_had_numerics() {
    std::printf("== gated_had_quant_i8g at group 128 and group 256 against silu_mul + "
                "had_quant_act_i8g, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto ffn = (Launch)dlsym(g_h, "r3d_rad_gated_had_quant_i8g");
    auto sfn = (Launch)sym_r3d_or_gen("r3d_rad_silu_mul");
    auto qfn = (Launch)dlsym(g_h, "r3d_rad_had_quant_act_i8g");
    if (!ffn || !sfn || !qfn) { fail("a gated / int8 entry point is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x9E37u);
    for (long long n : { 256LL, 512LL, 4352LL })
        for (const char* act : { "silu", "sigmoid" })
            run_gated_had_case(ffn, sfn, qfn, rng, 37, n, 256, act, false, false);
    /* Group 128: the single-group form takes n == 128 only. */
    for (const char* act : { "silu", "sigmoid" })
        run_gated_had_case(ffn, sfn, qfn, rng, 5, 128, 128, act, true, false);
    /* Refusal checks: group 128 takes n == 128 only; wide form takes whole 256-groups only. */
    const struct { long long n, grp; } bad[] = { { 256, 128 }, { 384, 256 } };
    for (const auto& b : bad) {
        const long long M = 4;
        Dev dv;
        const RadTensor t[3] = { dense(dv.alloc((size_t)(M * 2 * b.n) * 2), RAD_BF16, M, 2 * b.n),
                                 dense(dv.alloc((size_t)(M * b.n)), RAD_I8, M, b.n),
                                 dense(dv.alloc((size_t)M * 4), RAD_F32, M, 1) };
        const int rc = launch_nosync(ffn, t, 3, { pi("M", M), pi("n", b.n), pi("group", b.grp),
                                                  ps("dtype", "bf16") });
        if (rc == 0) fail("n %lld at group %lld was accepted", b.n, b.grp);
        else ok("n %lld at group %lld is refused (rc %d)", b.n, b.grp, rc);
    }
#endif
}

/* ---- gated_had_quant_i8g at group 128, any n % 128 (r3dh_rad_gated_had_quant_i8g), by value ----------------------------
 * The fused kernel against the chain it replaces: the gated product rounded to bf16 (silu_mul for
 * silu; for sigmoid, f32 sigmoid * up rounded once, as libhalo's halo_fused_quant_fp8 does -- the
 * sigmoid + mul rows would round the activation to bf16 first), and had_quant_act_i8g at the same
 * group over that product. The product is compared byte for byte too, so the codes must be the quantiser's own
 * rotation of the unrotated bf16 product. */
static void check_gated_had_mg_numerics() {
    std::printf("== gated_had_quant_i8g at group 128, n % 128, against silu_mul + "
                "had_quant_act_i8g, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto ffn = (Launch)dlsym(g_h, "r3dh_rad_gated_had_quant_i8g");
    auto sfn = (Launch)sym_r3d_or_gen("r3d_rad_silu_mul");
    auto qfn = (Launch)dlsym(g_h, "r3d_rad_had_quant_act_i8g");
    if (!ffn || !sfn || !qfn) { fail("a gated / int8 entry point is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x9E37u);
    for (long long n : { 128LL, 384LL, 4352LL, 17408LL })
        for (const char* act : { "silu", "sigmoid" })
            run_gated_had_case(ffn, sfn, qfn, rng, 37, n, 128, act, false, true);
#endif
}

/* ---- norm_add_norm_route_i8g and join_add_scale, by value (31b) -------------------------------------
 * A host mirror in double of the chain libhalo's header describes: every value the unfused chain stores
 * as bf16 is rounded at the same point (a norm is bf16((v * rsqrt(mean(v^2) + eps)) * g), an add and the
 * layer scalar one bf16 each). The kernel's order of the sum of squares differs, so a bf16 output may
 * sit one step away: rel_l2 1e-2. The experts' int8 codes and scales are compared with libr3d's own
 * rmsnorm_had_quant_i8g run on the x the kernel wrote: at most 1% of code bytes differ, each by <= 2,
 * every scale within 1e-2 relative. */
static void check_norm_join_numerics() {
    std::printf("== norm_add_norm_route_i8g and join_add_scale, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto route = (Launch)dlsym(g_h, "r3dh_rad_norm_add_norm_route_i8g_bf16");
    auto join = (Launch)dlsym(g_h, "r3dh_rad_join_add_scale_bf16");
    auto ffn = (Launch)dlsym(g_h, "r3d_rad_rmsnorm_had_quant_i8g");
    if (!route || !join || !ffn) { fail("an entry point is missing (route %p, join %p, rmsnorm_had_quant %p)", (void*)route, (void*)join, (void*)ffn); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x31B0u); auto rnd = [&]() { return rng.next_u16_sym(); };
    auto bf = [](double v) { return (double)bf16_to_f32(f32_to_bf16((float)v)); };
    auto pf = [](const char* k, double v) { return RadParam{ k, RAD_P_F64, 0, 0, nullptr, v }; };
    const double eps = 1e-6, mult = 0.0188445;
    /* out[i] = bf16((v[i] * rsqrt(mean(v^2) + eps)) * g[i]) over one row; returns the factor */
    auto norm = [&](const double* v, const float* g, long long n, double* out) {
        double ss = 0;
        for (long long i = 0; i < n; ++i) ss += v[i] * v[i];
        const double f = 1.0 / std::sqrt(ss / (double)n + eps);
        for (long long i = 0; i < n; ++i) out[i] = bf((v[i] * f) * (double)g[i]);
        return f;
    };
    auto bf_vec = [&](long long cnt, float amp) { std::vector<uint16_t> v((size_t)cnt); for (auto& x : v) x = f32_to_bf16(rnd() * amp); return v; };
    auto f_vec = [&](long long cnt) { std::vector<float> v((size_t)cnt); for (auto& x : v) x = 0.5f + rnd(); return v; };
    auto wid = [](const std::vector<uint16_t>& v, size_t i) { return (double)bf16_to_f32(v[i]); };
    for (const long long n : { 384LL, 2816LL, 4096LL, 6144LL }) {   /* 384 and 2816 take the 12-per-thread kernel, 4096 and 6144 the 24 */
        const long long M = 5, G = n / 128;
        const std::vector<uint16_t> a = bf_vec(M * n, 4.0f), x0 = bf_vec(M * n, 2.0f);
        const std::vector<float> wa = f_vec(n), wy = f_vec(n), wr = f_vec(n), we = f_vec(n);
        char what[96];
        {   /* ---- norm_add_norm_route_i8g */
            std::snprintf(what, sizeof what, "norm_add_norm_route_i8g, n %lld", n);
            Dev dv;
            void* da = dv.put_vec(a); void* dx = dv.put_vec(x0);
            void* dy = dv.put(nullptr, a.size() * 2); void* dr = dv.put(nullptr, a.size() * 2);
            void* dq = dv.put(nullptr, (size_t)(M * n)); void* ds = dv.put(nullptr, (size_t)(M * G) * 4);
            RadTensor t[10] = { dense(da, RAD_BF16, M, n), vec(dv.put_vec(wa), RAD_F32, n),
                                dense(dx, RAD_BF16, M, n), vec(dv.put_vec(wy), RAD_F32, n),
                                dense(dy, RAD_BF16, M, n), vec(dv.put_vec(wr), RAD_F32, n),
                                dense(dr, RAD_BF16, M, n), vec(dv.put_vec(we), RAD_F32, n),
                                dense(dq, RAD_I8, M, n), dense(ds, RAD_F32, M, G) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pf("eps", eps), ps("dtype", "bf16"),
                                        pf("mult", mult), pi("group", 128) };
            const int rc = launch_sync(route, t, 10, p);
            if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
            std::vector<double> rx((size_t)(M * n)), ry((size_t)(M * n)), rrt((size_t)(M * n)), tmp((size_t)n), av((size_t)n);
            for (long long m = 0; m < M; ++m) {
                for (long long i = 0; i < n; ++i) av[(size_t)i] = wid(a, (size_t)(m * n + i));
                norm(av.data(), wa.data(), n, tmp.data());                         /* t = norm(a) * w_a */
                for (long long i = 0; i < n; ++i) rx[(size_t)(m * n + i)] = bf(wid(x0, (size_t)(m * n + i)) + tmp[(size_t)i]);
                const double f = norm(&rx[(size_t)(m * n)], wy.data(), n, &ry[(size_t)(m * n)]);   /* y = norm(x) * w_y */
                for (long long i = 0; i < n; ++i)                                /* r = ((x * f) * w_r) * mult */
                    rrt[(size_t)(m * n + i)] = bf(((rx[(size_t)(m * n + i)] * f) * (double)wr[(size_t)i]) * mult);
            }
            std::vector<uint16_t> gx((size_t)(M * n)), gy((size_t)(M * n)), gr((size_t)(M * n));
            StDevScope::get_into(dx, gx);
            StDevScope::get_into(dy, gy);
            StDevScope::get_into(dr, gr);
            compare((std::string(what) + ", x").c_str(), rx, gx, 1e-2);
            compare((std::string(what) + ", y").c_str(), ry, gy, 1e-2);
            compare((std::string(what) + ", r").c_str(), rrt, gr, 1e-2);
            /* the codes: rmsnorm_had_quant_i8g over the x the kernel wrote, gain w_e */
            void* dq2 = dv.put(nullptr, (size_t)(M * n)); void* ds2 = dv.put(nullptr, (size_t)(M * G) * 4);
            void* dy2 = dv.put(nullptr, a.size() * 2);
            RadTensor none{}; none.dtype = RAD_BF16;
            RadTensor t2[6] = { dense(dx, RAD_BF16, M, n), none, t[7], dense(dq2, RAD_I8, M, n),
                                dense(ds2, RAD_F32, M, G), dense(dy2, RAD_BF16, M, n) };
            std::vector<RadParam> p2 = { pi("M", M), pi("n", n), pf("eps", eps), pi("group", 128), ps("dtype", "bf16"), pf("wadd", 0.0) };
            RadArgs a2{ t2, 6, p2.data(), (int)p2.size(), nullptr, 0, nullptr, 0, 1 };
            if (ffn(&a2, nullptr) != 0) { fail("%s: the rmsnorm_had_quant_i8g launch failed", what); continue; }
            hipDeviceSynchronize();
            std::vector<int8_t> q1((size_t)(M * n)), q2((size_t)(M * n));
            std::vector<float> s1((size_t)(M * G)), s2((size_t)(M * G));
            StDevScope::get_into(dq, q1);
            StDevScope::get_into(dq2, q2);
            StDevScope::get_into(ds, s1);
            StDevScope::get_into(ds2, s2);
            long long dif = 0, big = 0, sbad = 0;
            for (size_t i = 0; i < q1.size(); ++i) { const int d = std::abs((int)q1[i] - (int)q2[i]); dif += d != 0; big += d > 2; }
            for (size_t i = 0; i < s1.size(); ++i) sbad += !(std::fabs(s1[i] - s2[i]) <= 1e-2 * std::fabs(s2[i]));
            if (big == 0 && sbad == 0 && dif * 100 <= (long long)q1.size())
                ok("%s, codes and scales: %lld of %zu code bytes differ (all by <= 2), scales agree", what, dif, q1.size());
            else
                fail("%s, codes and scales: %lld of %zu code bytes differ, %lld by more than 2, %lld scales off", what, dif, q1.size(), big, sbad);
        }
        for (int with_y = 1; with_y >= 0; --with_y) {   /* ---- join_add_scale, with and without the next norm */
            std::snprintf(what, sizeof what, "join_add_scale, n %lld, %s", n, with_y ? "with w_n and y" : "no next norm");
            const std::vector<uint16_t> d = bf_vec(M * n, 3.0f), r = bf_vec(M * n, 3.0f), sc = { f32_to_bf16(0.75f) };
            const std::vector<float> wd = f_vec(n), wr2 = f_vec(n), wj = f_vec(n), wn = f_vec(n);
            Dev dv;
            void* dd = dv.put_vec(d); void* drr = dv.put_vec(r);
            void* dx = dv.put_vec(x0); void* dy = dv.put(nullptr, d.size() * 2);
            RadTensor t[9] = { dense(dd, RAD_BF16, M, n), vec(dv.put_vec(wd), RAD_F32, n),
                               dense(drr, RAD_BF16, M, n), vec(dv.put_vec(wr2), RAD_F32, n),
                               vec(dv.put_vec(wj), RAD_F32, n), dense(dx, RAD_BF16, M, n),
                               vec(dv.put(sc.data(), 2), RAD_BF16, 1), vec(dv.put_vec(wn), RAD_F32, n),
                               dense(dy, RAD_BF16, M, n) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pf("eps", eps), ps("dtype", "bf16") };
            const int rc = launch_sync(join, t, with_y ? 9 : 7, p);
            if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
            std::vector<double> rx((size_t)(M * n)), ry((size_t)(M * n)), t1((size_t)n), t2((size_t)n), sm((size_t)n), j((size_t)n), v((size_t)n);
            const double s = (double)bf16_to_f32(sc[0]);
            for (long long m = 0; m < M; ++m) {
                for (long long i = 0; i < n; ++i) v[(size_t)i] = wid(d, (size_t)(m * n + i));
                norm(v.data(), wd.data(), n, t1.data());                           /* d' */
                for (long long i = 0; i < n; ++i) v[(size_t)i] = wid(r, (size_t)(m * n + i));
                norm(v.data(), wr2.data(), n, t2.data());                          /* r' */
                for (long long i = 0; i < n; ++i) sm[(size_t)i] = bf(t1[(size_t)i] + t2[(size_t)i]);
                norm(sm.data(), wj.data(), n, j.data());                           /* j */
                for (long long i = 0; i < n; ++i) rx[(size_t)(m * n + i)] = bf(bf(wid(x0, (size_t)(m * n + i)) + j[(size_t)i]) * s);
                if (with_y) norm(&rx[(size_t)(m * n)], wn.data(), n, &ry[(size_t)(m * n)]);
            }
            std::vector<uint16_t> gx((size_t)(M * n)), gy((size_t)(M * n));
            StDevScope::get_into(dx, gx);
            compare((std::string(what) + ", x").c_str(), rx, gx, 1e-2);
            if (with_y) { hipMemcpy(gy.data(), dy, gy.size() * 2, hipMemcpyDeviceToHost); compare((std::string(what) + ", y").c_str(), ry, gy, 1e-2); }
        }
    }
#endif
}

/* ---- gelu_mul and logit_softcap, by value (31c) ------------------------------------------------------
 * Against a host mirror in double: gelu_mul is gelu_tanh(gate) * up with libhalo's constants over a fused
 * [M, 2n] gate_up, bf16 in and out; logit_softcap is cap * tanh(x / cap) at bf16 (rel_l2 5e-3, one bf16
 * rounding) and at f32 (every element within 1e-5 relative: tanhf against std::tanh). n 262144 and 70001
 * take the multi-block softcap, an odd n the tail. */
static void check_gelu_softcap_numerics() {
    std::printf("== gelu_mul and logit_softcap, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto gelu = (Launch)dlsym(g_h, "r3dh_rad_gelu_mul");
    auto cap = (Launch)dlsym(g_h, "r3dh_rad_logit_softcap");
    if (!gelu || !cap) { fail("r3dh_rad_gelu_mul or r3dh_rad_logit_softcap is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x31C0u); auto rnd = [&]() { return rng.next_u16_sym(); };
    const long long M = 3;
    for (const long long n : { 8192LL, 2816LL, 131LL }) {
        std::vector<uint16_t> gu((size_t)(M * 2 * n));
        for (auto& v : gu) v = f32_to_bf16(rnd() * 16.0f);
        Dev dv;
        RadTensor t[2] = { dense(dv.put_vec(gu), RAD_BF16, M, 2 * n),
                           dense(dv.put(nullptr, (size_t)(M * n) * 2), RAD_BF16, M, n) };
        std::vector<RadParam> p = { pi("M", M), pi("n", n), ps("dtype", "bf16") };
        const int rc = launch_sync(gelu, t, 2, p);
        char what[96];
        std::snprintf(what, sizeof what, "gelu_mul, n %lld", n);
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        std::vector<double> ref((size_t)(M * n));
        for (long long m = 0; m < M; ++m)
            for (long long i = 0; i < n; ++i) {
                const double g = bf16_to_f32(gu[(size_t)(m * 2 * n + i)]), u = bf16_to_f32(gu[(size_t)(m * 2 * n + n + i)]);
                ref[(size_t)(m * n + i)] = 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g))) * u;
            }
        auto y = StDevScope::get_vec<uint16_t>(t[1].data, (size_t)(M * n));
        compare(what, ref, y, 5e-3);
    }
    for (const bool f32 : { false, true })
    for (const long long n : { 262144LL, 70001LL, 5LL }) {
        const double c = 30.0;
        std::vector<float> x((size_t)(M * n));
        for (auto& v : x) v = rnd() * 120.0f;
        std::vector<uint16_t> xb(x.size());
        for (size_t i = 0; i < x.size(); ++i) { xb[i] = f32_to_bf16(x[i]); if (!f32) x[i] = bf16_to_f32(xb[i]); }
        Dev dv;
        const uint32_t dt = f32 ? RAD_F32 : RAD_BF16;
        const size_t eb = f32 ? 4 : 2;
        RadTensor t[2] = { dense(f32 ? dv.put_vec(x) : dv.put_vec(xb), dt, M, n),
                           dense(dv.put(nullptr, x.size() * eb), dt, M, n) };
        std::vector<RadParam> p = { pi("M", M), pi("n", n), RadParam{ "cap", RAD_P_F64, 0, 0, nullptr, c },
                                    ps("dtype", f32 ? "f32" : "bf16") };
        const int rc = launch_sync(cap, t, 2, p);
        char what[96];
        std::snprintf(what, sizeof what, "logit_softcap %s, n %lld", f32 ? "f32" : "bf16", n);
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        std::vector<double> ref(x.size());
        for (size_t i = 0; i < x.size(); ++i) ref[i] = c * std::tanh((double)x[i] / c);
        if (f32) {
            auto y = StDevScope::get_vec<float>(t[1].data, x.size());
            long long bad = 0;
            for (size_t i = 0; i < y.size(); ++i) bad += !(std::fabs((double)y[i] - ref[i]) <= 1e-5 * std::fabs(ref[i]) + 1e-12);
            if (bad == 0) ok("%s: every element within 1e-5 relative", what);
            else fail("%s: %lld of %zu elements off by more than 1e-5 relative", what, bad, y.size());
        } else {
            auto y = StDevScope::get_vec<uint16_t>(t[1].data, x.size());
            compare(what, ref, y, 5e-3);
        }
    }
#endif
}

/* ---- rmsnorm_had_quant_i8g, by value -----------------------------------------------------------
 * The fused norm + rotated int8 quantiser against the three libr3d rows it replaces: add (residual
 * form only), rmsnorm, had_quant_act_i8g. Every output byte must agree: codes, scales, the
 * unrotated norm output and the residual left behind. */
static void check_rms_had_numerics() {
    std::printf("== rmsnorm_had_quant_i8g against add + rmsnorm + had_quant_act_i8g, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto ffn = (Launch)dlsym(g_h, "r3d_rad_rmsnorm_had_quant_i8g");
    auto afn = (Launch)dlsym(g_h, "r3d_rad_add");
    auto nfn = (Launch)dlsym(g_h, "r3d_rad_rmsnorm");
    auto qfn = (Launch)dlsym(g_h, "r3d_rad_had_quant_act_i8g");
    if (!ffn || !afn || !nfn || !qfn) { fail("a norm / int8 entry point is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x2A4Du); auto rnd = [&]() { return rng.next_u16_sym(); };
    auto pf = [](const char* k, double v) { return RadParam{ k, RAD_P_F64, 0, 0, nullptr, v }; };
    const double eps = 1e-6;

    /* 12288 runs past the prefetched groups (n > 8192); 2560 and 12288 take a bf16 gain. Both
     * groups: 128 (one block a wave) and IQ8R's 256 (two blocks a wave, one scale). */
    struct RN { long long n, grp; };
    for (const RN& rn : { RN{384, 128}, RN{2560, 128}, RN{5120, 128}, RN{12288, 128},
                          RN{512, 256}, RN{2560, 256}, RN{5120, 256}, RN{12288, 256} })
    for (int resid = 0; resid < 2; ++resid)
    for (double wadd : { 0.0, 1.0 }) {
        const long long n = rn.n, GW = rn.grp;
        const long long M = 5, G = n / GW;
        char what[128];
        const bool wbf = n == 2560 || n == 12288;
        const uint32_t wdt = wbf ? RAD_BF16 : RAD_F32;
        std::snprintf(what, sizeof(what), "n %lld, group %lld, %s, wadd %g, %s gain", n, GW,
                      resid ? "residual" : "no residual", wadd, wbf ? "bf16" : "f32");
        std::vector<uint16_t> x((size_t)(M * n)), r((size_t)(M * n));
        std::vector<float> w((size_t)n);
        for (size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(rnd() * ((i % 89) == 0 ? 30.0f : 2.0f));
        for (size_t i = 0; i < r.size(); ++i) r[i] = f32_to_bf16(rnd() * 4.0f);
        for (size_t i = 0; i < w.size(); ++i) w[i] = 0.5f + rnd();
        if (!resid) for (long long i = 0; i < GW; ++i) x[(size_t)(2 * n + GW + i)] = 0;   /* a zero group */
        Dev dv;
        void* dx = dv.put_vec(x);
        std::vector<uint16_t> wb(w.size());
        for (size_t i = 0; i < w.size(); ++i) wb[i] = f32_to_bf16(w[i]);
        void* dw = wbf ? dv.put_vec(wb) : dv.put_vec(w);
        void* dr0 = dv.put_vec(r);
        void* dr1 = dv.put_vec(r);
        void* dy0 = dv.put(nullptr, x.size() * 2);
        void* dy1 = dv.put(nullptr, x.size() * 2);
        void* dq0 = dv.put(nullptr, x.size());
        void* dq1 = dv.put(nullptr, x.size());
        void* ds0 = dv.put(nullptr, (size_t)(M * G) * 4);
        void* ds1 = dv.put(nullptr, (size_t)(M * G) * 4);
        int rc = 0;
        void* nin = dx;
        if (resid) {   /* the residual stream: r += x, rounded to bf16 by add's store */
            RadTensor t[3] = { dense(dr0, RAD_BF16, M, n), dense(dx, RAD_BF16, M, n),
                               dense(dr0, RAD_BF16, M, n) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), ps("dtype", "bf16") };
            rc = launch_nosync(afn, t, 3, p);
            nin = dr0;
        }
        if (rc == 0) {
            RadTensor t[3] = { dense(nin, RAD_BF16, M, n), vec(dw, wdt, n),
                               dense(dy0, RAD_BF16, M, n) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pf("eps", eps), ps("dtype", "bf16"),
                                        pf("wadd", wadd) };
            RadArgs a{ t, 3, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            rc = nfn(&a, nullptr);
        }
        if (rc == 0) {
            RadTensor t[3] = { dense(dy0, RAD_BF16, M, n), dense(dq0, RAD_I8, M, n),
                               dense(ds0, RAD_F32, M, G) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pi("group", GW), ps("dtype", "bf16") };
            rc = launch_nosync(qfn, t, 3, p);
        }
        if (rc == 0) {
            RadTensor none{};
            none.dtype = RAD_BF16;
            RadTensor t[6] = { dense(dx, RAD_BF16, M, n),
                               resid ? dense(dr1, RAD_BF16, M, n) : none, vec(dw, wdt, n),
                               dense(dq1, RAD_I8, M, n), dense(ds1, RAD_F32, M, G),
                               dense(dy1, RAD_BF16, M, n) };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pf("eps", eps), pi("group", GW),
                                        ps("dtype", "bf16"), pf("wadd", wadd) };
            RadArgs a{ t, 6, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            rc = ffn(&a, nullptr);
        }
        hipDeviceSynchronize();
        if (rc != 0) { fail("%s: a launch returned %d", what, rc); continue; }
        auto differ = [&](void* a0, void* a1, size_t bytes) {
            std::vector<uint8_t> h0(bytes), h1(bytes);
            hipMemcpy(h0.data(), a0, bytes, hipMemcpyDeviceToHost);
            hipMemcpy(h1.data(), a1, bytes, hipMemcpyDeviceToHost);
            long long d = 0;
            for (size_t i = 0; i < bytes; ++i) d += h0[i] != h1[i];
            return d;
        };
        const long long dq = differ(dq0, dq1, x.size()), dsc = differ(ds0, ds1, (size_t)(M * G) * 4);
        const long long dy = differ(dy0, dy1, x.size() * 2);
        const long long drs = resid ? differ(dr0, dr1, r.size() * 2) : 0;
        if (dq || dsc || dy || drs)
            fail("%s: bytes differ (codes %lld, scales %lld, norm out %lld, residual %lld)", what, dq,
                 dsc, dy, drs);
        else ok("%s: byte-identical", what);
    }

    {   /* a row the norm folds in one wave is refused, not run on another partition */
        Dev dv;
        const long long M = 1, n = 256;
        for (long long gg : { 128LL, 256LL }) {
            RadTensor none{};
            none.dtype = RAD_BF16;
            RadTensor t[6] = { dense(dv.put(nullptr, n * 2), RAD_BF16, M, n), none,
                               vec(dv.put(nullptr, n * 4), RAD_F32, n),
                               dense(dv.put(nullptr, n), RAD_I8, M, n),
                               dense(dv.put(nullptr, 8), RAD_F32, M, n / gg), none };
            std::vector<RadParam> p = { pi("M", M), pi("n", n), pf("eps", eps), pi("group", gg),
                                        ps("dtype", "bf16") };
            const int rc = launch_nosync(ffn, t, 6, p);
            if (rc != 0) ok("n 256 at group %lld is refused (rc %d)", gg, rc);
            else fail("n 256 at group %lld was accepted", gg);
        }
    }
#endif
}

/* ---- attn_decode_h128_gqa4_bf16kv, by value against libref's attn_paged -----------------------------
 * libhalo's windowed gqa 4 decode over the bf16 cache; the window is a launch argument. Window 0
 * (full attention) and window 2048 at context 4096 (the first 2048 keys must drop out), at q_len 1
 * and 8. libref's attn_paged is a HOST kernel, so it gets host copies of the same operand values. A
 * kernel that ignored the window would attend over all 4096 keys and miss the 2e-2 tolerance. */
static void check_attn_decode_h128_gqa4() {
    std::printf("== attn_decode_h128_gqa4_bf16kv (window 0 and 2048), by value against libref\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: attention is not run");
#else
    using namespace moenum;
    const RadKernelInfo* k = nullptr;
    for (int i = 0; i < rows() && !k; ++i) {
        const RadKernelInfo* r = row_at(i);
        if (r && r->name && !std::strcmp(r->name, "attn_decode_h128_gqa4_bf16kv")) k = r;
    }
    if (!k || !k->launch) { fail("attn_decode_h128_gqa4_bf16kv: the row or its launch is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    std::string path(g_plugin);
    const size_t slash = path.find_last_of('/');
    path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { skip("no reference library at %s (%s)", path.c_str(), dlerror()); return; }
    auto rc = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto ra = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    const RadKernelInfo* rk = nullptr;
    for (int i = 0; rc && ra && i < rc() && !rk; ++i) {
        const RadKernelInfo* r = ra(i);
        if (r && r->op && !std::strcmp(r->op, "attn_paged") && r->launch) rk = r;
    }
    if (!rk) { skip("the reference declares no attn_paged launch"); dlclose(h); return; }

    struct Case { long long window, q_len, ctx; };
    const Case cases[] = { { 0, 1, 4096 }, { 0, 8, 4096 }, { 2048, 1, 4096 }, { 2048, 8, 4096 } };
    const long long hd = 128, gqa = 4, nkv = 2, nh = nkv * gqa, bs = 16;
    for (const Case& c : cases) {
        const long long ql = c.q_len, ctx = c.ctx, nb = ctx / bs;
        StXorShift32 rnd(0x9E37u + (uint32_t)(c.window + ql * 7));
        auto draw = [&](float amp) { return amp * ((float)(rnd() & 0xffff) / 32768.0f - 1.0f); };
        std::vector<uint16_t> q((size_t)(ql * nh * hd)), kv((size_t)(nb * nkv * bs * 2 * hd));
        for (auto& v : q) v = f32_to_bf16(draw(1.5f));
        for (auto& v : kv) v = f32_to_bf16(draw(1.0f));
        std::vector<int32_t> bt((size_t)nb), su = { (int32_t)ctx };
        for (long long b = 0; b < nb; ++b) bt[(size_t)b] = (int32_t)((b * 37 + 5) % nb);
        std::vector<RadParam> p = { pi("q_len", ql), pi("head_dim", hd), pi("gqa", gqa),
                                    pi("block_size", bs), pi("causal", 1), pi("window", c.window),
                                    pi("n_head", nh), pi("max_seqs", 1), pi("max_ctx", nb * bs),
                                    ps("q_dtype", "bf16"), ps("kv_dtype", "bf16"),
                                    RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, 1.0 / std::sqrt((double)hd) } };
        char what[128];
        std::snprintf(what, sizeof(what), "attn_decode_h128_gqa4_bf16kv, window %lld, q_len %lld, context %lld",
                      c.window, ql, ctx);
        RadArgs pa{ nullptr, 0, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const long long bytes = k->scratch ? (long long)k->scratch(&pa) : 0;
        if (bytes <= 0) { fail("%s: the scratch hook gives %lld bytes", what, bytes); continue; }
        auto qt = [&](void* d) {
            RadTensor t{};
            t.data = d; t.dtype = RAD_BF16; t.rank = 3;
            t.shape[0] = ql; t.shape[1] = nh; t.shape[2] = hd;
            t.stride[0] = nh * hd; t.stride[1] = hd; t.stride[2] = 1;
            return t;
        };
        auto kt = [&](void* d) {
            RadTensor t{};
            t.data = d; t.dtype = RAD_BF16; t.rank = 4;
            t.shape[0] = nb; t.shape[1] = nkv; t.shape[2] = bs; t.shape[3] = 2 * hd;
            t.stride[0] = nkv * bs * 2 * hd; t.stride[1] = bs * 2 * hd; t.stride[2] = 2 * hd; t.stride[3] = 1;
            return t;
        };
        Dev dv;
        RadTensor td[8] = {};
        td[0] = qt(dv.put_vec(q));
        td[1] = kt(dv.put_vec(kv));
        td[2] = dense(dv.put_vec(bt), RAD_I32, 1, nb);
        td[3] = vec(dv.put(su.data(), 4), RAD_I32, 1);
        td[7] = qt(dv.put(nullptr, q.size() * 2));
        std::vector<uint16_t> hq = q, hkv = kv, hout(q.size(), 0);
        std::vector<int32_t> hbt = bt, hsu = su;
        RadTensor th[8] = {};
        th[0] = qt(hq.data());
        th[1] = kt(hkv.data());
        th[2] = dense(hbt.data(), RAD_I32, 1, nb);
        th[3] = vec(hsu.data(), RAD_I32, 1);
        th[7] = qt(hout.data());
        RadArgs a1{ td, 8, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        a1.scratch = dv.put(nullptr, (size_t)bytes);
        a1.scratch_bytes = bytes;
        const int ret = k->launch(&a1, nullptr);
        hipDeviceSynchronize();
        if (ret != 0) { fail("%s: the row returned %d", what, ret); continue; }
        RadArgs a2{ th, 8, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const int rret = rk->launch(&a2, nullptr);
        if (rret != 0) { fail("%s: the reference returned %d", what, rret); continue; }
        auto got = StDevScope::get_vec<uint16_t>(td[7].data, q.size());
        std::vector<double> ref;
        for (uint16_t v : hout) ref.push_back(bf16_to_f32(v));
        compare(what, ref, got, 5e-3);
    }
    dlclose(h);
#endif
}

/* ---- attn_paged decode over the int8 cache at head_dim 256, by value -----------------------------
 * The rows attn_decode_h256_gqa{6,8}_i8 against a host mirror of the reference (scores and sums in
 * double; a value is its int8 code times its f16 scale, K's then V's, as libref's kv_i8_scale reads
 * the row [K codes (hd), V codes (hd), f16 k scale, f16 v scale]). One sequence of `ctx` keys, the
 * query's last `q_len` positions (every key of the sequence when `causal` is 0), over a permuted block
 * table; ctx 100 and 2500 take one and several split-KV segments. The scratch hook is called the way
 * the builder calls it (params, no tensors) and must size the partials: decode_common refuses a launch
 * without them. */
static void check_attn_decode_h256_i8() {
    std::printf("== attn_paged decode and prefill over the int8 and bf16 caches, head_dim 256, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: attention is not run");
#else
    using namespace moenum;
    auto gqfn = (Launch)dlsym(g_h, "r3d_rad_gate_had_quant_i8g");
    if (!gqfn) { fail("r3d_rad_gate_had_quant_i8g is missing"); return; }
    struct Case8 { const char* row; long long gqa, q_len, causal; const char* ghq; bool bf; long long window = 0; long long hd = 256; long long bs = 16; };
    static const Case8 cases[] = {
        { "attn_decode_h256_gqa6_i8", 6, 1, 1, "attn_decode_ghq_h256_gqa6_i8" },
        { "attn_decode_h256_gqa6_i8", 6, 4, 1, "attn_decode_ghq_h256_gqa6_i8" },
        { "attn_decode_h256_gqa6_i8", 6, 10, 1, "attn_decode_ghq_h256_gqa6_i8" },
        { "attn_decode_h256_gqa8_i8", 8, 1, 1, "attn_decode_ghq_h256_gqa8_i8" },
        { "attn_decode_h256_gqa8_i8", 8, 4, 1, "attn_decode_ghq_h256_gqa8_i8" },
        { "attn_decode_h256_gqa8_i8", 8, 8, 1, "attn_decode_ghq_h256_gqa8_i8" },
        { "attn_decode_h256_gqa8_i8", 8, 4, 0, nullptr },
        { "attn_decode_h256_gqa8_i8", 8, 8, 0, nullptr },
        { "attn_prefill_h256_gqa6_i8", 6, 33, 1, nullptr },
        { "attn_prefill_h256_gqa6_i8", 6, 70, 1, nullptr },
        { "attn_prefill_h256_gqa8_i8", 8, 20, 1, nullptr },
        { "attn_prefill_h256_gqa8_i8", 8, 60, 1, nullptr },
        { "attn_decode_h256_gqa6_bf16kv", 6, 1, 1, nullptr, true },
        { "attn_decode_h256_gqa6_bf16kv", 6, 4, 1, nullptr, true },
        { "attn_decode_h256_gqa6_bf16kv", 6, 10, 1, nullptr, true },
        { "attn_prefill_h256_gqa6_bf16kv", 6, 33, 1, nullptr, true },
        { "attn_prefill_h256_gqa6_bf16kv", 6, 70, 1, nullptr, true },
        { "attn_decode_h256_gqa8_bf16kv", 8, 1, 1, nullptr, true },
        { "attn_decode_h256_gqa8_bf16kv", 8, 4, 1, nullptr, true },
        { "attn_decode_h256_gqa8_bf16kv", 8, 8, 1, nullptr, true },
        { "attn_decode_h256_gqa8_bf16kv", 8, 4, 0, nullptr, true },
        { "attn_decode_h256_gqa8_bf16kv", 8, 8, 0, nullptr, true },
        { "attn_prefill_h256_gqa8_bf16kv", 8, 20, 1, nullptr, true },
        { "attn_prefill_h256_gqa8_bf16kv", 8, 60, 1, nullptr, true },
        /* Qwen3.8 Flash Next's gqa 12 over a 4-token page, int8 and bf16 caches, plain and gated. */
        { "attn_decode_h256_gqa12_i8", 12, 1, 1, "attn_decode_ghq_h256_gqa12_i8", false, 0, 256, 4 },
        { "attn_decode_h256_gqa12_i8", 12, 5, 1, "attn_decode_ghq_h256_gqa12_i8", false, 0, 256, 4 },
        { "attn_decode_h256_gqa12_i8", 12, 5, 0, nullptr, false, 0, 256, 4 },
        { "attn_prefill_h256_gqa12_i8", 12, 20, 1, nullptr, false, 0, 256, 4 },
        { "attn_prefill_h256_gqa12_i8", 12, 60, 1, nullptr, false, 0, 256, 4 },
        { "attn_decode_h256_gqa12_bf16kv", 12, 1, 1, "attn_decode_ghq_h256_gqa12_bf16kv", true, 0, 256, 4 },
        { "attn_decode_h256_gqa12_bf16kv", 12, 5, 1, "attn_decode_ghq_h256_gqa12_bf16kv", true, 0, 256, 4 },
        { "attn_decode_h256_gqa12_bf16kv", 12, 5, 0, nullptr, true, 0, 256, 4 },
        { "attn_prefill_h256_gqa12_bf16kv", 12, 20, 1, nullptr, true, 0, 256, 4 },
        { "attn_prefill_h256_gqa12_bf16kv", 12, 60, 1, nullptr, true, 0, 256, 4 },
        /* Qwen4-35B-A3B's gqa 8 over a 4-token page, the same set at q_len <= 8. */
        { "attn_decode_h256_gqa8_bs4_i8", 8, 1, 1, "attn_decode_ghq_h256_gqa8_bs4_i8", false, 0, 256, 4 },
        { "attn_decode_h256_gqa8_bs4_i8", 8, 8, 1, "attn_decode_ghq_h256_gqa8_bs4_i8", false, 0, 256, 4 },
        { "attn_decode_h256_gqa8_bs4_i8", 8, 8, 0, nullptr, false, 0, 256, 4 },
        { "attn_prefill_h256_gqa8_bs4_i8", 8, 20, 1, nullptr, false, 0, 256, 4 },
        { "attn_prefill_h256_gqa8_bs4_i8", 8, 60, 1, nullptr, false, 0, 256, 4 },
        { "attn_decode_h256_gqa8_bs4_bf16kv", 8, 1, 1, "attn_decode_ghq_h256_gqa8_bs4_bf16kv", true, 0, 256, 4 },
        { "attn_decode_h256_gqa8_bs4_bf16kv", 8, 8, 1, "attn_decode_ghq_h256_gqa8_bs4_bf16kv", true, 0, 256, 4 },
        { "attn_decode_h256_gqa8_bs4_bf16kv", 8, 8, 0, nullptr, true, 0, 256, 4 },
        { "attn_prefill_h256_gqa8_bs4_bf16kv", 8, 20, 1, nullptr, true, 0, 256, 4 },
        { "attn_prefill_h256_gqa8_bs4_bf16kv", 8, 60, 1, nullptr, true, 0, 256, 4 },
        /* Gemma 4's sliding layers: head_dim 256, gqa 2, window 1024 (context 2500 reaches past it, 100 does not), the bf16 and int8 caches, plain and q-pitched rows. */
        { "attn_decode_h256_gqa2_bf16kv", 2, 1, 1, nullptr, true, 1024 },
        { "attn_decode_h256_gqa2_bf16kv", 2, 16, 1, nullptr, true, 1024 },
        { "attn_decode_h256_gqa2_bf16kv", 2, 32, 1, nullptr, true, 1024 },
        { "attn_decode_h256_gqa2_bf16kv", 2, 4, 1, nullptr, true, 0 },
        { "attn_decode_h256_gqa2_i8", 2, 1, 1, nullptr, false, 1024 },
        { "attn_decode_h256_gqa2_i8", 2, 32, 1, nullptr, false, 1024 },
        /* The DFlash2 drafter's int8 cache: head_dim 128, gqa 4, window 0 and 1024 (libhalo's attn_numeric_case "i8" 0/256 and 8/1024/2048), causal and not (the oracle windows causal rows only). */
        { "attn_decode_h128_gqa4_i8", 4, 1, 1, nullptr, false, 0, 128 },
        { "attn_decode_h128_gqa4_i8", 4, 8, 1, nullptr, false, 1024, 128 },
        { "attn_decode_h128_gqa4_i8", 4, 5, 0, nullptr, false, 0, 128 },
        { "attn_decode_h128_gqa4_i8", 4, 8, 0, nullptr, false, 0, 128 },
        { "attn_decode_h128_gqa8w_i8", 8, 1, 1, nullptr, false, 1, 128 },
        { "attn_decode_h128_gqa8w_i8", 8, 4, 1, nullptr, false, 2048, 128 },
        { "attn_decode_h128_gqa8w_i8", 8, 8, 1, nullptr, false, 31, 128 },
        { "attn_qrow_decode_h256_gqa2_bf16kv", 2, 1, 1, nullptr, true, 1024 },
        { "attn_qrow_decode_h256_gqa2_bf16kv", 2, 16, 1, nullptr, true, 1024 },
        { "attn_qrow_decode_h256_gqa2_i8", 2, 1, 1, nullptr, false, 1024 },
        { "attn_qrow_decode_h256_gqa2_i8", 2, 32, 1, nullptr, false, 1024 },
        /* libhalo's windowed kernels: Gemma 4's full layers (head_dim 512, gqa 8, no window, q_len 1..9: the scalar kernel) and its sliding layers above the decode band (head_dim 256, gqa 2, window 1024, q_len 40: the wave-matrix kernel). */
        { "attn_window_h512_gqa8_bf16kv", 8, 1, 1, nullptr, true, 0, 512 },
        { "attn_window_h512_gqa8_bf16kv", 8, 5, 1, nullptr, true, 0, 512 },
        { "attn_window_h512_gqa8_bf16kv", 8, 8, 0, nullptr, true, 0, 512 },
        { "attn_window_h512_gqa8_i8kv", 8, 1, 1, nullptr, false, 0, 512 },
        { "attn_window_h512_gqa8_i8kv", 8, 9, 1, nullptr, false, 0, 512 },
        { "attn_qrow_h512_gqa8_i8kv", 8, 5, 1, nullptr, false, 0, 512 },
        { "attn_window_h256_gqa2_bf16kv", 2, 40, 1, nullptr, true, 1024, 256 },
        { "attn_qrow_h256_gqa2_bf16kv", 2, 1, 1, nullptr, true, 1024, 256 },
        { "attn_qrow_h256_gqa2_bf16kv", 2, 40, 1, nullptr, true, 1024, 256 },
        { "attn_qrow_h256_gqa2_i8kv", 2, 1, 1, nullptr, false, 1024, 256 },
        { "attn_qrow_h256_gqa2_i8kv", 2, 40, 1, nullptr, false, 1024, 256 },
        { "attn_qrow_h256_gqa2_i8kv", 2, 40, 1, nullptr, false, 0, 256 },
    };
    /* Byte differences of two device buffers, with the first mismatching byte. */
    auto gq_diff = [&](void* a0, void* a1, size_t bytes, long long* first) {
        std::vector<uint8_t> h0(bytes), h1(bytes);
        hipMemcpy(h0.data(), a0, bytes, hipMemcpyDeviceToHost);
        hipMemcpy(h1.data(), a1, bytes, hipMemcpyDeviceToHost);
        long long d = 0;
        *first = -1;
        for (size_t i = 0; i < bytes; ++i)
            if (h0[i] != h1[i]) { if (*first < 0) *first = (long long)i; ++d; }
        return d;
    };
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    for (const Case8& cs : cases) {
        const RadKernelInfo* k = nullptr;
        for (int i = 0; i < rows(); ++i)
            if (row_at(i) && !std::strcmp(row_at(i)->name, cs.row)) k = row_at(i);
        if (!k || !k->launch) { fail("%s is missing", cs.row); continue; }
        const RadKernelInfo* kg = nullptr;
        if (cs.ghq) {
            for (int i = 0; i < rows() && !kg; ++i)
                if (row_at(i) && !std::strcmp(row_at(i)->name, cs.ghq)) kg = row_at(i);
            if (!kg || !kg->launch) { fail("%s is missing", cs.ghq); continue; }
        }
        bool gq_ok = true;
        char gq_msg[256] = {};
        const long long hd = cs.hd, nkv = 2, nh = nkv * cs.gqa, bs = cs.bs, ql = cs.q_len,
                         row = cs.bf ? 2 * hd : 2 * hd + 4;
        const float scale = 1.0f / std::sqrt((float)hd);
        for (const long long ctx : { 100LL, 2500LL }) {
            if (ql > ctx) continue;   /* a prefill case never has fewer keys than queries */
            const long long nb = (ctx + bs - 1) / bs;
            StXorShift32 rnd(0x51A7u + (uint32_t)(cs.gqa * 131 + ql * 7 + ctx));
            auto draw = [&](float amp) { return amp * ((float)(rnd() & 0xffff) / 32768.0f - 1.0f); };
            std::vector<uint16_t> q((size_t)(ql * nh * hd));
            for (auto& v : q) v = f32_to_bf16(draw(1.5f));
            std::vector<int8_t> kv((size_t)(nb * nkv * bs * row) * (cs.bf ? 2 : 1));
            for (auto& v : kv) v = (int8_t)((int)(rnd() % 255u) - 127);
            for (long long s = 0; s < nb * nkv * bs; ++s) {     /* the two f16 scales of each row */
                const uint16_t ks = f32_to_f16(0.002f + 0.006f * (float)(rnd() & 0xff) / 255.0f);
                const uint16_t vs = f32_to_f16(0.004f + 0.012f * (float)(rnd() & 0xff) / 255.0f);
                std::memcpy(kv.data() + (size_t)(s * row + 2 * hd), &ks, 2);
                std::memcpy(kv.data() + (size_t)(s * row + 2 * hd + 2), &vs, 2);
            }
            if (cs.bf)   /* bf16 K and V values in place of the codes */
                for (size_t i = 0; i < kv.size() / 2; ++i) {
                    const uint16_t b = f32_to_bf16(draw(1.0f));
                    std::memcpy(kv.data() + 2 * i, &b, 2);
                }
            std::vector<int32_t> bt((size_t)nb), su = { (int32_t)ctx };
            for (long long b = 0; b < nb; ++b) bt[(size_t)b] = (int32_t)((b * 37 + 5) % nb);  /* a permutation */
            std::vector<RadParam> p = { pi("q_len", ql), pi("head_dim", hd), pi("gqa", cs.gqa),
                                        pi("block_size", bs), pi("causal", cs.causal), pi("window", cs.window),
                                        pi("n_head", nh), pi("max_seqs", 1), pi("max_ctx", nb * bs),
                                        ps("q_dtype", "bf16"), ps("kv_dtype", cs.bf ? "bf16" : "i8"),
                                        RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, (double)scale } };
            char what[128];
            std::snprintf(what, sizeof(what), "%s, q_len %lld, %s, context %lld", cs.row, ql,
                          cs.causal ? "causal" : "not causal", ctx);
            RadArgs pa{ nullptr, 0, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            const long long bytes = k->scratch ? (long long)k->scratch(&pa) : 0;
            /* A short context never splits, so a prefill row's hook rightly answers 0 there: run
             * unsplit, as the launch does without scratch. The decode rows always size partials. */
            if (bytes < 0 || (bytes == 0 && std::strncmp(cs.row, "attn_prefill_", 13))) {
                fail("%s: the scratch hook gives %lld bytes from the params alone", what, bytes);
                continue;
            }

            std::vector<double> kvbuf((size_t)hd);
            auto code_scale = [&](long long j, long long kh, int half, const double** codes) {
                const size_t slot = (size_t)(((bt[(size_t)(j / bs)] * nkv + kh) * bs + j % bs) * row);
                *codes = kvbuf.data();
                if (cs.bf) {   /* a bf16 cache: the value itself, scale 1 */
                    for (long long e = 0; e < hd; ++e) {
                        uint16_t b; std::memcpy(&b, kv.data() + 2 * (slot + (size_t)(half * hd + e)), 2);
                        kvbuf[(size_t)e] = (double)bf16_to_f32(b);
                    }
                    return 1.0;
                }
                const int8_t* sl = kv.data() + slot;
                uint16_t h; std::memcpy(&h, sl + 2 * hd + 2 * half, 2);
                for (long long e = 0; e < hd; ++e) kvbuf[(size_t)e] = (double)sl[half * hd + e];
                return (double)f16_to_f32(h);
            };
            std::vector<double> ref((size_t)(ql * nh * hd));
            for (long long r = 0; r < ql; ++r)
                for (long long h = 0; h < nh; ++h) {
                    const long long kh = h / cs.gqa;
                    const long long last = cs.causal ? ctx - ql + r : ctx - 1;   /* the last key it sees */
                    const long long lo = cs.window > 0 && cs.causal ? std::max(0LL, last - cs.window + 1) : 0;   /* a key j is visible when last - j < window */
                    std::vector<double> sc((size_t)(last + 1));
                    double mx = -1e300;
                    for (long long j = lo; j <= last; ++j) {
                        const double* c; const double ks = code_scale(j, kh, 0, &c);
                        double d = 0;
                        for (long long e = 0; e < hd; ++e)
                            d += (double)bf16_to_f32(q[(size_t)((r * nh + h) * hd + e)]) * ((double)c[e] * ks);
                        sc[(size_t)j] = d * (double)scale;
                        mx = std::max(mx, sc[(size_t)j]);
                    }
                    double sum = 0;
                    std::vector<double> acc((size_t)hd, 0.0);
                    for (long long j = lo; j <= last; ++j) {
                        const double* c; const double vs = code_scale(j, kh, 1, &c);
                        const double w = std::exp(sc[(size_t)j] - mx);
                        sum += w;
                        for (long long e = 0; e < hd; ++e) acc[(size_t)e] += w * ((double)c[e] * vs);
                    }
                    for (long long e = 0; e < hd; ++e) ref[(size_t)((r * nh + h) * hd + e)] = acc[(size_t)e] / sum;
                }

            Dev dv;
            RadTensor t[8] = {};
            t[0].data = dv.put_vec(q); t[0].dtype = RAD_BF16; t[0].rank = 3;
            t[0].shape[0] = ql; t[0].shape[1] = nh; t[0].shape[2] = hd;
            t[0].stride[0] = nh * hd; t[0].stride[1] = hd; t[0].stride[2] = 1;
            t[7] = t[0]; t[7].data = dv.put(nullptr, q.size() * 2);
            t[1].data = dv.put_vec(kv); t[1].dtype = cs.bf ? RAD_BF16 : RAD_I8; t[1].rank = 4;
            t[1].shape[0] = nb; t[1].shape[1] = nkv; t[1].shape[2] = bs; t[1].shape[3] = row;
            t[1].stride[0] = nkv * bs * row; t[1].stride[1] = bs * row; t[1].stride[2] = row;
            t[1].stride[3] = 1;
            t[2] = dense(dv.put_vec(bt), RAD_I32, 1, nb);
            t[3] = vec(dv.put(su.data(), 4), RAD_I32, 1);
            RadArgs a{ t, 8, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            a.scratch = bytes > 0 ? dv.put(nullptr, (size_t)bytes) : nullptr;
            a.scratch_bytes = bytes;
            const int rc = k->launch(&a, nullptr);
            hipDeviceSynchronize();
            if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
            auto got = StDevScope::get_vec<uint16_t>(t[7].data, q.size());
            compare(what, ref, got, 5e-3);
            if (kg) {
                /* The fused row on the same inputs plus a gate; then gate_had_quant_i8g over the
                 * plain row's out. Every output byte must agree. */
                const long long grows = ql * nh, ng = hd / 128;
                std::vector<uint16_t> gate((size_t)(grows * hd));
                for (auto& v : gate) v = f32_to_bf16(draw(4.0f));
                void* dgate = dv.put_vec(gate);
                void* dq8 = dv.put(nullptr, (size_t)(grows * hd));
                void* dsc = dv.put(nullptr, (size_t)(grows * ng) * 4);
                void* gout = dv.put(nullptr, q.size() * 2);
                void* cq8 = dv.put(nullptr, (size_t)(grows * hd));
                void* csc = dv.put(nullptr, (size_t)(grows * ng) * 4);
                void* cout = dv.put(nullptr, q.size() * 2);
                RadTensor gt[11] = {};
                for (int o = 0; o < 8; ++o) gt[o] = t[o];
                gt[7].data = gout;
                gt[8] = dense(dgate, RAD_BF16, grows, hd);
                gt[9] = dense(dq8, RAD_I8, grows, hd);
                gt[10] = dense(dsc, RAD_F32, grows, ng);
                std::vector<RadParam> gp = p;
                gp.push_back(pi("group", 128));
                gp.push_back(ps("act", "sigmoid"));
                RadArgs ga{ gt, 11, gp.data(), (int)gp.size(), nullptr, 0, nullptr, 0, 1 };
                ga.scratch = dv.put(nullptr, (size_t)bytes);   /* the plain row's bytes */
                ga.scratch_bytes = bytes;
                int rc2 = kg->launch(&ga, nullptr);
                hipDeviceSynchronize();
                int rc3 = -1;
                if (rc2 == 0) {
                    RadTensor ct[5] = { gt[8], dense(t[7].data, RAD_BF16, grows, hd),
                                        dense(cq8, RAD_I8, grows, hd),
                                        dense(csc, RAD_F32, grows, ng),
                                        dense(cout, RAD_BF16, grows, hd) };
                    std::vector<RadParam> cp = { pi("M", grows), pi("n", hd), pi("group", 128),
                                                 ps("dtype", "bf16"), ps("act", "sigmoid") };
                    rc3 = launch_sync(gqfn, ct, 5, cp);
                }
                if (rc2 != 0 || rc3 != 0) {
                    if (gq_ok) {
                        gq_ok = false;
                        std::snprintf(gq_msg, sizeof(gq_msg),
                                      "%s, q_len %lld, context %lld: the %s launch returned %d",
                                      cs.ghq, ql, ctx, rc2 ? "fused" : "chain",
                                      rc2 ? rc2 : rc3);
                    }
                } else {
                    long long f0 = -1, f1 = -1, f2 = -1;
                    const long long d0 = gq_diff(gout, cout, (size_t)(grows * hd) * 2, &f0);
                    const long long d1 = gq_diff(dq8, cq8, (size_t)(grows * hd), &f1);
                    const long long d2 = gq_diff(dsc, csc, (size_t)(grows * ng) * 4, &f2);
                    if ((d0 || d1 || d2) && gq_ok) {
                        gq_ok = false;
                        std::snprintf(gq_msg, sizeof(gq_msg),
                                      "%s, q_len %lld, context %lld: bytes differ (out %lld from "
                                      "%lld, q8 %lld from %lld, scale %lld from %lld)",
                                      cs.ghq, ql, ctx, d0, f0, d1, f1, d2, f2);
                    }
                }
            }
        }
        if (kg) {
            if (gq_ok) ok("%s, q_len %lld: out/q8/scale byte-identical", cs.ghq, ql);
            else fail("%s", gq_msg);
        }
    }
#endif
}

/* ---- the rotated int4 / int6 caches (kv-cache-dtype i4r, i6r; abi/rad_kv_i4r.h) -------------
 * (a) kv_store_i4r / _i6r against the host codec: every byte of every written row equal to
 * rad_kvr_put's on the same bf16 inputs (the sign table, the transform's order, the scale search,
 * the nibble and high-pair packing), every other byte untouched; head_dim 64, 128, 256, a pad slot
 * and one past the cache. (b) attn_decode / attn_prefill h256 gqa4/6/8/12 bs4 over a cache the codec
 * wrote, against a host mirror in double that reads K and V back through rad_kvr_get (the model's
 * basis): the query's rotation and the output's un-rotation are the kernels' own. Contexts 100 and
 * 2500 (one and several split-KV segments). K carries a few large channels, the case the rotation
 * is for. Honours RADIANCE_KV_I4R_ROTATE as the codec does; the attention rows serve only the
 * default (both rotated) and are skipped otherwise. */
#ifdef RAD_HAVE_HIP
/* The streamed forms of the rotated stores (kv_store_streamed_*, the host KV tier): the same launch
 * with the cache operand at `at` swapped for a two-slot ring, then the residency map and the host
 * mirror [nb, row pitch]. Block 0 is resident in slot 1, block 2 in slot 0, block 1 nowhere, any
 * further block in slot 5 (past the ring: stores nothing). The mirror must hold `want` (the plain
 * cache's bytes, `fill` where nothing was stored) and each ring slot its block's bytes or `fill`. */
static void check_kvr_streamed(moenum::Launch fn, const RadTensor* t, int at, const RadParam* p, int np,
                               const std::vector<uint8_t>& want, long long nb, long long kvh,
                               long long bs, long long rowb, uint32_t cdt, uint8_t fill,
                               const char* what) {
    using namespace moenum;
    const long long brow = kvh * bs * rowb, slots = 2;
    std::vector<int32_t> res((size_t)nb);
    for (long long b = 0; b < nb; ++b) res[(size_t)b] = b == 0 ? 1 : b == 1 ? -1 : b == 2 ? 0 : 5;
    Dev dv;
    std::vector<RadTensor> tt(t, t + at);
    const std::vector<uint8_t> rinit((size_t)(slots * brow), fill), hinit((size_t)(nb * brow), fill);
    RadTensor ring{};
    ring.data = dv.put(rinit.data(), rinit.size()); ring.dtype = cdt; ring.rank = 4;
    ring.shape[0] = slots; ring.shape[1] = kvh; ring.shape[2] = bs; ring.shape[3] = rowb;
    ring.stride[0] = brow; ring.stride[1] = bs * rowb; ring.stride[2] = rowb; ring.stride[3] = 1;
    tt.push_back(ring);
    tt.push_back(vec(dv.put(res.data(), res.size() * 4), RAD_I32, nb));
    tt.push_back(dense(dv.put(hinit.data(), hinit.size()), RAD_U8, nb, brow));
    const int rc = launch_nosync(fn, tt.data(), (int)tt.size(), p, np);
    hipDeviceSynchronize();
    if (rc) { fail("%s, streamed: the launch returned %d", what, rc); return; }
    std::vector<uint8_t> mir(hinit.size()), rg(rinit.size());
    hipMemcpy(mir.data(), tt[at + 2].data, mir.size(), hipMemcpyDeviceToHost);
    hipMemcpy(rg.data(), tt[at].data, rg.size(), hipMemcpyDeviceToHost);
    long long bm = 0, br = 0;
    for (size_t i = 0; i < mir.size(); ++i) bm += mir[i] != want[i];
    for (long long r = 0; r < slots; ++r) {
        long long b = -1;
        for (long long j = 0; j < nb; ++j) if (res[(size_t)j] == r) b = j;
        for (long long i = 0; i < brow; ++i)
            br += rg[(size_t)(r * brow + i)] != (b < 0 ? fill : want[(size_t)(b * brow + i)]);
    }
    if (bm || br) fail("%s, streamed: %lld mirror and %lld ring bytes differ", what, bm, br);
    else ok("%s, streamed: the mirror and the resident ring slots hold the plain store's bytes", what);
}
#endif

static void check_kv_i4r() {
    std::printf("== kv_store and attention over the rotated i4r / i6r caches, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the rotated caches are not run");
#else
    using namespace moenum;
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    auto store = (Launch)dlsym(g_h, "r3d_rad_kv_store_i4r");
    if (!store) { fail("r3d_rad_kv_store_i4r is missing"); return; }
    auto store_st = (Launch)dlsym(g_h, "r3d_rad_kv_store_streamed_i4r");
    if (!store_st) { fail("r3d_rad_kv_store_streamed_i4r is missing"); return; }
    const int rot = rad_kv_i4r_rot_mask();
    for (int bits : { 4, 6 })
    for (const long long hd : { 64LL, 128LL, 256LL }) {
        const char* dts = bits == 6 ? "i6r" : "i4r";
        const uint32_t cdt = bits == 6 ? RAD_I6R : RAD_I4R;
        const long long kvh = 2, bs = 4, nb = 4, rowb = rad_kvr_row_bytes(hd, bits), lane = kvh * hd;
        const std::vector<int32_t> slots = { 0, 7, 13, -1, (int32_t)(nb * bs), 9 };
        const long long T = (long long)slots.size();
        StXorShift32 rnd(0x2545f491u + (uint32_t)hd + 977u * (uint32_t)bits);
        auto draw = [&](float amp) { return amp * ((float)(rnd() & 0xffff) / 32768.0f - 1.0f); };
        std::vector<uint16_t> hk((size_t)(T * lane)), hv((size_t)(T * lane));
        for (long long i = 0; i < T * lane; ++i) {
            const long long d = i % hd;
            const float big = (d == 5 || d == hd / 2 + 5 || d == hd - 3) ? 20.0f : 1.0f;
            hk[(size_t)i] = f32_to_bf16(draw(2.0f) * big);
            hv[(size_t)i] = f32_to_bf16(draw(2000.0f));
        }
        const size_t cbytes = (size_t)(nb * kvh * bs * rowb);
        Dev dv;
        RadTensor t[4] = {};
        t[0] = dense(dv.put_vec(hk), RAD_BF16, T, lane);
        t[1] = dense(dv.put_vec(hv), RAD_BF16, T, lane);
        t[2] = vec(dv.put(slots.data(), slots.size() * 4), RAD_I32, T);
        const std::vector<uint8_t> init(cbytes, 0x7f);
        t[3].data = dv.put(init.data(), cbytes); t[3].dtype = cdt; t[3].rank = 4;
        t[3].shape[0] = nb; t[3].shape[1] = kvh; t[3].shape[2] = bs; t[3].shape[3] = rowb;
        t[3].stride[0] = kvh * bs * rowb; t[3].stride[1] = bs * rowb; t[3].stride[2] = rowb;
        t[3].stride[3] = 1;
        /* i6r takes the chained form (no engine record here, so its wait and completion are
         * no-ops), i4r the plain one: both kernels of the row are held to the codec. */
        const RadParam p[] = { pi("M", T), pi("head_dim", hd), pi("n_head_kv", kvh),
                               pi("block_size", bs), ps("kv_dtype", dts), pi("chain", bits == 6) };
        const int rc = launch_nosync(store, t, 4, p, 6);
        hipDeviceSynchronize();
        char what[96];
        std::snprintf(what, sizeof(what), "kv_store_%s head_dim %lld (%s)", dts, hd, rad_kv_i4r_rot_name(rot));
        if (rc) { fail("%s: the launch returned %d", what, rc); continue; }
        std::vector<uint8_t> got(cbytes), want(cbytes, 0x7f);
        hipMemcpy(got.data(), t[3].data, cbytes, hipMemcpyDeviceToHost);
        for (long long tk = 0; tk < T; ++tk) {
            const int32_t sl = slots[(size_t)tk];
            if (sl < 0 || sl / bs >= nb) continue;
            for (long long h = 0; h < kvh; ++h) {
                uint8_t row[RAD_KV_I4R_MAX_HD * 3 / 2 + 4];
                float x[RAD_KV_I4R_MAX_HD];
                for (long long d = 0; d < hd; ++d) x[d] = bf16_to_f32(hk[(size_t)(tk * lane + h * hd + d)]);
                rad_kvr_put(row, (int)hd, bits, 0, x);
                for (long long d = 0; d < hd; ++d) x[d] = bf16_to_f32(hv[(size_t)(tk * lane + h * hd + d)]);
                rad_kvr_put(row, (int)hd, bits, 1, x);
                std::memcpy(&want[(size_t)((((sl / bs) * kvh + h) * bs + sl % bs) * rowb)], row, (size_t)rowb);
            }
        }
        long long bad = 0, first = -1;
        for (size_t i = 0; i < cbytes; ++i)
            if (got[i] != want[i]) { if (first < 0) first = (long long)i; ++bad; }
        if (bad) fail("%s: %lld bytes differ, first at %lld (row offset %lld of %lld)", what, bad, first,
                      first % rowb, rowb);
        else ok("%s: the host codec's bytes", what);
        check_kvr_streamed(store_st, t, 3, p, 6, want, nb, kvh, bs, rowb, cdt, 0x7f, what);
    }

    /* (c) qk_norm_rope_gate_kv_store_i4r / _i6r: q, k and the gate byte for byte against
     * libgeneric's qk_norm_rope_gate (the prologue gfx11 runs for the other caches) on the same
     * inputs, and the cache against the host codec over that k and v. Slots include a negative one
     * and one past the cache; the cache starts as 0xA5 so an unwritten byte is checked too. */
    {
        std::string gpath = g_plugin;
        const size_t sl_ = gpath.rfind('/');
        gpath = (sl_ == std::string::npos ? std::string() : gpath.substr(0, sl_ + 1)) + "libgeneric.so";
        void* gh = dlopen(gpath.c_str(), RTLD_NOW | RTLD_LOCAL);
        auto pro = gh ? (Launch)dlsym(gh, "gen_rad_qk_norm_rope_gate") : nullptr;
        auto fused = (Launch)dlsym(g_h, "r3d_rad_qk_norm_rope_gate_kv_store_i4r");
        auto fused_st = (Launch)dlsym(g_h, "r3d_rad_qk_norm_rope_gate_kv_store_streamed_i4r");
        if (!pro || !fused || !fused_st) {
            fail("qk_norm_rope_gate_kv_store_i4r: %s", !fused ? "the entry point is missing"
                                                         : "libgeneric's qk_norm_rope_gate is not beside it");
        } else {
            const long long nkv = 2, bs = 4, nb = 3, M = 8, rows_tab = 128;
            const int32_t slots[8] = { 0, 9, -1, 11, 5, 100, 2, 7 };
            StXorShift32 rnd(0x7A11u);
            auto draw = [&](float amp) { return amp * ((float)(rnd() & 0xffff) / 32768.0f - 1.0f); };
            for (int bits : { 4, 6 })
            for (const long long hd : { 64LL, 128LL, 256LL })
            for (const long long nq : { 0LL, 8LL }) {
                const char* dts = bits == 6 ? "i6r" : "i4r";
                const long long rt = hd / 4, hlf = rt / 2, qgw = nq * 2 * hd, kw = nkv * hd;
                const long long rowb = rad_kvr_row_bytes(hd, bits);
                const size_t nbytes = (size_t)(nb * nkv * bs * rowb);
                char what[112];
                std::snprintf(what, sizeof(what), "qk_norm_rope_gate_kv_store_%s head_dim %lld, n_head %lld", dts, hd, nq);
                std::vector<uint16_t> qg((size_t)(M * qgw)), k((size_t)(M * kw)), v((size_t)(M * kw));
                for (auto& x : qg) x = f32_to_bf16(draw(6.0f));
                for (auto& x : k)  x = f32_to_bf16(draw(6.0f));
                for (auto& x : v)  x = f32_to_bf16(draw(4.0f));
                std::vector<float> wq((size_t)hd), wk((size_t)hd), tab((size_t)(rows_tab * rt));
                for (auto& x : wq) x = draw(1.0f);
                for (auto& x : wk) x = draw(1.0f);
                for (long long r = 0; r < rows_tab; ++r)
                    for (long long i = 0; i < hlf; ++i) {
                        const float ang = (float)(r + 1) * (0.37f / (float)(i + 1));
                        tab[(size_t)(r * rt + i)] = cosf(ang);
                        tab[(size_t)(r * rt + hlf + i)] = sinf(ang);
                    }
                std::vector<int32_t> pos((size_t)M);
                for (long long m = 0; m < M; ++m) pos[(size_t)m] = (int32_t)((m * 37 + 5) % rows_tab);
                std::vector<uint16_t> oq[2], ok_[2], og[2];
                std::vector<uint8_t> cache;
                int rcs[2] = { -1, -1 };
                /* the streamed form runs over the fused launch's inputs, once its want is known */
                for (int one = 0; one < 2; ++one) {
                    Dev dv;
                    RadTensor t[12] = {};
                    if (nq) {
                        t[0] = dense(dv.put_vec(qg), RAD_BF16, M, qgw);
                        t[4] = vec(dv.put_vec(wq), RAD_F32, hd);
                        t[6] = dense(dv.put(nullptr, (size_t)(M * nq * hd) * 2), RAD_BF16, M, nq * hd);
                        t[8] = dense(dv.put(nullptr, (size_t)(M * nq * hd) * 2), RAD_BF16, M, nq * hd);
                    }
                    t[1] = dense(dv.put_vec(k), RAD_BF16, M, kw);
                    t[2] = dense(dv.put_vec(tab), RAD_F32, rows_tab, rt);
                    t[3] = vec(dv.put_vec(pos), RAD_I32, M);
                    t[5] = vec(dv.put_vec(wk), RAD_F32, hd);
                    t[7] = dense(dv.put(nullptr, (size_t)(M * kw) * 2), RAD_BF16, M, kw);
                    t[9]  = dense(dv.put_vec(v), RAD_BF16, M, kw);
                    t[10] = vec(dv.put(slots, sizeof slots), RAD_I32, M);
                    const std::vector<uint8_t> init(nbytes, 0xA5);
                    t[11].data = dv.put(init.data(), nbytes);
                    t[11].dtype = bits == 6 ? RAD_I6R : RAD_I4R; t[11].rank = 4;
                    t[11].shape[0] = nb; t[11].shape[1] = nkv; t[11].shape[2] = bs; t[11].shape[3] = rowb;
                    t[11].stride[0] = nkv * bs * rowb; t[11].stride[1] = bs * rowb; t[11].stride[2] = rowb;
                    t[11].stride[3] = 1;
                    const RadParam pr[] = { pi("M", M), pi("head_dim", hd), pi("n_head", nq),
                                            pi("n_head_kv", nkv), pi("rot", rt), ps("q_dtype", "bf16"),
                                            st_pf("eps", 1e-6), st_pf("wadd", 1.0),
                                            pi("block_size", bs), ps("kv_dtype", dts),
                                            pi("chain", bits == 6) };   /* i6r: the chained form */
                    rcs[one] = one ? launch_nosync(fused, t, 12, pr, 11) : launch_nosync(pro, t, 9, pr, 8);
                    hipDeviceSynchronize();
                    ok_[one].assign((size_t)(M * kw), 0);
                    oq[one].assign((size_t)(M * nq * hd), 0);
                    og[one].assign((size_t)(M * nq * hd), 0);
                    hipMemcpy(ok_[one].data(), t[7].data, ok_[one].size() * 2, hipMemcpyDeviceToHost);
                    if (nq) {
                        hipMemcpy(oq[one].data(), t[6].data, oq[one].size() * 2, hipMemcpyDeviceToHost);
                        hipMemcpy(og[one].data(), t[8].data, og[one].size() * 2, hipMemcpyDeviceToHost);
                    }
                    if (one) {
                        cache.assign(nbytes, 0);
                        hipMemcpy(cache.data(), t[11].data, nbytes, hipMemcpyDeviceToHost);
                        /* the inputs live until this scope ends, so the streamed launch runs here
                         * against the host codec's bytes for the prologue's k, computed the same way
                         * as `want` below */
                        std::vector<uint8_t> w2(nbytes, 0xA5);
                        for (long long m = 0; m < M; ++m) {
                            const int32_t sl = slots[m];
                            if (sl < 0 || sl / bs >= nb) continue;
                            for (long long h = 0; h < nkv; ++h) {
                                uint8_t row[RAD_KV_I4R_MAX_HD * 3 / 2 + 4];
                                float x[RAD_KV_I4R_MAX_HD];
                                for (long long d = 0; d < hd; ++d) x[d] = bf16_to_f32(ok_[1][(size_t)(m * kw + h * hd + d)]);
                                rad_kvr_put(row, (int)hd, bits, 0, x);
                                for (long long d = 0; d < hd; ++d) x[d] = bf16_to_f32(v[(size_t)(m * kw + h * hd + d)]);
                                rad_kvr_put(row, (int)hd, bits, 1, x);
                                std::memcpy(&w2[(size_t)((((sl / bs) * nkv + h) * bs + sl % bs) * rowb)], row, (size_t)rowb);
                            }
                        }
                        if (rcs[1] == 0)
                            check_kvr_streamed(fused_st, t, 11, pr, 11, w2, nb, nkv, bs, rowb,
                                               t[11].dtype, 0xA5, what);
                    }
                }
                if (rcs[0] || rcs[1]) {
                    fail("%s: launches returned %d (libgeneric) and %d (fused)", what, rcs[0], rcs[1]);
                    continue;
                }
                long long bq = 0, bk = 0, bg = 0;
                for (size_t i = 0; i < ok_[0].size(); ++i) bk += ok_[0][i] != ok_[1][i];
                for (size_t i = 0; i < oq[0].size(); ++i) bq += oq[0][i] != oq[1][i];
                for (size_t i = 0; i < og[0].size(); ++i) bg += og[0][i] != og[1][i];
                std::vector<uint8_t> want(nbytes, 0xA5);
                for (long long m = 0; m < M; ++m) {
                    const int32_t sl = slots[m];
                    if (sl < 0 || sl / bs >= nb) continue;
                    for (long long h = 0; h < nkv; ++h) {
                        uint8_t row[RAD_KV_I4R_MAX_HD * 3 / 2 + 4];
                        float x[RAD_KV_I4R_MAX_HD];
                        for (long long d = 0; d < hd; ++d) x[d] = bf16_to_f32(ok_[0][(size_t)(m * kw + h * hd + d)]);
                        rad_kvr_put(row, (int)hd, bits, 0, x);
                        for (long long d = 0; d < hd; ++d) x[d] = bf16_to_f32(v[(size_t)(m * kw + h * hd + d)]);
                        rad_kvr_put(row, (int)hd, bits, 1, x);
                        std::memcpy(&want[(size_t)((((sl / bs) * nkv + h) * bs + sl % bs) * rowb)], row, (size_t)rowb);
                    }
                }
                long long bc = 0, first = -1;
                for (size_t i = 0; i < nbytes; ++i)
                    if (cache[i] != want[i]) { if (first < 0) first = (long long)i; ++bc; }
                if (bq || bk || bg || bc)
                    fail("%s: %lld q, %lld k, %lld gate values and %lld cache bytes differ (first cache byte %lld)",
                         what, bq, bk, bg, bc, first);
                else ok("%s: q, k, gate (libgeneric's) and the cache (the host codec's) byte for byte", what);
            }
        }
        if (gh) dlclose(gh);
    }

    if (rot != (RAD_KV_I4R_ROT_K | RAD_KV_I4R_ROT_V)) {
        skip("RADIANCE_KV_I4R_ROTATE=%s: the attention rows serve only the default", rad_kv_i4r_rot_name(rot));
        return;
    }
    auto gqfn = (Launch)dlsym(g_h, "r3d_rad_gate_had_quant_i8g");
    if (!gqfn) { fail("r3d_rad_gate_had_quant_i8g is missing"); return; }
    /* `ghq`: the gated row on the same inputs plus a gate, against the plain row then
     * gate_had_quant_i8g over its out; every output byte must agree. */
    struct CaseR { const char* row; int bits; long long q_len; const char* ghq = nullptr; long long gqa = 6; };
    static const CaseR cases[] = {
        { "attn_decode_h256_gqa6_bs4_i4r", 4, 1, "attn_decode_ghq_h256_gqa6_bs4_i4r" },
        { "attn_decode_h256_gqa6_bs4_i4r", 4, 4, "attn_decode_ghq_h256_gqa6_bs4_i4r" },
        { "attn_decode_h256_gqa6_bs4_i4r", 4, 10, "attn_decode_ghq_h256_gqa6_bs4_i4r" },
        { "attn_decode_h256_gqa6_bs4_i6r", 6, 1, "attn_decode_ghq_h256_gqa6_bs4_i6r" },
        { "attn_decode_h256_gqa6_bs4_i6r", 6, 4, "attn_decode_ghq_h256_gqa6_bs4_i6r" },
        { "attn_decode_h256_gqa6_bs4_i6r", 6, 10, "attn_decode_ghq_h256_gqa6_bs4_i6r" },
        /* q_len 12 over context 2500 is a short chunk over a long context: the split-KV path. */
        { "attn_prefill_h256_gqa6_bs4_i4r", 4, 12 }, { "attn_prefill_h256_gqa6_bs4_i4r", 4, 33 },
        { "attn_prefill_h256_gqa6_bs4_i4r", 4, 70 },
        { "attn_prefill_h256_gqa6_bs4_i6r", 6, 12 }, { "attn_prefill_h256_gqa6_bs4_i6r", 6, 33 },
        { "attn_prefill_h256_gqa6_bs4_i6r", 6, 70 },
        /* gqa 4 and 8 (libr4d's rotated gqa4 / gqa8 rows; Qwen4-35B-A3B is 8): the widest verify
         * each takes, and a prefill each side of the tile's position count. */
        { "attn_decode_h256_gqa4_bs4_i4r", 4, 1, "attn_decode_ghq_h256_gqa4_bs4_i4r", 4 },
        { "attn_decode_h256_gqa4_bs4_i6r", 6, 16, "attn_decode_ghq_h256_gqa4_bs4_i6r", 4 },
        { "attn_decode_h256_gqa8_bs4_i4r", 4, 1, "attn_decode_ghq_h256_gqa8_bs4_i4r", 8 },
        { "attn_decode_h256_gqa8_bs4_i6r", 6, 1, "attn_decode_ghq_h256_gqa8_bs4_i6r", 8 },
        { "attn_decode_h256_gqa8_bs4_i6r", 6, 8, "attn_decode_ghq_h256_gqa8_bs4_i6r", 8 },
        { "attn_prefill_h256_gqa4_bs4_i4r", 4, 12, nullptr, 4 }, { "attn_prefill_h256_gqa4_bs4_i6r", 6, 33, nullptr, 4 },
        { "attn_prefill_h256_gqa8_bs4_i4r", 4, 12, nullptr, 8 }, { "attn_prefill_h256_gqa8_bs4_i6r", 6, 33, nullptr, 8 },
        { "attn_prefill_h256_gqa8_bs4_i6r", 6, 70, nullptr, 8 },
        /* gqa 12 (Flash-Next): q_len <= 5 at decode, and a prefill each side of the tile's four
         * positions. */
        { "attn_decode_h256_gqa12_i4r", 4, 1, "attn_decode_ghq_h256_gqa12_i4r", 12 },
        { "attn_decode_h256_gqa12_i4r", 4, 5, "attn_decode_ghq_h256_gqa12_i4r", 12 },
        { "attn_decode_h256_gqa12_i6r", 6, 1, "attn_decode_ghq_h256_gqa12_i6r", 12 },
        { "attn_decode_h256_gqa12_i6r", 6, 5, "attn_decode_ghq_h256_gqa12_i6r", 12 },
        { "attn_prefill_h256_gqa12_i4r", 4, 3, nullptr, 12 }, { "attn_prefill_h256_gqa12_i4r", 4, 33, nullptr, 12 },
        { "attn_prefill_h256_gqa12_i6r", 6, 12, nullptr, 12 }, { "attn_prefill_h256_gqa12_i6r", 6, 70, nullptr, 12 },
    };
    for (const CaseR& cs : cases) {
        const RadKernelInfo* k = nullptr;
        for (int i = 0; i < rows(); ++i)
            if (row_at(i) && !std::strcmp(row_at(i)->name, cs.row)) k = row_at(i);
        if (!k || !k->launch) { fail("%s is missing", cs.row); continue; }
        const RadKernelInfo* kg = nullptr;
        if (cs.ghq) {
            for (int i = 0; i < rows() && !kg; ++i)
                if (row_at(i) && !std::strcmp(row_at(i)->name, cs.ghq)) kg = row_at(i);
            if (!kg || !kg->launch) { fail("%s is missing", cs.ghq); continue; }
        }
        const int bits = cs.bits;
        const char* dts = bits == 6 ? "i6r" : "i4r";
        const long long hd = 256, gqa = cs.gqa, nkv = 2, nh = nkv * gqa, bs = 4, ql = cs.q_len,
                        row = rad_kvr_row_bytes(hd, bits);
        const float scale = 1.0f / std::sqrt((float)hd);
        for (const long long ctx : { 100LL, 2500LL }) {
            if (ql > ctx) continue;
            const long long nb = (ctx + bs - 1) / bs;
            StXorShift32 rnd(0x6A7Eu + (uint32_t)(bits * 131 + ql * 7 + ctx));
            auto draw = [&](float amp) { return amp * ((float)(rnd() & 0xffff) / 32768.0f - 1.0f); };
            std::vector<uint16_t> q((size_t)(ql * nh * hd));
            for (auto& v : q) v = f32_to_bf16(draw(1.5f));
            /* The cache through the codec, and what it reads back (model basis, double). */
            std::vector<uint8_t> kv((size_t)(nb * nkv * bs * row));
            std::vector<double> kx((size_t)(nb * bs * nkv * hd)), vx(kx.size());
            for (long long s = 0; s < nb * bs; ++s)
                for (long long h = 0; h < nkv; ++h) {
                    float x[256], y[256];
                    uint8_t* r = kv.data() + (size_t)(((s / bs) * nkv + h) * bs + s % bs) * row;
                    for (long long d = 0; d < hd; ++d)
                        x[d] = bf16_to_f32(f32_to_bf16(draw(1.0f) * ((d % 37) == 5 ? 12.0f : 1.0f)));
                    rad_kvr_put(r, (int)hd, bits, 0, x);
                    for (long long d = 0; d < hd; ++d) x[d] = bf16_to_f32(f32_to_bf16(draw(1.0f)));
                    rad_kvr_put(r, (int)hd, bits, 1, x);
                    rad_kvr_get(r, (int)hd, bits, 0, y);
                    for (long long d = 0; d < hd; ++d) kx[(size_t)((s * nkv + h) * hd + d)] = y[d];
                    rad_kvr_get(r, (int)hd, bits, 1, y);
                    for (long long d = 0; d < hd; ++d) vx[(size_t)((s * nkv + h) * hd + d)] = y[d];
                }
            /* The block table permutes the pages, so the device cache is the host's reindexed. */
            std::vector<int32_t> bt((size_t)nb), su = { (int32_t)ctx };
            for (long long b = 0; b < nb; ++b) bt[(size_t)b] = (int32_t)((b * 37 + 5) % nb);
            std::vector<uint8_t> dkv(kv.size());
            const size_t page = (size_t)(nkv * bs * row);
            for (long long b = 0; b < nb; ++b)
                std::memcpy(dkv.data() + (size_t)bt[(size_t)b] * page, kv.data() + (size_t)b * page, page);
            std::vector<double> ref((size_t)(ql * nh * hd));
            for (long long r = 0; r < ql; ++r)
                for (long long h = 0; h < nh; ++h) {
                    const long long kh = h / gqa, last = ctx - ql + r;
                    std::vector<double> sc((size_t)(last + 1));
                    double mx = -1e300;
                    for (long long j = 0; j <= last; ++j) {
                        double d = 0;
                        for (long long e = 0; e < hd; ++e)
                            d += (double)bf16_to_f32(q[(size_t)((r * nh + h) * hd + e)]) * kx[(size_t)((j * nkv + kh) * hd + e)];
                        sc[(size_t)j] = d * (double)scale;
                        mx = std::max(mx, sc[(size_t)j]);
                    }
                    double sum = 0;
                    std::vector<double> acc((size_t)hd, 0.0);
                    for (long long j = 0; j <= last; ++j) {
                        const double w = std::exp(sc[(size_t)j] - mx);
                        sum += w;
                        for (long long e = 0; e < hd; ++e) acc[(size_t)e] += w * vx[(size_t)((j * nkv + kh) * hd + e)];
                    }
                    for (long long e = 0; e < hd; ++e) ref[(size_t)((r * nh + h) * hd + e)] = acc[(size_t)e] / sum;
                }
            std::vector<RadParam> p = { pi("q_len", ql), pi("head_dim", hd), pi("gqa", gqa),
                                        pi("block_size", bs), pi("causal", 1), pi("window", 0),
                                        pi("n_head", nh), pi("max_seqs", 1), pi("max_ctx", nb * bs),
                                        ps("q_dtype", "bf16"), ps("kv_dtype", dts),
                                        RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, (double)scale },
                                        pi("chain", ctx > 100) };   /* the long context: chained form */
            char what[128];
            RadArgs pa{ nullptr, 0, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            const long long bytes = k->scratch ? (long long)k->scratch(&pa) : 0;
            std::snprintf(what, sizeof(what), "%s, q_len %lld, context %lld%s%s", cs.row, ql, ctx,
                          bytes > 0 ? ", split-KV" : "",
                          ctx > 100 && std::strstr(cs.row, "decode") ? ", chained" : "");
            if (bytes < 0 || (bytes == 0 && std::strncmp(cs.row, "attn_prefill_", 13))) {
                fail("%s: the scratch hook gives %lld bytes from the params alone", what, bytes);
                continue;
            }
            Dev dv;
            RadTensor t[8] = {};
            t[0].data = dv.put_vec(q); t[0].dtype = RAD_BF16; t[0].rank = 3;
            t[0].shape[0] = ql; t[0].shape[1] = nh; t[0].shape[2] = hd;
            t[0].stride[0] = nh * hd; t[0].stride[1] = hd; t[0].stride[2] = 1;
            t[7] = t[0]; t[7].data = dv.put(nullptr, q.size() * 2);
            t[1].data = dv.put_vec(dkv); t[1].dtype = bits == 6 ? RAD_I6R : RAD_I4R; t[1].rank = 4;
            t[1].shape[0] = nb; t[1].shape[1] = nkv; t[1].shape[2] = bs; t[1].shape[3] = row;
            t[1].stride[0] = nkv * bs * row; t[1].stride[1] = bs * row; t[1].stride[2] = row;
            t[1].stride[3] = 1;
            t[2] = dense(dv.put_vec(bt), RAD_I32, 1, nb);
            t[3] = vec(dv.put(su.data(), 4), RAD_I32, 1);
            RadArgs a{ t, 8, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            a.scratch = bytes > 0 ? dv.put(nullptr, (size_t)bytes) : nullptr;
            a.scratch_bytes = bytes;
            const int rc = k->launch(&a, nullptr);
            hipDeviceSynchronize();
            if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
            auto got = StDevScope::get_vec<uint16_t>(t[7].data, q.size());
            /* the q was untouched (the prefill rotates it into out, not in place) */
            auto q2 = StDevScope::get_vec<uint16_t>(t[0].data, q.size());
            if (q2 != q) { fail("%s: the launch wrote the query", what); continue; }
            compare(what, ref, got, 5e-3);
            if (kg) {
                const long long grows = ql * nh, ng = hd / 128;
                std::vector<uint16_t> gate((size_t)(grows * hd));
                for (auto& x : gate) x = f32_to_bf16(draw(4.0f));
                void* dgate = dv.put_vec(gate);
                void* dq8 = dv.put(nullptr, (size_t)(grows * hd));
                void* dsc = dv.put(nullptr, (size_t)(grows * ng) * 4);
                void* gout = dv.put(nullptr, q.size() * 2);
                void* cq8 = dv.put(nullptr, (size_t)(grows * hd));
                void* csc = dv.put(nullptr, (size_t)(grows * ng) * 4);
                void* cout = dv.put(nullptr, q.size() * 2);
                RadTensor gt[11] = {};
                for (int o = 0; o < 8; ++o) gt[o] = t[o];
                gt[7].data = gout;
                gt[8] = dense(dgate, RAD_BF16, grows, hd);
                gt[9] = dense(dq8, RAD_I8, grows, hd);
                gt[10] = dense(dsc, RAD_F32, grows, ng);
                std::vector<RadParam> gp = p;
                gp.push_back(pi("group", 128));
                gp.push_back(ps("act", "sigmoid"));
                RadArgs ga{ gt, 11, gp.data(), (int)gp.size(), nullptr, 0, nullptr, 0, 1 };
                ga.scratch = dv.put(nullptr, (size_t)bytes);
                ga.scratch_bytes = bytes;
                const int rc2 = kg->launch(&ga, nullptr);
                hipDeviceSynchronize();
                int rc3 = -1;
                if (rc2 == 0) {
                    RadTensor ct[5] = { gt[8], dense(t[7].data, RAD_BF16, grows, hd),
                                        dense(cq8, RAD_I8, grows, hd), dense(csc, RAD_F32, grows, ng),
                                        dense(cout, RAD_BF16, grows, hd) };
                    std::vector<RadParam> cp = { pi("M", grows), pi("n", hd), pi("group", 128),
                                                 ps("dtype", "bf16"), ps("act", "sigmoid") };
                    rc3 = launch_sync(gqfn, ct, 5, cp);
                }
                if (rc2 != 0 || rc3 != 0) {
                    fail("%s, q_len %lld, context %lld: the %s launch returned %d", cs.ghq, ql, ctx,
                         rc2 ? "gated" : "chain", rc2 ? rc2 : rc3);
                } else {
                    auto bd = [&](void* a0, void* a1, size_t n) {
                        std::vector<uint8_t> h0(n), h1(n);
                        hipMemcpy(h0.data(), a0, n, hipMemcpyDeviceToHost);
                        hipMemcpy(h1.data(), a1, n, hipMemcpyDeviceToHost);
                        long long d = 0;
                        for (size_t i = 0; i < n; ++i) d += h0[i] != h1[i];
                        return d;
                    };
                    const long long d0 = bd(gout, cout, (size_t)(grows * hd) * 2);
                    const long long d1 = bd(dq8, cq8, (size_t)(grows * hd));
                    const long long d2 = bd(dsc, csc, (size_t)(grows * ng) * 4);
                    if (d0 || d1 || d2)
                        fail("%s, q_len %lld, context %lld: %lld out, %lld code and %lld scale bytes differ",
                             cs.ghq, ql, ctx, d0, d1, d2);
                    else ok("%s, q_len %lld, context %lld: out/q8/scale byte-identical to the plain row then gate_had_quant_i8g",
                            cs.ghq, ql, ctx);
                }
            }
        }
    }
#endif
}

/* ---- attn_paged_qrow_tree, by value against libref's attn_paged_tree -------------------------------
 * The same windowed h256 gqa2 kernel with the TREE mask: spec_parent is -2 for an ordinary causal
 * row, else its parent's index within the verify block (-1 the root). Two things are checked.
 * (a) all -2 must be byte-identical to the non-tree `attn_qrow_h256_gqa2_*` row over the same
 * inputs, since a causal row's mask and the tree one's coincide. (b) a heap tree
 * parent[t] = (t-1)/2 over 16 nodes must agree with libref's ref_attn_paged_tree within 2e-2 max
 * abs: a kernel that ignored the mask (or measured the window from the row, not the block plus
 * depth) departs far past that on the block's later rows. q arrives at its own row pitch, as the
 * qrow rows read it. */
static void check_attn_qrow_tree_numerics() {
    std::printf("== attn_paged_qrow_tree (h256 gqa2, both caches, causal and a 16-node tree), by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: attention is not run");
#else
    using namespace moenum;
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    std::string path(g_plugin);
    const size_t slash = path.find_last_of('/');
    path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { skip("no reference library at %s (%s)", path.c_str(), dlerror()); return; }
    auto refn = (Launch)dlsym(h, "ref_attn_paged_tree");
    if (!refn) { skip("libref declares no ref_attn_paged_tree"); dlclose(h); return; }
    auto find_row = [&](const char* nm) -> const RadKernelInfo* {
        for (int i = 0; i < rows(); ++i)
            if (row_at(i) && row_at(i)->name && !std::strcmp(row_at(i)->name, nm)) return row_at(i);
        return nullptr;
    };
    struct Case { const char* row; const char* plain; bool bf; long long q_len, window; bool tree;
                  long long gqa, nh, ctx, qpad; };
    static const Case cases[] = {
        { "attn_qrow_tree_h256_gqa2_i8",     "attn_qrow_h256_gqa2_i8kv",     false, 6,  0, false, 2, 4, 100, 32 },
        { "attn_qrow_tree_h256_gqa2_i8",     "attn_qrow_h256_gqa2_i8kv",     false, 6,  0, true,  2, 4, 100, 32 },
        { "attn_qrow_tree_h256_gqa2_i8",     "attn_qrow_h256_gqa2_i8kv",     false, 16, 0, false, 2, 4, 100, 32 },
        { "attn_qrow_tree_h256_gqa2_i8",     "attn_qrow_h256_gqa2_i8kv",     false, 16, 16, true, 2, 4, 100, 32 },
        { "attn_qrow_tree_h256_gqa2_bf16kv", "attn_qrow_h256_gqa2_bf16kv",   true,  6,  0, false, 2, 4, 100, 32 },
        { "attn_qrow_tree_h256_gqa2_bf16kv", "attn_qrow_h256_gqa2_bf16kv",   true,  6,  0, true,  2, 4, 100, 32 },
        { "attn_qrow_tree_h256_gqa2_bf16kv", "attn_qrow_h256_gqa2_bf16kv",   true,  16, 0, false, 2, 4, 100, 32 },
        { "attn_qrow_tree_h256_gqa2_bf16kv", "attn_qrow_h256_gqa2_bf16kv",   true,  16, 16, true, 2, 4, 100, 32 },
        /* The dense-q attn_paged_tree rows: h256 gqa 6, q at its dense pitch, q_len <= 10 (a
         * 64-row workgroup), the same two parent patterns; all-causal must be byte-identical to
         * the plain dense decode rows. */
        { "attn_tree_decode_h256_gqa6_i8",     "attn_decode_h256_gqa6_i8",     false, 6,  0, false, 6, 12, 100, 0 },
        { "attn_tree_decode_h256_gqa6_i8",     "attn_decode_h256_gqa6_i8",     false, 6,  0, true,  6, 12, 100, 0 },
        { "attn_tree_decode_h256_gqa6_i8",     "attn_decode_h256_gqa6_i8",     false, 10, 0, false, 6, 12, 100, 0 },
        { "attn_tree_decode_h256_gqa6_i8",     "attn_decode_h256_gqa6_i8",     false, 10, 0, true,  6, 12, 100, 0 },
        { "attn_tree_decode_h256_gqa6_bf16kv", "attn_decode_h256_gqa6_bf16kv", true,  6,  0, false, 6, 12, 100, 0 },
        { "attn_tree_decode_h256_gqa6_bf16kv", "attn_decode_h256_gqa6_bf16kv", true,  6,  0, true,  6, 12, 100, 0 },
        { "attn_tree_decode_h256_gqa6_bf16kv", "attn_decode_h256_gqa6_bf16kv", true,  10, 0, false, 6, 12, 100, 0 },
        { "attn_tree_decode_h256_gqa6_bf16kv", "attn_decode_h256_gqa6_bf16kv", true,  10, 0, true,  6, 12, 100, 0 },
    };
    const long long hd = 256, bs = 16;
    for (const Case& cs : cases) {
        const long long gqa = cs.gqa, nh = cs.nh, nkv = nh / gqa, ctx = cs.ctx;
        const long long nb = (ctx + bs - 1) / bs;
        const RadKernelInfo* k = find_row(cs.row);
        const RadKernelInfo* kp = find_row(cs.plain);
        if (!k || !k->launch) { fail("%s is missing", cs.row); continue; }
        if (!kp || !kp->launch) { fail("%s is missing", cs.plain); continue; }
        const long long ql = cs.q_len, row = cs.bf ? 2 * hd : 2 * hd + 4, pitch = nh * hd + cs.qpad;
        const double scale = 1.0 / std::sqrt((double)hd);
        StXorShift32 rnd(0x7A12u + (uint32_t)(ql * 131 + (cs.tree ? 7 : 0) + (cs.bf ? 3 : 0)));
        auto draw = [&](float amp) { return amp * ((float)(rnd() & 0xffff) / 32768.0f - 1.0f); };
        std::vector<uint16_t> q((size_t)(ql * pitch));
        for (auto& v : q) v = f32_to_bf16(draw(1.5f));
        /* A slot is `row` elements: K then V (int8 codes and their two f16 scales, or bf16
         * values). kv is bytes, so a bf16 element is two of them. */
        const long long nslot = nb * nkv * bs;
        std::vector<int8_t> kv((size_t)(nslot * row) * (cs.bf ? 2 : 1));
        if (!cs.bf) {
            for (auto& v : kv) v = (int8_t)((int)(rnd() % 255u) - 127);
            for (long long sl = 0; sl < nslot; ++sl) {   /* the two f16 scales of each row */
                const uint16_t ks = f32_to_f16(0.002f + 0.006f * (float)(rnd() & 0xff) / 255.0f);
                const uint16_t vs = f32_to_f16(0.004f + 0.012f * (float)(rnd() & 0xff) / 255.0f);
                std::memcpy(kv.data() + (size_t)(sl * row + 2 * hd), &ks, 2);
                std::memcpy(kv.data() + (size_t)(sl * row + 2 * hd + 2), &vs, 2);
            }
        } else {
            for (long long sl = 0; sl < nslot * row; ++sl) {
                const uint16_t b = f32_to_bf16(draw(1.0f));
                std::memcpy(kv.data() + (size_t)sl * 2, &b, 2);
            }
        }
        std::vector<int32_t> bt((size_t)nb), su = { (int32_t)ctx };
        for (long long b = 0; b < nb; ++b) bt[(size_t)b] = (int32_t)((b * 37 + 5) % nb);
        std::vector<int32_t> par((size_t)ql);
        for (long long r0 = 0; r0 < ql; ++r0)
            par[(size_t)r0] = !cs.tree ? -2 : (r0 == 0 ? -1 : (int32_t)((r0 - 1) / 2));
        std::vector<RadParam> p = { pi("q_len", ql), pi("head_dim", hd), pi("gqa", gqa),
                                    pi("block_size", bs), pi("causal", 1), pi("window", cs.window),
                                    pi("n_head", nh), pi("max_seqs", 1), pi("max_ctx", nb * bs),
                                    ps("q_dtype", "bf16"), ps("kv_dtype", cs.bf ? "bf16" : "i8"),
                                    RadParam{ "scale", RAD_P_F64, 0, 0, nullptr, scale } };
        char what[160];
        std::snprintf(what, sizeof(what), "%s, q_len %lld, %s, %s, window %lld", cs.row, ql,
                      cs.bf ? "bf16" : "i8", cs.tree ? "16-node tree" : "all causal", cs.window);
        RadArgs pa{ nullptr, 0, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        const long long bytes = k->scratch ? (long long)k->scratch(&pa) : 0;
        if (bytes <= 0) { fail("%s: the scratch hook gives %lld bytes from the params alone", what, bytes);
                          continue; }
        auto qt = [&](void* d, long long rs) {
            RadTensor t{};
            t.data = d; t.dtype = RAD_BF16; t.rank = 3;
            t.shape[0] = ql; t.shape[1] = nh; t.shape[2] = hd;
            t.stride[0] = rs; t.stride[1] = hd; t.stride[2] = 1;
            return t;
        };
        Dev dv;
        RadTensor td[9] = {};
        td[0] = qt(dv.put_vec(q), pitch);
        td[1].data = dv.put_vec(kv);
        td[1].dtype = cs.bf ? RAD_BF16 : RAD_I8; td[1].rank = 4;
        td[1].shape[0] = nb; td[1].shape[1] = nkv; td[1].shape[2] = bs; td[1].shape[3] = row;
        td[1].stride[0] = nkv * bs * row; td[1].stride[1] = bs * row; td[1].stride[2] = row;
        td[1].stride[3] = 1;
        td[2] = dense(dv.put_vec(bt), RAD_I32, 1, nb);
        td[3] = vec(dv.put(su.data(), 4), RAD_I32, 1);
        td[7] = qt(dv.put(nullptr, (size_t)(ql * nh * hd) * 2), nh * hd);
        td[8] = dense(dv.put_vec(par), RAD_I32, 1, ql);
        RadArgs a{ td, 9, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
        a.scratch = dv.put(nullptr, (size_t)bytes);
        a.scratch_bytes = bytes;
        const int rc = k->launch(&a, nullptr);
        hipDeviceSynchronize();
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        auto got = StDevScope::get_vec<uint16_t>(td[7].data, (size_t)(ql * nh * hd));

        /* (a) the same launch without the tree operand must leave the same bytes. */
        if (!cs.tree) {
            void* dplain = dv.put(nullptr, got.size() * 2);
            RadTensor pp[8] = {};
            for (int o = 0; o < 8; ++o) pp[o] = td[o];
            pp[7] = qt(dplain, nh * hd);
            RadArgs ap{ pp, 8, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
            ap.scratch = dv.put(nullptr, (size_t)bytes);
            ap.scratch_bytes = bytes;
            const int prc = kp->launch(&ap, nullptr);
            hipDeviceSynchronize();
            std::vector<uint16_t> plain(got.size());
            if (prc == 0) hipMemcpy(plain.data(), dplain, plain.size() * 2, hipMemcpyDeviceToHost);
            if (prc != 0) fail("%s: %s returned %d", what, cs.plain, prc);
            else if (plain != got) {
                long long nd = 0, f = -1, nan_got = 0, nan_plain = 0;
                for (size_t i = 0; i < got.size(); ++i) {
                    if (plain[i] != got[i]) { if (f < 0) f = (long long)i; ++nd; }
                    if ((got[i] & 0x7f80u) == 0x7f80u && (got[i] & 0x7fu)) ++nan_got;
                    if ((plain[i] & 0x7f80u) == 0x7f80u && (plain[i] & 0x7fu)) ++nan_plain;
                }
                /* The differing span and a sample, since NaN payloads differ while the values are
                 * both NaN and a kernel-choice rounding does not. */
                long long last = -1;
                for (size_t i = 0; i < got.size(); ++i) if (plain[i] != got[i]) last = (long long)i;
                fail("%s: not byte-identical to %s (%lld bf16 values differ, %lld..%lld, first %u vs "
                     "%u; NaN %lld vs %lld)", what, cs.plain, nd, f, last,
                     (unsigned)got[(size_t)f], (unsigned)plain[(size_t)f], nan_got, nan_plain);
            } else ok("%s: byte-identical to %s", what, cs.plain);
        }

        /* (b) libref's host kernel on host copies of the same operand values. */
        std::vector<uint16_t> hq = q, hkv((size_t)(nb * nkv * bs * row)), hout(got.size());
        std::memcpy(hkv.data(), kv.data(), kv.size());
        std::vector<int32_t> hbt = bt, hsu = su, hpar = par;
        RadTensor th[9] = {};
        th[0] = qt(hq.data(), pitch);
        th[1] = td[1]; th[1].data = hkv.data();
        th[2] = dense(hbt.data(), RAD_I32, 1, nb);
        th[3] = vec(hsu.data(), RAD_I32, 1);
        th[7] = qt(hout.data(), nh * hd);
        th[8] = dense(hpar.data(), RAD_I32, 1, ql);
        const int rrc = launch_nosync(refn, th, 9, p);
        if (rrc != 0) { fail("%s: the reference returned %d", what, rrc); continue; }
        double mxd = 0;
        long long nan = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            const double a0 = bf16_to_f32(got[i]), b0 = bf16_to_f32(hout[i]);
            if (!(a0 == a0) || !(b0 == b0)) { ++nan; continue; }
            mxd = std::max(mxd, std::fabs(a0 - b0));
        }
        if (nan) fail("%s: %lld of %zu outputs are NaN", what, nan, got.size());
        else if (mxd <= 2e-2) ok("%s: max abs diff %.3g", what, mxd);
        else fail("%s: max abs diff %.3g (tolerance 2e-2)", what, mxd);
    }
    dlclose(h);
#endif
}

/* ---- gemm_nt_bias, by value ---------------------------------------------------------------------
 * C = res + act(A @ W^T + bias) at bf16, over the three roundings libref does in the same order
 * (gemm_tiles stores bf16(acc + bias), gemm_epilogue then bf16(act(t)) and bf16(res + t)). The
 * accumulator's order is the kernel's own, so an output may sit one bf16 ulp from the mirror: the
 * check counts each and fails on anything further, a sign flip past one code, or a NaN. The
 * mirror accumulates the exact bf16 products in double, widens bias, and uses the kernel's own
 * erf and tanh forms. */
/* prefetch has no oracle (libref declares no kernel for it), so the check proves its contract:
 * the launch succeeds, the weight is unchanged byte for byte, `bytes` is clamped to the tensor,
 * `bytes <= 0` returns without a launch, and a data pointer off 16 bytes is refused. */
static void check_prefetch_numerics() {
    std::printf("== prefetch, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: prefetch is not run");
#else
    using namespace moenum;
    auto fn = (Launch)dlsym(g_h, "r3d_rad_prefetch");
    if (!fn) { fail("r3d_rad_prefetch is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    const long long n = 1 << 19;                 /* 1 MiB of bf16: 524288 elements */
    std::vector<uint16_t> src((size_t)n), got((size_t)n);
    uint32_t st = 0x9e3779b9u;
    for (long long i = 0; i < n; ++i) { st = st * 1664525u + 1013904223u; src[(size_t)i] = (uint16_t)(st >> 16); }
    R3dDevBuf d;
    if (!d.put_vec(src)) { fail("prefetch: hipMalloc failed"); return; }

    auto run = [&](const char* what, long long nb_bytes, long long blocks, void* data, int want) {
        std::vector<RadParam> p = { pi("bytes", nb_bytes) };
        if (blocks) p.push_back(pi("blocks", blocks));
        const RadTensor t = vec(data, RAD_BF16, n);
        const int ret = launch_sync(fn, &t, 1, p);
        if (want >= 0) {
            if (ret != want) { fail("%s: returned %d, wanted %d", what, ret, want); return; }
            d.get_into(got);
            if (got != src) fail("%s: the weight changed", what);
            else ok("%s: RAD_OK, the weight unchanged", what);
            return;
        }
        if (ret != want) fail("%s: returned %d, wanted %d", what, ret, want);
        else ok("%s: refused with %d", what, ret);
    };

    run("bytes 65536, no blocks", 65536, 0, d.p, RAD_OK);
    run("bytes 3000000 (clamped to 1 MiB), blocks 16", 3000000, 16, d.p, RAD_OK);
    run("bytes 0", 0, 0, d.p, RAD_OK);
    run("bytes -1", -1, 0, d.p, RAD_OK);
    run("data 2 bytes off 16", 65536, 0, (char*)d.p + 2, RAD_E_ALIGN);
#endif
}

static void check_gemm_nt_bias_numerics() {
    std::printf("== gemm_nt_bias, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: gemm_nt_bias is not run");
#else
    using namespace moenum;
    auto fn = (Launch)dlsym(g_h, "halo_rad_gemm_nt_bias");
    if (!fn) { fail("halo_rad_gemm_nt_bias is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x67ABu); auto rnd = [&](float sc) { return rng.next_bf16(sc); };
    auto actf = [](int act, float t) -> float {
        if (act == 1) return 0.5f * t * (1.0f + std::erf(t * 0.70710678118654752f));
        if (act == 2) {
            const float u = 0.7978845608028654f * (t + 0.044715f * t * t * t);
            return 0.5f * t * (1.0f + std::tanh(u));
        }
        if (act == 3) return t < 0.0f ? 0.2f * t : t;
        if (act == 4) return t * std::tanh(t > 20.0f ? t : std::log1p(std::exp(t)));
        if (act == 5) return 1.0f / (1.0f + std::exp(-t));
        if (act == 6) return t < 0.0f ? 0.01f * t : t;
        return t;
    };
    const struct { const char* act; int code; } acts[7] = {
        { "none", 0 }, { "gelu", 1 }, { "gelu_tanh", 2 }, { "lrelu", 3 }, { "mish", 4 },
        { "sigmoid", 5 }, { "lrelu001", 6 } };
    const long long geom[3][3] = { { 3, 64, 64 }, { 17, 130, 200 }, { 130, 257, 72 } };
    for (int gi = 0; gi < 3; ++gi) {
        const long long M = geom[gi][0], N = geom[gi][1], K = geom[gi][2];
        std::vector<uint16_t> A((size_t)(M * K)), W((size_t)(N * K)), res((size_t)(M * N));
        std::vector<float> biasf((size_t)N);
        std::vector<uint16_t> biasb((size_t)N);
        for (auto& v : A) v = rnd(2.0f);
        for (auto& v : W) v = rnd(1.0f);
        for (auto& v : res) v = rnd(2.0f);
        for (long long n = 0; n < N; ++n) {
            biasb[(size_t)n] = rnd(1.0f);
            biasf[(size_t)n] = bf16_to_f32(biasb[(size_t)n]) * 0.5f;
        }
        for (int ai = 0; ai < 7; ++ai)
            for (int b32 = 0; b32 < 2; ++b32)
                for (int with_res = 0; with_res < 2; ++with_res)
                    for (int inplace = 0; inplace < (with_res ? 2 : 1); ++inplace) {
                        /* `res == y`: the residual is read from the bytes being overwritten. */
                        const bool same = with_res && inplace;
                        Dev dv;
                        std::vector<uint16_t> y0 = same ? res : std::vector<uint16_t>((size_t)(M * N), 0);
                        RadTensor t[5];
                        t[0] = dense(dv.put_vec(A), RAD_BF16, M, K);
                        t[1] = dense(dv.put_vec(W), RAD_BF16, N, K);
                        t[2] = vec(dv.put(b32 ? (const void*)biasf.data() : (const void*)biasb.data(),
                                          (size_t)N * (b32 ? 4 : 2)),
                                   b32 ? RAD_F32 : RAD_BF16, N);
                        t[3] = with_res ? dense(dv.put_vec(res), RAD_BF16, M, N)
                                        : dense(nullptr, RAD_BF16, M, N);
                        t[4] = dense(dv.put(same ? y0.data() : nullptr, (size_t)(M * N) * 2),
                                     RAD_BF16, M, N);
                        if (same) t[3].data = t[4].data;  /* alias: res and y are one buffer */
                        std::vector<RadParam> p = { pi("M", M), pi("N", N), pi("K", K),
                                                    ps("dtype", "bf16"), ps("act", acts[ai].act) };
                        RadArgs a{ t, 5, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
                        char what[128];
                        std::snprintf(what, sizeof(what), "%lldx%lldx%lld act %s, bias %s, res %s%s",
                                      M, N, K, acts[ai].act, b32 ? "f32" : "bf16",
                                      with_res ? "present" : "absent",
                                      same ? " (res == y)" : "");
                        const int rc = fn(&a, nullptr);
                        hipDeviceSynchronize();
                        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
                        auto y = StDevScope::get_vec<uint16_t>(t[4].data, (size_t)(M * N));
                        long long off1 = 0, worse = 0, nan = 0;
                        for (long long m = 0; m < M; ++m)
                            for (long long n = 0; n < N; ++n) {
                                double acc = 0.0;
                                for (long long k = 0; k < K; ++k)
                                    acc += (double)bf16_to_f32(A[(size_t)(m * K + k)]) *
                                           (double)bf16_to_f32(W[(size_t)(n * K + k)]);
                                const float bv = b32 ? biasf[(size_t)n] : bf16_to_f32(biasb[(size_t)n]);
                                uint16_t ref = f32_to_bf16((float)acc + bv);
                                if (acts[ai].code)
                                    ref = f32_to_bf16(actf(acts[ai].code, bf16_to_f32(ref)));
                                if (with_res)
                                    ref = f32_to_bf16(bf16_to_f32(
                                        res[(size_t)(m * N + n)]) + bf16_to_f32(ref));
                                const uint16_t got = y[(size_t)(m * N + n)];
                                const int ga = (int)(got & 0x7fffu), ra = (int)(ref & 0x7fffu);
                                if ((ga >= 0x7f80) || (got >> 15) != (ref >> 15)) {
                                    if (ga >= 0x7f80) ++nan; else ++worse;
                                    continue;
                                }
                                int d = std::abs(ga - ra);
                                /* The accumulator's order may put the pre-activation one bf16 ulp
                                 * from the mirror's. An activation whose slope is not a power of
                                 * two near zero (lrelu's 0.2, mish's ~0.6) carries that ulp into a
                                 * lower binade as two, so a code within one ulp of the activation
                                 * of a neighbouring pre-activation counts as one ulp. */
                                if (d > 1 && acts[ai].code && !with_res) {
                                    const float bv2 = b32 ? biasf[(size_t)n]
                                                          : bf16_to_f32(biasb[(size_t)n]);
                                    const uint16_t pre = f32_to_bf16((float)acc + bv2);
                                    for (int dl = -1; dl <= 1 && d > 1; dl += 2) {
                                        const uint16_t nb = (uint16_t)(pre + dl);
                                        const uint16_t r2 = f32_to_bf16(
                                            actf(acts[ai].code, bf16_to_f32(nb)));
                                        if ((r2 >> 15) == (got >> 15) &&
                                            std::abs(ga - (int)(r2 & 0x7fffu)) <= 1)
                                            d = 1;
                                    }
                                }
                                if (d == 1) ++off1; else if (d > 1) ++worse;
                            }
                        if (nan == 0 && worse == 0 && off1 * 1000 <= M * N)
                            ok("%s: no NaN, %lld of %lld one bf16 ulp", what, off1, M * N);
                        else
                            fail("%s: %lld NaN, %lld past one ulp, %lld one ulp (of %lld)", what,
                                 nan, worse, off1, M * N);
                    }
    }
#endif
}

/* ---- logits_gemm_i8, by value ----------------------------------------------------------------
 * relayout then gemm against a host reference: logits[m][n] = sum over the 128-column groups g of
 * scale[n][g] * sum_k x[m][k] * code[n][k], in double. libref has no int8 head, so this is the
 * oracle. The kernel decodes a code and its scale exactly and accumulates in fp32, so the two
 * differ only by summation order: tolerance 1e-3 on the relative L2 error per case (a wrong scale
 * offset, row stride or tail handling lands near 1, so 1e-3 separates them). M covers the matvec
 * (M < 4), the wave-matrix tile (4..64), and the six-tile band (65..96); N is not a multiple of
 * the 64-column tile in several cases. The first case also checks the stored bytes. */
static void check_logits_i8_numerics() {
    std::printf("== logits_gemm_i8, relayout and gemm by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto fn = (Launch)dlsym(g_h, "r3d_rad_logits_gemm_i8");
    if (!fn) { fail("r3d_rad_logits_gemm_i8 is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    struct G { long long M, N, K; };
    bool first = true;
    for (const G& g : { G{ 1, 1000, 640 }, G{ 3, 130, 128 }, G{ 4, 1000, 640 }, G{ 16, 257, 256 },
                        G{ 17, 1000, 640 }, G{ 33, 130, 384 }, G{ 64, 513, 256 },
                        G{ 70, 1000, 640 }, G{ 96, 300, 128 } }) {
        const long long Gn = g.K / 128;
        std::vector<int8_t> codes;
        std::vector<uint16_t> scales;
        std::vector<uint8_t> stored;
        if (i8_head(g.N, g.K, 0x1A8u + (uint32_t)g.M, codes, scales, stored)) continue;
        const long long rb = (long long)(stored.size() / (size_t)g.N);
        char what[96];
        std::snprintf(what, sizeof what, "logits_gemm_i8, M %lld N %lld K %lld", g.M, g.N, g.K);
        if (first) {
            first = false;
            long long bad = 0;
            for (long long r = 0; r < g.N; ++r) {
                const uint8_t* row = stored.data() + r * rb;
                if (std::memcmp(row, codes.data() + r * g.K, (size_t)g.K)) ++bad;
                if (std::memcmp(row + g.K, scales.data() + r * Gn, (size_t)(2 * Gn))) ++bad;
                for (long long b = g.K + 2 * Gn; b < rb; ++b) if (row[b]) ++bad;
            }
            if (bad == 0) ok("relayout: %lld rows are codes, then scales, then a zero tail (row %lld bytes)", g.N, rb);
            else fail("relayout: %lld rows differ from the stored form", bad);
        }
        uint32_t st = 0x2B7u + (uint32_t)g.N;
        std::vector<uint16_t> x((size_t)(g.M * g.K));
        for (auto& v : x) { st = st * 1664525u + 1013904223u;
                            v = f32_to_bf16((float)((st >> 8) & 0xffffu) / 65536.0f - 0.5f); }
        std::vector<double> ref((size_t)(g.M * g.N), 0.0);
        for (long long m = 0; m < g.M; ++m)
            for (long long n = 0; n < g.N; ++n) {
                double acc = 0.0;
                for (long long q = 0; q < Gn; ++q) {
                    double dot = 0.0;
                    for (long long k = q * 128; k < (q + 1) * 128; ++k)
                        dot += (double)bf16_to_f32(x[(size_t)(m * g.K + k)]) * (double)codes[(size_t)(n * g.K + k)];
                    acc += dot * (double)bf16_to_f32(scales[(size_t)(n * Gn + q)]);
                }
                ref[(size_t)(m * g.N + n)] = acc;
            }
        std::vector<float> ynan((size_t)(g.M * g.N), std::nanf(""));
        Dev dv;
        RadTensor t[3] = { dense(dv.put_vec(x), RAD_BF16, g.M, g.K),
                           dense(dv.put_vec(stored), RAD_I8, g.N, rb),
                           dense(dv.put_vec(ynan), RAD_F32, g.M, g.N) };
        std::vector<RadParam> p = { pi("M", g.M), pi("n_vocab", g.N), pi("n_embd", g.K), ps("dtype", "bf16") };
        const int rc = launch_sync(fn, t, 3, p);
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        auto y = StDevScope::get_vec<float>(t[2].data, ynan.size());
        double num = 0.0, den = 0.0;
        long long nonfinite = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            if (!std::isfinite(y[i])) { ++nonfinite; continue; }
            num += ((double)y[i] - ref[i]) * ((double)y[i] - ref[i]);
            den += ref[i] * ref[i];
        }
        const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
        if (nonfinite == 0 && rel <= 1e-3) ok("%s: rel_l2 %.2e", what, rel);
        else fail("%s: rel_l2 %.2e (tolerance 1e-3), %lld non-finite of %zu", what, rel, nonfinite, y.size());
    }
#endif
}

/* logits_gemm_bf16_wmma, by value: the f32-logits WMMA form of the lm_head projection. The contract
 * is "product within f32 rounding", NOT byte-identity -- the WMMA summation order differs from the
 * scalar logits kernel (libr4d's prose). Each case is compared against a host f64 product of the
 * same bf16 operands; the kernel accumulates in f32, so the relative L2 against the f64 reference
 * is the f32-rounding band (1e-3, the logits house tol). The fragment algebra is
 * halo_gemm_bf16_nt_m64_body's (device-verified for gemm_nt_bf16_m64_halo), so a fragment-map
 * error shows as a large relative error, not rounding-level. Cases cover MT 2/3/4 (M 17/33/64) and
 * N not a multiple of 16 (the n < N store guard). */
static void check_logits_gemm_wmma_numerics() {
    std::printf("== logits_gemm_bf16_wmma, f32 logits by value (tolerance 1e-3: f32 rounding)\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto fn = (Launch)dlsym(g_h, "halo_rad_logits_gemm_bf16_wmma");
    if (!fn) { fail("halo_rad_logits_gemm_bf16_wmma is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    struct G { long long M, N, K; };
    for (const G& g : { G{ 17, 1000, 640 }, G{ 32, 512, 256 }, G{ 33, 130, 384 },
                        G{ 48, 257, 128 }, G{ 64, 513, 256 }, G{ 64, 1000, 640 } }) {
        char what[96];
        std::snprintf(what, sizeof what, "logits_gemm_bf16_wmma, M %lld N %lld K %lld", g.M, g.N, g.K);
        uint32_t st = 0x9E3779B9u + (uint32_t)(g.M * 131 + g.N * 7 + g.K);
        std::vector<uint16_t> x((size_t)(g.M * g.K));
        for (auto& v : x) { st = st * 1664525u + 1013904223u;
                            v = f32_to_bf16((float)((st >> 8) & 0xffffu) / 65536.0f - 0.5f); }
        std::vector<uint16_t> w((size_t)(g.N * g.K));
        for (auto& v : w) { st = st * 1664525u + 1013904223u;
                            v = f32_to_bf16((float)((st >> 8) & 0xffffu) / 65536.0f - 0.5f); }
        std::vector<double> ref((size_t)(g.M * g.N), 0.0);
        for (long long m = 0; m < g.M; ++m)
            for (long long n = 0; n < g.N; ++n) {
                double acc = 0.0;
                for (long long k = 0; k < g.K; ++k)
                    acc += (double)bf16_to_f32(x[(size_t)(m * g.K + k)]) *
                           (double)bf16_to_f32(w[(size_t)(n * g.K + k)]);
                ref[(size_t)(m * g.N + n)] = acc;
            }
        std::vector<float> ynan((size_t)(g.M * g.N), std::nanf(""));
        Dev dv;
        RadTensor t[3] = { dense(dv.put_vec(x), RAD_BF16, g.M, g.K),
                           dense(dv.put_vec(w), RAD_BF16, g.N, g.K),
                           dense(dv.put_vec(ynan), RAD_F32, g.M, g.N) };
        std::vector<RadParam> p = { pi("M", g.M), pi("n_vocab", g.N), pi("n_embd", g.K),
                                    ps("dtype", "bf16") };
        const int rc = launch_sync(fn, t, 3, p);
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        auto y = StDevScope::get_vec<float>(t[2].data, ynan.size());
        double num = 0.0, den = 0.0;
        long long nonfinite = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            if (!std::isfinite(y[i])) { ++nonfinite; continue; }
            num += ((double)y[i] - ref[i]) * ((double)y[i] - ref[i]);
            den += ref[i] * ref[i];
        }
        const double rel = den > 0.0 ? std::sqrt(num / den) : std::sqrt(num);
        if (nonfinite == 0 && rel <= 1e-3) ok("%s: rel_l2 %.2e", what, rel);
        else fail("%s: rel_l2 %.2e (tolerance 1e-3), %lld non-finite of %zu", what, rel, nonfinite, y.size());
    }
#endif
}
/* ---- gdn_conv_recurrent_update_had, by value -----------------------------------------------------
 * The plain row and had_quant_act_i8g run in sequence must produce the same bytes as the fused
 * `_had` row, over the same inputs: the bf16 `o`, the i8 codes and their f32 group scales, and
 * the recurrent and conv states the update mutates. All three cases come from the same builder,
 * which seeds its own generator, so nothing differs but the path. The third case omits `o` and
 * goes through the shim's scratch. */
static void gdn_had_numerics_common(long long GRP, bool is_tree) {
    const char* tag = is_tree ? "gdn_conv_recurrent had_tree" : "gdn_conv_recurrent had";
    std::printf("== gdn_conv_recurrent_update_had%s against the %s row + had_quant_act_i8g, "
                "group %lld, by value\n", is_tree ? "_tree" : "", is_tree ? "tree" : "plain", GRP);
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    const char* plain_nm = is_tree ? "gdn_conv_recurrent_update_tree_k128_v128_bf16"
                                   : "gdn_conv_recurrent_update_k128_v128";
    const char* fused_nm = is_tree ? "gdn_conv_recurrent_update_had_tree_k128_v128_bf16"
                                   : "gdn_conv_recurrent_update_had_k128_v128_bf16";
    const RadKernelInfo *kp = nullptr, *kh = nullptr;
    for (int i = 0; i < rows(); ++i) {
        const RadKernelInfo* k = row_at(i);
        if (!k || !k->name) continue;
        if (!std::strcmp(k->name, plain_nm)) kp = k;
        if (!std::strcmp(k->name, fused_nm)) kh = k;
    }
    auto qfn = (Launch)dlsym(g_h, "r3d_rad_had_quant_act_i8g");
    if (!kp || !kh || !qfn) { fail("%s: a row or the quantiser is missing", tag); return; }
    const RadOpSchema* sP = find_schema(kp->op);
    const RadOpSchema* sH = find_schema(kh->op);
    if (!sH || (is_tree && !sP)) { fail("%s: no schema for %s", tag, kh->op); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    CaseGuard gA, gA2, gB, gC;
    Case &cA = gA.c, &cA2 = gA2.c, &cB = gB.c, &cC = gC.c;
    if (build_gdn_conv_recurrent(cA, is_tree ? sP : sH) || build_gdn_conv_recurrent(cB, sH) ||
        (!is_tree && (build_gdn_conv_recurrent(cC, sH) || build_gdn_conv_recurrent(cA2, sH)))) {
        fail("%s: the builder failed", tag); return;
    }
    const int nt = is_tree ? 19 : 18;
    const long long T = (long long)cB.t[15].shape[0], H = (long long)cB.t[15].shape[1];
    const long long V = (long long)cB.t[15].shape[2];
    const size_t qn = (size_t)(T * H * V), sn = (size_t)(T * H * V / GRP);

    R3dDevBuf dq_buf, ds_buf, sc_buf;
    RadTensor qA{}, sA{};
    if (is_tree) {
        if (!dq_buf.alloc(qn) || !ds_buf.alloc(sn * sizeof(float))) {
            fail("%s: hipMalloc/hipMemset failed", tag); return;
        }
        qA = dense(dq_buf.p, RAD_I8, T, H * V);
        sA = dense(ds_buf.p, RAD_F32, T, H * V / GRP);
    } else {
        qA = cA.t[16]; sA = cA.t[17];
        cA.t[16] = RadTensor{}; cA.t[17] = RadTensor{};
    }
    const int rcA = launch_nosync(kp->launch, cA.t, nt, cA.p, cA.n_p);
    RadTensor oA = cA.t[15];
    if (is_tree || GRP == 256) oA = dense(oA.data, oA.dtype, T, H * V);
    const RadTensor qt[3] = { oA, qA, sA };
    const int rcQ = launch_nosync(qfn, qt, 3, { pi("group", GRP) });

    cB.p[cB.n_p++] = pi("group", GRP);
    const int rcB = launch_nosync(kh->launch, cB.t, nt, cB.p, cB.n_p);

    int rcA2 = 0, rcC = 0;
    if (!is_tree) {
        cA2.t[16] = RadTensor{}; cA2.t[17] = RadTensor{};
        rcA2 = launch_nosync(kp->launch, cA2.t, nt, cA2.p, cA2.n_p);
        cC.t[15] = RadTensor{};
        cC.p[cC.n_p++] = pi("group", GRP);
        cC.p[cC.n_p++] = pi("n_head_v", 4);
        RadArgs aC{ cC.t, nt, cC.p, cC.n_p, nullptr, 0, nullptr, 0, 1 };
        const int64_t need = kh->scratch(&aC);
        if (need != 4096) { fail("%s: scratch is %lld bytes, not 4096", tag, (long long)need); return; }
        if (!sc_buf.alloc((size_t)need, false)) {
            fail("%s: hipMalloc(%lld) failed", tag, (long long)need); return;
        }
        rcC = launch_nosync(kh->launch, cC.t, nt, cC.p, cC.n_p, sc_buf.p, need);
    }

    const int sync = (int)hipDeviceSynchronize();
    if (sync != 0) fail("%s: hipDeviceSynchronize returned %d", tag, sync);
    if (rcA || rcA2 || rcQ || rcB || rcC)
        fail("%s: a launch returned %d %d %d %d %d", tag, rcA, rcA2, rcQ, rcB, rcC);

    auto cmp = [&](const char* what, const RadTensor& x, const RadTensor& y) {
        const size_t bytes = tensor_bytes(x);
        const long long d = dev_byte_diffs(x.data, y.data, bytes);
        if (d < 0) fail("%s: %s copy failed", tag, what);
        else if (d) fail("%s: %s differs in %lld of %zu bytes", tag, what, d, bytes);
        else ok("%s: %s identical", tag, what);
    };
    if (!is_tree) {
        cmp("A2 o", cA2.t[15], cA.t[15]);
        cmp("A2 state", cA2.t[9], cA.t[9]);
        cmp("A2 conv_state", cA2.t[3], cA.t[3]);
    }
    cmp(is_tree ? "o" : "B o", cB.t[15], cA.t[15]);
    cmp(is_tree ? "o_q" : "B o_q", cB.t[16], qA);
    cmp(is_tree ? "o_scale" : "B o_scale", cB.t[17], sA);
    cmp(is_tree ? "state" : "B state", cB.t[9], cA.t[9]);
    cmp(is_tree ? "conv_state" : "B conv_state", cB.t[3], cA.t[3]);
    if (!is_tree) {
        cmp("C o_q", cC.t[16], qA);
        cmp("C o_scale", cC.t[17], sA);
        cmp("C state", cC.t[9], cA.t[9]);
        cmp("C conv_state", cC.t[3], cA.t[3]);
    }

    /* A quantiser that never ran leaves every scale at zero; the codes would then be zero too. */
    std::vector<float> hsb(sn);
    if (hipMemcpy(hsb.data(), cB.t[17].data, sn * sizeof(float), hipMemcpyDeviceToHost) != hipSuccess) {
        fail("%s: the o_scale copy failed", tag);
    } else {
        int bad = 0, nz = 0;
        for (float v : hsb) { if (!std::isfinite(v) || v <= 0.0f) ++bad; nz += (v != 0.0f); }
        if (bad) fail("%s: %d of o_scale are not finite and positive", tag, bad);
        else if (!nz) fail("%s: o_scale is all zero", tag);
        else ok("%s: o_scale is finite and positive", tag);
    }
    if (!is_tree) {
        std::vector<uint8_t> hq(qn);
        if (hipMemcpy(hq.data(), qA.data, qn, hipMemcpyDeviceToHost) != hipSuccess)
            fail("%s: the o_q copy failed", tag);
        else {
            int nz = 0;
            for (uint8_t v : hq) nz += (v != 0);
            if (!nz) fail("%s: A's o_q is all zero", tag);
            else ok("%s: A's o_q has %d non-zero bytes", tag, nz);
        }
    }
#endif
}
static void check_gdn_conv_recurrent_had_numerics() {
    gdn_had_numerics_common(128, false);
    gdn_had_numerics_common(256, false);
}
static void check_gdn_conv_recurrent_had_tree_numerics() {
    gdn_had_numerics_common(128, true);
    gdn_had_numerics_common(256, true);
}

/* ---- gdn_conv_recurrent_update_tree, by value ---------------------------------------------------
 * The tree fold is anchor-only: six state-index columns a sequence (three anchor pages, three
 * factor copies), the committed state in one slot and this step's replay factors in the next. Two
 * cases, each on fresh buffers from the seeded builder above.
 * (a) `spec_parent` all -2 is an ordinary causal row: the tree row must agree with the non-tree
 *     anchor chain on `o` to 2e-2 and leave the same conv-window bytes.
 * (b) a heap tree over the block (`parent[t] = (t-1)/2`) must agree with libref's
 *     ref_gdn_conv_recurrent_update_tree on `o` to 2e-2, leave the same conv-window bytes, and
 *     leave the committed state's slot byte for byte: the anchor form does not commit a tree
 *     step, so that slot holds the step's start state on both sides, while the factor slot holds
 *     this step's records, whose k normalisation the two sides sum in different orders (reported,
 *     not compared byte for byte). */
static void check_gdn_conv_recurrent_tree_numerics() {
    std::printf("== gdn_conv_recurrent_update_tree against the anchor chain and libref, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    std::string path(g_plugin);
    const size_t slash = path.find_last_of('/');
    path = (slash == std::string::npos ? std::string() : path.substr(0, slash + 1)) + "libref.so";
    void* h = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!h) { skip("no reference library at %s (%s)", path.c_str(), dlerror()); return; }
    struct DlClose { void* p; ~DlClose() { if (p) dlclose(p); } } hg{ h };
    auto refn = (Launch)dlsym(h, "ref_gdn_conv_recurrent_update_tree");
    if (!refn) { skip("libref declares no ref_gdn_conv_recurrent_update_tree"); return; }
    auto find_row = [&](const char* nm) -> const RadKernelInfo* {
        for (int i = 0; i < rows(); ++i)
            if (row_at(i) && row_at(i)->name && !std::strcmp(row_at(i)->name, nm)) return row_at(i);
        return nullptr;
    };
    const RadKernelInfo* rt = find_row("gdn_conv_recurrent_update_tree_k128_v128_bf16");
    const RadKernelInfo* rp = find_row("gdn_conv_recurrent_update_k128_v128");
    if (!rt || !rp) { fail("gdn_conv_recurrent tree: a row is missing"); return; }
    const RadOpSchema* s = find_schema(rt->op);
    if (!s) { fail("gdn_conv_recurrent tree: no schema for %s", rt->op); return; }

    CaseGuard gA, gB, gC;
    Case &cA = gA.c, &cB = gB.c, &cC = gC.c;
    if (build_gdn_conv_recurrent(cA, s) || build_gdn_conv_recurrent(cB, s) ||
        build_gdn_conv_recurrent(cC, s)) {
        fail("gdn_conv_recurrent tree: the builder failed"); return;
    }
    /* (a) every row continues from the one before. */
    const long long T4 = (long long)cB.t[18].shape[0];
    std::vector<int32_t> all2((size_t)T4, -2);
    if (hipMemcpy(cB.t[18].data, all2.data(), (size_t)T4 * sizeof(int32_t),
                  hipMemcpyHostToDevice) != hipSuccess) {
        fail("gdn_conv_recurrent tree: the parent copy failed"); return;
    }
    const int rcA = launch_nosync(rp->launch, cA.t, 19, cA.p, cA.n_p);
    const int rcB = launch_nosync(rt->launch, cB.t, 19, cB.p, cB.n_p);

    /* (b) libref on host copies of the same (still unlaunched) operands. */
    std::vector<std::vector<uint8_t>> hst(19);
    RadTensor th[19] = {};
    for (int o = 0; o < 19; ++o) {
        const RadTensor& t = cC.t[o];
        if (!t.data) continue;
        hst[o].resize(tensor_bytes(t));
        if (hipMemcpy(hst[o].data(), t.data, hst[o].size(), hipMemcpyDeviceToHost) != hipSuccess) {
            fail("gdn_conv_recurrent tree: an operand copy failed"); return;
        }
        th[o] = t; th[o].data = hst[o].data();
    }
    const int rrc = launch_nosync(refn, th, 19, cC.p, cC.n_p);
    const int rcC = launch_nosync(rt->launch, cC.t, 19, cC.p, cC.n_p);
    const int sync = (int)hipDeviceSynchronize();
    if (sync != 0) fail("gdn_conv_recurrent tree: hipDeviceSynchronize returned %d", sync);
    if (rcA || rcB || rcC || rrc)
        fail("gdn_conv_recurrent tree: a launch returned chain %d, tree %d, tree %d, ref %d",
             rcA, rcB, rcC, rrc);

    auto fetch8 = [&](const RadTensor& t) {
        std::vector<uint8_t> v(tensor_bytes(t));
        if (hipMemcpy(v.data(), t.data, v.size(), hipMemcpyDeviceToHost) != hipSuccess) v.clear();
        return v;
    };
    auto max_abs_bf16 = [](const std::vector<uint8_t>& x, const void* y, size_t n) {
        double mx = 0; long long nan = 0;
        const uint16_t* a0 = (const uint16_t*)x.data();
        const uint16_t* b0 = (const uint16_t*)y;
        for (size_t i = 0; i < n; ++i) {
            const double u = bf16_to_f32(a0[i]), w = bf16_to_f32(b0[i]);
            if (!(u == u) || !(w == w)) { ++nan; continue; }
            mx = std::max(mx, std::fabs(u - w));
        }
        return std::make_pair(mx, nan);
    };
    auto cmp_bytes = [&](const char* what, const RadTensor& x, const void* y, size_t bytes) {
        const std::vector<uint8_t> a0 = fetch8(x);
        if (a0.empty()) { fail("gdn_conv_recurrent tree: %s copy failed", what); return; }
        long long d = 0;
        for (size_t i = 0; i < bytes; ++i) d += (a0[i] != ((const uint8_t*)y)[i]);
        if (d) fail("gdn_conv_recurrent tree: %s differs in %lld of %zu bytes", what, d, bytes);
        else ok("gdn_conv_recurrent tree: %s identical", what);
    };

    /* (a) the chain, to rounding. */
    {
        const std::vector<uint8_t> oa = fetch8(cA.t[15]), ob = fetch8(cB.t[15]);
        const size_t n = tensor_bytes(cA.t[15]) / 2;
        if (oa.empty() || ob.empty()) fail("gdn_conv_recurrent tree: an `o` copy failed");
        else {
            const auto m = max_abs_bf16(ob, oa.data(), n);
            if (m.second) fail("(a) causal tree: %lld of %zu outputs are NaN", m.second, n);
            else if (m.first <= 2e-2) ok("(a) causal tree against the anchor chain: max abs diff %.3g", m.first);
            else fail("(a) causal tree against the anchor chain: max abs diff %.3g (tolerance 2e-2)",
                      m.first);
        }
        const std::vector<uint8_t> ca = fetch8(cA.t[3]);
        if (!ca.empty()) cmp_bytes("(a) conv_state", cB.t[3], ca.data(), ca.size());
    }

    /* (b) libref, to rounding; the committed slot byte for byte. */
    {
        const std::vector<uint8_t> ob = fetch8(cC.t[15]);
        const size_t n = tensor_bytes(cC.t[15]) / 2;
        if (ob.empty()) fail("gdn_conv_recurrent tree: the `o` copy failed");
        else {
            const auto m = max_abs_bf16(ob, hst[15].data(), n);
            if (m.second) fail("(b) heap tree: %lld of %zu outputs are NaN", m.second, n);
            else if (m.first <= 2e-2) ok("(b) heap tree against libref: max abs diff %.3g", m.first);
            else fail("(b) heap tree against libref: max abs diff %.3g (tolerance 2e-2)", m.first);
        }
        cmp_bytes("(b) conv_state", cC.t[3], hst[3].data(), hst[3].size());
        const RadTensor& st = cC.t[9];
        const size_t slot = (size_t)st.shape[1] * (size_t)st.shape[2] * (size_t)st.shape[3] *
                            dt_bytes(st.dtype);
        cmp_bytes("(b) committed state", st, hst[9].data(), slot);
        const std::vector<uint8_t> sb = fetch8(st);
        long long fd = 0;
        for (size_t i = slot; i < sb.size() && i < hst[9].size(); ++i)
            fd += (sb[i] != hst[9][i]);
        if (fd) ok("(b) the factor slot's records differ in %lld of %zu bytes (k's normalisation "
                   "sums in a different order here and in libref)", fd, hst[9].size() - slot);
        else ok("(b) the factor slot's records are byte-identical too");
    }
#endif
}

/* ---- the int8 trunk, by value -------------------------------------------------------------------
 * had_quant_act_i8g and gemm_nt_q at i8a8 against host mirrors of libref's arithmetic
 * (had_quant_act_q8 / q8_group, quant_dot). The quantiser's scale must be amax / 127 of the
 * unnormalised transform and 1 for an all-zero group; a code may sit one step from the mirror's
 * where the device's reciprocal differs in its last place. The GEMM's group term is
 * (sub * a_scale[m, g]) * b_scale[n, g], each product rounded, groups ascending, one bf16 store,
 * and the device's output is compared bit for bit. */
static void check_i8a8_numerics() {
    std::printf("== the int8 trunk (had_quant_act_i8g, gemm_nt_q i8a8, and IQ8R's group 256), by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto qfn = (Launch)dlsym(g_h, "r3d_rad_had_quant_act_i8g");
    auto gfn = (Launch)dlsym(g_h, "r3d_rad_gemm_nt_q_i8a8");
    if (!qfn || !gfn) { fail("an int8 trunk entry point is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x18A8u); auto rnd = [&]() { return rng.next_u16_sym(); };

    struct HG { long long n, grp; };
    for (const HG& hg : { HG{128, 128}, HG{2048, 128}, HG{7680, 128}, HG{256, 256}, HG{2048, 256},
                          HG{7680, 256} }) {
        const long long n = hg.n, GW = hg.grp;
        const long long M = 3, G = n / GW;
        char what[96];
        std::snprintf(what, sizeof(what), "had_quant_act_i8g, n %lld, group %lld, 3 rows", n, GW);
        std::vector<uint16_t> x((size_t)(M * n));
        for (size_t i = 0; i < x.size(); ++i) x[i] = f32_to_bf16(rnd() * ((i % 97) == 0 ? 40.0f : 3.0f));
        if (G > 1) for (long long i = 0; i < GW; ++i) x[(size_t)(n + GW + i)] = 0;   /* row 1, group 1: all zero */
        std::vector<int8_t> q0((size_t)(M * n), (int8_t)0x55);
        std::vector<float> s0((size_t)(M * G), -1.0f);
        Dev dv;
        RadTensor t[3] = { dense(dv.put_vec(x), RAD_BF16, M, n),
                           dense(dv.put_vec(q0), RAD_I8, M, n),
                           dense(dv.put_vec(s0), RAD_F32, M, G) };
        std::vector<RadParam> p = { pi("M", M), pi("n", n), pi("group", GW), ps("dtype", "bf16") };
        const int rc = launch_sync(qfn, t, 3, p);
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        std::vector<int8_t> q(q0.size());
        std::vector<float> sc(s0.size());
        StDevScope::get_into(t[1].data, q);
        StDevScope::get_into(t[2].data, sc);
        long long off1 = 0, worse = 0, sbad = 0;
        for (long long r = 0; r < M; ++r)
            for (long long g = 0; g < G; ++g) {
                float v[256];
                for (long long i = 0; i < GW; ++i) v[i] = bf16_to_f32(x[(size_t)(r * n + g * GW + i)]);
                for (long long hb = 0; hb < GW / 128; ++hb) {   /* each half rotated on its own */
                    float* w = v + hb * 128;
                    for (int h = 1; h < 128; h <<= 1)
                        for (int i = 0; i < 128; i += 2 * h)
                            for (int j = i; j < i + h; ++j) {
                                const float u = w[j], z = w[j + h];
                                w[j] = u + z; w[j + h] = u - z;
                            }
                }
                float amax = 0.0f;
                for (long long i = 0; i < GW; ++i) amax = std::max(amax, std::fabs(v[i]));
                const float want = amax > 0.0f ? amax * (1.0f / 127.0f) : 1.0f, inv = 1.0f / want;
                if (sc[(size_t)(r * G + g)] != want) ++sbad;
                for (long long i = 0; i < GW; ++i) {
                    float c = v[i] * inv;
                    c = c > 127.0f ? 127.0f : (c < -127.0f ? -127.0f : c);
                    const long long d = std::llabs((long long)std::nearbyint(c) -
                                                   (long long)q[(size_t)(r * n + g * GW + i)]);
                    if (d == 1) ++off1; else if (d > 1) ++worse;
                }
            }
        if (sbad == 0 && worse == 0 && off1 * 1000 <= M * n)
            ok("%s: every scale exact, %lld of %lld codes one step off", what, off1, M * n);
        else
            fail("%s: %lld scales differ, %lld codes one step off, %lld further", what, sbad, off1, worse);
    }

    /* gemm_nt_q i8a8, bit for bit. Four host mirrors of an output: the reference's (two rounded
     * multiplies, then the add, groups ascending: quant_dot), a fused one (the add takes the
     * unrounded product, what a v_fmac does), the other scale order ((sub * b_scale) * a_scale)
     * and the reference's terms summed from the last group down. The device must equal the first
     * on every output. Each case counts the outputs the other three would move. Random codes
     * seldom land on a rounding boundary (a handful of outputs in a few hundred thousand), so the
     * rounding and the order are carried by three constructed cells, each run on every kernel
     * (M <= 16, 17 to 127, the tile from 128) and each required to be moved on every output by
     * the mirror it is for: a pass of a cell says the case could have failed. The volatile
     * temporaries keep the host's own compiler from fusing the mirror. */
    auto term = [](float acc, int32_t sub, float sa, float sb, int mode) -> float {
        if (mode == 2) { volatile float u = (float)sub * sb; volatile float q = u * sa; return acc + q; }
        volatile float u = (float)sub * sa;
        if (mode == 1) return std::fma((float)u, sb, acc);
        volatile float q = u * sb;
        return acc + q;
    };
    /* The order cell's scales: group 0 leaves exactly -16129, group 1 adds about +16129, so the
     * sum is the last places of group 1's product. Searched, not typed: a pair is kept only when
     * the fused mirror and the swapped mirror both store a bf16 other than the reference's. */
    float o_sa = 0.0f; uint16_t o_sb = 0; bool o_found = false;
    for (int i = 0; i < 200000 && !o_found; ++i) {
        const uint16_t sbw = f32_to_bf16(0.75f + (rnd() + 0.5f) * 0.75f);
        const float sb = bf16_to_f32(sbw);
        float sa = 1.0f / sb;
        const int steps = (int)std::lrint(rnd() * 16.0f);
        for (int j = 0; j < std::abs(steps); ++j) sa = std::nextafter(sa, steps > 0 ? 4.0f : 0.0f);
        uint16_t r[3];
        for (int mode = 0; mode < 3; ++mode)
            r[mode] = f32_to_bf16(term(term(0.0f, -16129, 1.0f, 1.0f, mode), 16129, sa, sb, mode));
        if (r[0] != r[1] && r[0] != r[2]) { o_sa = sa; o_sb = sbw; o_found = true; }
    }
    if (!o_found) fail("gemm_nt_q i8a8: no scale pair separates the three mirrors (the order cell cannot be built)");

    /* cell: 0 random, 1 fused-add, 2 scale order, 3 group order. nt 0 launches the kernels'
     * plain-load instantiation (the row has no tune axis, so an engine launch is always nt 1). */
    struct G8 { long long M, N, K; int pad; int cell; int nt = 1; int grp = 128; };
    for (const G8& c : { G8{ 1, 1, 128, 0, 0 },     G8{ 1, 143, 256, 1, 0 },   G8{ 5, 512, 2048, 0, 0 },
                         G8{ 16, 17, 384, 1, 0, 0 }, G8{ 16, 128, 7680, 0, 0 }, G8{ 17, 127, 256, 0, 0, 0 },
                         G8{ 33, 129, 2048, 1, 0 }, G8{ 127, 257, 128, 0, 0 }, G8{ 128, 143, 384, 1, 0 },
                         G8{ 129, 17, 2048, 0, 0 }, G8{ 257, 129, 256, 1, 0 }, G8{ 300, 144, 384, 0, 0 },
                         G8{ 128, 1, 128, 0, 0 },   G8{ 255, 130, 256, 1, 0, 0 }, G8{ 256, 128, 7680, 0, 0 },
                         G8{ 130, 131, 7680, 1, 0 }, G8{ 513, 255, 384, 0, 0 },
                         G8{ 1, 17, 256, 0, 1 },    G8{ 33, 143, 256, 1, 1 },  G8{ 257, 143, 256, 0, 1 },
                         G8{ 16, 17, 256, 1, 2 },   G8{ 33, 17, 256, 1, 2 },   G8{ 129, 17, 256, 1, 2 },
                         G8{ 5, 17, 384, 0, 3 },    G8{ 33, 17, 384, 1, 3 },   G8{ 129, 143, 384, 1, 3 },
                         G8{ 1, 16, 256, 0, 0, 1, 256 },  G8{ 5, 48, 768, 1, 0, 1, 256 },
                         G8{ 16, 128, 2048, 0, 0, 1, 256 }, G8{ 17, 32, 512, 0, 0, 0, 256 },
                         G8{ 33, 144, 512, 1, 0, 1, 256 }, G8{ 64, 16, 7680, 0, 0, 1, 256 },
                         G8{ 65, 17, 512, 0, 0, 1, 256 },  G8{ 127, 143, 768, 1, 0, 0, 256 },
                         G8{ 128, 143, 768, 1, 0, 1, 256 }, G8{ 129, 17, 2048, 0, 0, 1, 256 },
                         G8{ 300, 144, 512, 1, 0, 0, 256 }, G8{ 257, 129, 7680, 0, 0, 1, 256 } }) {
        if (c.cell == 2 && !o_found) continue;
        const long long G = c.K / c.grp;
        /* a's padded pitch is 12 mod 16: the rows start at every 4-byte phase of a 16-byte load. */
        const long long a_ld = c.K + (c.pad ? 12 : 0), as_ld = G + (c.pad ? 3 : 0);
        const long long bs_ld = G + (c.pad ? 5 : 0), y_ld = c.N + (c.pad ? 7 : 0);
        char what[144];
        std::snprintf(what, sizeof(what), "gemm_nt_q i8a8, M %lld N %lld K %lld%s%s%s%s", c.M, c.N, c.K,
                      c.pad ? ", padded pitches" : "", c.nt ? "" : ", nt 0",
                      c.cell == 1 ? ", the fused-add cell" : c.cell == 2 ? ", the order cell"
                      : c.cell == 3 ? ", the group-order cell" : "",
                      c.grp == 256 ? ", group 256" : "");
        std::vector<int8_t> a8((size_t)(c.M * a_ld), (int8_t)0x55), b8((size_t)(c.N * c.K));
        std::vector<float> as((size_t)(c.M * as_ld), std::nanf(""));
        /* y has a guard row before its first row and one after its last: a store guard off by a
         * row writes there, where the pitch canaries of the M rows do not look. y's canary is a
         * finite word, not the NaN the scale padding holds: a stray store of a value computed from
         * that padding would be the same NaN word and go unseen. */
        const uint16_t kYCanary = 0x5a5au;
        std::vector<uint16_t> bs((size_t)(c.N * bs_ld), 0x7fc0u), y0((size_t)((c.M + 2) * y_ld), kYCanary);
        auto A = [&](long long m, long long k) -> int8_t& { return a8[(size_t)(m * a_ld + k)]; };
        auto B = [&](long long n, long long k) -> int8_t& { return b8[(size_t)(n * c.K + k)]; };
        auto AS = [&](long long m, long long g) -> float& { return as[(size_t)(m * as_ld + g)]; };
        auto BS = [&](long long n, long long g) -> uint16_t& { return bs[(size_t)(n * bs_ld + g)]; };
        if (c.cell == 0) {
            /* Random codes over the whole int8 range, a saturated group on one row and one
             * column (sub = 127 * -128 * 128), an all-zero group, and scales that step 2^6
             * between neighbouring groups, so a scale read from the group beside is far off. */
            auto code = [&]() { const float u = rnd(); return (rng.s & 0x3f00u) == 0 ? (int8_t)-128 : (int8_t)std::lrint(u * 254.0f); };
            for (long long m = 0; m < c.M; ++m) for (long long k = 0; k < c.K; ++k) A(m, k) = code();
            for (long long n = 0; n < c.N; ++n) for (long long k = 0; k < c.K; ++k) B(n, k) = code();
            if (G > 1) for (long long k = c.grp; k < 2 * c.grp; ++k) { A(0, k) = 127; B(0, k) = -128; }
            if (c.M > 2) for (long long k = 0; k < c.grp; ++k) A(2, k) = 0;
            for (long long m = 0; m < c.M; ++m) for (long long g = 0; g < G; ++g)
                AS(m, g) = (0.002f + (rnd() + 0.5f) * 0.02f) * ((g & 1) ? 64.0f : 1.0f);
            for (long long n = 0; n < c.N; ++n) for (long long g = 0; g < G; ++g)
                BS(n, g) = f32_to_bf16((0.0005f + (rnd() + 0.5f) * 0.004f) * ((g & 1) ? 1.0f / 64.0f : 1.0f));
        } else if (c.cell == 3) {
            /* Three groups: 2^25, then -2^25, then 1 (64 * 64 = 2^12 with an activation scale of
             * 2^13; the weight's scale 1). Ascending, the first two cancel and 1 is stored (0x3f80);
             * from the last group down, 1 - 2^25 rounds to -2^25 and 0 is stored. */
            for (long long m = 0; m < c.M; ++m) for (long long k = 0; k < c.K; ++k) A(m, k) = 0;
            for (long long m = 0; m < c.M; ++m) {
                A(m, 0) = 64; A(m, 128) = 64; A(m, 256) = 1;
                AS(m, 0) = 8192.0f; AS(m, 1) = 8192.0f; AS(m, 2) = 1.0f;
            }
            for (long long n = 0; n < c.N; ++n) {
                B(n, 0) = 64; B(n, 128) = -64; B(n, 256) = 1;
                for (long long g = 0; g < G; ++g) BS(n, g) = 0x3f80u;
            }
        } else {
            /* One code pair a group. The fused-add cell: 1 from group 0, then 6710989 * 2^-31 * 1.25,
             * whose rounded product is 2^-8 + 2^-24: the sum ties to 1 + 2^-8 and stores 0x3f80, while
             * the unrounded product sits above the tie and stores 0x3f81. The order cell: see o_sa. */
            for (long long m = 0; m < c.M; ++m) for (long long k = 0; k < c.K; ++k) A(m, k) = 0;
            const int8_t a0 = c.cell == 1 ? 1 : 127, b0 = c.cell == 1 ? 1 : -127, b1 = c.cell == 1 ? 1 : 127;
            for (long long m = 0; m < c.M; ++m) {
                A(m, 0) = a0; A(m, 128) = a0;
                AS(m, 0) = 1.0f; AS(m, 1) = c.cell == 1 ? std::ldexp(6710989.0f, -31) : o_sa;
            }
            for (long long n = 0; n < c.N; ++n) {
                B(n, 0) = b0; B(n, 128) = b1;
                BS(n, 0) = 0x3f80u; BS(n, 1) = c.cell == 1 ? (uint16_t)0x3fa0u : o_sb;
            }
        }
        Dev dv;
        auto pitched = [](void* d, uint32_t dt, long long r, long long cols, long long ld) {
            RadTensor t = dense(d, dt, r, cols); t.stride[0] = ld; return t; };
        void* yd = dv.put_vec(y0);
        RadTensor t[7] = { pitched(dv.put_vec(a8), RAD_I8, c.M, c.K, a_ld),
                           pitched(dv.put_vec(as), RAD_F32, c.M, G, as_ld),
                           dense(dv.put_vec(b8), RAD_I8, c.N, c.K),
                           pitched(dv.put_vec(bs), RAD_BF16, c.N, G, bs_ld),
                           pitched(yd ? (char*)yd + y_ld * 2 : nullptr, RAD_BF16, c.M, c.N, y_ld),
                           RadTensor{}, RadTensor{} };
        if (!yd) { fail("%s: no device memory for y", what); continue; }
        std::vector<RadParam> p = { pi("M", c.M), pi("N", c.N), pi("K", c.K), pi("group", c.grp),
                                    ps("dtype", c.grp == 256 ? "i8a8h" : "i8a8") };
        if (!c.nt) p.push_back(pi("nt", 0));
        const int rc = launch_sync(gfn, t, 7, p);
        if (rc != 0) { fail("%s: the launch returned %d", what, rc); continue; }
        auto yg = StDevScope::get_vec<uint16_t>((char*)t[4].data - y_ld * 2, y0.size());
        const uint16_t* y = yg.data() + y_ld;
        long long bad = 0, fused = 0, swapped = 0, reversed = 0, canary = 0, guard = 0, bm = -1, bn = -1;
        for (long long i = 0; i < y_ld; ++i) guard += (yg[(size_t)i] != kYCanary) + (y[(size_t)(c.M * y_ld + i)] != kYCanary);
        std::vector<int32_t> subs((size_t)G);
        uint16_t bgot = 0, bwant = 0;
        for (long long m = 0; m < c.M; ++m) {
            for (long long n = 0; n < c.N; ++n) {
                float acc[3] = { 0.0f, 0.0f, 0.0f };
                for (long long g = 0; g < G; ++g) {
                    int32_t sub = 0;
                    for (long long k = g * c.grp; k < (g + 1) * c.grp; ++k) sub += (int32_t)A(m, k) * (int32_t)B(n, k);
                    subs[(size_t)g] = sub;
                    for (int mode = 0; mode < 3; ++mode)
                        acc[mode] = term(acc[mode], sub, AS(m, g), bf16_to_f32(BS(n, g)), mode);
                }
                float rev = 0.0f;
                for (long long g = G - 1; g >= 0; --g) rev = term(rev, subs[(size_t)g], AS(m, g), bf16_to_f32(BS(n, g)), 0);
                const uint16_t want = f32_to_bf16(acc[0]), got = y[(size_t)(m * y_ld + n)];
                if (f32_to_bf16(acc[1]) != want) ++fused;
                if (f32_to_bf16(acc[2]) != want) ++swapped;
                if (f32_to_bf16(rev) != want) ++reversed;
                if (got != want) { if (!bad) { bm = m; bn = n; bgot = got; bwant = want; } ++bad; }
            }
            for (long long n = c.N; n < y_ld; ++n) if (y[(size_t)(m * y_ld + n)] != kYCanary) ++canary;
        }
        const long long nout = c.M * c.N;
        if ((c.cell == 1 && fused != nout) || (c.cell == 2 && (fused != nout || swapped != nout)) ||
            (c.cell == 3 && reversed != nout))
            fail("%s: the cell does not discriminate (a fused add moves %lld of %lld outputs, the other "
                 "scale order %lld, the other group order %lld)", what, fused, nout, swapped, reversed);
        else if (bad || canary || guard)
            fail("%s: %lld of %lld outputs differ from the reference (first at m %lld n %lld: 0x%04x, "
                 "want 0x%04x), %lld written past a row's end, %lld in the guard rows", what, bad, nout, bm, bn,
                 bgot, bwant, canary, guard);
        else
            ok("%s: %lld outputs bit-identical to the reference; a fused add would move %lld, the other "
               "scale order %lld, the other group order %lld", what, nout, fused, swapped, reversed);
    }
#endif
}

/* ---- a plain weight the host cannot read -------------------------------------------------------
 * The engine maps weights through its own pool (core/device/aql.cpp), and on an integrated GPU (a
 * Radeon 860M) the host cannot read those pages, where hipMalloc's can be. Until 2026-11-18
 * rad_gemm_run looked for a joined-planes header through every weight's address on the host, so
 * the first prefill GEMM of a bf16 model faulted there, while this selftest, whose weights come
 * from hipMalloc, passed. This case maps the weight with HIP's virtual memory calls and grants
 * access to the device only; the host's read is caught (SIGSEGV) and reported as a FAIL. */
#ifdef RAD_HAVE_HIP
namespace devw {

sigjmp_buf g_jb;
volatile sig_atomic_t g_armed = 0;
void on_segv(int) { if (g_armed) siglongjmp(g_jb, 1); signal(SIGSEGV, SIG_DFL); raise(SIGSEGV); }

/* fn() with SIGSEGV caught: 1 when it faulted, else 0 and *rc its return. */
template <class F> int guarded(F fn, int* rc) {
    struct sigaction sa{}, old{};
    sa.sa_handler = on_segv; sigemptyset(&sa.sa_mask);
    sigaction(SIGSEGV, &sa, &old);
    int faulted = 0;
    if (sigsetjmp(g_jb, 1) == 0) { g_armed = 1; *rc = fn(); }
    else faulted = 1;
    g_armed = 0;
    sigaction(SIGSEGV, &old, nullptr);
    return faulted;
}

struct DeviceOnly {
    void* p = nullptr; size_t size = 0; hipMemGenericAllocationHandle_t h{}; int stage = 0;
    ~DeviceOnly() {
        if (stage >= 3) (void)hipMemUnmap(p, size);
        if (stage >= 2) (void)hipMemAddressFree(p, size);
        if (stage >= 1) (void)hipMemRelease(h);
    }
    /* 0, or the failing call's status */
    int map(size_t bytes) {
        hipMemAllocationProp prop{};
        prop.type = hipMemAllocationTypePinned;
        prop.location.type = hipMemLocationTypeDevice; prop.location.id = 0;
        size_t g = 0;
        if (int e = hipMemGetAllocationGranularity(&g, &prop, hipMemAllocationGranularityMinimum)) return e;
        if (!g) return -1;
        size = (bytes + g - 1) / g * g;
        if (int e = hipMemCreate(&h, size, &prop, 0)) return e;
        stage = 1;
        if (int e = hipMemAddressReserve(&p, size, 0, nullptr, 0)) return e;
        stage = 2;
        if (int e = hipMemMap(p, size, 0, h, 0)) return e;
        stage = 3;
        hipMemAccessDesc ad{};
        ad.location.type = hipMemLocationTypeDevice; ad.location.id = 0;
        ad.flags = hipMemAccessFlagsProtReadWrite;
        if (int e = hipMemSetAccess(p, size, &ad, 1)) return e;
        return 0;
    }
};

}  // namespace devw
static void run_gemm_bf16_case(moenum::Launch fn, StLcg32& rng, long long M, long long N,
                               long long K, const char* label, bool dev_only) {
    using namespace moenum;
    using namespace devw;
    std::vector<uint16_t> x((size_t)(M * K)), w((size_t)(N * K)), ynan((size_t)(M * N), 0x7fc0u);
    for (auto& v : x) v = rng.next_bf16(2.0f);
    for (auto& v : w) v = rng.next_bf16(1.0f);
    DeviceOnly dw;
    Dev dv;
    void* wp = nullptr;
    if (dev_only) {
        if (int e = dw.map(w.size() * 2)) {
            skip("HIP's virtual memory calls are not available here (status %d)", e); return;
        }
        if (hipMemcpy(dw.p, w.data(), w.size() * 2, hipMemcpyHostToDevice) != hipSuccess) {
            fail("copying the weight into device-only memory failed"); return;
        }
        int probe = 0;
        if (!guarded([&] { return (int)*(volatile const uint8_t*)dw.p; }, &probe)) {
            skip("the host can read device-only memory on this machine, so the case proves nothing here");
            return;
        }
        wp = dw.p;
    } else {
        wp = dv.put_vec(w);
    }
    const RadTensor t[3] = { dense(dv.put_vec(x), RAD_BF16, M, K),
                             dense(wp, RAD_BF16, N, K),
                             dense(dv.put_vec(ynan), RAD_BF16, M, N) };
    std::vector<RadParam> p = { pi("M", M), pi("N", N), pi("K", K), ps("dtype", "bf16") };
    RadArgs a{ t, 3, p.data(), (int)p.size(), nullptr, 0, nullptr, 0, 1 };
    int rc = 0;
    if (dev_only) {
        if (guarded([&] { return fn(&a, nullptr); }, &rc)) {
            fail("the shim read the weight's bytes on the host (SIGSEGV)"); return;
        }
    } else {
        rc = fn(&a, nullptr);
    }
    (void)hipDeviceSynchronize();
    if (rc != 0) { fail("%s: the launch returned %d", label, rc); return; }
    std::vector<uint16_t> y((size_t)(M * N));
    if (hipMemcpy(y.data(), t[2].data, y.size() * 2, hipMemcpyDeviceToHost) != hipSuccess) {
        fail("%s: copying y back failed", label); return;
    }
    std::vector<double> ref((size_t)(M * N));
    for (long long m = 0; m < M; ++m)
        for (long long n = 0; n < N; ++n) {
            double s = 0;
            for (long long k = 0; k < K; ++k)
                s += (double)bf16_to_f32(x[m * K + k]) * bf16_to_f32(w[n * K + k]);
            ref[m * N + n] = s;
        }
    compare(label, ref, y, 2e-3);
}
#endif

static void check_gemm_device_weight() {
    std::printf("== gemm_nt_bf16_tiled, a plain weight the host cannot read\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    auto fn = (moenum::Launch)dlsym(g_h, "r3d_rad_gemm_nt_bf16_tiled");
    if (!fn) { fail("r3d_rad_gemm_nt_bf16_tiled is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x6E3D17u);
    run_gemm_bf16_case(fn, rng, 32, 64, 128,
                       "gemm_nt_bf16_tiled, M 32 N 64 K 128, the weight device-only", true);
#endif
}

static void check_kv_store_i8_numerics() {
    std::printf("== kv_store_i8 against ref's kv_i8_put, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    using namespace moenum;
    auto fn = (Launch)sym_r3d_or_gen("r3d_rad_kv_store_i8");
    if (!fn) { fail("r3d_rad_kv_store_i8 is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    const long long M = 8, hd = 128, kvh = 2, bs = 8, nb = 3, row = 2 * hd + 4;
    const long long nbytes = nb * kvh * bs * row;
    StLcg32 rng(0x1A80u); auto rnd = [&]() { return rng.next_u16_sym(); };
    std::vector<uint16_t> k((size_t)(M * kvh * hd)), v((size_t)(M * kvh * hd));
    for (size_t i = 0; i < k.size(); ++i) k[i] = f32_to_bf16(rnd() * ((i % 97) == 0 ? 40.0f : 3.0f));
    for (size_t i = 0; i < v.size(); ++i) v[i] = f32_to_bf16(rnd() * ((i % 89) == 0 ? 30.0f : 2.0f));
    for (long long i = 0; i < hd; ++i) { k[(size_t)(3 * kvh * hd + i)] = 0; v[(size_t)(3 * kvh * hd + i)] = 0; }
    /* Distinct slots, a negative padding slot, and one past the cache's span (dropped). */
    const int32_t slots[M] = { 0, 9, -1, 23, 5, 100, 2, 17 };
    std::vector<uint8_t> zero(nbytes, 0xA5);
    Dev dv;
    void* dk = dv.put_vec(k);
    void* dvv = dv.put_vec(v);
    void* dsm = dv.put(slots, sizeof slots);
    void* dkv = dv.put_vec(zero);
    RadTensor kt = dense(dk, RAD_BF16, M, kvh * hd);
    RadTensor vt = dense(dvv, RAD_BF16, M, kvh * hd);
    RadTensor smt = vec(dsm, RAD_I32, M);
    RadTensor kvt{};
    kvt.data = dkv; kvt.dtype = RAD_I8; kvt.rank = 4;
    kvt.shape[0] = nb; kvt.shape[1] = kvh; kvt.shape[2] = bs; kvt.shape[3] = row;
    kvt.stride[0] = kvh * bs * row; kvt.stride[1] = bs * row; kvt.stride[2] = row; kvt.stride[3] = 1;
    RadTensor t[4] = { kt, vt, smt, kvt };
    const RadParam p[] = { pi("M", M), pi("head_dim", hd), pi("n_head_kv", kvh), pi("block_size", bs),
                           ps("kv_dtype", "i8") };
    const int rc = launch_sync(fn, t, 4, p, (int)(sizeof(p) / sizeof(p[0])));
    if (rc != 0) { fail("the launch returned %d", rc); return; }

    std::vector<uint8_t> got(nbytes);
    hipMemcpy(got.data(), dkv, nbytes, hipMemcpyDeviceToHost);

    /* Ref's kv_i8_put, from libref/ref_attn.cpp: absmax / 127 rounded to f16 (clamped at 515),
     * the codes round(x / scale) against the rounded scale, clamped to +-127. */
    std::vector<uint8_t> ref = zero;
    auto put = [&](long long cb, long long half, long long t, long long h) {
        const uint16_t* x = half ? v.data() : k.data();
        float am = 0.0f;
        for (long long d = 0; d < hd; ++d)
            am = std::fmax(am, std::fabs(bf16_to_f32(x[(size_t)((t * kvh + h) * hd + d)])));
        const uint16_t hs = f32_to_f16(std::fmin(am / 127.0f, 515.0f));
        const float sc = f16_to_f32(hs);
        for (long long d = 0; d < hd; ++d) {
            const float xf = bf16_to_f32(x[(size_t)((t * kvh + h) * hd + d)]);
            const float r = sc > 0.0f ? std::nearbyint(xf / sc) : 0.0f;
            ref[(size_t)(cb + half * hd + d)] =
                (uint8_t)(int8_t)(int)std::fmin(std::fmax(r, -127.0f), 127.0f);
        }
        std::memcpy(&ref[(size_t)(cb + 2 * hd + 2 * half)], &hs, 2);
    };
    for (long long ti = 0; ti < M; ++ti) {
        const int32_t s = slots[ti];
        if (s < 0 || s / bs >= nb) continue;
        const long long blk = s / bs, off = s % bs;
        for (long long h = 0; h < kvh; ++h) {
            const long long cb = ((blk * kvh + h) * bs + off) * row;
            put(cb, 0, ti, h);
            put(cb, 1, ti, h);
        }
    }
    /* Every byte of the mapped rows is checked by value (codes and f16 scales); a slot the store
     * must drop leaves its cache bytes untouched. */
    std::vector<double> rg, gg;
    long long untouched = 0;
    bool moved = false;
    for (long long b = 0; b < nb; ++b)
        for (long long h = 0; h < kvh; ++h)
            for (long long o = 0; o < bs; ++o) {
                const long long cb = ((b * kvh + h) * bs + o) * row;
                for (long long d = 0; d < 2 * hd; ++d) {
                    if (got[(size_t)(cb + d)] != ref[(size_t)(cb + d)]) moved = true;
                    rg.push_back((double)ref[(size_t)(cb + d)]);
                    gg.push_back((double)got[(size_t)(cb + d)]);
                }
                const uint16_t rs = (uint16_t)ref[(size_t)(cb + 2 * hd)] |
                                    ((uint16_t)ref[(size_t)(cb + 2 * hd + 1)] << 8);
                const uint16_t gs = (uint16_t)got[(size_t)(cb + 2 * hd)] |
                                    ((uint16_t)got[(size_t)(cb + 2 * hd + 1)] << 8);
                if (rs != gs) moved = true;
            }
    for (size_t i = 0; i < ref.size(); ++i)
        if (ref[i] == zero[i] && got[i] == zero[i]) ++untouched;
    double bad = 0;
    for (size_t i = 0; i < rg.size(); ++i) bad += rg[i] != gg[i];
    if (!moved && bad == 0)
        ok("M %lld, head_dim %lld, %lld heads, %lld-byte rows: codes and scales agree; "
           "%lld dropped-slot bytes untouched", M, hd, kvh, row, untouched);
    else
        fail("bytes differ: %g code/scale values, a scale or code mismatch%s", bad,
             moved ? ", row moved" : "");
#endif
}

static void check_gemm_bf16_ragged_numerics() {
    std::printf("== gemm_nt_bf16_m64, the ragged prefill band\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    auto fn = (moenum::Launch)dlsym(g_h, "r3d_rad_gemm_nt_bf16_m64");
    if (!fn) { fail("r3d_rad_gemm_nt_bf16_m64 is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    StLcg32 rng(0x6E3D17u);
    run_gemm_bf16_case(fn, rng, 64, 1, 2048, "gemm_nt_bf16_m64, M 64 N 1 K 2048", false);
    run_gemm_bf16_case(fn, rng, 130, 4, 2048, "gemm_nt_bf16_m64, M 130 N 4 K 2048", false);
    run_gemm_bf16_case(fn, rng, 40, 3, 48, "gemm_nt_bf16_m64, M 40 N 3 K 48", false);
    run_gemm_bf16_case(fn, rng, 17, 1, 16, "gemm_nt_bf16_m64, M 17 N 1 K 16", false);
    /* One device-only-weight case, run after the plain ones. */
    run_gemm_bf16_case(fn, rng, 64, 1, 2048,
                       "gemm_nt_bf16_m64, M 64 N 1 K 2048, the weight device-only", true);
#endif
}

/* ---- gemm_nt_q_w2a8_halo, by value against libref ---------------------------------------------
 * The MTP draft head's vocabulary projection (77e286f6). The row reads libhalo's stored weight
 * form (the u2 codes in fragment order, a tile-major (scale, zero) dword stream), so the canonical
 * planes are stored through the row's own layout hooks and the same codes, joined as the container
 * joins them, are handed to libref's gemm_nt_q (its w2a8 path, a host kernel, so it reads host
 * copies). Two shapes: the draft head's (N the vocabulary, K 5120) and a small odd N whose 16-row
 * tile does not divide anything. Both outputs are bf16, so the sums differ only by the order of
 * the f32 group adds: 3e-3 relative L2 leaves room for the bf16 store's own rounding on both sides
 * and still separates a misplaced scale, zero or row. */
static void check_w2a8_halo_numerics() {
    std::printf("== gemm_nt_q_w2a8_halo, by value against libref\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the w2a8 halo row is not run");
#else
    using namespace moenum;
    auto fn = (Launch)dlsym(g_h, "r3dh_rad_gemm_w2a8");
    if (!fn) { fail("r3dh_rad_gemm_w2a8 is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    RefOpGuard ref;
    if (!ref.open("gemm_nt_q")) return;

    auto ht = [](void* d, uint32_t dt, long long r0, long long r1) {
        return r1 ? dense(d, dt, r0, r1) : vec(d, dt, r0);
    };
    const struct { long long M, N, K; uint32_t seed; const char* what; } cases[] = {
        { 4, 248320, 5120, 0x2A8001u, "the draft head, M 4 N 248320 K 5120" },
        { 5, 48, 640, 0x5A17Au, "a small odd N, M 5 N 48 K 640" },
    };
    for (const auto& cs : cases) {
        const long long M = cs.M, N = cs.N, K = cs.K;
        char what[160];
        std::snprintf(what, sizeof what, "gemm_nt_q_w2a8_halo, %s", cs.what);
        W2a8Halo w;
        const int brc = w2a8_halo_build(w, M, N, K, cs.seed);
        if (brc) { fail("%s: the weight build returned %d", what, brc); continue; }

        std::vector<float> yref((size_t)(M * N), -1.0f);
        const RadTensor rt[7] = {
            ht(w.a.data(), RAD_I8, M, K), ht(w.ascale.data(), RAD_F32, M, 1),
            ht(w.codes.data(), RAD_U2, N, K), ht(w.joined.data(), RAD_U8, (long long)w.joined.size(), 0),
            ht(yref.data(), RAD_F32, M, N), ht(w.asum.data(), RAD_F32, w.G, w.mpad), RadTensor{}
        };
        const std::vector<RadParam> rp = { pi("M", M), pi("N", N), pi("K", K), pi("group", 128),
                                           ps("dtype", "w2a8") };
        const int rrc = launch_nosync(ref.rk->launch, rt, 7, rp);
        if (rrc != RAD_OK) { fail("%s: the reference returned %d", what, rrc); continue; }

        Dev dv;
        std::vector<uint8_t> nanf((size_t)(M * N) * 2, 0xff);
        void* da  = dv.put_vec(w.a);
        void* das = dv.put_vec(w.ascale);
        void* db  = dv.put_vec(w.frag);
        void* dbs = dv.put_vec(w.sz);
        void* dy  = dv.put_vec(nanf);
        void* dsm = dv.put_vec(w.asum);
        if (!da || !das || !db || !dbs || !dy || !dsm) { fail("%s: hipMalloc failed", what); continue; }
        const RadTensor yt[7] = {
            ht(da, RAD_I8, M, K), ht(das, RAD_F32, M, 1),
            ht(db, RAD_U8, (long long)w.frag.size(), 0), ht(dbs, RAD_U8, (long long)w.sz.size(), 0),
            ht(dy, RAD_BF16, M, N), ht(dsm, RAD_F32, w.G, w.mpad), RadTensor{}
        };
        const int rc = launch_nosync(fn, yt, 7, rp);
        const hipError_t le = hipGetLastError();
        const int sync = (int)hipDeviceSynchronize();
        if (rc != RAD_OK || le != hipSuccess || sync != hipSuccess) {
            fail("%s: the launch returned %d (last error %d, sync %d)", what, rc, (int)le, sync);
            continue;
        }
        std::vector<uint16_t> y((size_t)(M * N));
        if (hipMemcpy(y.data(), dy, y.size() * 2, hipMemcpyDeviceToHost) != hipSuccess) {
            fail("%s: copying y back failed", what); continue;
        }
        double num = 0, den = 0, worst = 0;
        long long nan = 0;
        for (size_t i = 0; i < y.size(); ++i) {
            const double v = bf16_to_f32(y[i]), r = (double)yref[i];
            if (v != v || r != r) { ++nan; continue; }
            const double d = v - r;
            num += d * d; den += r * r; worst = std::max(worst, std::fabs(d));
        }
        const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        if (!nan && rel <= 3e-3)
            ok("%s: rel_l2 %.2e over %lld outputs (worst |d| %.3g)", what, rel,
               (long long)y.size(), worst);
        else
            fail("%s: rel_l2 %.2e, %lld NaN (of %lld), worst |d| %.3g", what, rel, nan,
                 (long long)y.size(), worst);
    }
#endif
}

/* ---- gemm_bf16x12_nt_m16/_m64/_tiled, by value against the bf16 GEMM rows --------------------
 *
 * libquant's bf16x12 keeps a bf16 weight losslessly in four planes (lq_bf16x12.cpp), and the rows'
 * layout hook arranges them for the kernel (r3dh_bf16x12_layout.cpp, natural k order: gfx11's
 * fragment is a lane's whole 16-wide k run, r3dh_wmma.h, so natural order is this part's fragment
 * order). The planes here are written from the format as libquant states it and the stored form
 * comes from the row's own hooks, so a wrong idea of the format on any side shows as a failed round
 * trip or unequal bytes (libr4d's x12 section, at the rows' shapes):
 *   - on the host: the planes decode to the weight; the stored form, read in the order the kernel's
 *     header states, is the weight; the row's inverse gives the planes back
 *   - C byte for byte against gemm_nt_bf16_m64_halo at each point of the row's tuning space run
 *     (wv, sk, mb, form), M 1 to 64 (1 to 16 for _m16); the plain row runs at each point's wv, sk
 *     and mb, and the decode is lossless, so the bytes are the plain row's
 *   - the prefill row: C byte for byte against gemm_bf16x12_nt_m64 at the same split (the unpack
 *     is exact) and against gemm_nt_bf16_tiled_halo over the decoded weight at the same split
 * A weight with a raw block rides the escape table; the synthetic weights keep every value finite
 * (exponent fields 100..140), so the comparisons are over finite outputs. */

static unsigned x12_exp(uint16_t v) { return (v >> 7) & 0xFFu; }

/* libquant's planes of an N x K bf16 weight: codes, d, e and an escape table of `cap` rows (0: one
 * a raw block, at least one). `raw` gets how many blocks are raw; with more than `cap` the planes
 * are empty (no encoding). */
static Planes x12_canon(const std::vector<uint16_t>& w, int64_t N, int64_t K, int64_t cap,
                        int64_t* raw) {
    const int64_t nb = K / 32;
    std::vector<uint8_t> top((size_t)(N * nb));      /* E, or 0xFF for a raw block */
    int64_t n = 0;
    for (int64_t r = 0; r < N; ++r)
        for (int64_t b = 0; b < nb; ++b) {
            unsigned hi = 0, lo = 255;
            for (int i = 0; i < 32; ++i) {
                const unsigned ex = x12_exp(w[(size_t)(r * K + b * 32 + i)]);
                hi = std::max(hi, ex);
                lo = std::min(lo, ex);
            }
            const bool is_raw = hi == 0xFFu || hi - lo > 15;
            top[(size_t)(r * nb + b)] = (uint8_t)(is_raw ? 0xFFu : hi);
            n += is_raw;
        }
    *raw = n;
    Planes p;
    if (cap <= 0) cap = std::max<int64_t>(n, 1);
    if (n > cap) return p;
    rad_enc_clear(&p.enc);
    rad_enc_copy_str(p.enc.scheme, "bf16x12");
    rad_enc_add_plane(&p.enc, "codes", RAD_U8, 1, 1);
    rad_enc_add_plane(&p.enc, "d", RAD_U4, 1, 1);
    rad_enc_add_plane(&p.enc, "e", RAD_U8, 1, 32);
    rad_enc_add_table(&p.enc, "esc", RAD_BF16, cap, 32);
    p.size(N, K);
    uint32_t idx = 0;
    for (int64_t r = 0; r < N; ++r)
        for (int64_t b = 0; b < nb; ++b) {
            const uint16_t* x = &w[(size_t)(r * K + b * 32)];
            uint8_t* c = &p.data[0][(size_t)(r * K + b * 32)];
            uint8_t* d = &p.data[1][(size_t)(r * (K / 2) + b * 16)];
            const unsigned E = top[(size_t)(r * nb + b)];
            p.data[2][(size_t)(r * nb + b)] = (uint8_t)E;
            if (E == 0xFFu) {
                std::memcpy(d, &idx, 4);
                std::memcpy(&p.data[3][(size_t)idx * 64], x, 64);
                ++idx;
                continue;
            }
            for (int i = 0; i < 32; ++i) {
                c[i] = (uint8_t)((x[i] >> 15) << 7 | (x[i] & 0x7Fu));
                d[i / 2] = (uint8_t)(d[i / 2] | (E - x12_exp(x[i])) << (4 * (i & 1)));
            }
        }
    return p;
}

/* The planes back to bf16, as libquant's decode hook reads them. */
static std::vector<uint16_t> x12_decode(const Planes& p, int64_t N, int64_t K) {
    const int64_t nb = K / 32;
    std::vector<uint16_t> out((size_t)(N * K), 0);
    for (int64_t r = 0; r < N; ++r)
        for (int64_t b = 0; b < nb; ++b) {
            const unsigned E = p.data[2][(size_t)(r * nb + b)];
            const uint8_t* c = &p.data[0][(size_t)(r * K + b * 32)];
            const uint8_t* d = &p.data[1][(size_t)(r * (K / 2) + b * 16)];
            uint16_t* o = &out[(size_t)(r * K + b * 32)];
            if (E == 0xFFu) {
                uint32_t idx;
                std::memcpy(&idx, d, 4);
                if ((int64_t)idx < p.rows[3]) std::memcpy(o, &p.data[3][(size_t)idx * 64], 64);
                continue;
            }
            for (int i = 0; i < 32; ++i) {
                const unsigned off = (d[i / 2] >> (4 * (i & 1))) & 0xFu;
                o[i] = (uint16_t)((c[i] >> 7) << 15 | ((E - off) & 0xFFu) << 7 | (c[i] & 0x7Fu));
            }
        }
    return out;
}

/* A stored form read back as the kernel reads it (r3dh_gemm_bf16x12_nt_m64.hip's header): the
 * regions in natural k order, a raw block's table row by the index in its first D dword. */
static std::vector<uint16_t> x12_read_stored(const std::vector<uint8_t>& s, int64_t N, int64_t K) {
    const int64_t nb = K / 32;
    const R3dhX12Regions g = r3dh_x12_regions(N, K, 0);
    std::vector<uint16_t> out((size_t)(N * K), 0);
    if ((int64_t)s.size() < g.esc) return out;
    const int64_t rows = ((int64_t)s.size() - g.esc) / 64;
    for (int64_t r = 0; r < N; ++r)
        for (int64_t b = 0; b < nb; ++b) {
            const unsigned E = s[(size_t)(g.e + r * nb + b)];
            const uint8_t* sm = &s[(size_t)(g.sm + r * K + b * 32)];
            const uint8_t* d = &s[(size_t)(g.d + r * (K / 2) + b * 16)];
            uint16_t* o = &out[(size_t)(r * K + b * 32)];
            if (E == 0xFFu) {
                uint32_t idx;
                std::memcpy(&idx, d, 4);
                if ((int64_t)idx < rows) std::memcpy(o, &s[(size_t)(g.esc + idx * 64)], 64);
                continue;
            }
            for (int i = 0; i < 32; ++i) {
                const unsigned off = (d[i / 2] >> (4 * (i & 1))) & 0xFu;
                o[i] = (uint16_t)((sm[i] >> 7) << 15 | ((E - off) & 0xFFu) << 7 | (sm[i] & 0x7Fu));
            }
        }
    return out;
}

static void check_bf16x12_numerics() {
    std::printf("== gemm_bf16x12 against the bf16 GEMM rows, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the bf16x12 rows are not run");
#else
    using namespace moenum;
    const RadKernelInfo *xk16 = nullptr, *xk64 = nullptr, *xkt = nullptr, *mk = nullptr,
                       *tk = nullptr;
    for (int i = 0; i < rows(); ++i) {
        const RadKernelInfo* r = row_at(i);
        if (!r || !r->name) continue;
        if      (!std::strcmp(r->name, "gemm_bf16x12_nt_m16"))    xk16 = r;
        else if (!std::strcmp(r->name, "gemm_bf16x12_nt_m64"))    xk64 = r;
        else if (!std::strcmp(r->name, "gemm_bf16x12_nt_tiled"))  xkt = r;
        else if (!std::strcmp(r->name, "gemm_nt_bf16_m64_halo"))  mk = r;
        else if (!std::strcmp(r->name, "gemm_nt_bf16_tiled_halo")) tk = r;
    }
    if (!xk16 || !xk64 || !xkt || !mk || !tk) {
        fail("a bf16x12 row or its bf16 references is missing");
        return;
    }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    /* Finite bf16 values: exponents 100..140, no inf, NaN or subnormal. */
    uint32_t seed = 0x1234567u;
    auto rand_bf16 = [&seed]() {
        seed = seed * 1664525u + 1013904223u;
        const uint32_t sign = (seed >> 31) << 15;
        const uint32_t exp = 100u + (seed >> 24) % 41u;
        const uint32_t man = (seed >> 8) & 0x7Fu;
        return (uint16_t)(sign | exp << 7 | man);
    };
    auto make_w = [&](long long N, long long K, long long* raw_out) {
        std::vector<uint16_t> w((size_t)(N * K));
        for (auto& v : w) v = rand_bf16();
        /* One forced raw block, finite: 1.0 (exponent 127) against 65536.0 (exponent 143), a span
         * above 15, so the block rides the escape table. */
        {
            uint16_t* x = &w[(size_t)(1 * K + 1 * 32)];
            x[0] = 0x3F80u;
            x[1] = 0x4780u;
        }
        int64_t raw = 0;
        Planes p = x12_canon(w, N, K, 0, &raw);
        *raw_out = raw;
        return std::make_tuple(std::move(p), std::move(w));
    };

    /* The packed row against the plain one at one point of the tuning space. */
    auto run_pair = [&](const RadKernelInfo* xk, long long M, long long N, long long K,
                        const std::vector<uint16_t>& a_bits, const std::vector<uint8_t>& sbytes,
                        const std::vector<uint16_t>& w_bits, int wv, int sk, int mb, int form,
                        const char* what) {
        Dev dv;
        void *da = dv.put_vec(a_bits), *dw = dv.put_vec(w_bits), *ds = dv.put_vec(sbytes);
        std::vector<uint16_t> nan((size_t)(M * N), 0x7FC0u);
        void *dy = dv.put_vec(nan), *dyr = dv.put_vec(nan);
        if (!da || !dw || !ds || !dy || !dyr) { fail("%s: hipMalloc failed", what); return; }
        const RadTensor xt[3] = { dense(da, RAD_BF16, M, K), dense(ds, R3DH_DT_BF16X12, N, K),
                                  dense(dy, RAD_BF16, M, N) };
        const std::vector<RadParam> xp = { pi("M", M), pi("N", N), pi("K", K),
                                           ps("dtype", "bf16x12"), pi("wv", wv), pi("sk", sk),
                                           pi("mb", mb), pi("form", form) };
        const int rc = launch_nosync((Launch)xk->launch, xt, 3, xp);
        const hipError_t le = hipGetLastError();
        const int sync = (int)hipDeviceSynchronize();
        if (rc != RAD_OK || le != hipSuccess || sync != hipSuccess) {
            fail("%s: the packed launch returned %d (last error %d, sync %d)", what, rc, (int)le,
                 sync);
            return;
        }
        const RadTensor rt[3] = { dense(da, RAD_BF16, M, K), dense(dw, RAD_BF16, N, K),
                                  dense(dyr, RAD_BF16, M, N) };
        const std::vector<RadParam> rp = { pi("M", M), pi("N", N), pi("K", K), ps("dtype", "bf16"),
                                           pi("wv", wv), pi("sk", sk), pi("mb", mb) };
        const int rc2 = launch_nosync((Launch)mk->launch, rt, 3, rp);
        const int sync2 = (int)hipDeviceSynchronize();
        if (rc2 != RAD_OK || sync2 != hipSuccess) {
            fail("%s: the reference launch returned %d (sync %d)", what, rc2, sync2);
            return;
        }
        std::vector<uint16_t> y = Dev::get_vec<uint16_t>(dy, (size_t)(M * N)),
                        yr = Dev::get_vec<uint16_t>(dyr, (size_t)(M * N));
        long long d = 0;
        for (size_t i = 0; i < y.size(); ++i) if (y[i] != yr[i]) ++d;
        if (!d) ok("%s: byte-identical to the reference over %lld outputs", what, M * N);
        else fail("%s: %lld of %lld outputs differ from the reference", what, d, M * N);
    };

    const struct { long long M, N, K; const char* what; } cases[] = {
        { 8, 256, 512, "the decode band, M 8 N 256 K 512" },
        { 16, 64, 256, "the m16 band's edge, M 16 N 64 K 256" },
    };
    for (const auto& cs : cases) {
        const long long M = cs.M, N = cs.N, K = cs.K;
        char what[160];
        std::snprintf(what, sizeof what, "gemm_bf16x12, %s", cs.what);
        long long raw = 0;
        auto [planes, w] = make_w(N, K, &raw);
        if (planes.data.empty()) { fail("%s: the weight has no encoding", what); continue; }
        std::printf("   %s: %lld raw blocks of %lld\n", what, raw, N * (K / 32));

        /* The host round trips: the planes, the stored form as the kernel reads it, the inverse. */
        std::vector<uint16_t> dec = x12_decode(planes, N, K);
        if (dec != w) { fail("%s: the planes do not decode to the weight", what); continue; }
        const std::vector<RadParam> lp = { pi("N", N), pi("K", K), ps("dtype", "bf16x12") };
        std::vector<uint8_t> sbytes;
        RadLayout lay;
        const int src = stored(xk64, lp, 1, planes, { "codes", "d", "e", "esc" }, &sbytes, &lay);
        if (src != RAD_OK) { fail("%s: the relayout returned %d", what, src); continue; }
        std::vector<uint16_t> rd = x12_read_stored(sbytes, N, K);
        if (rd != w) { fail("%s: the stored form, read as the kernel reads it, is not the weight",
                            what); continue; }
        std::string why;
        if (!restores(xk64, lp, 1, planes, { "codes", "d", "e", "esc" }, sbytes, &why))
            fail("%s: the row's inverse: %s", what, why.c_str());

        std::vector<uint16_t> a_bits((size_t)(M * K));
        for (auto& v : a_bits) v = rand_bf16();
        const struct { int wv, sk, mb, form; } pts[] = { { 1, 1, 1, 0 }, { 1, 4, 1, 2 },
                                                         { 2, 2, 1, 1 }, { 1, 8, 1, 0 } };
        for (const auto& pt : pts) {
            char pw[200];
            std::snprintf(pw, sizeof pw, "%s, wv %d sk %d mb %d form %d", what, pt.wv, pt.sk,
                          pt.mb, pt.form);
            run_pair(xk64, M, N, K, a_bits, sbytes, w, pt.wv, pt.sk, pt.mb, pt.form, pw);
        }
        if (M <= 16) {
            char pw[200];
            std::snprintf(pw, sizeof pw, "%s, the m16 row, wv 1 sk 1 mb 1 form 0", what);
            run_pair(xk16, M, N, K, a_bits, sbytes, w, 1, 1, 1, 0, pw);
        }
    }

    /* The prefill row: M 128 N 128 K 128, its weight unpacked into the op's scratch. */
    {
        const long long M = 128, N = 128, K = 128;
        const char* what = "gemm_bf16x12_nt_tiled, the prefill band, M 128 N 128 K 128";
        long long raw = 0;
        auto [planes, w] = make_w(N, K, &raw);
        if (planes.data.empty()) { fail("%s: the weight has no encoding", what); return; }
        std::vector<uint16_t> dec = x12_decode(planes, N, K);
        if (dec != w) { fail("%s: the planes do not decode to the weight", what); return; }
        const std::vector<RadParam> lp = { pi("N", N), pi("K", K), ps("dtype", "bf16x12") };
        std::vector<uint8_t> sbytes;
        const int src = stored(xkt, lp, 1, planes, { "codes", "d", "e", "esc" }, &sbytes, nullptr);
        if (src != RAD_OK) { fail("%s: the relayout returned %d", what, src); return; }
        std::vector<uint16_t> rd = x12_read_stored(sbytes, N, K);
        if (rd != w) { fail("%s: the stored form is not the weight", what); return; }

        std::vector<uint16_t> a_bits((size_t)(M * K));
        for (auto& v : a_bits) v = rand_bf16();
        const struct { int sk, tile; } pts[] = { { 2, 0 }, { 1, 2 } };
        for (const auto& pt : pts) {
            char pw[200];
            std::snprintf(pw, sizeof pw, "%s, sk %d tile %d", what, pt.sk, pt.tile);
            Dev dv;
            void *da = dv.put_vec(a_bits), *ds = dv.put_vec(sbytes), *dw = dv.put_vec(w);
            std::vector<uint16_t> nan((size_t)(M * N), 0x7FC0u);
            void *dy = dv.put_vec(nan), *dyr = dv.put_vec(nan);
            const int64_t scratch = 2 * N * K;
            void* dscratch = dv.alloc((size_t)scratch);
            if (!da || !ds || !dw || !dy || !dyr || !dscratch) {
                fail("%s: hipMalloc failed", pw); continue;
            }
            const RadTensor xt[3] = { dense(da, RAD_BF16, M, K), dense(ds, R3DH_DT_BF16X12, N, K),
                                      dense(dy, RAD_BF16, M, N) };
            const std::vector<RadParam> xp = { pi("M", M), pi("N", N), pi("K", K),
                                               ps("dtype", "bf16x12"), pi("wv", 1), pi("sk", pt.sk),
                                               pi("mb", 1), pi("tile", pt.tile) };
            const int rc = launch_nosync((Launch)xkt->launch, xt, 3, xp, dscratch, scratch);
            const hipError_t le = hipGetLastError();
            const int sync = (int)hipDeviceSynchronize();
            if (rc != RAD_OK || le != hipSuccess || sync != hipSuccess) {
                fail("%s: the tiled launch returned %d (last error %d, sync %d)", pw, rc, (int)le,
                     sync);
                continue;
            }
            /* The same split through the m64 row, and the same split through the plain tiled row
             * over the decoded weight. */
            const RadTensor rt[3] = { dense(da, RAD_BF16, M, K), dense(dw, RAD_BF16, N, K),
                                      dense(dyr, RAD_BF16, M, N) };
            const std::vector<RadParam> rp = { pi("M", M), pi("N", N), pi("K", K),
                                               ps("dtype", "bf16"), pi("wv", 1), pi("sk", pt.sk),
                                               pi("mb", 1), pi("tile", pt.tile) };
            const int rc2 = launch_nosync((Launch)tk->launch, rt, 3, rp);
            const int sync2 = (int)hipDeviceSynchronize();
            if (rc2 != RAD_OK || sync2 != hipSuccess) {
                fail("%s: the plain tiled launch returned %d (sync %d)", pw, rc2, sync2);
                continue;
            }
            std::vector<uint16_t> y = Dev::get_vec<uint16_t>(dy, (size_t)(M * N)),
                            yr = Dev::get_vec<uint16_t>(dyr, (size_t)(M * N));
            long long d = 0;
            for (size_t i = 0; i < y.size(); ++i) if (y[i] != yr[i]) ++d;
            if (!d) ok("%s: byte-identical to the plain tiled row over %lld outputs", pw, M * N);
            else fail("%s: %lld of %lld outputs differ from the plain tiled row", pw, d, M * N);
        }
    }
#endif
}

/* ---- gemm_i8a8_row against gemm_nt_q_i8a8_halo_tiled over the same weight, bitwise ------------
 *
 * The container-form row reads the weight where it lies -- row-major int8 codes and a bf16 scale
 * per (row, 128 of K), through the identity layout hook r3dh_rad_layout_i8_rowmajor -- and runs the
 * prefill tile's MMA and fold, which are gemm_nt_q_i8a8_halo_tiled's. So over the same logical
 * weight the two rows' bf16 output is byte-identical: the row on the container's row-major planes,
 * the tiled row on the fragment-order planes its relayout hook writes from those same planes
 * (libr4d's i8a8_row_numeric). A differing byte is a gather that missed frag_src or a scale read at
 * the wrong pitch. The cases are past one 64-row band, where the tiled row runs its LDS tile too,
 * so the comparison isolates the ROWM staging from the narrow/GEMV path; the row's own kernel is
 * the same 128x128 tile at every M (a partial last band's rows past M are dropped by the store). */
static void check_i8a8_row_numerics() {
    std::printf("== gemm_i8a8_row against gemm_nt_q_i8a8_halo_tiled, bitwise\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the container-form row is not run");
#else
    using namespace moenum;
    const RadKernelInfo *row = nullptr, *tiled = nullptr;
    for (int i = 0; i < rows(); ++i) {
        const RadKernelInfo* r = row_at(i);
        if (!r || !r->name) continue;
        if      (!std::strcmp(r->name, "gemm_i8a8_row"))              row = r;
        else if (!std::strcmp(r->name, "gemm_nt_q_i8a8_halo_tiled"))  tiled = r;
    }
    if (!row || !tiled) { fail("gemm_i8a8_row or its tiled reference is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    const struct { long long M, N, K; } cases[] = {
        { 128, 256, 512 }, { 192, 128, 256 }, { 256, 384, 128 },
    };
    uint32_t seed = 0x18A8Au;
    auto rnd = [&seed]() { seed = seed * 1664525u + 1013904223u; return seed; };
    for (const auto& cs : cases) {
        const long long M = cs.M, N = cs.N, K = cs.K, nkb = K / 128;
        char what[160];
        std::snprintf(what, sizeof what, "gemm_i8a8_row, M %lld N %lld K %lld", M, N, K);

        /* The container's row-major planes: int8 codes and a bf16 scale per (row, 128 of K). */
        Planes p;
        p.enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
        p.size(N, K);
        for (long long n = 0; n < N; ++n)
            for (long long g = 0; g < nkb; ++g) {
                const float sc = 0.02f * (float)(1 + (n + 3 * g) % 7);
                rad_store_f32(p.data[1].data(), RAD_BF16, n * nkb + g, sc);
                for (long long j = 0; j < 128; ++j)
                    p.data[0][(size_t)(n * K + g * 128 + j)] =
                        (uint8_t)(int8_t)((int)((n * 13 + g * 5 + j * 3 + (int)(rnd() & 7u)) % 251)
                                          - 125);
            }

        /* The row's identity hook: the stored plane IS the container's form, so the relayout
         * refuses -- there is nothing to rewrite. */
        const std::vector<RadParam> lp = { pi("N", N), pi("K", K), pi("group", 128), pi("w_rb", 1) };
        std::vector<uint8_t> wrow, srow;
        const int idw = stored(row, lp, 2, p, { "codes" }, &wrow);
        const int ids = stored(row, lp, 3, p, { "scale" }, &srow);
        if (idw != RAD_E_UNSUPPORTED || ids != RAD_E_UNSUPPORTED) {
            fail("%s: the identity layout returned %d/%d, expected %d", what, idw, ids,
                 (int)RAD_E_UNSUPPORTED);
            continue;
        }

        /* The tiled row's relayout: the same planes into fragment order + tile-major scale. */
        const std::vector<RadParam> tp = { pi("N", N), pi("K", K), pi("group", 128) };
        std::vector<uint8_t> wfrag, sfrag;
        const int rw = stored(tiled, tp, 2, p, { "codes" }, &wfrag);
        const int rs = stored(tiled, tp, 3, p, { "scale" }, &sfrag);
        if (rw != RAD_OK || rs != RAD_OK) {
            fail("%s: the tiled relayout returned %d/%d", what, rw, rs);
            continue;
        }

        /* The activation: random int8 codes and f32 scales per (row, 128 of K), shared by both. */
        std::vector<int8_t> a((size_t)(M * K));
        for (auto& v : a) v = (int8_t)((int)(rnd() % 251u) - 125);
        std::vector<float> as((size_t)(M * nkb));
        for (auto& v : as) v = 0.01f * (float)(1 + (rnd() % 5u));

        Dev dv;
        void *d_a = dv.put_vec(a), *d_as = dv.put_vec(as);
        void *d_w = dv.put_vec(p.data[0]), *d_s = dv.put_vec(p.data[1]);   /* the row: row-major */
        void *d_wf = dv.put_vec(wfrag), *d_sf = dv.put_vec(sfrag);         /* tiled: fragment */
        const std::vector<uint16_t> nan((size_t)(M * N), 0x7FC0u);
        void *d_y = dv.put_vec(nan), *d_yt = dv.put_vec(nan);
        if (!d_a || !d_as || !d_w || !d_s || !d_wf || !d_sf || !d_y || !d_yt) {
            fail("%s: hipMalloc failed", what);
            continue;
        }

        const RadTensor rt[5] = { dense(d_a, RAD_I8, M, K), dense(d_as, RAD_F32, M, nkb),
                                  dense(d_w, RAD_I8, N, K), dense(d_s, RAD_BF16, N, nkb),
                                  dense(d_y, RAD_BF16, M, N) };
        const std::vector<RadParam> rp = { pi("M", M), pi("N", N), pi("K", K), pi("group", 128),
                                           ps("dtype", "i8a8"), pi("w_rb", 1) };
        const int rc = launch_nosync((Launch)row->launch, rt, 5, rp);
        const int sync = (int)hipDeviceSynchronize();
        if (rc != RAD_OK || sync != hipSuccess) {
            fail("%s: the row launch returned %d (sync %d)", what, rc, sync);
            continue;
        }

        const RadTensor tt[5] = { dense(d_a, RAD_I8, M, K), dense(d_as, RAD_F32, M, nkb),
                                  dense(d_wf, RAD_I8, N, K), dense(d_sf, RAD_BF16, N, nkb),
                                  dense(d_yt, RAD_BF16, M, N) };
        const std::vector<RadParam> tp2 = { pi("M", M), pi("N", N), pi("K", K), pi("group", 128),
                                            ps("dtype", "i8a8") };
        const int rc2 = launch_nosync((Launch)tiled->launch, tt, 5, tp2);
        const int sync2 = (int)hipDeviceSynchronize();
        if (rc2 != RAD_OK || sync2 != hipSuccess) {
            fail("%s: the tiled launch returned %d (sync %d)", what, rc2, sync2);
            continue;
        }

        std::vector<uint16_t> y = Dev::get_vec<uint16_t>(d_y, (size_t)(M * N)),
                        yt = Dev::get_vec<uint16_t>(d_yt, (size_t)(M * N));
        long long d = 0;
        for (size_t i = 0; i < y.size(); ++i) if (y[i] != yt[i]) ++d;
        if (!d) ok("%s: byte-identical to gemm_nt_q_i8a8_halo_tiled over %lld outputs", what, M * N);
        else fail("%s: %lld of %lld outputs differ from gemm_nt_q_i8a8_halo_tiled", what, d, M * N);
    }
#endif
}

/* ---- gemm_i8a8_multi_m16 against a host product, by value ------------------------------------
 *
 * The K-parallel multi-slice row: up to five int8 linears in one launch, each slice a 16-row tile
 * of one weight, the KW waves striding the K groups. Its contract (libr4d's gemm_i8a8_nt_m16) is
 * "the product within f32 rounding" -- a TOLERANCE contract, not a bitwise one: the kpar tile's
 * wave-major fold is a different summation order from the narrow row's ascending-group fold, and
 * gemm_nt_q_multi has no libref reference (r4d's selftest carries no multi harness either). So each
 * slice is checked against a host f64 product -- the exact int32 group sums scaled by the activation
 * and weight scales, accumulated in f64 -- at the house GEMM tolerance. The kpar fragment algebra is
 * r3dh_gemm_i8a8_body's MT=1 arm (device-verified), so a true fragment-map error would show as a
 * large relative error, not a rounding-level one. Cases: one slice (KW 4), two slices sharing an
 * input (KW 2), two slices on different inputs (src selection). */
static void check_i8a8_multi_numerics() {
    std::printf("== gemm_i8a8_multi_m16 against a host product, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the multi row is not run");
#else
    using namespace moenum;
    const RadKernelInfo* multi = nullptr;
    for (int i = 0; i < rows(); ++i) {
        const RadKernelInfo* r = row_at(i);
        if (r && r->name && !std::strcmp(r->name, "gemm_i8a8_multi_m16")) { multi = r; break; }
    }
    if (!multi) { fail("gemm_i8a8_multi_m16 is missing"); return; }
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }

    /* The exact product of one slice: y[t][n] = sum_g (sum_{k in g} a[t][k] w[n][k]) * as[t][g] *
     * ws[n][g], the group sums int32-exact, accumulated in f64. */
    auto host_product = [](const std::vector<int8_t>& ac, const std::vector<float>& asc,
                           const Planes& w, long long M, long long Ni, long long K,
                           long long nkb) {
        std::vector<double> out((size_t)(M * Ni), 0.0);
        for (long long t = 0; t < M; ++t)
            for (long long n = 0; n < Ni; ++n) {
                double acc = 0.0;
                for (long long g = 0; g < nkb; ++g) {
                    int sum = 0;
                    for (long long j = 0; j < 128; ++j)
                        sum += (int)ac[(size_t)(t * K + g * 128 + j)]
                             * (int)(int8_t)w.data[0][(size_t)(n * K + g * 128 + j)];
                    uint16_t wb;
                    std::memcpy(&wb, &w.data[1][(size_t)(n * nkb + g) * 2], 2);
                    acc += (double)sum * ((double)asc[(size_t)(t * nkb + g)]
                                          * (double)rad_bf16_to_f32(wb));
                }
                out[(size_t)(t * Ni + n)] = acc;
            }
        return out;
    };

    const struct { long long M, K; int ns; long long N[5]; int src[5]; } cases[] = {
        {  8, 512, 1, { 256,   0,   0,   0,   0 }, { 0, 0, 0, 0, 0 } },
        { 16, 256, 2, { 128, 256,   0,   0,   0 }, { 0, 0, 0, 0, 0 } },
        { 16, 384, 2, { 128, 256,   0,   0,   0 }, { 0, 1, 0, 0, 0 } },
    };
    uint32_t seed = 0x1A8A9u;
    auto rnd = [&seed]() { seed = seed * 1664525u + 1013904223u; return seed; };

    for (const auto& cs : cases) {
        const long long M = cs.M, K = cs.K, nkb = K / 128;
        const int ns = cs.ns;
        char what[192];
        std::snprintf(what, sizeof what, "gemm_i8a8_multi_m16, M %lld K %lld, %d slice(s)", M, K, ns);

        /* The activations of the inputs in use (src 0..2), shared by the slices that pick them. */
        std::vector<int8_t> ac[3];
        std::vector<float> asc[3];
        bool used[3] = { false, false, false };
        for (int i = 0; i < ns; ++i) used[cs.src[i]] = true;
        for (int s = 0; s < 3; ++s) {
            if (!used[s]) continue;
            ac[s].assign((size_t)(M * K), 0);
            for (auto& v : ac[s]) v = (int8_t)((int)(rnd() % 251u) - 125);
            asc[s].assign((size_t)(M * nkb), 0.01f);
            for (auto& v : asc[s]) v = 0.01f * (float)(1 + (rnd() % 5u));
        }

        /* Each slice's weight in the container's row-major form, then through this row's i8_multi
         * hooks into the stored fragment-order codes and tile-major scale the kernel reads. */
        const std::vector<RadParam> lp = { pi("N0", cs.N[0]), pi("N1", cs.N[1]), pi("N2", cs.N[2]),
                                           pi("N3", cs.N[3]), pi("N4", cs.N[4]), pi("K", K),
                                           pi("group", 128) };
        Dev dv;
        void *d_ac[3] = { nullptr, nullptr, nullptr }, *d_asc[3] = { nullptr, nullptr, nullptr };
        for (int s = 0; s < 3; ++s)
            if (used[s]) {
                d_ac[s] = dv.put_vec(ac[s]);
                d_asc[s] = dv.put_vec(asc[s]);
            }
        std::vector<std::vector<double>> ref(ns);
        std::vector<void*> d_w(ns, nullptr), d_ws(ns, nullptr), d_y(ns, nullptr);
        bool bad = false;
        for (int i = 0; i < ns && !bad; ++i) {
            const long long Ni = cs.N[i];
            Planes p;
            p.enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
            p.size(Ni, K);
            for (long long n = 0; n < Ni; ++n)
                for (long long g = 0; g < nkb; ++g) {
                    const float sc = 0.02f * (float)(1 + (n + 3 * g) % 7);
                    rad_store_f32(p.data[1].data(), RAD_BF16, n * nkb + g, sc);
                    for (long long j = 0; j < 128; ++j)
                        p.data[0][(size_t)(n * K + g * 128 + j)] =
                            (uint8_t)(int8_t)((int)((n * 13 + g * 5 + j * 3 + (int)(rnd() & 7u)) % 251)
                                              - 125);
                }
            std::vector<uint8_t> frag, tsc;
            const int rw = stored(multi, lp, 6 + 2 * i, p, { "codes" }, &frag);
            const int rs = stored(multi, lp, 7 + 2 * i, p, { "scale" }, &tsc);
            if (rw != RAD_OK || rs != RAD_OK) {
                fail("%s slice %d: the i8_multi relayout returned %d/%d", what, i, rw, rs);
                bad = true;
                break;
            }
            ref[i] = host_product(ac[cs.src[i]], asc[cs.src[i]], p, M, Ni, K, nkb);
            d_w[i] = dv.put_vec(frag);
            d_ws[i] = dv.put_vec(tsc);
            const std::vector<uint16_t> nan((size_t)(M * Ni), 0x7FC0u);
            d_y[i] = dv.put_vec(nan);
        }
        if (bad) continue;
        for (int s = 0; s < 3; ++s)
            if (used[s] && (!d_ac[s] || !d_asc[s])) { fail("%s: hipMalloc failed", what); bad = true; }
        for (int i = 0; i < ns; ++i)
            if (!d_w[i] || !d_ws[i] || !d_y[i]) { fail("%s: hipMalloc failed", what); bad = true; }
        if (bad) continue;

        /* The 21 operands of kRadSo_105: a0 a0_scale | a1 a1_scale | a2 a2_scale | b0 b0_scale ..
         * b4 b4_scale | y0 .. y4. Unused operands stay null; the entry reads only the slices' own. */
        RadTensor t[21] = {};
        for (int s = 0; s < 3; ++s)
            if (used[s]) {
                t[2 * s]     = dense(d_ac[s], RAD_I8, M, K);
                t[2 * s + 1] = dense(d_asc[s], RAD_F32, M, nkb);
            }
        for (int i = 0; i < ns; ++i) {
            t[6 + 2 * i] = dense(d_w[i], RAD_I8, cs.N[i], K);
            t[7 + 2 * i] = dense(d_ws[i], RAD_BF16, cs.N[i], nkb);
            t[16 + i]    = dense(d_y[i], RAD_BF16, M, cs.N[i]);
        }
        const std::vector<RadParam> pp = { pi("M", M), pi("K", K), pi("group", 128),
                                           ps("dtype", "i8a8"), pi("N0", cs.N[0]), pi("N1", cs.N[1]),
                                           pi("N2", cs.N[2]), pi("N3", cs.N[3]), pi("N4", cs.N[4]),
                                           pi("src0", cs.src[0]), pi("src1", cs.src[1]),
                                           pi("src2", cs.src[2]), pi("src3", cs.src[3]),
                                           pi("src4", cs.src[4]) };
        const int rc = launch_nosync((Launch)multi->launch, t, 21, pp);
        const int sync = (int)hipDeviceSynchronize();
        if (rc != RAD_OK || sync != hipSuccess) {
            fail("%s: the launch returned %d (sync %d)", what, rc, sync);
            continue;
        }
        for (int i = 0; i < ns; ++i) {
            char sw[208];
            std::snprintf(sw, sizeof sw, "%s, slice %d (N %lld, src %d)", what, i, cs.N[i], cs.src[i]);
            auto y = Dev::get_vec<uint16_t>(d_y[i], (size_t)(M * cs.N[i]));
            compare(sw, ref[i], y, 1e-2);
        }
    }
#endif
}

/* moe_gemm_iqr against gemm_nt_q_iqr_m64 over the same expert buffers, by value (cases from
 * libhalo's selftest plus Gemma 4 26B-A4B's two geometries at 16 experts). */
static void check_moe_iqr_numerics() {
    std::printf("== moe_gemm_iqr against the dense IQR row, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: moe_gemm_iqr is not run");
#else
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    auto find_row = [](const char* name) -> const RadKernelInfo* {
        for (int i = 0; i < rows(); ++i)
            if (row_at(i) && !std::strcmp(row_at(i)->name, name)) return row_at(i);
        return nullptr;
    };
    if (!find_row("moe_gemm_iqr")) {
        skip("moe_gemm_iqr is not in this build (it is gfx1100 only)");
        return;
    }
    auto report_ok = [](const char* what, bool good, const std::string& why) {
        if (good) ok("%s: %s", what, why.c_str());
        else fail("%s: %s", what, why.c_str());
    };
    std::vector<MoeIqrShape> shapes = st_moe_iqr_base_shapes();
    /* Gemma 4 26B-A4B: gate_up N 1536 K 2816 (token order), down N 2816 K 768 (sorted), one
     * class, top_k 8; a decode step and a prefill chunk (the run map). */
    shapes.push_back({ "gemma gate/up", 4, 16, 128, 16, 8, 2, 1536, 1536, 2816, 2816, 1, false, 0 });
    shapes.push_back({ "gemma down", 4, 16, 128, 16, 8, 2, 2816, 2816, 768, 768, 1, true, 0 });
    shapes.push_back({ "gemma gate/up, prefill", 4, 16, 128, 16, 8, 64, 1536, 1536, 2816, 2816, 1, false, 3 });
    shapes.push_back({ "gemma down, prefill", 4, 16, 128, 16, 8, 64, 2816, 2816, 768, 768, 1, true, 3 });
    for (const MoeIqrShape& sh : shapes)
        st_moe_iqr_case(sh, "gemm_nt_q_iqr_m64", find_row, report_ok);
#endif
}

/* moe_scatter_inv + moe_gather_inv, by value: the inverse pair is a bitwise contract — scatter_inv
 * must write the same sort moe_scatter writes plus a table consistent with it, and gather_inv over
 * that table must return the same bytes moe_gather returns over sorted_tok (the schema's promise:
 * "the same sums in ascending slot order, the same bytes"). */
static void check_moe_inv_numerics() {
    std::printf("== moe_scatter_inv + moe_gather_inv, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the inverse MoE pair is not run");
#else
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    using namespace moenum;
    auto sfn  = (Launch)dlsym(g_h, "halo_rad_moe_scatter");
    auto sifn = (Launch)dlsym(g_h, "halo_rad_moe_scatter_inv");
    auto gfn  = (Launch)dlsym(g_h, "halo_rad_moe_gather");
    auto gifn = (Launch)dlsym(g_h, "halo_rad_moe_gather_inv");
    auto ssc  = (int64_t (*)(const RadArgs*))dlsym(g_h, "halo_rad_moe_scatter_scratch");
    auto gsc  = (int64_t (*)(const RadArgs*))dlsym(g_h, "halo_rad_moe_gather_scratch");
    if (!sfn || !sifn || !gfn || !gifn || !ssc || !gsc) {
        fail("an inverse MoE entry point is missing");
        return;
    }
    const long long M = 12, TK = 4, NE = 16, n = 128;
    const long long T = M * TK;
    uint32_t st = 0x4C0DE000u;
    /* Expert NE means "not on this rank": those slots drop and the sort's tail is -1. */
    const Route r = route(M, TK, NE, st);
    std::vector<int32_t> ids((size_t)T, (int32_t)NE);
    for (long long e = 0; e < NE; ++e)
        for (long long i = r.off[e]; i < r.off[e + 1]; ++i) ids[(size_t)r.sorted[i]] = (int32_t)e;

    Dev dv;
    const RadParam sp[] = { pi("M", M), pi("n_expert", NE), pi("top_k", TK) };
    RadTensor ts[4] = { vec(dv.put_vec(ids), RAD_I32, T),
                        vec(dv.alloc((size_t)T * 4), RAD_I32, T),
                        vec(dv.alloc((size_t)(NE + 1) * 4), RAD_I32, NE + 1),
                        vec(dv.alloc((size_t)NE * 4), RAD_I32, NE) };
    RadTensor ti[5] = { ts[0],
                        vec(dv.alloc((size_t)T * 4), RAD_I32, T),
                        vec(dv.alloc((size_t)(NE + 1) * 4), RAD_I32, NE + 1),
                        vec(dv.alloc((size_t)NE * 4), RAD_I32, NE),
                        vec(dv.alloc((size_t)T * 4), RAD_I32, T) };
    RadArgs sa{}; sa.t = ts; sa.n_t = 4; sa.p = sp; sa.n_p = 3;
    RadArgs si{}; si.t = ti; si.n_t = 5; si.p = sp; si.n_p = 3;
    void* sb1 = nullptr; void* sb2 = nullptr;
    const int64_t nb1 = ssc(&sa), nb2 = ssc(&si);
    if ((nb1 > 0 && hipMalloc(&sb1, (size_t)nb1) != hipSuccess) ||
        (nb2 > 0 && hipMalloc(&sb2, (size_t)nb2) != hipSuccess)) {
        if (sb1) hipFree(sb1);
        if (sb2) hipFree(sb2);
        fail("the scatter rows want scratch and none could be allocated");
        return;
    }
    sa.scratch = sb1; sa.scratch_bytes = nb1;
    si.scratch = sb2; si.scratch_bytes = nb2;
    const int rc_s  = sfn(&sa, nullptr);
    const int rc_si = sifn(&si, nullptr);
    (void)hipDeviceSynchronize();
    const std::vector<int32_t> sorted1 = StDevScope::get_vec<int32_t>(ts[1].data, (size_t)T),
                              off1    = StDevScope::get_vec<int32_t>(ts[2].data, (size_t)(NE + 1)),
                              cnt1    = StDevScope::get_vec<int32_t>(ts[3].data, (size_t)NE),
                              sorted2 = StDevScope::get_vec<int32_t>(ti[1].data, (size_t)T),
                              off2    = StDevScope::get_vec<int32_t>(ti[2].data, (size_t)(NE + 1)),
                              cnt2    = StDevScope::get_vec<int32_t>(ti[3].data, (size_t)NE),
                              inv     = StDevScope::get_vec<int32_t>(ti[4].data, (size_t)T);
    if (rc_s != RAD_OK || rc_si != RAD_OK) {
        fail("the scatter launches returned %d and %d", rc_s, rc_si);
        if (sb1) hipFree(sb1);
        if (sb2) hipFree(sb2);
        return;
    }
    if (sorted1 == sorted2 && off1 == off2 && cnt1 == cnt2)
        ok("moe_scatter_inv: the same sort, offsets and counts as moe_scatter, bit for bit");
    else
        fail("moe_scatter_inv wrote a different sort than moe_scatter over the same ids");
    const std::vector<int32_t> want(r.sorted.begin(), r.sorted.end());
    if (sorted1 == want)
        ok("moe_scatter_inv: the sort is the stable counting sort's, expert by expert");
    else
        fail("the sort differs from the route's stable order");
    std::vector<int32_t> winv((size_t)T, -1);
    for (long long i = 0; i < off1[NE]; ++i) winv[(size_t)sorted1[(size_t)i]] = (int32_t)i;
    if (inv == winv)
        ok("moe_scatter_inv: every kept slot's row in the sort, -1 for a dropped slot");
    else
        fail("the inverse table is inconsistent with the sort it came from");

    /* ---- the gather pair: gather over sorted_tok vs gather_inv over the written table. */
    auto rndf = [&]() { st = st * 1664525u + 1013904223u;
                        return ((st >> 8) & 0xffffu) / 65536.0f - 0.5f; };
    std::vector<uint16_t> hye((size_t)T * n), hew((size_t)(M * TK)), hsh((size_t)M * n), hsg(M);
    for (auto& x : hye) x = f32_to_bf16(rndf());
    for (auto& x : hew) x = f32_to_bf16(rndf());
    for (auto& x : hsh) x = f32_to_bf16(rndf());
    for (auto& x : hsg) x = f32_to_bf16(rndf() * 4.0f);
    const RadParam gp[] = { pi("M", M), pi("n", n), pi("top_k", TK), ps("dtype", "bf16"),
                            ps("act", "none") };
    RadTensor tg[6] = { dense(dv.put_vec(hye), RAD_BF16, T, n),
                        dense(dv.put_vec(hew), RAD_BF16, M, TK),
                        ts[1],
                        dense(dv.put_vec(hsh), RAD_BF16, M, n),
                        dense(dv.put_vec(hsg), RAD_BF16, M, 1),
                        dense(dv.alloc((size_t)M * n * 2), RAD_BF16, M, n) };
    RadTensor gi[6] = { tg[0], tg[1], ti[4], tg[3], tg[4],
                        dense(dv.alloc((size_t)M * n * 2), RAD_BF16, M, n) };
    RadArgs ag{}; ag.t = tg; ag.n_t = 6; ag.p = gp; ag.n_p = 5;
    RadArgs ai{}; ai.t = gi; ai.n_t = 6; ai.p = gp; ai.n_p = 5;
    void* gb1 = nullptr; void* gb2 = nullptr;
    const int64_t ng1 = gsc(&ag), ng2 = gsc(&ai);
    if ((ng1 > 0 && hipMalloc(&gb1, (size_t)ng1) != hipSuccess) ||
        (ng2 > 0 && hipMalloc(&gb2, (size_t)ng2) != hipSuccess)) {
        if (gb1) hipFree(gb1);
        if (gb2) hipFree(gb2);
        if (sb1) hipFree(sb1);
        if (sb2) hipFree(sb2);
        fail("the gather rows want scratch and none could be allocated");
        return;
    }
    ag.scratch = gb1; ag.scratch_bytes = ng1;
    ai.scratch = gb2; ai.scratch_bytes = ng2;
    const int rc_g  = gfn(&ag, nullptr);
    const int rc_gi = gifn(&ai, nullptr);
    (void)hipDeviceSynchronize();
    const std::vector<uint16_t> y1 = StDevScope::get_vec<uint16_t>(tg[5].data, (size_t)(M * n)),
                              y2 = StDevScope::get_vec<uint16_t>(gi[5].data, (size_t)(M * n));
    if (sb1) hipFree(sb1);
    if (sb2) hipFree(sb2);
    if (gb1) hipFree(gb1);
    if (gb2) hipFree(gb2);
    if (rc_g != RAD_OK || rc_gi != RAD_OK) {
        fail("the gather launches returned %d and %d", rc_g, rc_gi);
        return;
    }
    bool nz = false;
    for (uint16_t v : y1) nz |= v != 0;
    if (y1 != y2) fail("moe_gather_inv returned different bytes than moe_gather over the same tables");
    else if (!nz) fail("moe_gather returned all zeros, so the pair proves nothing");
    else ok("moe_gather_inv: the same bytes as moe_gather over sorted_tok and its inverse table");
#endif
}

/* moe_gemm_w4nl by value: the experts through the row's own layout hooks, pointer-array and stacked, both scale groups (64, 32), both a_groups (128,
 * 256), both a_orders, Ornith-shaped geometries (gate_up N 1024 / K 2048 and down N 2048 / K 512,
 * 8 experts, top_k 8: the Qwen3.5-MoE-35B-A3B geometry, assumed) and small ones (two experts, three
 * experts, an N tail). */
static void check_moe_w4nl_numerics() {
    std::printf("== moe_gemm_w4nl, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: moe_gemm_w4nl is not run");
#else
    auto launch = (int (*)(const RadArgs*, RadStream))dlsym(g_h, "r3dh_rad_moe_gemm_w4a8i8");
    const RadOpSchema* s = find_schema("moe_gemm_q");
    if (!launch || !s) { fail("moe_gemm_w4nl: entry point or moe_gemm_q schema missing"); return; }
    //                    M  N     K     NE TK G   AG  order     seed
    const W4nlSpec cs[] = { { 2, 1024, 2048, 8, 8, 64, 128, "token",  0xA101u },
                            { 2, 2048,  512, 8, 8, 32, 256, "sorted", 0xA102u },
                            { 6,  128,  256, 4, 4, 64, 256, "token",  0xA103u },
                            { 6,  192,  384, 3, 2, 32, 128, "sorted", 0xA104u },
                            { 3,   64,  256, 2, 2, 64, 256, "token",  0xA105u },
                            { 4,  256,  512, 2, 4, 32, 128, "token",  0xA106u },
                            /* the stacked-table form (stride[0] > 0), decode and prefill bands */
                            { 2, 1024, 2048, 8, 8, 64, 128, "token",  0xA107u, true },
                            { 6,  192,  512, 3, 2, 32, 256, "sorted", 0xA108u, true },
                            { 40, 256,  512, 4, 4, 64, 128, "token",  0xA109u, true },
                            { 40, 128,  256, 4, 4, 32, 256, "token",  0xA10Au } };
    for (const W4nlSpec& sp : cs) {
        char what[96];
        std::snprintf(what, sizeof what, "moe_gemm_w4nl N %lld K %lld NE %lld G %lld AG %lld %s",
                      sp.N, sp.K, sp.NE, sp.G, sp.AG, sp.order);
        Case c;
        W4nlHost H;
        if (build_w4nl_case(c, s, sp, &H)) { fail("%s: the case did not build", what); continue; }
        RadArgs a{};
        a.t = c.t; a.n_t = 10; a.p = c.p; a.n_p = c.n_p;
        const int rc = launch(&a, nullptr);
        (void)hipDeviceSynchronize();
        const long long T = sp.M * sp.TK, N = sp.N, K = sp.K, G = sp.G, AG = sp.AG, NG = K / G;
        auto y = StDevScope::get_vec<uint16_t>(c.t[8].data, (size_t)(T * N));
        uint64_t hsh = 14695981039346656037ull;
        for (uint16_t v : y) hsh = (hsh ^ v) * 1099511628211ull;
        if (rc != RAD_OK) {
            fail("%s: the launch returned %d", what, rc);
        } else {
            const bool sorted_a = std::strcmp(sp.order, "sorted") == 0;
            long long exact = 0, off1 = 0, worse = 0;
            for (long long i = 0; i < T; ++i) {
                const long long e = i / (T / sp.NE);
                const long long tok = sorted_a ? i : H.sorted[i] / sp.TK;
                for (long long n = 0; n < N; ++n) {
                    float acc = 0.f;
                    for (long long gi = 0; gi < NG; ++gi) {
                        float sub = 0.f;
                        for (long long k = gi * G; k < (gi + 1) * G; ++k) {
                            const uint32_t code =
                                (H.codes[e][(size_t)((n * K + k) >> 1)] >> (4 * (k & 1))) & 15u;
                            sub += (float)H.a[(size_t)(tok * K + k)] * H.tab[e][code];
                        }
                        const float sa = H.asc[(size_t)(tok * (K / AG) + (gi * G) / AG)];
                        const float sb = e4m3_to_f32(H.sc[e][(size_t)(n * NG + gi)]) * H.lvl[e];
                        acc += sub * sa * sb;
                    }
                    const int dv = (int)y[(size_t)(i * N + n)] - (int)f32_to_bf16(acc);
                    if (dv == 0) ++exact; else if (dv == 1 || dv == -1) ++off1; else ++worse;
                }
            }
            const long long tot = T * N;
            if (worse == 0 && exact * 100 >= tot * 99)
                ok("%s: %lld/%lld bit-identical, %lld one ulp off y fnv %016llx", what, exact, tot, off1,
                   (unsigned long long)hsh);
            else
                fail("%s: %lld/%lld bit-identical, %lld one ulp off, %lld worse y fnv %016llx", what, exact,
                     tot, off1, worse, (unsigned long long)hsh);
        }
        for (void* d : c.dev) (void)hipFree(d);
    }
#endif
}

/* ---- --perfrgs <M> [--halo <libhalo.so>] : the fused router op timed at the served geometry
 * (512 experts, K 2560, top_k 10, norm, the shared expert's gate). Prints microseconds a call, warm
 * (200 back-to-back launches) and cold (a 192 MB memset before each launch evicts the weights;
 * median of 100), for libr3d's row (moe_router_gemm_topk_scatter_upto64, or the one --rgrow names) and,
 * with --halo, libhalo's router_gemm_topk_scatter_bf16 from the second plugin. Both plugins are
 * driven through the same RadKernelInfo ABI with identical inputs. */
static long long g_perfrgs = 0;
static const char* g_halo_path = nullptr;
static const char* g_rgrow = nullptr;   /* --rgrow <row>: the libr3d row --perfrgs times */

static const RadKernelInfo* perf_find_row(void* h, const char* name)
{
    auto cnt = (int (*)(void))dlsym(h, "rad_kernel_count");
    auto at = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    if (!cnt || !at) return nullptr;
    for (int i = 0; i < cnt(); ++i) {
        const RadKernelInfo* r = at(i);
        if (r && r->name && !std::strcmp(r->name, name)) return r;
    }
    return nullptr;
}

#ifdef RAD_HAVE_HIP
static void perf_time_launch(const RadKernelInfo* k, const RadArgs& a, const char* label,
                             const char* row, long long M, int ramp_iters) {
    hipStream_t hs = nullptr;
    hipStreamCreate(&hs);
    const size_t fb = (size_t)192 << 20;
    StDevBuf flush;
    (void)flush.alloc(fb, false);
    const int rc = k->launch(&a, (RadStream)hs);
    hipStreamSynchronize(hs);
    if (rc != RAD_OK) {
        std::printf("%s: launch returned %d\n", label, rc);
        hipStreamDestroy(hs);
        return;
    }
    for (int i = 0; i < ramp_iters; ++i) k->launch(&a, (RadStream)hs);
    hipStreamSynchronize(hs);
    hipEvent_t e0, e1;
    hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0, hs);
    for (int i = 0; i < 200; ++i) k->launch(&a, (RadStream)hs);
    hipEventRecord(e1, hs);
    hipEventSynchronize(e1);
    float ms = 0.f;
    hipEventElapsedTime(&ms, e0, e1);
    const double warm = 1000.0 * ms / 200.0;
    std::vector<double> cold;
    for (int i = 0; flush && i < 100; ++i) {
        hipMemsetAsync(flush.p, i, fb, hs);
        hipEventRecord(e0, hs);
        k->launch(&a, (RadStream)hs);
        hipEventRecord(e1, hs);
        hipEventSynchronize(e1);
        hipEventElapsedTime(&ms, e0, e1);
        cold.push_back(1000.0 * ms);
    }
    std::sort(cold.begin(), cold.end());
    std::printf("%-8s M=%-3lld %-34s warm %7.1f us   cold(median) %7.1f us\n", label, M, row, warm,
                cold.empty() ? 0.0 : cold[cold.size() / 2]);
    hipEventDestroy(e0); hipEventDestroy(e1);
    hipStreamDestroy(hs);
}
#endif

static void perf_one(void* h, const char* label, const char* row, long long M)
{
#ifdef RAD_HAVE_HIP
    using namespace moenum;
    const RadKernelInfo* k = perf_find_row(h, row);
    if (!k || !k->init || !k->fini || !k->launch) { std::printf("%s: row '%s' absent\n", label, row); return; }
    const long long ne = 512, K = 2560, tk = 10, T = M * tk;
    StLcg32 rng(0xC0FFEE00u + (uint32_t)M);
    std::vector<uint16_t> ha((size_t)(M * K)), hb((size_t)(ne * K)), hg((size_t)K);
    for (auto& v : ha) v = rng.next_bf16(0.12f);
    for (auto& v : hb) v = rng.next_bf16(0.12f);
    for (auto& v : hg) v = rng.next_bf16(0.12f);
    Dev dv;
    void* dA = dv.put_vec(ha);
    void* dB = dv.put_vec(hb);
    void* dG = dv.put_vec(hg);
    void* dL = dv.put(nullptr, (size_t)(M * ne) * 2);
    void* dI = dv.put(nullptr, (size_t)T * 4);
    void* dW = dv.put(nullptr, (size_t)T * 2);
    void* dS = dv.put(nullptr, (size_t)T * 4);
    void* dO = dv.put(nullptr, (size_t)(ne + 1) * 4);
    void* dC = dv.put(nullptr, (size_t)ne * 4);
    void* dY = dv.put(nullptr, (size_t)M * 2);
    RadTensor t[10] = { dense(dA, RAD_BF16, M, K), dense(dB, RAD_BF16, ne, K), dense(dG, RAD_BF16, K, 1),
                        dense(dL, RAD_BF16, M, ne), vec(dI, RAD_I32, T), vec(dW, RAD_BF16, T),
                        vec(dS, RAD_I32, T), vec(dO, RAD_I32, ne + 1), vec(dC, RAD_I32, ne),
                        vec(dY, RAD_BF16, M) };
    const RadParam ip[] = { pi("M", 64), pi("K", K), pi("n_expert", ne), pi("top_k", tk), pi("norm", 1), ps("dtype", "bf16") };
    const RadParam p[] = { pi("M", M), pi("K", K), pi("n_expert", ne), pi("n_local", ne), pi("top_k", tk),
                           pi("norm", 1), ps("dtype", "bf16"), pi("expert_base", 0) };
    RadArgs a{};
    a.t = t; a.n_t = 10; a.p = p; a.n_p = (int)(sizeof(p) / sizeof(p[0])); a.world_size = 1;
    const int64_t sb = k->scratch ? k->scratch(&a) : 0;
    void* sc = sb > 0 ? dv.put(nullptr, (size_t)sb) : nullptr;
    a.scratch = sc; a.scratch_bytes = sb;
    void* inst = nullptr;
    if (k->init(ip, (int)(sizeof(ip) / sizeof(ip[0])), 0, 1, &inst) != RAD_OK) { std::printf("%s: init failed\n", label); return; }
    a.instance = inst;
    perf_time_launch(k, a, label, row, M, 20);
    k->fini(inst);
#else
    (void)h; (void)label; (void)row; (void)M;
    std::printf("built without HIP\n");
#endif
}

/* ---- --perfrope <M> [--halo <libhalo.so>] : the rope op timed three ways at the served geometry.
 * libr3d WITH its init (instance cached ladder), libr3d WITHOUT an instance (a.instance null, the
 * per-launch ladder), and libhalo's rope_bf16 (no init). Same timing loop as --perfrgs:
 * warm = 200 back-to-back launches after a 4000-launch ramp (the first case in a process otherwise
 * times a GPU still at idle clocks, +3 us), cold = median of 100 after a 192 MB memset. */
static long long g_perfrope = 0;

struct RopePerfCase {
    const char* tag;       /* printed in the label */
    const char* r3d_row;   /* libr3d row */
    const char* halo_row;  /* libhalo row */
    long long hd, nh, rot; /* rot 0: no rotary_dim param */
    const char* mode;
    const char* sections;  /* nullptr: [M] positions, no sections param; else [3, M] positions */
};

static void perf_rope_one(void* h, const char* label, const char* row, long long M, const RopePerfCase& c, bool with_init)
{
#ifdef RAD_HAVE_HIP
    using namespace moenum;
    const RadKernelInfo* k = perf_find_row(h, row);
    if (!k || !k->launch) { std::printf("%s: row '%s' absent\n", label, row); return; }
    const long long width = c.nh * c.hd;
    std::vector<uint16_t> hx((size_t)(M * width));
    for (size_t i = 0; i < hx.size(); ++i) hx[i] = f32_to_bf16((float)(((long long)(i * 7) % 23) - 11) / 5.0f);
    const long long ncomp = c.sections ? 3 : 1;
    std::vector<int32_t> pos((size_t)(ncomp * M));
    for (long long i = 0; i < ncomp * M; ++i) pos[(size_t)i] = (int32_t)(i * 131 % 4093);
    Dev dv;
    void* dx = dv.put_vec(hx);
    void* dp = dv.put_vec(pos);
    RadTensor t[2] = { dense(dx, RAD_BF16, M, width),
                       c.sections ? dense(dp, RAD_I32, 3, M) : vec(dp, RAD_I32, M) };
    std::vector<RadParam> p = { pi("M", M), pi("head_dim", c.hd), pi("n_head", c.nh), pi("n_head_kv", 0),
                                st_pf("theta", 1e7), st_pf("scale", 1.0), ps("mode", c.mode) };
    if (c.rot) p.push_back(pi("rotary_dim", c.rot));
    if (c.sections) p.push_back(ps("sections", c.sections));
    RadArgs a{};
    a.t = t; a.n_t = 2; a.p = p.data(); a.n_p = (int)p.size(); a.world_size = 1;
    const int64_t sb = k->scratch ? k->scratch(&a) : 0;
    void* sc = sb > 0 ? dv.put(nullptr, (size_t)sb) : nullptr;
    a.scratch = sc; a.scratch_bytes = sb;
    void* inst = nullptr;
    if (with_init && k->init) {
        if (k->init(p.data(), (int)p.size(), 0, 1, &inst) != RAD_OK || !inst) { std::printf("%s: init failed\n", label); return; }
    }
    a.instance = inst;
    perf_time_launch(k, a, label, row, M, 4000);
    if (k->fini && inst) k->fini(inst);
#else
    (void)h; (void)label; (void)row; (void)M; (void)c; (void)with_init;
    std::printf("built without HIP\n");
#endif
}

static void rope_perf_main(long long M)
{
    const RopePerfCase cases[2] = {
        { "neox128h32", "rope_bf16",    "rope_bf16", 128, 32, 0,  "neox",   nullptr },
        { "imrope256h24", "rope_mc_bf16", "rope_bf16", 256, 24, 64, "imrope", "11 11 10" },
    };
    void* hh = nullptr;
    if (g_halo_path) {
        hh = dlopen(g_halo_path, RTLD_NOW | RTLD_LOCAL);
        if (!hh) std::printf("libhalo: %s\n", dlerror());
    }
    for (const RopePerfCase& c : cases) {
        char l1[96], l2[96], l3[96];
        std::snprintf(l1, sizeof(l1), "r3d-cached/%s", c.tag);
        std::snprintf(l2, sizeof(l2), "r3d-noinst/%s", c.tag);
        std::snprintf(l3, sizeof(l3), "halo/%s", c.tag);
        perf_rope_one(g_h, l1, c.r3d_row, M, c, true);
        perf_rope_one(g_h, l2, c.r3d_row, M, c, false);
        if (hh) perf_rope_one(hh, l3, c.halo_row, M, c, true);
    }
}

static void router_perf_main(long long M)
{
    /* The first timing of a plugin's kernel in a process runs ~2x slow warm (the same ISA: whichever
     * plugin went first, or was loaded first, read 17% behind the other). One unread pass per plugin
     * ("warmup" lines) before the pass that counts. */
    perf_one(g_h, "warmup", g_rgrow ? g_rgrow : "moe_router_gemm_topk_scatter_upto64", M);
    perf_one(g_h, "libr3d", g_rgrow ? g_rgrow : "moe_router_gemm_topk_scatter_upto64", M);
    if (g_halo_path) {
        void* hh = dlopen(g_halo_path, RTLD_NOW | RTLD_LOCAL);
        if (!hh) { std::printf("libhalo: %s\n", dlerror()); return; }
        perf_one(hh, "warmup", "router_gemm_topk_scatter_bf16", M);
        perf_one(hh, "libhalo", "router_gemm_topk_scatter_bf16", M);
    }
}

/* ------------------------------------------------------------------ the two-rank all-reduce
 * The collective rows need a peer, so no single-process row loop can run them (they have no operand
 * description and the loop skips them). This runs the exact two-rank all-reduce the way the engine
 * does: one thread a rank, each calling init (the peer rendezvous allocates the scratch and flags,
 * on gfx110x as hipDeviceMallocUncached), then launching on its own card. Rank r contributes
 * (r + 1) * (1 + i % 7) * (round + 1), so the sum is 3 * (1 + i % 7) * (round + 1) in fp32, exactly,
 * and a stale slot or an early flag read shows as a wrong element. Three rounds on one instance, so
 * the double-buffered slots are each reused.
 *
 *   two or more gfx11 cards: rank r on card r.
 *   R3D_SELFTEST_ONE_CARD=1: both ranks on card 0, each on its own non-blocking stream, with the
 *   launch pinned to 2 blocks of 256 threads so both ranks' grids are resident at once (a rank
 *   whose blocks never start never publishes its flag, and the other spins). Protocol, allocation
 *   and arithmetic are checked; the cross-card link is not.
 * Neither condition holding is a skip. */
struct ArRank {
    const RadKernelInfo* row = nullptr;
    int rank = 0, dev = 0;
    bool one_card = false;
    long long numel = 0;
    void* inst = nullptr;
    int rc_init = RAD_E_STATE, rc_launch = RAD_OK;
    long long bad = 0;
};
#ifdef RAD_HAVE_HIP
static void ar_rank_worker(ArRank* t) {
    using namespace moenum;
    if (hipSetDevice(t->dev) != hipSuccess) { t->rc_init = RAD_E_DEVICE; return; }
    hipStream_t st = nullptr;
    if (t->one_card && hipStreamCreateWithFlags(&st, hipStreamNonBlocking) != hipSuccess) {
        t->rc_init = RAD_E_DEVICE; return;
    }
    std::vector<RadParam> p = { pi("world_size", 2), pi("numel", t->numel), ps("dtype", "fp32"),
                                pi("exact", 1) };
    t->rc_init = t->row->init(p.data(), (int)p.size(), t->rank, 2, &t->inst);
    if (t->rc_init != RAD_OK) return;
    if (t->one_card) { p.push_back(pi("nblocks", 2)); p.push_back(pi("nthreads", 256)); }
    StDevBuf din, dout;
    if (!din.alloc((size_t)t->numel * 4, false) || !dout.alloc((size_t)t->numel * 4, false)) {
        t->rc_launch = RAD_E_NOMEM;
        return;
    }
    std::vector<float> h((size_t)t->numel), got((size_t)t->numel);
    for (int round = 0; round < 3 && t->rc_launch == RAD_OK; ++round) {
        for (long long i = 0; i < t->numel; ++i)
            h[(size_t)i] = (float)((t->rank + 1) * (1 + i % 7) * (round + 1));
        /* Staged on the rank's own stream, the one the launch runs on. The one-card stream is
         * non-blocking, so a NULL-stream hipMemcpy/hipMemset is ordered against neither it nor the
         * other rank's, and the copy or the zero fill can then land on either side of the kernel:
         * a whole round reads round-1 input or a zeroed output. That was 48e's intermittent
         * "round 0 right, rounds 1-2 wholly wrong"; the kernel's round protocol is fine (see
         * r3dh_ar_seq.h -- scratch alternates per launch so back-to-back rounds may overlap). */
        hipMemcpyAsync(din.p, h.data(), (size_t)t->numel * 4, hipMemcpyHostToDevice, st);
        hipMemsetAsync(dout.p, 0, (size_t)t->numel * 4, st);
        RadTensor ts[2] = { vec(din.p, RAD_F32, t->numel), vec(dout.p, RAD_F32, t->numel) };
        RadArgs a{};
        a.t = ts; a.n_t = 2; a.p = p.data(); a.n_p = (int)p.size();
        a.instance = t->inst; a.rank = t->rank; a.world_size = 2;
        t->rc_launch = t->row->launch(&a, (RadStream)st);
        if (st) hipStreamSynchronize(st); else hipDeviceSynchronize();
        dout.get_into(got);
        for (long long i = 0; i < t->numel; ++i)
            if (got[(size_t)i] != (float)(3 * (1 + i % 7) * (round + 1))) ++t->bad;
    }
}

/* ================================================================== the four-class expert GEMMs
 *
 * moe_gemm_q_mod4 reads expert e from class e % 4's table at entry e / 4, and the w4a8i8 / w4a8i8h
 * names of the two-class row read class e % 2 at e / 2. Each form runs over planes the row's own
 * hooks stored, with the operand each class binds, and is compared with the product on the host:
 * a group of K summed, scaled by its weight scale and its activation scale, added in f32. */
#ifdef RAD_HAVE_HIP
struct MoeClsSpec {
    const char* fn; int ncls; const char* dtype; long long M, N, K, NE, TK, AG; bool sorted; uint32_t seed;
};

static void check_moe_cls_case(const MoeClsSpec& sp) {
    using namespace moenum;
    const std::string dt(sp.dtype);
    const bool i8w = dt.rfind("i8a8", 0) == 0, ai8 = i8w || dt.find("a8i8") != std::string::npos;
    const int G = dt.rfind("w4nl64", 0) == 0 ? 64 : dt.rfind("w4nl32", 0) == 0 ? 32 : 128;
    const bool nl = G != 128;
    const long long N = sp.N, K = sp.K, NE = sp.NE, T = sp.M * sp.TK, NG = K / G, AR = sp.sorted ? T : sp.M;
    const std::string what = fmt("%s %s M %lld N %lld K %lld NE %lld TK %lld a_group %lld %s", sp.fn + 9, sp.dtype, sp.M, N,
                                 K, NE, sp.TK, sp.AG, sp.sorted ? "sorted" : "token");
    auto fn = (Launch)dlsym(g_h, sp.fn);
    using LayoutFn = int (*)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, RadLayout*);
    using RelayoutFn = int (*)(const RadParam*, int, int, const RadEncoding*, const int*, const RadTensor*, int, void*, int64_t);
    auto lay = (LayoutFn)dlsym(g_h, sp.ncls == 4 ? "halo_rad_layout_moe_w4_mod4" : "halo_rad_layout_moe_w4");
    auto rel = (RelayoutFn)dlsym(g_h, sp.ncls == 4 ? "halo_rad_relayout_moe_w4_mod4" : "halo_rad_relayout_moe_w4");
    if (!fn || !lay || !rel) { fail("%s: an entry point is missing", what.c_str()); return; }
    std::vector<RadParam> p = { pi("M", sp.M), pi("N", N), pi("K", K), pi("n_expert", NE), pi("top_k", sp.TK),
                                pi("group", 128), ps("a_order", sp.sorted ? "sorted" : "token"), ps("dtype", sp.dtype),
                                pi("parts", 1), pi("a_group", sp.AG) };

    RadEncoding enc;
    std::memset(&enc, 0, sizeof enc);
    rad_enc_copy_str(enc.scheme, "affine");
    if (dt.back() == 'h') rad_enc_copy_str(enc.transform, "fwht128");
    auto plane = [&](int i, const char* role, uint32_t d, int kind, long long b0, long long b1) {
        rad_enc_copy_str(enc.plane[i].role, role);
        enc.plane[i].dtype = d; enc.plane[i].kind = kind;
        enc.plane[i].block[0] = b0; enc.plane[i].block[1] = b1;
    };
    enc.n_planes = nl ? 4 : 2;
    plane(0, "codes", nl ? RAD_U4 : RAD_I4, RAD_PLANE_TILED, 1, 1);
    plane(1, "scale", nl ? RAD_F8E4M3 : RAD_BF16, RAD_PLANE_TILED, 1, G);
    if (nl) {
        plane(2, "scale.1", RAD_F32, RAD_PLANE_TILED, 0, 0);
        plane(3, "table", RAD_F32, RAD_PLANE_TABLE, 0, 0);
        enc.plane[3].extent[0] = 1; enc.plane[3].extent[1] = 16;
    }

    StLcg32 rnd(sp.seed);
    std::vector<uint8_t> a((size_t)(AR * K));
    std::vector<float> av(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        if (ai8) { const int c = (int)(rnd.next_u16() % 255u) - 127; a[i] = (uint8_t)(int8_t)c; av[i] = (float)c; }
        else     { a[i] = f32_to_e4m3(rnd.next_sym(64.0f)); av[i] = e4m3_to_f32(a[i]); }
    }
    std::vector<float> as((size_t)(AR * (K / sp.AG)));
    for (float& x : as) x = 0.002f + 0.01f * (float)rnd.next_u8() / 255.0f;
    std::vector<int32_t> sorted((size_t)T), off((size_t)(NE + 1));
    for (long long i = 0; i < T; ++i) sorted[(size_t)i] = (int32_t)((i * 7) % T);
    for (long long e = 0; e <= NE; ++e) off[(size_t)e] = (int32_t)(e * T / NE);

    /* Every expert: its values on the host, and its planes as the hooks store them, on the card. */
    StDevScope dv;
    std::vector<std::vector<float>> wv((size_t)NE), sv((size_t)NE);
    std::vector<std::vector<void*>> wp((size_t)sp.ncls), wsp((size_t)sp.ncls);
    uint32_t wdt = RAD_I8;
    for (long long e = 0; e < NE; ++e) {
        std::vector<uint8_t> code((size_t)(i8w ? N * K : N * K / 2)), sc((size_t)(N * NG * (nl ? 1 : 2)));
        for (uint8_t& x : code) x = i8w ? (uint8_t)(int8_t)((int)(rnd.next_u16() % 255u) - 127) : (uint8_t)rnd.next_u8();
        wv[(size_t)e].resize((size_t)(N * K));
        for (long long j = 0; j < N * K; ++j) {
            const int c = i8w ? (int8_t)code[(size_t)j] : (code[(size_t)(j >> 1)] >> (4 * (j & 1))) & 15;
            wv[(size_t)e][(size_t)j] = nl ? kW4nlTable[c] : (float)(i8w || c < 8 ? c : c - 16);
        }
        sv[(size_t)e].resize((size_t)(N * NG));
        for (long long j = 0; j < N * NG; ++j) {
            if (nl) {
                sc[(size_t)j] = (uint8_t)((((rnd.next_u8() % 8u) + 4u) << 3) | (rnd.next_u8() & 7u));
                sv[(size_t)e][(size_t)j] = e4m3_to_f32(sc[(size_t)j]) * kW4G64Scale;
            } else {
                const uint16_t b = f32_to_bf16(0.001f + 0.02f * (float)rnd.next_u8() / 255.0f);
                std::memcpy(sc.data() + 2 * j, &b, 2);
                sv[(size_t)e][(size_t)j] = bf16_to_f32(b);
            }
        }
        const int q = (int)(e % sp.ncls), wo = q ? 4 + 2 * q : 2;   /* operands 2/3, 6/7, 8/9, 10/11 */
        if (!i8w) {
            float tab[16], lvl = kW4G64Scale;
            std::memcpy(tab, kW4nlTable, sizeof tab);
            const RadTensor pw[2] = { dense(code.data(), enc.plane[0].dtype, N, K), dense(tab, RAD_F32, 1, 16) };
            const RadTensor pss[2] = { dense(sc.data(), RAD_F8E4M3, N, NG), dense(&lvl, RAD_F32, 1, 1) };
            const int sel_w[2] = { 0, 3 }, sel_s[2] = { 1, 2 }, np = nl ? 2 : 1;
            RadLayout L{};
            if (lay(p.data(), (int)p.size(), wo, &enc, sel_w, pw, np, &L) != RAD_OK) { fail("%s: the weight hook refused", what.c_str()); return; }
            wdt = (uint32_t)L.dtype;
            std::vector<uint8_t> st((size_t)L.bytes);
            if (rel(p.data(), (int)p.size(), wo, &enc, sel_w, pw, np, st.data(), L.bytes) != RAD_OK) { fail("%s: the weight relayout refused", what.c_str()); return; }
            code.swap(st);
            if (nl) {
                if (lay(p.data(), (int)p.size(), wo + 1, &enc, sel_s, pss, 2, &L) != RAD_OK) { fail("%s: the scale hook refused", what.c_str()); return; }
                st.assign((size_t)L.bytes, 0);
                if (rel(p.data(), (int)p.size(), wo + 1, &enc, sel_s, pss, 2, st.data(), L.bytes) != RAD_OK) { fail("%s: the scale relayout refused", what.c_str()); return; }
                sc.swap(st);
            }
        }
        wp[(size_t)q].push_back(dv.put_vec(code));
        wsp[(size_t)q].push_back(dv.put_vec(sc));
    }
    std::vector<RadTensor> t(sp.ncls == 4 ? 14 : 10);
    t[0] = dense(dv.put_vec(a), ai8 ? RAD_I8 : RAD_F8E4M3, AR, K);
    t[1] = dense(dv.put_vec(as), RAD_F32, AR, K / sp.AG);
    t[4] = vec(dv.put_vec(sorted), RAD_I32, T);
    t[5] = vec(dv.put_vec(off), RAD_I32, NE + 1);
    for (int q = 0; q < sp.ncls; ++q) {
        const int wo = q ? 4 + 2 * q : 2;
        t[(size_t)wo] = st_tensor(dv.put_vec(wp[(size_t)q]), wdt, { (int64_t)wp[(size_t)q].size(), N, K });
        t[(size_t)wo + 1] = st_tensor(dv.put_vec(wsp[(size_t)q]), nl ? RAD_F8E4M3 : RAD_BF16, { (int64_t)wp[(size_t)q].size(), N, NG });
        t[(size_t)wo].stride[0] = t[(size_t)wo + 1].stride[0] = 0;
    }
    const size_t yo = sp.ncls == 4 ? 12 : 8;
    t[yo] = dense(dv.put_vec(std::vector<uint16_t>((size_t)(T * N), 0x7fc0u)), RAD_BF16, T, N);
    const int rc = launch_sync(fn, t.data(), (int)t.size(), p);
    if (rc != RAD_OK) { fail("%s: the launch returned %d", what.c_str(), rc); return; }

    std::vector<double> ref((size_t)(T * N));
    for (long long e = 0; e < NE; ++e)
        for (long long i = off[(size_t)e]; i < off[(size_t)e + 1]; ++i) {
            const long long r = sp.sorted ? i : sorted[(size_t)i] / sp.TK;
            for (long long n = 0; n < N; ++n) {
                double acc = 0;
                for (long long g = 0; g < NG; ++g) {
                    double sub = 0;
                    for (long long k = g * G; k < (g + 1) * G; ++k)
                        sub += (double)av[(size_t)(r * K + k)] * wv[(size_t)e][(size_t)(n * K + k)];
                    acc += sub * sv[(size_t)e][(size_t)(n * NG + g)] * as[(size_t)(r * (K / sp.AG) + g * G / sp.AG)];
                }
                ref[(size_t)(i * N + n)] = acc;
            }
        }
    compare(what.c_str(), ref, StDevScope::get_vec<uint16_t>(t[yo].data, (size_t)(T * N)), 3e-3);
}

/* moe_gemm_iqr's own cases through the four-class row: a launch over the even and odd experts'
 * tables becomes one over classes 0 to 3 of the same entries, so every check of st_moe_iqr_case
 * holds for it as it is. */
static RadLaunchFn g_iqr_mod4 = nullptr;
static int iqr_as_mod4(const RadArgs* a, RadStream s) {
    std::vector<RadTensor> t(14);
    StDevScope dv;
    for (int o : { 0, 1, 4, 5 }) t[(size_t)o] = a->t[o];
    t[12] = a->t[8];
    for (int q = 0; q < 4; ++q)
        for (int sc = 0; sc < 2; ++sc) {
            RadTensor x = a->t[(q & 1 ? 6 : 2) + sc];
            std::vector<void*> all((size_t)x.shape[0]), mine;
            if (hipMemcpy(all.data(), x.data, all.size() * sizeof(void*), hipMemcpyDeviceToHost) != hipSuccess) return RAD_E_DEVICE;
            for (size_t i = (size_t)(q >> 1); i < all.size(); i += 2) mine.push_back(all[i]);
            x.data = dv.put_vec(mine);
            x.shape[0] = (int64_t)mine.size();
            t[(size_t)((q ? 4 + 2 * q : 2) + sc)] = x;
        }
    std::vector<RadParam> p;
    for (int i = 0; i < a->n_p; ++i) {
        const RadParam& x = a->p[i];
        const char* const to[4][3] = { { "N", "N", "N_2" }, { "K", "K", "K_2" }, { "N_odd", "N_1", "N_3" }, { "K_odd", "K_1", "K_3" } };
        bool split = false;
        for (const auto& m : to)
            if (!std::strcmp(x.key, m[0])) {
                p.push_back(st_pi(m[1], x.ival));
                p.push_back(st_pi(m[2], x.ival));
                split = true;
            }
        if (!split) p.push_back(x);
    }
    RadArgs b = *a;
    b.t = t.data(); b.n_t = 14; b.p = p.data(); b.n_p = (int)p.size();
    const int rc = g_iqr_mod4(&b, s);
    (void)hipDeviceSynchronize();   /* before this scope's tables go */
    return rc;
}
#endif

static void check_moe_mod4_numerics() {
    std::printf("== the four-class expert GEMMs, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    /* A decode step, a prefill chunk, and an expert count 4 does not divide. */
    const char* const w4i = "r3dh_rad_moe_gemm_w4a8i8_mod4";
    const char* const w4e = "r3dh_rad_moe_gemm_w4a8_mod4";
    const char* const i8i = "r3dh_rad_moe_gemm_i8a8_mod4";
    const MoeClsSpec cs[] = {
        { i8i, 4, "i8a8h", 2, 1024, 512, 8, 8, 256, false, 0xB001u },  { i8i, 4, "i8a8", 40, 128, 512, 7, 4, 128, true, 0xB002u },
        { w4i, 4, "w4nl64a8i8h", 2, 1024, 512, 8, 8, 128, false, 0xB003u }, { w4i, 4, "w4nl32a8i8h", 40, 128, 512, 7, 4, 256, true, 0xB004u },
        { w4i, 4, "w4a8i8h", 2, 1024, 512, 8, 8, 256, false, 0xB005u }, { w4i, 4, "w4a8i8", 40, 128, 512, 7, 4, 128, true, 0xB006u },
        { w4e, 4, "w4a8", 2, 1024, 512, 8, 8, 128, false, 0xB007u },   { w4e, 4, "w4a8h", 40, 128, 512, 7, 4, 128, true, 0xB008u },
        { w4e, 4, "w4nl64a8h", 2, 1024, 512, 8, 8, 128, false, 0xB009u }, { w4e, 4, "w4nl32a8h", 40, 128, 512, 7, 4, 128, true, 0xB00Au },
        { "r3dh_rad_moe_gemm_w4a8i8", 2, "w4a8i8h", 2, 1024, 512, 8, 8, 128, false, 0xB00Bu },
        { "r3dh_rad_moe_gemm_w4a8i8", 2, "w4a8i8", 40, 128, 512, 7, 4, 256, true, 0xB00Cu },
    };
    for (const MoeClsSpec& sp : cs) check_moe_cls_case(sp);

    auto row = [](const char* name) -> const RadKernelInfo* {
        for (int i = 0; i < rows(); ++i)
            if (row_at(i) && !std::strcmp(row_at(i)->name, name)) return row_at(i);
        return nullptr;
    };
    if (!row("moe_gemm_iqr_mod4")) { skip("moe_gemm_iqr_mod4 is not in this build"); return; }
    static RadKernelInfo as4;
    as4 = *row("moe_gemm_iqr");
    g_iqr_mod4 = row("moe_gemm_iqr_mod4")->launch;
    as4.launch = iqr_as_mod4;
    auto find = [&](const char* name) { return std::strcmp(name, "moe_gemm_iqr") ? row(name) : (const RadKernelInfo*)&as4; };
    auto report = [](const char* what, bool good, const std::string& why) {
        if (good) ok("mod4 of %s: %s", what, why.c_str());
        else fail("mod4 of %s: %s", what, why.c_str());
    };
    for (const MoeIqrShape& sh : st_moe_iqr_base_shapes()) st_moe_iqr_case(sh, "gemm_nt_q_iqr_m64", find, report);
#endif
}

/* ================================================================== the GEMM and logits rows
 *
 * The stored forms over planes the row's own hooks wrote, against the product on the host. */
#ifdef RAD_HAVE_HIP
static void check_i8a8_rb_case(const RadKernelInfo* r, long long rb, long long M, long long N, long long K, const char* dtype) {
    using namespace moenum;
    const long long nkb = K / 128;
    const std::string what = fmt("%s, M %lld N %lld K %lld %s", r->name, M, N, K, dtype);
    StLcg32 rnd((uint32_t)(0xB100 + rb + M));
    Planes p;
    p.enc = rad_enc_affine(RAD_I8, RAD_BF16, 1, 128);
    if (!std::strcmp(dtype, "i8a8h")) rad_enc_copy_str(p.enc.transform, "fwht128");
    p.size(N, K);
    for (uint8_t& x : p.data[0]) x = (uint8_t)(int8_t)((int)(rnd.next_u16() % 255u) - 127);
    std::vector<float> ws((size_t)(N * nkb));
    for (long long n = 0; n < N; ++n)
        for (long long g = 0; g < nkb; ++g) {
            /* every row of a block holds the block's scale */
            const float v = n % rb ? ws[(size_t)((n - n % rb) * nkb + g)] : 0.001f + 0.02f * (float)rnd.next_u8() / 255.0f;
            rad_store_f32(p.data[1].data(), RAD_BF16, n * nkb + g, v);
            ws[(size_t)(n * nkb + g)] = rad_load_f32(p.data[1].data(), RAD_BF16, n * nkb + g);
        }
    const std::vector<RadParam> prm = { pi("M", M), pi("N", N), pi("K", K), pi("group", 128), ps("dtype", dtype), pi("w_rb", rb) };
    std::vector<uint8_t> w, s;
    const int rw = stored(r, prm, 2, p, { "codes" }, &w), rs = stored(r, prm, 3, p, { "scale" }, &s);
    if (rw != RAD_OK || rs != RAD_OK) { fail("%s: the relayout returned %d/%d", what.c_str(), rw, rs); return; }
    std::vector<int8_t> a((size_t)(M * K));
    for (int8_t& x : a) x = (int8_t)((int)(rnd.next_u16() % 255u) - 127);
    std::vector<float> as((size_t)(M * nkb));
    for (float& x : as) x = 0.002f + 0.01f * (float)rnd.next_u8() / 255.0f;
    StDevScope dv;
    const RadTensor t[5] = { dense(dv.put_vec(a), RAD_I8, M, K), dense(dv.put_vec(as), RAD_F32, M, nkb),
                             dense(dv.put_vec(w), RAD_I8, N, K), dense(dv.put_vec(s), RAD_BF16, N, nkb),
                             dense(dv.put_vec(std::vector<uint16_t>((size_t)(M * N), 0x7fc0u)), RAD_BF16, M, N) };
    const int rc = launch_sync((Launch)r->launch, t, 5, prm);
    if (rc != RAD_OK) { fail("%s: the launch returned %d", what.c_str(), rc); return; }
    std::vector<double> ref((size_t)(M * N));
    for (long long m = 0; m < M; ++m)
        for (long long n = 0; n < N; ++n)
            for (long long g = 0; g < nkb; ++g) {
                long long sub = 0;
                for (long long k = g * 128; k < (g + 1) * 128; ++k)
                    sub += (long long)a[(size_t)(m * K + k)] * (int8_t)p.data[0][(size_t)(n * K + k)];
                ref[(size_t)(m * N + n)] += (double)sub * ws[(size_t)(n * nkb + g)] * as[(size_t)(m * nkb + g)];
            }
    compare(what.c_str(), ref, StDevScope::get_vec<uint16_t>(t[4].data, (size_t)(M * N)), 3e-3);
}

static void check_logits_iqr_case(const RadKernelInfo* r, int bits, long long M, long long N, long long K) {
    using namespace moenum;
    static const uint32_t kU[] = { 0, 0, RAD_U2, RAD_U3, RAD_U4, RAD_U5, RAD_U6 };
    const long long nkb = K / 128, nt = 1ll << bits;
    const std::string what = fmt("logits_gemm_iqr, %d bits, M %lld n_vocab %lld n_embd %lld", bits, M, N, K);
    StLcg32 rnd((uint32_t)(0xB200 + bits + M));
    Planes p;
    p.enc = rad_enc_affine(kU[bits], RAD_BF16, 1, 128);
    const int ti = rad_enc_add_table(&p.enc, "table", RAD_I8, 1, (int)nt);
    p.data = { std::vector<uint8_t>((size_t)(N * K * bits / 8)), std::vector<uint8_t>((size_t)(N * nkb * 2)), std::vector<uint8_t>((size_t)nt) };
    p.rows = { N, N, 1 };
    p.cols = { K, nkb, nt };
    if (ti != 2) { fail("%s: the encoding's planes are not in order", what.c_str()); return; }
    for (uint8_t& x : p.data[2]) x = (uint8_t)(int8_t)((int)(rnd.next_u16() % 255u) - 127);
    std::vector<int> w((size_t)(N * K));
    for (long long j = 0; j < N * K; ++j) {
        const uint32_t c = rnd.next_u16() & (uint32_t)(nt - 1);
        for (int b = 0; b < bits; ++b)
            if ((c >> b) & 1u) p.data[0][(size_t)((j * bits + b) >> 3)] |= (uint8_t)(1u << ((j * bits + b) & 7));
        w[(size_t)j] = (int8_t)p.data[2][c];
    }
    for (long long j = 0; j < N * nkb; ++j) rad_store_f32(p.data[1].data(), RAD_BF16, j, 0.001f + 0.02f * (float)rnd.next_u8() / 255.0f);
    const std::vector<RadParam> prm = { pi("M", M), pi("n_vocab", N), pi("n_embd", K), ps("dtype", "i8") };
    std::vector<uint8_t> img;
    RadLayout L{};
    const int rw = stored(r, prm, 1, p, { "codes", "scale", "table" }, &img, &L);
    if (rw != RAD_OK) { fail("%s: the relayout returned %d", what.c_str(), rw); return; }
    std::vector<uint16_t> x((size_t)(M * K));
    for (uint16_t& v : x) v = rnd.next_bf16(4.0f);
    StDevScope dv;
    const RadTensor t[3] = { dense(dv.put_vec(x), RAD_BF16, M, K), dense(dv.put_vec(img), (uint32_t)L.dtype, N, K),
                             dense(dv.put_vec(std::vector<float>((size_t)(M * N), std::nanf(""))), RAD_F32, M, N) };
    const int rc = launch_sync((Launch)r->launch, t, 3, prm);
    if (rc != RAD_OK) { fail("%s: the launch returned %d", what.c_str(), rc); return; }
    const std::vector<float> y = StDevScope::get_vec<float>(t[2].data, (size_t)(M * N));
    double num = 0, den = 0;
    for (long long m = 0; m < M; ++m)
        for (long long n = 0; n < N; ++n) {
            double acc = 0;
            for (long long g = 0; g < nkb; ++g) {
                double sub = 0;
                for (long long k = g * 128; k < (g + 1) * 128; ++k) sub += (double)bf16_to_f32(x[(size_t)(m * K + k)]) * w[(size_t)(n * K + k)];
                acc += sub * rad_load_f32(p.data[1].data(), RAD_BF16, n * nkb + g);
            }
            num += (y[(size_t)(m * N + n)] - acc) * (y[(size_t)(m * N + n)] - acc);
            den += acc * acc;
        }
    const double rel = std::sqrt(num / den);
    if (rel <= 2e-5) ok("%s: rel_l2 %.2e", what.c_str(), rel);
    else fail("%s: rel_l2 %.2e over 2e-5", what.c_str(), rel);
}
/* gemm_bf16_nt_multi: each slice against the product on the host. */
static void check_nt_multi_case(const RadKernelInfo* r, long long M, long long K, const std::vector<long long>& N, const std::vector<long long>& src) {
    using namespace moenum;
    const RadOpSchema* s = find_schema("gemm_nt_multi");
    auto at = [&](const std::string& name) { for (int i = 0; s && i < s->n_operands; ++i) if (name == s->operands[i].name) return i; return -1; };
    StLcg32 rnd((uint32_t)(0xB300 + M + K));
    StDevScope dv;
    std::vector<RadTensor> t((size_t)(s ? s->n_operands : 0));
    std::vector<RadParam> p = { pi("M", M), pi("K", K), ps("dtype", "bf16") };
    static const char* const kN[] = { "N0", "N1", "N2" };
    static const char* const kS[] = { "src0", "src1", "src2" };
    std::vector<uint16_t> a[2];
    std::vector<std::vector<uint16_t>> b(N.size());
    for (int q = 0; q < 2; ++q) {
        a[q].resize((size_t)(M * K));
        for (uint16_t& x : a[q]) x = rnd.next_bf16(2.0f);
        const int o = at(fmt("a%d", q));
        if (o < 0) { fail("gemm_bf16_nt_multi: the schema has no operand a%d", q); return; }
        t[(size_t)o] = dense(dv.put_vec(a[q]), RAD_BF16, M, K);
    }
    for (size_t i = 0; i < N.size(); ++i) {
        b[i].resize((size_t)(N[i] * K));
        for (uint16_t& x : b[i]) x = rnd.next_bf16(2.0f);
        p.push_back(pi(kN[i], N[i]));
        p.push_back(pi(kS[i], src[i]));
        const int ob = at(fmt("b%d", (int)i)), oy = at(fmt("y%d", (int)i));
        if (ob < 0 || oy < 0) { fail("gemm_bf16_nt_multi: the schema has no operand b%d or y%d", (int)i, (int)i); return; }
        t[(size_t)ob] = dense(dv.put_vec(b[i]), RAD_BF16, N[i], K);
        t[(size_t)oy] = dense(dv.put_vec(std::vector<uint16_t>((size_t)(M * N[i]), 0x7fc0u)), RAD_BF16, M, N[i]);
    }
    const int rc = launch_sync((Launch)r->launch, t.data(), (int)t.size(), p);
    if (rc != RAD_OK) { fail("gemm_bf16_nt_multi, M %lld K %lld: the launch returned %d", M, K, rc); return; }
    for (size_t i = 0; i < N.size(); ++i) {
        std::vector<double> ref((size_t)(M * N[i]));
        for (long long m = 0; m < M; ++m)
            for (long long n = 0; n < N[i]; ++n) {
                double acc = 0;
                for (long long k = 0; k < K; ++k)
                    acc += (double)bf16_to_f32(a[src[i]][(size_t)(m * K + k)]) * bf16_to_f32(b[i][(size_t)(n * K + k)]);
                ref[(size_t)(m * N[i] + n)] = acc;
            }
        compare(fmt("gemm_bf16_nt_multi, M %lld K %lld, slice %d of %d (N %lld, src %lld)", M, K, (int)i, (int)N.size(), N[i], src[i]).c_str(),
                ref, StDevScope::get_vec<uint16_t>(t[(size_t)at(fmt("y%d", (int)i))].data, (size_t)(M * N[i])), 3e-3);
    }
}

/* logits_gemm_bf16_cols states logits_gemm_bf16_halo's bytes. */
static void check_logits_cols_case(const RadKernelInfo* cols, const RadKernelInfo* plain, long long M, long long N) {
    using namespace moenum;
    const long long K = 4096;
    StLcg32 rnd((uint32_t)(0xB400 + M));
    std::vector<uint16_t> x((size_t)(M * K)), w((size_t)(N * K));
    for (uint16_t& v : x) v = rnd.next_bf16(4.0f);
    for (uint16_t& v : w) v = rnd.next_bf16(0.1f);
    const std::vector<RadParam> p = { pi("M", M), pi("n_vocab", N), pi("n_embd", K), ps("dtype", "bf16") };
    StDevScope dv;
    const RadTensor tx = dense(dv.put_vec(x), RAD_BF16, M, K), tw = dense(dv.put_vec(w), RAD_BF16, N, K);
    std::vector<uint32_t> y[2];
    int rc[2];
    for (int i = 0; i < 2; ++i) {
        const RadTensor t[3] = { tx, tw, dense(dv.put_vec(std::vector<uint32_t>((size_t)(M * N), i ? 0x7fc00001u : 0x7fc00002u)), RAD_F32, M, N) };
        rc[i] = launch_sync((Launch)(i ? plain : cols)->launch, t, 3, p);
        y[i] = StDevScope::get_vec<uint32_t>(t[2].data, (size_t)(M * N));
    }
    if (rc[0] != RAD_OK || rc[1] != RAD_OK) fail("logits_gemm_bf16_cols, M %lld n_vocab %lld: the launches returned %d/%d", M, N, rc[0], rc[1]);
    else if (y[0] == y[1]) ok("logits_gemm_bf16_cols, M %lld n_vocab %lld: byte-identical to logits_gemm_bf16_halo", M, N);
    else fail("logits_gemm_bf16_cols, M %lld n_vocab %lld: differs from logits_gemm_bf16_halo", M, N);
}
#endif

static void check_gemm_logits_numerics() {
    std::printf("== gemm_i8a8_rb8 / rb32_tiled, gemm_bf16_nt_multi and the logits rows, by value\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: not run");
#else
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) { skip("no device visible"); return; }
    bool head = false;
    const RadKernelInfo *cols = nullptr, *plain = nullptr;
    for (int i = 0; i < rows(); ++i) {
        const RadKernelInfo* r = row_at(i);
        if (!r) continue;
        if (!std::strcmp(r->name, "gemm_i8a8_rb8_tiled")) {
            check_i8a8_rb_case(r, 8, 128, 256, 512, "i8a8");
            check_i8a8_rb_case(r, 8, 37, 128, 384, "i8a8h");
        } else if (!std::strcmp(r->name, "gemm_i8a8_rb32_tiled")) {
            check_i8a8_rb_case(r, 32, 128, 256, 512, "i8a8");
            check_i8a8_rb_case(r, 32, 37, 128, 384, "i8a8h");
        } else if (!std::strcmp(r->name, "gemm_bf16_nt_multi")) {
            check_nt_multi_case(r, 3, 1024, { 1000 }, { 0 });
            check_nt_multi_case(r, 16, 1024, { 256, 512, 128 }, { 0, 1, 0 });
            check_nt_multi_case(r, 200, 512, { 256, 512 }, { 1, 0 });
        } else if (!std::strcmp(r->name, "logits_gemm_bf16_cols")) {
            cols = r;
        } else if (!std::strcmp(r->name, "logits_gemm_bf16_halo")) {
            plain = r;
        } else if (!std::strcmp(r->name, "logits_gemm_iqr")) {
            head = true;
            for (int b = 2; b <= 6; ++b) {
                check_logits_iqr_case(r, b, 1, 1000, 640);
                check_logits_iqr_case(r, b, 40, 1000, 256);
            }
        }
    }
    if (!head) skip("logits_gemm_iqr is not in this build");
    if (!cols || !plain) { fail("logits_gemm_bf16_cols or logits_gemm_bf16_halo is missing"); return; }
    check_logits_cols_case(cols, plain, 1, 1000);
    check_logits_cols_case(cols, plain, 8, 1001);
#endif
}

#endif

static void check_ar_two_rank() {
    std::printf("== two-rank all-reduce, ranks as threads\n");
#ifndef RAD_HAVE_HIP
    skip("built without HIP: the all-reduce is not run");
#else
    int nd = 0;
    if (hipGetDeviceCount(&nd) != hipSuccess || nd == 0) { skip("no device visible"); return; }
    /* gfx11 cards only: this box has one 7900 XTX and, as device 1, the Ryzen's integrated
     * graphics, which reports as a second HIP device but cannot peer. Same filter as libhalo. */
    std::vector<int> devs;
    for (int d = 0; d < nd; ++d) {
        hipDeviceProp_t pr;
        if (hipGetDeviceProperties(&pr, d) == hipSuccess && !std::strncmp(pr.gcnArchName, "gfx11", 5))
            devs.push_back(d);
    }
    if (devs.size() < 2) {
        const char* e1 = std::getenv("R3D_SELFTEST_ONE_CARD");
        if (devs.empty()) { skip("no gfx11 card visible"); return; }
        if (!(e1 && *e1 && std::strcmp(e1, "0") != 0)) {
            skip("one card: set R3D_SELFTEST_ONE_CARD=1 to run both ranks on it");
            return;
        }
        devs.assign(2, devs[0]);
    }
    const bool one_card = devs[0] == devs[1];
    const char* names[] = { "ar_oneshot_2rank_exact", "ar_oneshot_2rank_exact_lane" };
    for (const char* name : names) {
        const RadKernelInfo* row = nullptr;
        for (int i = 0; i < rows() && !row; ++i)
            if (row_at(i) && !std::strcmp(row_at(i)->name, name)) row = row_at(i);
        if (!row || !row->init || !row->fini || !row->launch) { fail("%s: row absent", name); continue; }
        ArRank r0, r1;
        r0.row = r1.row = row; r0.rank = 0; r1.rank = 1;
        r0.dev = devs[0]; r1.dev = devs[1];
        r0.one_card = r1.one_card = one_card;
        r0.numel = r1.numel = 8192;
        std::thread ta(ar_rank_worker, &r0), tb(ar_rank_worker, &r1);
        ta.join(); tb.join();
        if (r0.rc_init != RAD_OK || r1.rc_init != RAD_OK) {
            fail("%s: init returned %d / %d", name, r0.rc_init, r1.rc_init); continue;
        }
        if (r0.rc_launch != RAD_OK || r1.rc_launch != RAD_OK) {
            fail("%s: launch returned %d / %d", name, r0.rc_launch, r1.rc_launch);
        } else if (r0.bad || r1.bad) {
            fail("%s: %lld / %lld elements wrong over three rounds", name, r0.bad, r1.bad);
        } else {
            ok("%s: both ranks sum 3 * (1 + i %% 7) * round, bit for bit, three rounds%s", name,
               one_card ? " (both ranks on one card)" : "");
        }
        row->fini(r0.inst); row->fini(r1.inst);
    }
#endif
}

int main(int argc, char** argv) {
    {   /* Before the runtime starts: two ranks on one card need a hardware queue each. */
        const char* oc = std::getenv("R3D_SELFTEST_ONE_CARD");
        if (oc && *oc && std::strcmp(oc, "0") != 0 && !std::getenv("GPU_MAX_HW_QUEUES")) setenv("GPU_MAX_HW_QUEUES", "16", 0);
    }
    /* Unbuffered stdout, so when a row dies the last line printed is the last thing that worked,
     * even when output goes to a file or pipe. */
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* path = nullptr;
    int jobs = 4;
    int batch_size = 16;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--case") && i + 1 < argc) g_case = argv[++i];
        else if (!std::strcmp(argv[i], "--jobs") && i + 1 < argc) jobs = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--batch") && i + 1 < argc) batch_size = std::max(1, std::atoi(argv[++i]));
        else if (!std::strcmp(argv[i], "--perfrgs") && i + 1 < argc) g_perfrgs = std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--perfrope") && i + 1 < argc) g_perfrope = std::atoll(argv[++i]);
        else if (!std::strcmp(argv[i], "--halo") && i + 1 < argc) g_halo_path = argv[++i];
        else if (!std::strcmp(argv[i], "--rgrow") && i + 1 < argc) g_rgrow = argv[++i];
        else if (!std::strcmp(argv[i], "--help")) {
            std::printf("usage: r3d_selftest <path>/libr3d.so [--case <row[,row...]>|ar_two_rank|kv_i4r] [--jobs N] [--batch N]\n");
            return 0;
        } else if (!path) path = argv[i];
    }
    if (!path) { std::fprintf(stderr, "r3d_selftest: no plugin given\n"); return 2; }
    g_plugin = path;

    /* dlopen, not link, so an undefined symbol in the .so is reported here. */
    void* h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { std::fprintf(stderr, "r3d_selftest: %s\n", dlerror()); return 2; }
    g_h = h;
    P_count  = (int (*)(void))dlsym(h, "rad_kernel_count");
    P_at     = (const RadKernelInfo* (*)(int))dlsym(h, "rad_kernel_at");
    P_scount = (int (*)(void))dlsym(h, "rad_kernel_schema_count");
    P_sat    = (const RadOpSchema* (*)(int))dlsym(h, "rad_kernel_schema_at");
    if (!P_count || !P_at || !P_scount || !P_sat) {
        std::fprintf(stderr, "r3d_selftest: %s is not a kernel plugin\n", path);
        return 2;
    }
    {
        const std::string p(path);
        const size_t sl = p.find_last_of('/');
        const std::string dir = sl == std::string::npos ? std::string() : p.substr(0, sl + 1);
        g_h_gen = dlopen((dir + "libgeneric.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        if (g_h_gen) {
            P_gen_count = (int (*)(void))dlsym(g_h_gen, "rad_kernel_count");
            P_gen_at    = (const RadKernelInfo* (*)(int))dlsym(g_h_gen, "rad_kernel_at");
        }
        g_h_ref = dlopen((dir + "libref.so").c_str(), RTLD_NOW | RTLD_LOCAL);
        if (g_h_ref) {
            P_ref_scount = (int (*)(void))dlsym(g_h_ref, "rad_kernel_schema_count");
            P_ref_sat    = (const RadOpSchema* (*)(int))dlsym(g_h_ref, "rad_kernel_schema_at");
        }
    }

    if (g_perfrgs > 0) { router_perf_main(g_perfrgs); return 0; }
    if (g_perfrope > 0) { rope_perf_main(g_perfrope); return 0; }
    if (!g_case) {
#ifdef RAD_HAVE_HIP
        {
            int ndev = 0;
            bool have_gfx11 = false;
            if (hipGetDeviceCount(&ndev) == hipSuccess && ndev > 0) {
                for (int d = 0; d < ndev; ++d) {
                    hipDeviceProp_t prop{};
                    if (hipGetDeviceProperties(&prop, d) == hipSuccess &&
                        std::strncmp(prop.gcnArchName, "gfx11", 5) == 0) {
                        have_gfx11 = true;
                        break;
                    }
                }
            }
            if (!have_gfx11) {
                std::printf("  skip r3d_selftest: no gfx11 device visible (exit 77)\n");
                dlclose(h);
                return 77;
            }
        }
#endif
        check_codecs();
        check_lanes();
        check_table();
        check_reference_schemas();
        check_band_reach();
        check_logits_head_layout();
        check_shapes();
        check_moe_band_overrun();
        check_moe_numerics();
        check_moe_i8a8_numerics();
        check_moe_i8a8_ag256_numerics();
        check_router_gemm_numerics();
        check_router_gemm_m64_numerics();
        check_router_gemm_m16_numerics();
        check_moe_w4nl_numerics();
        check_moe_iqr_numerics();
        check_moe_inv_numerics();
        check_conv_numerics();
        check_rope_numerics();
        check_rope_cache_numerics();
        check_rope_yarn_numerics();
        check_rope_table_numerics();
        check_index_ops_numerics();
        check_prefetch_numerics();
        check_moe_mod4_numerics();
        check_gemm_logits_numerics();
        check_ar_two_rank();
        check_mul_weight_numerics();
        check_chan_affine_numerics();
        check_gemm_nt_bias_numerics();
        check_rope_mc_numerics();
        check_attn_vit_h72_numerics();
        check_attn_decode_h128_gqa4();
        check_rope_axial_numerics();
        check_attn_depth();
        check_attn_decode_h256_i8();
        check_kv_i4r();
        check_attn_qrow_tree_numerics();
        check_i8a8_numerics();
        check_qk_norm_rope_gate_kv_store_i8_numerics();
        check_qk_norm_rope_gate_kv_store_bf16_numerics();
        check_kv_store_i8_numerics();
        check_rms_had_numerics();
        check_dflash_conv_numerics();
        check_dflash_markov_numerics();
        check_dflash_tree_numerics();
        check_w2a8_halo_numerics();
        check_bf16x12_numerics();
        check_i8a8_row_numerics();
        check_i8a8_multi_numerics();
        check_gelu_softcap_numerics();
        check_norm_join_numerics();
        check_gate_had_numerics();
        check_gated_had_numerics();
        check_gated_had_mg_numerics();
        check_gated_had_g128_numerics();
        check_had_quant_head_shaped();
        check_qk_norm_rope_gate_numerics();
        check_qk_norm_rope_head_numerics();
        check_gdn_conv_recurrent_had_numerics();
        check_gdn_conv_recurrent_tree_numerics();
        check_gdn_conv_recurrent_had_tree_numerics();
        check_logits_i8_numerics();
        check_logits_gemm_wmma_numerics();
        check_gemm_device_weight();
        check_gemm_bf16_ragged_numerics();

        std::vector<std::string> names;
        const int n = rows();
        for (int i = 0; i < n; ++i) {
            const RadKernelInfo* k = row_at(i);
            if (k && k->name) names.emplace_back(k->name);
        }
        std::vector<std::vector<std::string>> batches;
        for (size_t i = 0; i < names.size(); i += (size_t)batch_size) {
            const size_t end = std::min(names.size(), i + (size_t)batch_size);
            batches.emplace_back(names.begin() + (ptrdiff_t)i, names.begin() + (ptrdiff_t)end);
        }

        int passed = 0, failed = 0;
        struct Slot { pid_t pid = 0; size_t bi = 0; std::string arg; };
        std::vector<Slot> running;
        size_t next_b = 0;
        const size_t max_jobs = (size_t)std::max(1, jobs);

        auto run_single = [&](const std::string& row_name) {
            pid_t pid = 0;
            if (!st_spawn_case(argv[0], path, row_name.c_str(), nullptr, -1, &pid)) {
                fail("could not spawn a child for '%s': %s", row_name.c_str(), std::strerror(errno));
                ++failed;
                return;
            }
            int status = 0;
            st_wait_child(pid, &status);
            if (WIFEXITED(status) && WEXITSTATUS(status) == 0) ++passed;
            else {
                if (WIFSIGNALED(status))
                    std::printf("  FAIL %s died on signal %d\n", row_name.c_str(), WTERMSIG(status));
                ++failed;
            }
        };

        while (next_b < batches.size() || !running.empty()) {
            while (next_b < batches.size() && running.size() < max_jobs) {
                std::string arg;
                for (size_t k = 0; k < batches[next_b].size(); ++k) {
                    if (k) arg += ',';
                    arg += batches[next_b][k];
                }
                pid_t pid = 0;
                if (!st_spawn_case(argv[0], path, arg.c_str(), nullptr, -1, &pid)) {
                    for (const std::string& nm : batches[next_b]) run_single(nm);
                } else {
                    running.push_back({ pid, next_b, std::move(arg) });
                }
                ++next_b;
            }
            if (running.empty()) break;
            int status = 0;
            const pid_t done = st_wait_child(running.front().pid, &status);
            (void)done;
            const Slot finished = running.front();
            running.erase(running.begin());
            if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
                passed += (int)batches[finished.bi].size();
            } else if (batches[finished.bi].size() == 1) {
                if (WIFSIGNALED(status))
                    std::printf("  FAIL %s died on signal %d\n", batches[finished.bi][0].c_str(),
                                WTERMSIG(status));
                ++failed;
            } else {
                for (const std::string& nm : batches[finished.bi]) run_single(nm);
            }
        }
        std::printf("== %d rows ran clean, %d failed, %d skipped by the shims\n", passed, failed,
                    g_skip);
        dlclose(h);
        return (failed || g_fail) ? 1 : 0;
    }

    /* --case attn_h256: the by-value h256 attention set alone. */
    if (!std::strcmp(g_case, "attn_h256")) {
        check_attn_decode_h256_i8();
        dlclose(h);
        return g_fail ? 1 : 0;
    }
    /* The two-rank all-reduce is a check, not a row: --case ar_two_rank runs it alone (the
     * one-card protocol test needs ten runs, not ten full selftests). */
    if (!std::strcmp(g_case, "ar_two_rank")) {
        check_ar_two_rank();
        dlclose(h);
        return g_fail ? 1 : 0;
    }
    /* --case kv_i4r: the rotated caches' store and attention checks alone. */
    if (!std::strcmp(g_case, "kv_i4r")) {
        check_kv_i4r();
        dlclose(h);
        return g_fail ? 1 : 0;
    }
    /* Support comma-separated --case a,b,c for batched child isolation. */
    int rc = 0;
    std::string spec(g_case);
    size_t pos = 0;
    while (pos <= spec.size()) {
        size_t comma = spec.find(',', pos);
        const std::string one = (comma == std::string::npos) ? spec.substr(pos)
                                                             : spec.substr(pos, comma - pos);
        if (!one.empty()) {
            bool found = false;
            for (int i = 0; i < rows(); ++i) {
                const RadKernelInfo* k = row_at(i);
                if (k && k->name && one == k->name) {
                    if (run_row(i) != 0) rc = 1;
                    found = true;
                    break;
                }
            }
            if (!found) {
                std::printf("  FAIL no row named '%s'\n", one.c_str());
                rc = 1;
            }
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    dlclose(h);
    return rc;
}
