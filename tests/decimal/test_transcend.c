#include <lmmc/decimal_transcend.h>
#include <lmmc/decimal_compare.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr); \
        return 0; \
    } \
} while (0)
#define RI (LMMC_DECIMAL_ROUNDED | LMMC_DECIMAL_INEXACT)
#define TINY (RI | LMMC_DECIMAL_UNDERFLOW | LMMC_DECIMAL_SUBNORMAL)
#define INVALID LMMC_DECIMAL_INVALID_OPERATION

enum { EXP, LN, LOG10, POW, LN10 };

static int call(int op, lmmc_decimal_t *out, const lmmc_decimal_t *a,
                 const lmmc_decimal_t *b, const lmmc_decimal_context_t *ctx,
                 uint32_t *status) {
    switch (op) {
    case EXP: return lmmc_decimal_exp_q(out, a, ctx, status);
    case LN: return lmmc_decimal_ln_q(out, a, ctx, status);
    case LOG10: return lmmc_decimal_log10_q(out, a, ctx, status);
    case POW: return lmmc_decimal_pow_q(out, a, b, ctx, status);
    default: return lmmc_decimal_ln10_q(out, ctx->precision, status);
    }
}


static int set(lmmc_decimal_t *v, const char *s) {
    uint32_t status = 0;
    CHECK(lmmc_decimal_set_text_exact_q(v, s, strlen(s), &status));
    CHECK(!status);
    return 1;
}

static int equals(const lmmc_decimal_t *v, const char *expected) {
    uint32_t status = 0;
    char *s = lmmc_decimal_to_scientific(v, 1, NULL, &status);
    CHECK(s && !status);
    if (strcmp(s, expected)) fprintf(stderr, "expected %s, got %s\n", expected, s);
    CHECK(!strcmp(s, expected));
    lmmc_decimal_buffer_free(s, NULL);
    return 1;
}

/* Independent Python decimal goldens, rounded at the stated precision.
 * sqrt(2) supplies an independent reference for the noninteger power path. */
static int goldens(void) {
    static const struct { int64_t p; const char *v[5]; } rows[] = {
        {15, {
            "2.71828182845905", "0.693147180559945", "0.301029995663981",
            "1.41421356237310", "2.30258509299405"}},
        {100, {
            "2.718281828459045235360287471352662497757247093699959574966967627724076630353547594571382178525166427",
            "0.6931471805599453094172321214581765680755001343602552541206800094933936219696947156058633269964186875",
            "0.3010299956639811952137388947244930267681898814621085413104274611271081892744245094869272521181861720",
            "1.414213562373095048801688724209698078569671875376948073176679737990732478462107038850387534327641573",
            "2.302585092994045684017991454684364207601101488628772976033327900967572609677352480235997205089598298"}},
        {200, {
            "2.7182818284590452353602874713526624977572470936999595749669676277240766303535475945713821785251664274274663919320030599218174135966290435729003342952605956307381323286279434907632338298807531952510190",
            "0.69314718055994530941723212145817656807550013436025525412068000949339362196969471560586332699641868754200148102057068573368552023575813055703267075163507596193072757082837143519030703862389167347112335",
            "0.30102999566398119521373889472449302676818988146210854131042746112710818927442450948692725211818617204068447719143099537909476788113352350599969233370469557506450296425419340266181973431160294350118390",
            "1.4142135623730950488016887242096980785696718753769480731766797379907324784621070388503875343276415727350138462309122970249248360558507372126441214970999358314132226659275055927557999505011527820605715",
            "2.3025850929940456840179914546843642076011014886287729760333279009675726096773524802359972050895982983419677840422862486334095254650828067566662873690987816894829072083255546808437998948262331985283935"}}
    };
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status), *dst;
    size_t i;
    int op, alias;
    CHECK(a && b && out);
    for (i = 0; i < sizeof rows / sizeof rows[0]; ++i) {
        CHECK(lmmc_decimal_context_init(&ctx, rows[i].p));
        for (op = EXP; op <= LN10; ++op) for (alias = 0; alias < 3; ++alias) {
            CHECK(set(a, op == EXP ? "1" : "2") && set(b, "0.5"));
            dst = alias == 1 ? a : alias == 2 ? b : out;
            status = LMMC_DECIMAL_DIVISION_BY_ZERO;
            CHECK(call(op, dst, a, b, &ctx, &status));
            CHECK(status == (LMMC_DECIMAL_DIVISION_BY_ZERO | RI));
            CHECK(equals(dst, rows[i].v[op]));
        }
    }
    lmmc_decimal_delete(a); lmmc_decimal_delete(b); lmmc_decimal_delete(out);
    return 1;
}

static int cases(void) {
    static const struct { int op; const char *a, *b, *v; uint32_t flags; } rows[] = {
        {EXP, "0", "0", "1", 0}, {EXP, "-0.000", "0", "1", 0},
        {EXP, "-Infinity", "0", "0", 0}, {EXP, "Infinity", "0", "Infinity", 0},
        {LN, "1.0000", "0", "0", 0}, {LOG10, "1.00", "0", "0", 0},
        {LN, "-0", "0", "-Infinity", 0}, {LOG10, "0.00", "0", "-Infinity", 0},
        {LN, "-1", "0", "NaN", INVALID}, {LOG10, "-Infinity", "0", "NaN", INVALID},
        {LN, "Infinity", "0", "Infinity", 0},
        {LOG10, "1e200", "0", "200", 0}, {LOG10, "10.000e-200", "0", "-199", 0},
        {POW, "0", "0", "NaN", INVALID}, {POW, "-0", "-3", "-Infinity", 0},
        {POW, "-0", "0.5", "0", 0}, {POW, "-0", "3", "-0", 0},
        {POW, "-2", "0.5", "NaN", INVALID}, {POW, "-Infinity", "0.5", "NaN", INVALID},
        {POW, "-Infinity", "3", "-Infinity", 0}, {POW, "-Infinity", "-3", "-0", 0},
        {POW, "Infinity", "0", "1", 0}, {POW, "2", "Infinity", "Infinity", 0},
        {POW, "0.5", "Infinity", "0", 0}, {POW, "2", "-Infinity", "0", 0},
        {POW, "1", "Infinity", "1.00000000000000", RI},
        {POW, "1.00", "0.5", "1.00000000000000", RI},
        {POW, "-1.00", "3", "-1.000000", 0}, {POW, "1.00", "-3", "1", 0},
        {POW, "2.00", "3", "8.000000", 0}, {POW, "2", "-3", "0.125", 0},
        {POW, "-2", "3", "-8", 0}, {POW, "-2", "4", "16", 0},
        {POW, "100.0", "3", "1000000.000", 0},
        {POW, "10", "-100", "1E-100", 0},
        {POW, "4", "0.5", "2.00000000000000", RI},
        {EXP, "NaN123", "0", "NaN123", 0}, {LN, "-sNaN42", "0", "-NaN42", INVALID},
        {POW, "NaN12", "-sNaN34", "-NaN34", INVALID},
        {POW, "sNaN12", "sNaN34", "NaN12", INVALID},
        {EXP, "1e-1000", "0", "1.00000000000000", RI},
        {EXP, "-1e-1000", "0", "1.00000000000000", RI}
    };
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    size_t i;
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 15));
    for (i = 0; i < sizeof rows / sizeof rows[0]; ++i) {
        CHECK(set(a, rows[i].a) && set(b, rows[i].b));
        status = 0;
        CHECK(call(rows[i].op, out, a, b, &ctx, &status));
        CHECK(status == rows[i].flags);
        CHECK(equals(out, rows[i].v));
    }
    ctx.precision = 0;
    status = 0;
    CHECK(lmmc_decimal_exp_q(out, a, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && equals(out, "NaN"));
    status = 0;
    CHECK(lmmc_decimal_ln10_q(out, 0, &status));
    CHECK(status == LMMC_DECIMAL_INVALID_CONTEXT && equals(out, "NaN"));
    lmmc_decimal_delete(a); lmmc_decimal_delete(b); lmmc_decimal_delete(out);
    return 1;
}

static int cancellation(void) {
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    char above[83], below[83];
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 15));
    memcpy(above, "1.", 2); memset(above + 2, '0', 79); above[81] = '1'; above[82] = 0;
    memcpy(below, "0.", 2); memset(below + 2, '9', 80); below[82] = 0;
    CHECK(set(a, above));
    status = 0; CHECK(lmmc_decimal_ln_q(out, a, &ctx, &status));
    CHECK(status == RI && equals(out, "1.00000000000000E-80"));
    status = 0; CHECK(lmmc_decimal_log10_q(out, a, &ctx, &status));
    CHECK(status == RI && equals(out, "4.34294481903252E-81"));
    CHECK(set(b, "1e80"));
    status = 0; CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
    CHECK(status == RI && equals(out, "2.71828182845905"));
    CHECK(set(a, below));
    status = 0; CHECK(lmmc_decimal_ln_q(out, a, &ctx, &status));
    CHECK(status == RI && equals(out, "-1.00000000000000E-80"));
    status = 0; CHECK(lmmc_decimal_log10_q(out, a, &ctx, &status));
    CHECK(status == RI && equals(out, "-4.34294481903252E-81"));
    status = 0; CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
    CHECK(status == RI && equals(out, "0.367879441171442"));
    lmmc_decimal_delete(a); lmmc_decimal_delete(b); lmmc_decimal_delete(out);
    return 1;
}

static int logarithm_scale(void) {
    static const struct { int64_t p; const char *a, *ln, *log10; } rows[] = {
        {15, "20", "2.99573227355399", "1.30102999566398"},
        {15, "0.02", "-3.91202300542815", "-1.69897000433602"},
        {30, "20", "2.99573227355399099343522357614", "1.30102999566398119521373889472"},
        {30, "0.02", "-3.91202300542814605861875078791", "-1.69897000433601880478626110528"}
    };
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    size_t i;
    int alias;
    CHECK(a && out);
    for (i = 0; i < sizeof rows / sizeof rows[0]; ++i) for (alias = 0; alias < 2; ++alias) {
        lmmc_decimal_t *dst = alias ? a : out;
        CHECK(lmmc_decimal_context_init(&ctx, rows[i].p) && set(a, rows[i].a));
        status = 0;
        CHECK(lmmc_decimal_ln_q(dst, a, &ctx, &status));
        CHECK(status == RI && equals(dst, rows[i].ln));
        CHECK(set(a, rows[i].a));
        status = LMMC_DECIMAL_DIVISION_BY_ZERO;
        CHECK(lmmc_decimal_log10_q(dst, a, &ctx, &status));
        CHECK(status == (LMMC_DECIMAL_DIVISION_BY_ZERO | RI) && equals(dst, rows[i].log10));
    }
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(set(a, "17.1619997031390407455518856195084739833700080218112595628763581226"));
    status = 0;
    CHECK(lmmc_decimal_log10_q(a, a, &ctx, &status));
    CHECK(status == RI && equals(a, "1.23456789012344"));
    lmmc_decimal_delete(a); lmmc_decimal_delete(out);
    return 1;
}

static int modes(void) {
    static const char *tie[] = {"2", "1", "2", "1", "2", "1", "2", "1", "1"};
    static const char *root[] = {"1.42", "1.41", "1.42", "1.41", "1.41", "1.41", "1.41", "1.41", "1.41"};
    static const char *unary[] = {"2.72", "0.693", "0.301"};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    int mode, op, cmp;
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 3));
    for (mode = 0; mode <= LMMC_DECIMAL_ROUND_TRUNC; ++mode) {
        ctx.round = mode; ctx.precision = 3;
        for (op = EXP; op <= LOG10; ++op) {
            CHECK(set(a, op == EXP ? "1" : "2")); status = 0;
            CHECK(call(op, out, a, b, &ctx, &status));
            CHECK(status == RI && equals(out, unary[op]));
        }
        CHECK(set(a, "2") && set(b, "0.5")); status = 0;
        CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
        CHECK(status == RI && equals(out, root[mode]));
        ctx.precision = 1;
        CHECK(set(a, "1.5") && set(b, "1")); status = 0;
        CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
        CHECK(status == RI && equals(out, tie[mode]));
        /* 2.25**0.5 is an exact midpoint: pow promises a bound, not CR. */
        CHECK(set(a, "2.25") && set(b, "0.5")); status = 0;
        CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
        CHECK(status == RI);
        CHECK(set(a, "1") && set(b, "2"));
        CHECK(lmmc_decimal_order_q(&cmp, out, a, &status) && cmp >= 0);
        CHECK(lmmc_decimal_order_q(&cmp, out, b, &status) && cmp <= 0);
    }
    lmmc_decimal_delete(a); lmmc_decimal_delete(b); lmmc_decimal_delete(out);
    return 1;
}

static int ranges(void) {
    static const struct { const char *a, *v; uint32_t flags; } rows[] = {
        {"6.90775527898213", "999.999999999993", RI},
        {"6.90775527898214", "Infinity", RI | LMMC_DECIMAL_OVERFLOW},
        {"-6.90775527898213", "0.0010000000000000", TINY},
        {"-39.8370937614588", "0E-16", TINY | LMMC_DECIMAL_CLAMPED},
        {"1e100", "Infinity", RI | LMMC_DECIMAL_OVERFLOW},
        {"-1e100", "0E-16", TINY | LMMC_DECIMAL_CLAMPED}
    };
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(NULL, &status);
    size_t i;
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 15));
    ctx.emax = 2; ctx.emin = -2;
    for (i = 0; i < sizeof rows / sizeof rows[0]; ++i) {
        CHECK(set(a, rows[i].a)); status = 0;
        CHECK(lmmc_decimal_exp_q(out, a, &ctx, &status));
        CHECK(status == rows[i].flags && equals(out, rows[i].v));
    }
    ctx.precision = 3; ctx.clamp = 1;
    CHECK(set(a, "1e100")); status = 0;
    CHECK(lmmc_decimal_log10_q(out, a, &ctx, &status));
    CHECK(status == 0 && equals(out, "100"));
    CHECK(set(a, "10") && set(b, "2")); status = 0;
    CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
    CHECK(status == 0 && equals(out, "100"));
    CHECK(set(a, "1e1") && set(b, "2")); status = 0;
    CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_CLAMPED && equals(out, "100"));
    ctx.round = LMMC_DECIMAL_ROUND_DOWN;
    CHECK(set(a, "10") && set(b, "100000000000000000000000")); status = 0;
    CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
    CHECK(status == (RI | LMMC_DECIMAL_OVERFLOW) && equals(out, "999"));
    ctx.round = LMMC_DECIMAL_ROUND_UP;
    CHECK(set(b, "-100000000000000000000000")); status = 0;
    CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
    CHECK(status == TINY && equals(out, "0.0001"));
    ctx.emax = 0;
    CHECK(set(a, "1") && set(b, "1")); status = 0;
    CHECK(lmmc_decimal_pow_q(out, a, b, &ctx, &status));
    CHECK(!status && equals(out, "1"));
    CHECK(lmmc_decimal_ln_q(out, a, &ctx, &status));
    CHECK(!status && equals(out, "0"));
    CHECK(lmmc_decimal_log10_q(out, a, &ctx, &status));
    CHECK(status == LMMC_DECIMAL_CLAMPED && equals(out, "0.00"));
    CHECK(set(a, "0")); status = 0;
    CHECK(lmmc_decimal_exp_q(out, a, &ctx, &status));
    CHECK(!status && equals(out, "1"));
    CHECK(lmmc_decimal_context_init(&ctx, 15));
    CHECK(set(a, "4e18")); status = 0;
    CHECK(lmmc_decimal_exp_q(out, a, &ctx, &status));
    CHECK(status == (RI | LMMC_DECIMAL_OVERFLOW) && equals(out, "Infinity"));
    CHECK(set(a, "-7e18")); status = 0;
    CHECK(lmmc_decimal_exp_q(out, a, &ctx, &status));
    CHECK(status == (TINY | LMMC_DECIMAL_CLAMPED));
    CHECK(lmmc_decimal_is_zero(out));
    CHECK(lmmc_decimal_exponent(out) == ctx.emin - ctx.precision + 1);
    lmmc_decimal_delete(a); lmmc_decimal_delete(b); lmmc_decimal_delete(out);
    return 1;
}

static int exact_invariants(void) {
    lmmc_decimal_context_t ctx;
    uint32_t status = 0;
    lmmc_decimal_t *a = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *positive = lmmc_decimal_new(NULL, &status);
    lmmc_decimal_t *negative = lmmc_decimal_new(NULL, &status);
    int p, cmp;
    CHECK(a && b && positive && negative);
    for (p = 100; p <= 200; p += 100) {
        CHECK(lmmc_decimal_context_init(&ctx, p));
        CHECK(set(a, "2") && set(b, p == 100 ? "100" : "256"));
        status = 0;
        CHECK(lmmc_decimal_pow_q(positive, a, b, &ctx, &status));
        CHECK(!status);
        CHECK(set(b, p == 100 ? "-100" : "-256"));
        CHECK(lmmc_decimal_pow_q(negative, a, b, &ctx, &status));
        CHECK(!status);
        CHECK(lmmc_decimal_multiply_q(positive, positive, negative, &ctx, &status));
        CHECK(!(status & LMMC_DECIMAL_INEXACT));
        CHECK(set(a, "1"));
        CHECK(lmmc_decimal_order_q(&cmp, positive, a, &status) && !cmp);
    }
    lmmc_decimal_delete(a); lmmc_decimal_delete(b);
    lmmc_decimal_delete(positive); lmmc_decimal_delete(negative);
    return 1;
}



struct fault { size_t calls, fail, live; };
static void *allocate(void *user, size_t bytes) {
    struct fault *f = user;
    void *p;
    if (++f->calls == f->fail) return NULL;
    p = malloc(bytes);
    if (p) ++f->live;
    return p;
}
static void deallocate(void *user, void *p) {
    struct fault *f = user;
    if (p) { --f->live; free(p); }
}

static int failures(void) {
    static const struct { int op; const char *a, *b; } rows[] = {
        {EXP, "0.125", "0"},
        {LN, "1.0000000000000000000000000000000000000001", "0"},
        {LOG10, "1.0000000000000000000000000000000000000001", "0"},
        {LOG10, "20", "0"},
        {POW, "1.0000000000000000000000000000000000000001", "0.5"},
        {LN10, "0", "0"}, {POW, "2.01", "-3"},
        {POW, "1.0000000000000000000000000000001", "3"},
        {POW, "10.000000000000000000000000000000", "100"},
        {POW, "1.000000000000000000000000000000", "100"},
        {LN, "sNaN12345678901234567890123456789012345678901234567890", "0"}
    };
    struct fault f = {0, 0, 0};
    lmmc_decimal_allocator_t alloc = {&f, allocate, deallocate};
    lmmc_decimal_context_t ctx;
    uint32_t status = 0, expected_flags;
    lmmc_decimal_t *a = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *b = lmmc_decimal_new(&alloc, &status);
    lmmc_decimal_t *out = lmmc_decimal_new(&alloc, &status), *dst;
    size_t count, ordinal, live, row;
    char *before, *expected;
    int op, alias;
    CHECK(a && b && out && lmmc_decimal_context_init(&ctx, 15));
    for (row = 0; row < sizeof rows / sizeof rows[0]; ++row) for (alias = 0; alias < 3; ++alias) {
        op = rows[row].op;
        f.fail = 0;
        CHECK(set(a, rows[row].a) && set(b, rows[row].b) && set(out, "12345.00"));
        dst = alias == 1 ? a : alias == 2 ? b : out;
        f.calls = 0; status = 0;
        CHECK(call(op, dst, a, b, &ctx, &status));
        count = f.calls; expected_flags = status;
        status = 0; expected = lmmc_decimal_to_scientific(dst, 1, NULL, &status);
        CHECK(expected && !status);
        for (ordinal = 1; ordinal <= count + 1; ++ordinal) {
            f.fail = 0;
            CHECK(set(a, rows[row].a) && set(b, rows[row].b) && set(out, "12345.00"));
            status = 0; before = lmmc_decimal_to_scientific(dst, 1, NULL, &status);
            CHECK(before && !status);
            live = f.live; f.calls = 0; f.fail = ordinal;
            status = LMMC_DECIMAL_DIVISION_BY_ZERO;
            if (ordinal <= count) {
                CHECK(!call(op, dst, a, b, &ctx, &status));
                CHECK(status == (LMMC_DECIMAL_DIVISION_BY_ZERO | LMMC_DECIMAL_MALLOC_ERROR |
                                 (expected_flags & LMMC_DECIMAL_INVALID_OPERATION)));
                CHECK(equals(dst, before) && f.live == live);
            } else {
                CHECK(call(op, dst, a, b, &ctx, &status));
                CHECK(status == (LMMC_DECIMAL_DIVISION_BY_ZERO | expected_flags));
                CHECK(equals(dst, expected));
            }
            lmmc_decimal_buffer_free(before, NULL);
        }
        lmmc_decimal_buffer_free(expected, NULL);
    }
    f.fail = 0;
    lmmc_decimal_delete(a); lmmc_decimal_delete(b); lmmc_decimal_delete(out);
    CHECK(!f.live);
    return 1;
}

int main(void) {
    return goldens() && cases() && cancellation() && logarithm_scale() && modes() && ranges() &&
        exact_invariants() && failures()
        ? EXIT_SUCCESS : EXIT_FAILURE;
}
