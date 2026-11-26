/* Portable LIF neuron core used for the RISC-V mapping study.
 * Fixed-point state: signed 32-bit with 15 fractional bits (Q16.15).
 * No heap, no globals, no library calls on cores with a multiplier.
 */
#include <stdint.h>

typedef struct { int32_t u; int32_t beta_q15; int32_t theta; int32_t u_reset; } lif_q_t;
typedef struct { int32_t u; int32_t k;        int32_t theta; int32_t u_reset; } lif_s_t;
typedef struct { int32_t s; int32_t k;        int32_t h; } cusum_t;

#define LEAK_SHIFT 5

/* B: shift leak with a per-neuron shift held in memory. */
int lif_step_shift(lif_s_t *n, int32_t x)
{
    int32_t u = n->u;
    u = u - (u >> n->k) + x;
    int fire = u >= n->theta;
    n->u = fire ? n->u_reset : u;
    return fire;
}

/* B2: shift leak with the shift fixed at compile time. */
int lif_step_shift_const(lif_s_t *n, int32_t x)
{
    int32_t u = n->u;
    u = u - (u >> LEAK_SHIFT) + x;
    int fire = u >= n->theta;
    n->u = fire ? n->u_reset : u;
    return fire;
}

/* C: constant-leak integrate-and-fire neuron (CUSUM). */
int cusum_step(cusum_t *c, int32_t x)
{
    int32_t s = c->s + x - c->k;
    if (s < 0) s = 0;
    int fire = s >= c->h;
    c->s = fire ? 0 : s;
    return fire;
}

/* E: software multiply for cores without the M extension.
 * The loop runs once per significant bit of the 15-bit decay factor. */
static int64_t mul_by_q15(int32_t a, uint32_t b_q15)
{
    uint64_t mag = (uint64_t)(a < 0 ? -(int64_t)a : (int64_t)a);
    uint64_t r = 0;
    while (b_q15) {
        if (b_q15 & 1u) r += mag;
        mag <<= 1;
        b_q15 >>= 1;
    }
    return a < 0 ? -(int64_t)r : (int64_t)r;
}

int lif_step_softmul(lif_q_t *n, int32_t x)
{
    int64_t p = mul_by_q15(n->u, (uint32_t)n->beta_q15);
    int32_t u = (int32_t)((p + 16384) >> 15) + x;
    int fire = u >= n->theta;
    n->u = fire ? n->u_reset : u;
    return fire;
}

/* Event-driven accumulation: add one 8-bit weight column to all neuron states. */
void lif_accumulate(int32_t *u, const int8_t *w_col, int n)
{
    for (int i = 0; i < n; i++) u[i] += w_col[i];
}

/* Layer update with shift leak: decay, add input, threshold, reset. Returns spike count. */
int lif_layer_shift(int32_t *u, const int32_t *x, uint8_t *spk, int n, int32_t theta, int32_t u_reset)
{
    int count = 0;
    for (int i = 0; i < n; i++) {
        int32_t v = u[i];
        v = v - (v >> LEAK_SHIFT) + x[i];
        int fire = v >= theta;
        u[i] = fire ? u_reset : v;
        spk[i] = (uint8_t)fire;
        count += fire;
    }
    return count;
}

#ifndef NO_MUL
/* A: exact decay by a Q15 factor, rounded. Needs a 32x32 multiply with high half. */
int lif_step_mul(lif_q_t *n, int32_t x)
{
    int64_t p = (int64_t)n->beta_q15 * (int64_t)n->u;
    int32_t u = (int32_t)((p + 16384) >> 15) + x;
    int fire = u >= n->theta;
    n->u = fire ? n->u_reset : u;
    return fire;
}

int lif_layer_mul(int32_t *u, const int32_t *x, uint8_t *spk, int n, int32_t beta_q15, int32_t theta, int32_t u_reset)
{
    int count = 0;
    for (int i = 0; i < n; i++) {
        int64_t p = (int64_t)beta_q15 * (int64_t)u[i];
        int32_t v = (int32_t)((p + 16384) >> 15) + x[i];
        int fire = v >= theta;
        u[i] = fire ? u_reset : v;
        spk[i] = (uint8_t)fire;
        count += fire;
    }
    return count;
}
#endif

#ifndef NO_MUL
typedef struct { int32_t u; uint32_t beta_q32; int32_t theta; int32_t u_reset; } lif_h_t;
/* A2: decay by an unsigned 0.32 fraction. On RISC-V this is one mulhsu instruction. */
int lif_step_mulh(lif_h_t *n, int32_t x)
{
    int32_t u = (int32_t)(((int64_t)n->u * (int64_t)(uint64_t)n->beta_q32) >> 32) + x;
    int fire = u >= n->theta;
    n->u = fire ? n->u_reset : u;
    return fire;
}

int lif_layer_mulh(int32_t *u, const int32_t *x, uint8_t *spk, int n, const lif_h_t *cfg)
{
    int count = 0;
    const uint32_t beta = cfg->beta_q32;
    const int32_t theta = cfg->theta, u_reset = cfg->u_reset;
    for (int i = 0; i < n; i++) {
        int32_t v = (int32_t)(((int64_t)u[i] * (int64_t)(uint64_t)beta) >> 32) + x[i];
        int fire = v >= theta;
        u[i] = fire ? u_reset : v;
        spk[i] = (uint8_t)fire;
        count += fire;
    }
    return count;
}
#endif

#ifdef HAVE_F
typedef struct { float u; float beta; float theta; float u_reset; } lif_f_t;
/* D: single-precision float, for cores with the F extension. */
int lif_step_f(lif_f_t *n, float x)
{
    float u = n->beta * n->u + x;
    int fire = u >= n->theta;
    n->u = fire ? n->u_reset : u;
    return fire;
}
#endif
