// "Trust the read" on Metal, ported one for one from preflop/gpu/rnr.cu
// (see gpu/rnr.rs). A ruled seat is its read with probability t and its free
// type otherwise. Where it does not traverse, it plays the behavioral
// mixture of the two types:
//
//   mix(a, h) = (t * read(a, h) + (1 - t) * free(a, h)) / (t * read_in(h) + (1 - t) * free_in(h))
//
// where read/free are the type's own reach after action a and *_in the reach
// at the node. Its reach under `mix` is then exactly t * read + (1 - t) * free
// at every node, so the ordinary down sweep and every terminal kernel see the
// mixed reach unchanged. One launch per tree level of ruled-seat nodes, top
// down: the free type's own reach flows through rf, block rf_in[r] in and
// rf_out[r] + a out.

#include <metal_stdlib>
using namespace metal;

typedef uint u32;
typedef ulong u64;
#define NC 169
#define MAX_NA 16
#define NO_LOCK 0xffffffffu

inline void rnr_sigma(device const float* src, u32 off, int na, int h, int regret, thread float* out)
{
    float sum = 0.f;
    for (int a = 0; a < na; a++) {
        float v = src[off + (u32)a * NC + h];
        if (regret) v = v > 0.f ? v : 0.f;
        out[a] = v;
        sum += v;
    }
    if (sum > 1e-12f) {
        for (int a = 0; a < na; a++) out[a] /= sum;
    } else {
        float u = 1.f / (float)na;
        for (int a = 0; a < na; a++) out[a] = u;
    }
}

// mode 0: the free type's current (regret-matching) strategy, else its
// average. lock[r] != NO_LOCK: a point lock binds both types; the node's
// forced sigma already is the lock and is left alone.
kernel void pf_rnr_mix(
    device const u32* nodes [[buffer(0)]], constant int& start [[buffer(1)]],
    constant int& count [[buffer(2)]],
    device const int* na_arr [[buffer(3)]],
    device const u32* loc [[buffer(4)]], constant u32& base [[buffer(5)]],
    device const float* regrets [[buffer(6)]], device const float* strat [[buffer(7)]],
    constant int& mode [[buffer(8)]],
    device const u32* lock [[buffer(9)]], device const u32* mix_off [[buffer(10)]],
    device float* forced [[buffer(11)]], device const float* rs [[buffer(12)]],
    device const u32* rf_in [[buffer(13)]], device const u32* rf_out [[buffer(14)]],
    device float* rf [[buffer(15)]], constant float& t [[buffer(16)]],
    uint bx [[threadgroup_position_in_grid]], uint tx [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]])
{
    if (bx >= (u32)count) return;
    int r = start + (int)bx;
    u32 nd = nodes[r];
    int na = na_arr[nd];
    u32 lo = loc[r];
    u32 lk = lock[r];
    u32 mo = mix_off[r];
    for (int h = tx; h < NC; h += bdim) {
        float sf[MAX_NA];
        if (lk != NO_LOCK) {
            for (int a = 0; a < na; a++) sf[a] = forced[lk + (u32)a * NC + h];
        } else if (mode == 0) {
            rnr_sigma(regrets, base + lo, na, h, 1, sf);
        } else {
            rnr_sigma(strat, base + lo, na, h, 0, sf);
        }
        float fin = rf[(u64)rf_in[r] * NC + h];
        float rin = 0.f;
        for (int a = 0; a < na; a++) rin += rs[lo + (u32)a * NC + h];
        float den = t * rin + (1.f - t) * fin;
        for (int a = 0; a < na; a++) {
            float fo = fin * sf[a];
            rf[(u64)(rf_out[r] + (u32)a) * NC + h] = fo;
            if (lk == NO_LOCK) {
                forced[mo + (u32)a * NC + h] = den > 1e-37f
                    ? (t * rs[lo + (u32)a * NC + h] + (1.f - t) * fo) / den
                    : sf[a];
            }
        }
    }
}
