// Blockers (card removal) on Metal, ported one for one from
// preflop/gpu/removal.cu; see preflop/removal.rs for the model and the CPU
// reference (removal_terminal_value).
//
// The ordinary terminal kernels price every terminal with the plain
// product of the other seats' reach masses. With card removal on:
//  1. pf_removal_rank_mass: per reach block, the mass on combos holding one
//     specific card of each rank (13 values).
//  2. pf_removal_heads_up (after pf_terminal): heads-up single-pot showdowns
//     and flop leaves are repriced with the opponent's range conditioned on
//     each hero class's cards, still times the plain reach product.
//  3. pf_removal_scale (after every other terminal kernel): each class's
//     value is rescaled from the plain reach product to its own conditioned
//     one.

#include <metal_stdlib>
using namespace metal;

typedef uint u32;
typedef ulong u64;
#define NC 169
#define NR 13
#define DECK_SCALE (1326.0f / 1225.0f)

#define TG1 uint bx [[threadgroup_position_in_grid]], \
            uint tx [[thread_position_in_threadgroup]], \
            uint bdim [[threads_per_threadgroup]]

kernel void pf_removal_rank_mass(
    device const float* reach [[buffer(0)]], constant u32& blocks [[buffer(1)]],
    device float* rank_mass [[buffer(2)]], TG1)
{
    u32 b = bx * bdim + tx;
    if (b >= blocks) return;
    device const float* r = reach + (u64)b * NC;
    float m[NR];
    for (int i = 0; i < NR; i++) m[i] = 0.f;
    for (int j = 0; j < NC; j++) {
        float x = r[j];
        int a = j / 13, c = j % 13;
        // Combos of this class holding one specific card of a rank, over the
        // class's combos: pairs 3/6, suited 1/4, offsuit 3/12.
        if (a == c) {
            m[a] += 0.5f * x;
        } else {
            m[a] += 0.25f * x;
            m[c] += 0.25f * x;
        }
    }
    for (int i = 0; i < NR; i++) rank_mass[(u64)b * NR + i] = m[i];
}

// Reach mass of `block` compatible with one combo of hero class h, rescaled
// to the 50-card deck (conditioned_mass on the CPU).
inline float pf_removal_mass(
    device const float* reach, device const float* reach_mass,
    device const float* rank_mass, u32 block, int h)
{
    int a = h / 13, c = h % 13;
    float combos = a == c ? 6.f : (a > c ? 4.f : 12.f);
    device const float* m = rank_mass + (u64)block * NR;
    float compatible = reach_mass[block] - m[a] - m[c] + reach[(u64)block * NC + h] / combos;
    return fmax(0.f, DECK_SCALE * compatible);
}

// One threadgroup per heads-up single-pot pot-share terminal; mirrors
// pf_terminal's pricing. eqw is eqtab with every entry [j*NC+h] multiplied
// by the removal weight W[h][j]; the equity cache (when used) was filled
// from it, so cache * mass = sum_j eqw * reach.
kernel void pf_removal_heads_up(
    device const u32* terms [[buffer(0)]], constant int& count [[buffer(1)]],
    constant int& p [[buffer(2)]], constant int& np [[buffer(3)]],
    device const int* live_arr [[buffer(4)]], device const float* pots [[buffer(5)]],
    device const float* inv [[buffer(6)]], device const float* rw [[buffer(7)]],
    device const float* potg [[buffer(8)]], device const int* calib [[buffer(9)]],
    device const float* cbase [[buffer(10)]], constant float& clip_lo [[buffer(11)]],
    constant float& clip_hi [[buffer(12)]],
    device const float* eqw [[buffer(13)]],
    device const u32* reach_src [[buffer(14)]], device const float* reach [[buffer(15)]],
    device const float* reach_mass [[buffer(16)]], device const float* rank_mass [[buffer(17)]],
    device const u32* eq_slots [[buffer(18)]], device const float* eq_cache [[buffer(19)]],
    constant int& use_eq_cache [[buffer(20)]], constant u64& eq_cache_stride [[buffer(21)]],
    device const u32* val_slot [[buffer(22)]], device float* val [[buffer(23)]], TG1)
{
    if (bx >= (u32)count) return;
    u32 nd = terms[bx];
    int lv = live_arr[nd];
    if (!((lv >> p) & 1)) return; // pf_terminal wrote -invested
    float prob = 1.f;
    u32 block = 0;
    for (int q = 0; q < np; q++) {
        if (q == p) continue;
        u32 b = reach_src[(u64)nd * np + q];
        prob *= reach_mass[b];
        if ((lv >> q) & 1) block = b;
    }
    float mass = reach_mass[block];
    float invp = inv[(u64)nd * np + p];
    float w = rw[(u64)nd * np + p];
    int mode = calib[nd];
    int channel = w < 1.f ? 1 : 2;
    device const float* rq = reach + (u64)block * NC;
    for (int h = tx; h < NC; h += bdim) {
        float v = 0.f;
        float cond = pf_removal_mass(reach, reach_mass, rank_mass, block, h);
        if (prob > 0.f && cond > 0.f) {
            float equity, relative = 0.f;
            if (use_eq_cache) {
                equity = eq_cache[(u64)eq_slots[block] * NC + h] * mass;
                if (mode == 2)
                    relative = eq_cache[(u64)channel * eq_cache_stride + (u64)eq_slots[block] * NC + h] * mass;
            } else {
                float d = 0.f;
                for (int j = 0; j < NC; j++) d += eqw[(u32)j * NC + h] * rq[j];
                equity = d;
                if (mode == 2) {
                    device const float* table = eqw + channel * NC * NC;
                    float e = 0.f;
                    for (int j = 0; j < NC; j++) e += table[j * NC + h] * rq[j];
                    relative = e;
                }
            }
            equity /= cond;
            float share;
            if (mode == 2) {
                relative /= cond;
                float blend = fmin(fabs(w - 1.f) / 0.08f, 1.f);
                share = pots[nd] * (equity + blend * (relative - equity));
            } else if (mode) {
                float r = cbase[h] * w;
                r = r < clip_lo ? clip_lo : (r > clip_hi ? clip_hi : r);
                share = potg[nd] * equity * r;
            } else {
                float pe = pots[nd];
                share = pe * equity * w;
                if (share > pe) share = pe;
            }
            v = prob * (share - invp);
        }
        val[(u64)val_slot[nd] * NC + h] = v;
    }
}

// One threadgroup per terminal: plain reach product -> each class's own.
kernel void pf_removal_scale(
    device const u32* terms [[buffer(0)]], constant int& count [[buffer(1)]],
    constant int& p [[buffer(2)]], constant int& np [[buffer(3)]],
    device const u32* reach_src [[buffer(4)]], device const float* reach [[buffer(5)]],
    device const float* reach_mass [[buffer(6)]], device const float* rank_mass [[buffer(7)]],
    device const u32* val_slot [[buffer(8)]], device float* val [[buffer(9)]], TG1)
{
    if (bx >= (u32)count) return;
    u32 nd = terms[bx];
    for (int h = tx; h < NC; h += bdim) {
        float scale = 1.f;
        for (int q = 0; q < np; q++) {
            if (q == p) continue;
            u32 block = reach_src[(u64)nd * np + q];
            float mass = reach_mass[block];
            scale *= mass > 0.f ? pf_removal_mass(reach, reach_mass, rank_mass, block, h) / mass : 0.f;
        }
        val[(u64)val_slot[nd] * NC + h] *= scale;
    }
}
