// ICM payoffs on Metal, ported one for one from preflop/gpu/icm.cu (see
// preflop/icm.rs and gpu/icm.rs for the model).
//
// A seat's ICM value at a terminal is linear in its chance b[t] of holding
// the best hand among each pot's eligible seats:
//
//     V[j] + sum over t < j of b[t] (V[t] - V[t+1])
//
// where V[t] is its average prize change when it first wins pot t (t = j:
// wins nothing). The chip-EV kernels already compute
// sum of amount[t] b[t] - invested, so before each traverser's terminal pass
// this kernel overwrites, for that traverser only, every terminal's pot
// amounts with the coefficients V[t] - V[t+1] and its investment with -V[j].
// The chip kernels then return ICM values unchanged.
//
// A pot that sees the flop with chips behind may end all-in for them
// (preflop/icm.rs StackOff): its value blends in the all-in's win-all and
// lose-all values, still linear in the flop pot share.
//
// V[t] weighs how the other pots fall by the other seats' range-against-range
// chances: the product of their heads-up chances, normalized, exactly as
// icm_range_odds() on the CPU.

#include <metal_stdlib>
using namespace metal;

typedef uint u32;
typedef ulong u64;
#define NC 169
#define ICM_SEATS 9

// Sum over the threadgroup (whole SIMD-groups of 32): a shuffle-down tree
// per SIMD-group, then the group totals in order on thread 0.
inline float icm_block_sum(float x, threadgroup float* scratch, uint tx, uint tpg, uint lane, uint warp)
{
    for (ushort o = 16; o > 0; o >>= 1) x += simd_shuffle_down(x, o);
    if (lane == 0) scratch[warp] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.f;
    if (tx == 0)
        for (uint w = 0; w < tpg / 32; w++) total += scratch[w];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return total; // valid in thread 0 only
}

// Chance that seat w holds the best hand among `cand`. pr is [seat][seat].
inline float icm_odds(threadgroup const float* pr, u32 cand, int w, int np)
{
    float total = 0.f, mine = 0.f;
    for (int a = 0; a < np; a++) {
        if (!((cand >> a) & 1)) continue;
        float v = 1.f;
        for (int x = 0; x < np; x++)
            if (x != a && ((cand >> x) & 1)) v *= pr[a * ICM_SEATS + x];
        total += v;
        if (a == w) mine = v;
    }
    return total > 0.f ? mine / total : 1.f / (float)popcount(cand);
}

// The traverser's average prize change when it first wins pot tt of the m
// pots at `masks` (tt = j: wins nothing), as icm_v() on the CPU.
float icm_v(int tt, int j, int p, int np, device const u32* masks, int m,
    device const u32* winners, device const float* values, u32 o0, u32 o1,
    threadgroup const float* pr)
{
    u32 me = 1u << p;
    float num = 0.f, den = 0.f;
    for (u32 o = o0; o < o1; o++) {
        u32 wbits = winners[o];
        float q = 1.f;
        for (int k = 0; k < m && q > 0.f; k++) {
            u32 mask = masks[k];
            int wk = (wbits >> (4 * k)) & 15;
            if (k > 0) {
                int prev = (wbits >> (4 * (k - 1))) & 15;
                if ((mask >> prev) & 1) {
                    if (wk != prev) q = 0.f;
                    continue;
                }
            }
            u32 cand;
            if (mask & me) {
                if (k == tt) {
                    if (wk != p) q = 0.f;
                    continue;
                }
                if (tt == j) cand = mask & ~me;
                else if (k < tt) cand = mask & ~masks[tt] & ~me;
                else cand = 0; // the traverser already won a larger pot it is in
            } else {
                cand = mask;
            }
            if (!((cand >> wk) & 1)) { q = 0.f; break; }
            if (popcount(cand) > 1) q *= icm_odds(pr, cand, wk, np);
        }
        if (q > 0.f) {
            num += q * values[(u64)o * np + p];
            den += q;
        }
    }
    return den > 0.f ? num / den : 0.f;
}

// One threadgroup (128 threads on CUDA) per ICM terminal, for traverser p.
// kinds: 0 = fold win, 1 = one pot, 2 = side pots (sp_base[t] is where its
// pots start in the side-pot amount list).
kernel void pf_icm_prepare(
    constant u32& count [[buffer(0)]], constant int& p [[buffer(1)]], constant int& np [[buffer(2)]],
    device const u32* nodes [[buffer(3)]], device const int* kinds [[buffer(4)]],
    device const u32* pot_start [[buffer(5)]], device const u32* masks [[buffer(6)]],
    device const u32* sp_base [[buffer(7)]], device const u32* out_start [[buffer(8)]],
    device const u32* winners [[buffer(9)]], device const float* values [[buffer(10)]],
    device const float* bal [[buffer(11)]], device const int* live [[buffer(12)]],
    device const u32* reach_src [[buffer(13)]], device const float* reach [[buffer(14)]],
    device const float* reach_mass [[buffer(15)]],
    device const u32* a_pot_start [[buffer(16)]], device const u32* a_masks [[buffer(17)]],
    device const u32* a_out_start [[buffer(18)]], device const u32* a_winners [[buffer(19)]],
    device const float* a_values [[buffer(20)]], device const float* weight [[buffer(21)]],
    device const float* flop_pot [[buffer(22)]], device const float* commit [[buffer(23)]],
    device const float* wins [[buffer(24)]],
    device float* pots [[buffer(25)]], device float* potg [[buffer(26)]],
    device float* invested [[buffer(27)]], device float* sp_amount [[buffer(28)]],
    uint bx [[threadgroup_position_in_grid]], uint tx [[thread_position_in_threadgroup]],
    uint bdim [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]])
{
    u32 t = bx;
    if (t >= count) return;
    u32 nd = nodes[t];
    int kind = kinds[t];
    u64 ip = (u64)nd * np + p;
    u32 o0 = out_start[t];
    if (kind == 0) {
        // Fold wins pay a constant; potf is zeroed once on upload.
        if (tx == 0) invested[ip] = -values[(u64)o0 * np + p];
        return;
    }
    threadgroup float dist[ICM_SEATS][NC];
    threadgroup float pr[ICM_SEATS * ICM_SEATS];
    threadgroup int has[ICM_SEATS];
    threadgroup float scratch[32];
    threadgroup float vt[ICM_SEATS];
    threadgroup float va[2];
    u32 others = (u32)live[nd] & ~(1u << p);
    if (popcount(others) >= 2) {
        for (int q = 0; q < np; q++) {
            if (!((others >> q) & 1)) continue;
            u32 block = reach_src[(u64)nd * np + q];
            float m = reach_mass[block];
            if (tx == 0) has[q] = m > 0.f;
            device const float* r = reach + (u64)block * NC;
            for (int h = tx; h < NC; h += bdim) dist[q][h] = m > 0.f ? r[h] / m : 0.f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int w = 0; w < np; w++) {
            if (!((others >> w) & 1)) continue;
            for (int x = w + 1; x < np; x++) {
                if (!((others >> x) & 1)) continue;
                if (!has[w] || !has[x]) {
                    if (tx == 0) { pr[w * ICM_SEATS + x] = 0.5f; pr[x * ICM_SEATS + w] = 0.5f; }
                    continue;
                }
                // P(w beats x) = sum_j d_x[j] sum_h bal[j][h] d_w[h].
                float part = 0.f;
                for (int j = tx; j < NC; j += bdim) {
                    float db = dist[x][j];
                    if (db == 0.f) continue;
                    device const float* row = bal + (u64)j * NC;
                    float s = 0.f;
                    for (int h = 0; h < NC; h++) s += row[h] * dist[w][h];
                    part += db * s;
                }
                float total = icm_block_sum(part, scratch, tx, bdim, lane, warp);
                if (tx == 0) { pr[w * ICM_SEATS + x] = total; pr[x * ICM_SEATS + w] = 1.f - total; }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    u32 first = pot_start[t];
    int m = (int)(pot_start[t + 1] - first);
    u32 me = 1u << p;
    int j = 0;
    while (j < m && (masks[first + j] & me)) j++;
    // The stack-off all-in of a flop pot (empty range otherwise).
    u32 afirst = a_pot_start[t];
    int am = (int)(a_pot_start[t + 1] - afirst);
    int ja = 0;
    while (ja < am && (a_masks[afirst + ja] & me)) ja++;
    // V[tt] for tt = 0..j, one thread each, as the CPU's icm_v; the all-in's
    // win-all and lose-all values on threads 32 and 33.
    int tt = tx;
    if (tt <= j) {
        vt[tt] = icm_v(tt, j, p, np, masks + first, m, winners, values, out_start[t], out_start[t + 1], pr);
    } else if (am > 0 && (tt == 32 || tt == 33)) {
        int at = tt == 32 ? 0 : ja;
        va[tt - 32] = icm_v(at, ja, p, np, a_masks + afirst, am, a_winners, a_values,
            a_out_start[t], a_out_start[t + 1], pr);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tx != 0) return;
    // Blend in the stack-off all-in (weight 0 elsewhere), as on the CPU.
    float base = j == 0 ? vt[0] : vt[1];
    float c = j == 0 ? 0.f : vt[0] - vt[1];
    if (am > 0) {
        float w = weight[t];
        if (ja == 0) {
            base = (1.f - w) * base + w * va[0];
        } else {
            u64 tp = (u64)t * np + p;
            float win = va[0], lose = va[1], all = wins[tp];
            base = (1.f - w) * base + w * (lose + commit[tp] / all * (win - lose));
            c = (1.f - w) * c + w * flop_pot[t] / all * (win - lose);
        }
    }
    if (j == 0) {
        invested[ip] = -base;
    } else if (kind == 1) {
        c = fmax(c, 0.f);
        pots[nd] = c;
        potg[nd] = c;
        invested[ip] = -base;
    } else {
        u32 base_at = sp_base[t];
        for (int k = 0; k < j; k++) sp_amount[base_at + k] = vt[k] - vt[k + 1];
        invested[ip] = -vt[j];
    }
}
