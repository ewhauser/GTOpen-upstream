// Preflop solver kernels on Metal, ported one for one from
// preflop/kernels.cu (same arguments in the same order, buffer index = CUDA
// argument index, the same arithmetic in the same order). Level-synchronous
// CFR over the 169-class lattice, mirroring the CPU traversal in
// preflop/mod.rs exactly. Keep the two files in step: every deviation from
// the CPU math is a bug by definition.
//
// Layouts:
//  - reach: compact blocks; reach_src[node*np+q] names the current block.
//    Roots use blocks 0..np; each non-root node has one new actor block.
//  - val:   traverser values: val[val_slot[node]*169 + h]; terminals stay
//           persistent, action scratch alternates between tree depths
//  - arenas (regrets/strat): node.data_off + a*169 + h
//
// mode: 0 = update pass (sigma from regrets), 1 = average-strategy
// evaluation, 2 = best response vs the average strategy.
//
// CUDA -> Metal: blockIdx/threadIdx/blockDim/gridDim are the threadgroup
// position, thread position, threads per threadgroup and threadgroups per
// grid; __shared__ arrays are threadgroup arrays declared in the kernel (MSL
// allows them nowhere else) and handed to the helpers; warp shuffles are
// SIMD-group shuffles (32 lanes on Apple GPUs, with the same result at lanes
// a shuffle does not reach).

#include <metal_stdlib>
using namespace metal;

typedef uint u32;
typedef ulong u64;
#define NC 169
#define MAX_NA 16

#define TG1 uint bx [[threadgroup_position_in_grid]], \
            uint tx [[thread_position_in_threadgroup]], \
            uint bdim [[threads_per_threadgroup]], \
            uint gdim [[threadgroups_per_grid]]

// sigma for one (node, hand) from regrets (mode 0: max(r,0)/sum) or from
// strategy sums (modes 1/2), uniform when the sum vanishes — identical to
// current_strategy()/average_strategy() on the CPU.
inline void node_sigma(device const float* src, u32 off, int na, int h, thread float* out)
{
    float sum = 0.f;
    for (int a = 0; a < na; a++) {
        float v = src[off + (u32)a * NC + h];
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

inline void node_sigma_regret(device const float* regrets, u32 off, int na, int h, thread float* out)
{
    float sum = 0.f;
    for (int a = 0; a < na; a++) {
        float v = regrets[off + (u32)a * NC + h];
        v = v > 0.f ? v : 0.f;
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

// Root reach = class probability for every player.
kernel void pf_init_root(
    device const float* cprob [[buffer(0)]], device float* reach [[buffer(1)]],
    constant int& np [[buffer(2)]], TG1)
{
    int i = bx * bdim + tx;
    int stride = gdim * bdim;
    int tot = np * NC;
    for (int k = i; k < tot; k += stride) reach[k] = cprob[k % NC];
}

// Down sweep over the action nodes of one level: compute sigma for this
// node, then write each child's actor reach. Other seats share their
// unchanged ancestor blocks through reach_src. Per-node reach/value blocks
// are addressed in 64 bits; arena offsets stay u32.
// src: 0 = learning node (regrets in the update pass, strategy sums when
// evaluating), 1 = frozen actor (strategy sums always — its average IS its
// play), 2 = forced sigma (point lock / profile) read from forced[foff..].
template<int NA>
inline void pf_down_impl(
    device const u32* nodes, int start, int count,
    device const int* actor_arr, device const int* na_arr,
    device const u32* off_arr, device const u32* cstart_arr,
    device const u32* children,
    device const float* regrets, device const float* strat,
    device const int* src_arr, device const u32* foff_arr,
    device const float* forced,
    device const u32* reach_src,
    device float* reach, int np, int mode, uint bx, uint tx, uint bdim)
{
    if (bx >= (u32)count) return;
    u32 nd = nodes[start + bx];
    int act = actor_arr[nd];
    const int na = NA == 0 ? na_arr[nd] : NA;
    u32 off = off_arr[nd];
    u32 cs = cstart_arr[nd];
    int src = src_arr[nd];
    for (int h = tx; h < NC; h += bdim) {
        float sig[NA == 0 ? MAX_NA : NA];
        if (src == 2) {
            u32 fo = foff_arr[nd];
            for (int a = 0; a < na; a++) sig[a] = forced[fo + (u32)a * NC + h];
        } else if (src == 1 || mode != 0) {
            node_sigma(strat, off, na, h, sig);
        } else {
            node_sigma_regret(regrets, off, na, h, sig);
        }
        for (int a = 0; a < na; a++) {
            u32 c = children[cs + a];
            float r = reach[(u64)reach_src[(u64)nd * np + act] * NC + h];
            reach[(u64)reach_src[(u64)c * np + act] * NC + h] = r * sig[a];
        }
    }
}

kernel void pf_down(
    device const u32* nodes [[buffer(0)]], constant int& start [[buffer(1)]],
    constant int& count [[buffer(2)]],
    device const int* actor_arr [[buffer(3)]], device const int* na_arr [[buffer(4)]],
    device const u32* off_arr [[buffer(5)]], device const u32* cstart_arr [[buffer(6)]],
    device const u32* children [[buffer(7)]],
    device const float* regrets [[buffer(8)]], device const float* strat [[buffer(9)]],
    device const int* src_arr [[buffer(10)]], device const u32* foff_arr [[buffer(11)]],
    device const float* forced [[buffer(12)]],
    device const u32* reach_src [[buffer(13)]],
    device float* reach [[buffer(14)]], constant int& np [[buffer(15)]],
    constant int& mode [[buffer(16)]], TG1)
{
    if (bx >= (u32)count) return;
    const int na = na_arr[nodes[start + bx]];
    if (na == 2) pf_down_impl<2>(nodes, start, count, actor_arr, na_arr, off_arr, cstart_arr, children, regrets, strat, src_arr, foff_arr, forced, reach_src, reach, np, mode, bx, tx, bdim);
    else if (na == 3) pf_down_impl<3>(nodes, start, count, actor_arr, na_arr, off_arr, cstart_arr, children, regrets, strat, src_arr, foff_arr, forced, reach_src, reach, np, mode, bx, tx, bdim);
    else if (na == 4) pf_down_impl<4>(nodes, start, count, actor_arr, na_arr, off_arr, cstart_arr, children, regrets, strat, src_arr, foff_arr, forced, reach_src, reach, np, mode, bx, tx, bdim);
    else pf_down_impl<0>(nodes, start, count, actor_arr, na_arr, off_arr, cstart_arr, children, regrets, strat, src_arr, foff_arr, forced, reach_src, reach, np, mode, bx, tx, bdim);
}

// Compute each reach total using the original 256-lane addition tree.
// Only 169 inputs exist: 128 threads reproduce the first 128 pair sums,
// then perform exactly the same 64/32/.../1 reductions. Launch with 128 lanes.
kernel void pf_reach_mass(
    device const float* reach [[buffer(0)]], device float* mass [[buffer(1)]], TG1)
{
    threadgroup float smem[128];
    u32 h = tx;
    float lo = 0.f, hi = 0.f;
    lo += reach[(u64)bx * NC + h];
    if (h + 128 < NC) hi += reach[(u64)bx * NC + h + 128];
    smem[h] = lo + hi;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = 64; step > 0; step >>= 1) {
        if (h < (u32)step) smem[h] += smem[h + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (h == 0) mass[bx] = smem[0];
}

// One normalized equity vector per distinct required opponent reach block.
// Each hero dot product keeps the original opponent-class accumulation order.
kernel void pf_equities(
    device const u32* work [[buffer(0)]], constant u32& start [[buffer(1)]],
    device const u32* blocks [[buffer(2)]], device const float* eqtab [[buffer(3)]],
    device const float* reach [[buffer(4)]], device const float* mass [[buffer(5)]],
    device float* cache [[buffer(6)]], TG1)
{
    u32 slot = work[start + bx];
    u32 block = blocks[slot];
    threadgroup float rq[NC];
    for (int j = tx; j < NC; j += bdim)
        rq[j] = reach[(u64)block * NC + j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int h = tx; h < NC; h += bdim) {
        float value = 0.f;
        if (mass[block] > 0.f) {
            float d = 0.f;
            for (int j = 0; j < NC; j++) d += eqtab[(u32)j * NC + h] * rq[j];
            value = d / mass[block];
        }
        cache[(u64)slot * NC + h] = value;
    }
}

// Reset the scratch before each traverser. No host readback or dynamic launch.
kernel void pf_multiway_clear_active(
    device u32* active [[buffer(0)]], constant u32& count [[buffer(1)]], TG1)
{
    u32 slot = bx * bdim + tx;
    if (slot < count) active[slot] = 0;
}

// Counterfactual probability excludes p, but includes folded opponents.
// Zero own reach MUST NOT prune a counterfactual value/regret update.
kernel void pf_multiway_prepare(
    device const u32* terms [[buffer(0)]], constant u32& count [[buffer(1)]],
    constant int& p [[buffer(2)]], constant int& np [[buffer(3)]],
    device const int* live [[buffer(4)]], device const u32* reach_src [[buffer(5)]],
    device const float* reach_mass [[buffer(6)]], device const u32* slots [[buffer(7)]],
    device atomic_uint* active [[buffer(8)]], device float* terminal_prob [[buffer(9)]],
    constant int& gate [[buffer(10)]], TG1)
{
    u32 index = bx * bdim + tx;
    if (index >= count) return;
    u32 nd = terms[index];
    int lv = live[nd];
    if (!((lv >> p) & 1)) { terminal_prob[index] = 0.f; return; }
    float prob = 1.f;
    // Identical order and float arithmetic to the former per-batch calculation.
    for (int q = 0; q < np; q++) {
        if (q == p) continue;
        u32 source = reach_src[(u64)nd * np + q];
        prob *= reach_mass[source];
    }
    terminal_prob[index] = prob;
    if (prob <= 0.f || !gate) return;
    for (int q = 0; q < np; q++) {
        if (q == p || !((lv >> q) & 1)) continue;
        u32 source = reach_src[(u64)nd * np + q];
        // Multiple terminals may need a slot. Atomic writes avoid a data race.
        atomic_exchange_explicit(active + slots[source], 1u, memory_order_relaxed);
    }
}

// Keep the original f32 division, but perform it once per needed reach/hand
// rather than once per particle. No approximate reciprocal or fast divide.
kernel void pf_multiway_normalize(
    device const u32* work [[buffer(0)]], constant u32& start [[buffer(1)]],
    device const u32* blocks [[buffer(2)]],
    device const float* reach [[buffer(3)]], device const float* mass [[buffer(4)]],
    device const u32* active [[buffer(5)]], constant int& gate [[buffer(6)]],
    constant int& compact [[buffer(7)]], device float* normalized [[buffer(8)]], TG1)
{
    u32 slot = work[start + bx];
    if (gate && !active[slot]) return;
    u32 block = blocks[slot];
    if (mass[block] <= 0.f) return;
    for (u32 h = tx; h < NC; h += bdim) {
        normalized[(u64)(compact ? bx : slot) * NC + h] = reach[(u64)block * NC + h] / mass[block];
    }
}

// Inclusive scan in particle rank order, cached as an exclusive 170-entry
// CDF. Each SIMD-group handles one particle for the same reach (4 per
// threadgroup at the CUDA width of 128; the host sizes the grid from the
// pipeline's width).
kernel void pf_multiway_cdf(
    device const u32* work [[buffer(0)]], constant u32& start [[buffer(1)]],
    device const u32* blocks [[buffer(2)]], device const u32* order [[buffer(3)]],
    device const float* normalized [[buffer(4)]], device const float* mass [[buffer(5)]],
    device const u32* active [[buffer(6)]], constant int& gate [[buffer(7)]],
    constant int& compact [[buffer(8)]],
    device float* cdf [[buffer(9)]], constant u32& sample_start [[buffer(10)]],
    constant u32& sample_count [[buffer(11)]], constant u32& batch_capacity [[buffer(12)]],
    uint3 bid [[threadgroup_position_in_grid]], uint3 tpg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]])
{
    u32 slot = work[start + bid.x];
    if (gate && !active[slot]) return;
    u32 block = blocks[slot];
    u32 local = bid.y * (tpg.x / 32) + warp;
    if (local >= sample_count || mass[block] <= 0.f) return;
    u32 particle = sample_start + local;
    u64 base = ((u64)(compact ? bid.x : slot) * batch_capacity + local) * (NC + 1);
    if (lane == 0) cdf[base] = 0.f;
    float carry = 0.f;
    for (u32 tile = 0; tile < NC; tile += 32) {
        u32 index = tile + lane;
        float value = index < NC
            ? normalized[(u64)(compact ? bid.x : slot) * NC + order[(u64)particle * NC + index]] : 0.f;
        for (ushort step = 1; step < 32; step <<= 1) {
            float add = simd_shuffle_up(value, step);
            if (lane >= (u32)step) value += add;
        }
        if (index < NC) cdf[base + index + 1] = carry + value;
        carry += simd_shuffle(value, (ushort)31);
    }
}

// Memory-constrained fallback. Keep a separate entry point so the preferred
// normalized kernel pays no runtime branch/register cost for the fallback.
kernel void pf_multiway_cdf_direct(
    device const u32* work [[buffer(0)]], constant u32& start [[buffer(1)]],
    device const u32* blocks [[buffer(2)]], device const u32* order [[buffer(3)]],
    device const float* reach [[buffer(4)]], device const float* mass [[buffer(5)]],
    device const u32* active [[buffer(6)]], constant int& gate [[buffer(7)]],
    constant int& compact [[buffer(8)]],
    device float* cdf [[buffer(9)]], constant u32& sample_start [[buffer(10)]],
    constant u32& sample_count [[buffer(11)]], constant u32& batch_capacity [[buffer(12)]],
    uint3 bid [[threadgroup_position_in_grid]], uint3 tpg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]], uint warp [[simdgroup_index_in_threadgroup]])
{
    u32 slot = work[start + bid.x];
    if (gate && !active[slot]) return;
    u32 block = blocks[slot];
    u32 local = bid.y * (tpg.x / 32) + warp;
    if (local >= sample_count || mass[block] <= 0.f) return;
    u32 particle = sample_start + local;
    u64 base = ((u64)(compact ? bid.x : slot) * batch_capacity + local) * (NC + 1);
    if (lane == 0) cdf[base] = 0.f;
    float carry = 0.f;
    for (u32 tile = 0; tile < NC; tile += 32) {
        u32 index = tile + lane;
        float value = index < NC
            ? reach[(u64)block * NC + order[(u64)particle * NC + index]] / mass[block] : 0.f;
        for (ushort step = 1; step < 32; step <<= 1) {
            float add = simd_shuffle_up(value, step);
            if (lane >= (u32)step) value += add;
        }
        if (index < NC) cdf[base + index + 1] = carry + value;
        carry += simd_shuffle(value, (ushort)31);
    }
}

// Five-point Gauss-Legendre integration on [0,1]. With at most eight
// opponents the product of (strictly-lower mass + t * tied mass) has degree
// at most eight, so this integrates every tied winner's 1/(ties+1) share.
constant float PF_MW_T[5] = {
    0.046910077030668f, 0.230765344947158f, 0.5f,
    0.769234655052842f, 0.953089922969332f
};
constant float PF_MW_W[5] = {
    0.118463442528095f, 0.239314335249683f, 0.284444444444444f,
    0.239314335249683f, 0.118463442528095f
};
constant float PF_MW_T2[2] = {0.211324865405187f, 0.788675134594813f};
constant float PF_MW_W2[2] = {0.5f, 0.5f};
constant float PF_MW_T3[3] = {0.112701665379258f, 0.5f, 0.887298334620742f};
constant float PF_MW_W3[3] = {0.277777777777778f, 0.444444444444444f, 0.277777777777778f};
constant float PF_MW_T4[4] = {0.069431844202974f, 0.330009478207572f, 0.669990521792428f, 0.930568155797026f};
constant float PF_MW_W4[4] = {0.173927422568727f, 0.326072577431273f, 0.326072577431273f, 0.173927422568727f};

template<int Q, int O>
inline float pf_multiway_sum(
    u32 h, threadgroup const u64* opponent_bases, device const float* cdf,
    device const u32* lower, device const u32* upper,
    u32 sample_start, u32 sample_count)
{
    float sum = 0.f;
    for (u32 local = 0; local < sample_count; local++) {
        u64 hand = (u64)(sample_start + local) * NC + h;
        u32 lo = lower[hand], hi = upper[hand];
        float product[Q];
        for (int t = 0; t < Q; t++) product[t] = 1.f;
        for (int q = 0; q < O; q++) {
            u64 base = opponent_bases[q] + (u64)local * (NC + 1);
            float less = cdf[base + lo];
            float equal = fmax(0.f, cdf[base + hi] - less);
            for (int t = 0; t < Q; t++) {
                float point = Q == 2 ? PF_MW_T2[t] : Q == 3 ? PF_MW_T3[t] : Q == 4 ? PF_MW_T4[t] : PF_MW_T[t];
                product[t] *= less + point * equal;
            }
        }
        for (int t = 0; t < Q; t++) {
            float weight = Q == 2 ? PF_MW_W2[t] : Q == 3 ? PF_MW_W3[t] : Q == 4 ? PF_MW_W4[t] : PF_MW_W[t];
            sum += weight * product[t];
        }
    }
    return sum;
}

// Q-point Gauss is exact through degree 2Q-1. The degree here is the number
// of opponents, so common 3/4-player pots need only two points. Live
// multiway terminals have exactly 2..8 opponents. The switch is
// threadgroup-uniform; each specialization preserves ascending q order.
inline float pf_multiway_any(
    int nopponents, u32 h, threadgroup const u64* bases, device const float* cdf,
    device const u32* lower, device const u32* upper, u32 sample_start, u32 sample_count)
{
    switch (nopponents) {
        case 2: return pf_multiway_sum<2, 2>(h, bases, cdf, lower, upper, sample_start, sample_count);
        case 3: return pf_multiway_sum<2, 3>(h, bases, cdf, lower, upper, sample_start, sample_count);
        case 4: return pf_multiway_sum<3, 4>(h, bases, cdf, lower, upper, sample_start, sample_count);
        case 5: return pf_multiway_sum<3, 5>(h, bases, cdf, lower, upper, sample_start, sample_count);
        case 6: return pf_multiway_sum<4, 6>(h, bases, cdf, lower, upper, sample_start, sample_count);
        case 7: return pf_multiway_sum<4, 7>(h, bases, cdf, lower, upper, sample_start, sample_count);
        default: return pf_multiway_sum<5, 8>(h, bases, cdf, lower, upper, sample_start, sample_count); // eight opponents
    }
}

kernel void pf_multiway_terminal(
    device const u32* terms [[buffer(0)]], constant int& p [[buffer(1)]],
    constant int& np [[buffer(2)]],
    device const int* live [[buffer(3)]], device const float* pots [[buffer(4)]],
    device const float* invested [[buffer(5)]], device const u32* reach_src [[buffer(6)]],
    device const float* terminal_prob [[buffer(7)]],
    device const u32* slots [[buffer(8)]], device const u32* compact_slots [[buffer(9)]],
    constant u32& union_slots [[buffer(10)]], constant int& compact [[buffer(11)]],
    device const float* cdf [[buffer(12)]],
    device const u32* lower [[buffer(13)]], device const u32* upper [[buffer(14)]],
    constant u32& sample_start [[buffer(15)]], constant u32& sample_count [[buffer(16)]],
    constant u32& batch_capacity [[buffer(17)]], constant u32& samples [[buffer(18)]],
    device const u32* val_slot [[buffer(19)]], device float* val [[buffer(20)]], TG1)
{
    u32 nd = terms[bx];
    int lv = live[nd];
    if (!((lv >> p) & 1)) return; // already handled by the ordinary terminal
    threadgroup float prob;
    threadgroup u64 opponent_bases[9];
    threadgroup int nopponents;
    if (tx == 0) {
        prob = terminal_prob[bx];
        nopponents = 0;
        if (!(prob <= 0.f)) {
            for (int q = 0; q < np; q++) {
                if (q == p || !((lv >> q) & 1)) continue;
                u32 source = reach_src[(u64)nd * np + q];
                u32 global_slot = slots[source];
                u32 cdf_slot = compact
                    ? compact_slots[(u64)p * union_slots + global_slot] : global_slot;
                // Cast before multiplying: large CDF caches exceed 32-bit offsets.
                opponent_bases[nopponents++] = (u64)cdf_slot * batch_capacity * (NC + 1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (u32 h = tx; h < NC; h += bdim) {
        u64 at = (u64)val_slot[nd] * NC + h;
        if (prob <= 0.f) { if (sample_start == 0) val[at] = 0.f; continue; }
        float sum = pf_multiway_any(nopponents, h, opponent_bases, cdf, lower, upper, sample_start, sample_count);
        float increment = prob * pots[nd] * sum / (float)samples;
        if (sample_start == 0)
            val[at] = increment - prob * invested[(u64)nd * np + p];
        else
            val[at] += increment;
    }
}

// Minimum-memory compatibility entry: no active/probability/normalization metadata.
kernel void pf_multiway_terminal_minimal(
    device const u32* terms [[buffer(0)]], constant int& p [[buffer(1)]],
    constant int& np [[buffer(2)]],
    device const int* live [[buffer(3)]], device const float* pots [[buffer(4)]],
    device const float* invested [[buffer(5)]], device const u32* reach_src [[buffer(6)]],
    device const float* reach_mass [[buffer(7)]],
    device const u32* slots [[buffer(8)]], device const u32* compact_slots [[buffer(9)]],
    constant u32& union_slots [[buffer(10)]], constant int& compact [[buffer(11)]],
    device const float* cdf [[buffer(12)]],
    device const u32* lower [[buffer(13)]], device const u32* upper [[buffer(14)]],
    constant u32& sample_start [[buffer(15)]], constant u32& sample_count [[buffer(16)]],
    constant u32& batch_capacity [[buffer(17)]], constant u32& samples [[buffer(18)]],
    device const u32* val_slot [[buffer(19)]], device float* val [[buffer(20)]], TG1)
{
    u32 nd = terms[bx];
    int lv = live[nd];
    if (!((lv >> p) & 1)) return; // already handled by the ordinary terminal
    threadgroup float prob;
    threadgroup u64 opponent_bases[9];
    threadgroup int nopponents;
    if (tx == 0) {
        // Same ascending opponent order as original/prepared probability.
        // Includes folded opponents, never own reach; refreshed every batch.
        prob = 1.f;
        for (int q = 0; q < np; q++) {
            if (q == p) continue;
            prob *= reach_mass[reach_src[(u64)nd * np + q]];
        }
        nopponents = 0;
        if (!(prob <= 0.f)) {
            for (int q = 0; q < np; q++) {
                if (q == p || !((lv >> q) & 1)) continue;
                u32 source = reach_src[(u64)nd * np + q];
                u32 global_slot = slots[source];
                u32 cdf_slot = compact
                    ? compact_slots[(u64)p * union_slots + global_slot] : global_slot;
                // Cast before multiplying: large CDF caches exceed 32-bit offsets.
                opponent_bases[nopponents++] = (u64)cdf_slot * batch_capacity * (NC + 1);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (u32 h = tx; h < NC; h += bdim) {
        u64 at = (u64)val_slot[nd] * NC + h;
        if (prob <= 0.f) { if (sample_start == 0) val[at] = 0.f; continue; }
        float sum = pf_multiway_any(nopponents, h, opponent_bases, cdf, lower, upper, sample_start, sample_count);
        float increment = prob * pots[nd] * sum / (float)samples;
        if (sample_start == 0)
            val[at] = increment - prob * invested[(u64)nd * np + p];
        else
            val[at] += increment;
    }
}

// Terminal values for traverser p. kind: 1 = fold win, 2 = pot share.
// One threadgroup per terminal; threads stride over the 169 classes.
// calib[nd] != 0 marks a heads-up pot-share terminal with chips behind
// priced by the calibrated realization fit (terminal_value() on the CPU):
// share = GROSS pot x equity x clamp(cbase[h] * rw, clip_lo, clip_hi) — no
// rake deduction (the fit is net-of-rake already) and no pot cap.
// NP = 0 (any seat count) keeps the opponents' masses in threadgroup memory,
// the 2/6/8 specializations in registers, as on CUDA.
template<int NP>
inline void pf_terminal_impl(
    device const u32* terms, int count, int p, int runtime_np,
    device const int* kind_arr, device const int* live_arr,
    device const int* winner_arr,
    device const float* potf, device const float* pots,
    device const float* inv, device const float* rw,
    device const float* potg, device const int* calib,
    device const float* cbase, float clip_lo, float clip_hi,
    device const float* eqtab,
    device const u32* reach_src,
    device const float* reach,
    device const float* reach_mass,
    device const u32* eq_slots, device const float* eq_cache,
    int use_eq_cache, u64 eq_cache_stride, int use_multiway,
    device const u32* val_slot, device float* val,
    threadgroup float* block_mass, threadgroup float* block_prob,
    uint bx, uint tx, uint bdim)
{
    const int np = NP == 0 ? runtime_np : NP;
    if (bx >= (u32)count) return;
    u32 nd = terms[bx];
    float private_mass[NP == 0 ? 1 : NP];
    float prob;
    if (NP == 0) {
        if (tx == 0) {
            for (int q = 0; q < np; q++)
                if (q != p) block_mass[q] = reach_mass[reach_src[(u64)nd * np + q]];
            float value = 1.f;
            for (int q = 0; q < np; q++)
                if (q != p) value *= block_mass[q];
            *block_prob = value;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        prob = *block_prob;
    } else {
        for (int q = 0; q < np; q++)
            if (q != p) private_mass[q] = reach_mass[reach_src[(u64)nd * np + q]];
        prob = 1.f;
        for (int q = 0; q < np; q++)
            if (q != p) prob *= private_mass[q];
    }
    int k = kind_arr[nd];
    int lv = live_arr[nd];
    float invp = inv[(u64)nd * np + p];
    // The coupled kernel fills live multiway values after each CDF batch.
    if (use_multiway && k == 2 && popcount((u32)lv) >= 3 && ((lv >> p) & 1)) return;
    for (int h = tx; h < NC; h += bdim) {
        float v;
        if (prob <= 0.f) {
            v = 0.f;
        } else if (k == 1) {
            v = prob * ((winner_arr[nd] == p) ? (potf[nd] - invp) : -invp);
        } else if (!((lv >> p) & 1)) {
            v = prob * (-invp);
        } else {
            float eqp = 1.f;
            for (int q = 0; q < np; q++) {
                float mass_q = NP == 0 ? block_mass[q] : private_mass[NP == 0 ? 0 : q];
                if (q == p || !((lv >> q) & 1) || mass_q <= 0.f) continue;
                u32 block = reach_src[(u64)nd * np + q];
                float equity;
                if (use_eq_cache) {
                    equity = eq_cache[(u64)eq_slots[block] * NC + h];
                } else {
                    device const float* rq = reach + (u64)block * NC;
                    float d = 0.f;
                    for (int j = 0; j < NC; j++) d += eqtab[(u32)j * NC + h] * rq[j];
                    equity = d / mass_q;
                }
                if (calib[nd] == 2) {
                    float w = rw[(u64)nd * np + p];
                    int channel = w < 1.f ? 1 : 2;
                    float relative;
                    if (use_eq_cache) {
                        relative = eq_cache[(u64)channel * eq_cache_stride + (u64)eq_slots[block] * NC + h];
                    } else {
                        device const float* rq = reach + (u64)block * NC;
                        device const float* table = eqtab + channel * NC * NC;
                        float d = 0.f;
                        for (int j = 0; j < NC; j++) d += table[j * NC + h] * rq[j];
                        relative = d / mass_q;
                    }
                    float blend = fmin(fabs(w - 1.f) / 0.08f, 1.f);
                    equity += blend * (relative - equity);
                }
                eqp *= equity;
            }
            float w = rw[(u64)nd * np + p];
            float share;
            if (calib[nd] == 2) {
                share = pots[nd] * eqp;
            } else if (calib[nd]) {
                float r = cbase[h] * w;
                r = r < clip_lo ? clip_lo : (r > clip_hi ? clip_hi : r);
                share = potg[nd] * eqp * r;
            } else {
                float pe = pots[nd];
                share = pe * eqp * w;
                if (share > pe) share = pe;
            }
            v = prob * (share - invp);
        }
        val[(u64)val_slot[nd] * NC + h] = v;
    }
}

#define PF_TERMINAL_ARGS \
    device const u32* terms [[buffer(0)]], constant int& count [[buffer(1)]], \
    constant int& p [[buffer(2)]], constant int& np [[buffer(3)]], \
    device const int* kind_arr [[buffer(4)]], device const int* live_arr [[buffer(5)]], \
    device const int* winner_arr [[buffer(6)]], \
    device const float* potf [[buffer(7)]], device const float* pots [[buffer(8)]], \
    device const float* inv [[buffer(9)]], device const float* rw [[buffer(10)]], \
    device const float* potg [[buffer(11)]], device const int* calib [[buffer(12)]], \
    device const float* cbase [[buffer(13)]], constant float& clip_lo [[buffer(14)]], \
    constant float& clip_hi [[buffer(15)]], \
    device const float* eqtab [[buffer(16)]], \
    device const u32* reach_src [[buffer(17)]], \
    device const float* reach [[buffer(18)]], \
    device const float* reach_mass [[buffer(19)]], \
    device const u32* eq_slots [[buffer(20)]], device const float* eq_cache [[buffer(21)]], \
    constant int& use_eq_cache [[buffer(22)]], constant u64& eq_cache_stride [[buffer(23)]], \
    constant int& use_multiway [[buffer(24)]], device const u32* val_slot [[buffer(25)]], \
    device float* val [[buffer(26)]], TG1

#define PF_TERMINAL_CALL(NP) \
    threadgroup float block_mass[10]; \
    threadgroup float block_prob; \
    pf_terminal_impl<NP>(terms, count, p, np, kind_arr, live_arr, winner_arr, potf, pots, inv, rw, \
        potg, calib, cbase, clip_lo, clip_hi, eqtab, reach_src, reach, reach_mass, eq_slots, \
        eq_cache, use_eq_cache, eq_cache_stride, use_multiway, val_slot, val, block_mass, \
        &block_prob, bx, tx, bdim)

kernel void pf_terminal(PF_TERMINAL_ARGS) { PF_TERMINAL_CALL(0); }
kernel void pf_terminal_2(PF_TERMINAL_ARGS) { PF_TERMINAL_CALL(2); }
kernel void pf_terminal_6(PF_TERMINAL_ARGS) { PF_TERMINAL_CALL(6); }
kernel void pf_terminal_8(PF_TERMINAL_ARGS) { PF_TERMINAL_CALL(8); }

// Up sweep over the action nodes of one level (bottom-up): combine child
// values; at the traverser's LEARNING nodes (src == 0) in mode 0 also apply
// the regret and (reach-weighted) strategy-sum updates. Best response
// (mode 2) still maxes at a frozen/forced traverser's nodes: that gap is
// the seat's bleed against its pinned strategy, as on the CPU. Mode 3
// measures adaptive-profile convergence: deviate only at learning nodes.
template<int NA>
inline void pf_up_impl(
    device const u32* nodes, int start, int count, int p, int np, int mode,
    device const int* actor_arr, device const int* na_arr,
    device const u32* off_arr, device const u32* cstart_arr,
    device const u32* children, device const int* src_arr,
    device const u32* foff_arr, device const float* forced,
    device const u32* reach_src,
    device const float* reach,
    device float* regrets, device float* strat, device const u32* val_slot, device float* val,
    uint bx, uint tx, uint bdim)
{
    if (bx >= (u32)count) return;
    u32 nd = nodes[start + bx];
    int act = actor_arr[nd];
    const int na = NA == 0 ? na_arr[nd] : NA;
    u32 off = off_arr[nd];
    u32 cs = cstart_arr[nd];
    int src = src_arr[nd];
    int learning = src == 0;
    for (int h = tx; h < NC; h += bdim) {
        float out;
        if (act == p) {
            if (mode == 2 || (mode == 3 && learning)) {
                out = -3.0e38f;
                for (int a = 0; a < na; a++) {
                    float v = val[(u64)val_slot[children[cs + a]] * NC + h];
                    if (v > out) out = v;
                }
            } else {
                // This node's arenas have not been updated yet in the up
                // sweep. Recompute the exact down-sweep probabilities here
                // instead of storing a full arena at every player's sweep.
                float sig[NA == 0 ? MAX_NA : NA];
                if (src == 2) {
                    u32 fo = foff_arr[nd];
                    for (int a = 0; a < na; a++) sig[a] = forced[fo + (u32)a * NC + h];
                } else if (src == 1 || mode != 0) {
                    node_sigma(strat, off, na, h, sig);
                } else {
                    node_sigma_regret(regrets, off, na, h, sig);
                }
                out = 0.f;
                for (int a = 0; a < na; a++)
                    out += sig[a] *
                           val[(u64)val_slot[children[cs + a]] * NC + h];
                if (mode == 0 && learning) {
                    float rp = reach[(u64)reach_src[(u64)nd * np + p] * NC + h];
                    for (int a = 0; a < na; a++) {
                        u32 ix = off + (u32)a * NC + h;
                        regrets[ix] += val[(u64)val_slot[children[cs + a]] * NC + h] - out;
                        strat[ix] += rp * sig[a];
                    }
                }
            }
        } else {
            out = 0.f;
            for (int a = 0; a < na; a++)
                out += val[(u64)val_slot[children[cs + a]] * NC + h];
        }
        val[(u64)val_slot[nd] * NC + h] = out;
    }
}

kernel void pf_up(
    device const u32* nodes [[buffer(0)]], constant int& start [[buffer(1)]],
    constant int& count [[buffer(2)]], constant int& p [[buffer(3)]],
    constant int& np [[buffer(4)]], constant int& mode [[buffer(5)]],
    device const int* actor_arr [[buffer(6)]], device const int* na_arr [[buffer(7)]],
    device const u32* off_arr [[buffer(8)]], device const u32* cstart_arr [[buffer(9)]],
    device const u32* children [[buffer(10)]], device const int* src_arr [[buffer(11)]],
    device const u32* foff_arr [[buffer(12)]], device const float* forced [[buffer(13)]],
    device const u32* reach_src [[buffer(14)]],
    device const float* reach [[buffer(15)]],
    device float* regrets [[buffer(16)]], device float* strat [[buffer(17)]],
    device const u32* val_slot [[buffer(18)]], device float* val [[buffer(19)]], TG1)
{
    if (bx >= (u32)count) return;
    const int na = na_arr[nodes[start + bx]];
    if (na == 2) pf_up_impl<2>(nodes, start, count, p, np, mode, actor_arr, na_arr, off_arr, cstart_arr, children, src_arr, foff_arr, forced, reach_src, reach, regrets, strat, val_slot, val, bx, tx, bdim);
    else if (na == 3) pf_up_impl<3>(nodes, start, count, p, np, mode, actor_arr, na_arr, off_arr, cstart_arr, children, src_arr, foff_arr, forced, reach_src, reach, regrets, strat, val_slot, val, bx, tx, bdim);
    else if (na == 4) pf_up_impl<4>(nodes, start, count, p, np, mode, actor_arr, na_arr, off_arr, cstart_arr, children, src_arr, foff_arr, forced, reach_src, reach, regrets, strat, val_slot, val, bx, tx, bdim);
    else pf_up_impl<0>(nodes, start, count, p, np, mode, actor_arr, na_arr, off_arr, cstart_arr, children, src_arr, foff_arr, forced, reach_src, reach, regrets, strat, val_slot, val, bx, tx, bdim);
}

// DCFR discounting, one threadgroup per action node (matches iterate() on
// the CPU): regrets always; strategy sums except at a frozen actor's nodes,
// whose sums receive no additions and ARE its play — decaying them would
// underflow the average to uniform.
kernel void pf_discount_nodes(
    device const u32* nodes [[buffer(0)]], constant int& count [[buffer(1)]],
    device const int* na_arr [[buffer(2)]], device const u32* off_arr [[buffer(3)]],
    device const int* src_arr [[buffer(4)]],
    device float* regrets [[buffer(5)]], device float* strat [[buffer(6)]],
    constant float& pos [[buffer(7)]], constant float& neg [[buffer(8)]],
    constant float& sd [[buffer(9)]], TG1)
{
    if (bx >= (u32)count) return;
    u32 nd = nodes[bx];
    int len = na_arr[nd] * NC;
    u32 off = off_arr[nd];
    int frozen = src_arr[nd] == 1;
    for (int k = tx; k < len; k += bdim) {
        float r = regrets[off + k];
        regrets[off + k] = r * (r > 0.f ? pos : neg);
        if (!frozen) strat[off + k] *= sd;
    }
}

// ---- Exact 3-way table (three_way_table_v1) --------------------------------
// Hero class h's share against opponent reach blocks qa, qb, as
// ThreeWayTable::shares() on the CPU: sum_ab A[a] B[b] ew[h,a,b] over the same
// sum with the compatible fractions w. ew/w are 169^3, index (h*169 + a)*169 + b.
inline float pf_three_way_share(
    int h, device const float* ew, device const float* w,
    device const float* ra, float ma, device const float* rb, float mb)
{
    float num = 0.f, den = 0.f;
    for (int a = 0; a < NC; a++) {
        float da = ra[a] / ma;
        if (da == 0.f) continue;
        u64 row = ((u64)h * NC + a) * NC;
        float n = 0.f, d = 0.f;
        for (int b = 0; b < NC; b++) {
            float db = rb[b] / mb;
            n += ew[row + b] * db;
            d += w[row + b] * db;
        }
        num += da * n;
        den += da * d;
    }
    return den > 0.f ? num / den : 1.f / 3.f;
}

// ---- Learned flop correction (realization "leafnet") ------------------------
// Mirrors leaf_correction() in chip_terminal_value(): runs after pf_terminal
// has priced these heads-up terminals as balanced and adds
// prob x gross pot x corr[class] for the traverser when it is one of the two
// live seats. corr is terminal-major: [leaf][oop, ip][169].
kernel void pf_leaf_terminal(
    device const u32* terms [[buffer(0)]], constant u32& count [[buffer(1)]],
    constant int& p [[buffer(2)]], constant int& np [[buffer(3)]],
    device const int* seats [[buffer(4)]], device const float* potg [[buffer(5)]],
    device const u32* reach_src [[buffer(6)]], device const float* reach_mass [[buffer(7)]],
    device const float* corr [[buffer(8)]], device const u32* val_slot [[buffer(9)]],
    device float* val [[buffer(10)]], TG1)
{
    if (bx >= count) return;
    int side = seats[2 * bx] == p ? 0 : (seats[2 * bx + 1] == p ? 1 : -1);
    if (side < 0) return;
    u32 nd = terms[bx];
    float prob = 1.f;
    for (int q = 0; q < np; q++)
        if (q != p) prob *= reach_mass[reach_src[(u64)nd * np + q]];
    if (prob <= 0.f) return;
    device const float* c = corr + ((u64)bx * 2 + side) * NC;
    float g = prob * potg[nd];
    device float* out = val + (u64)val_slot[nd] * NC;
    for (int h = tx; h < NC; h += bdim) out[h] += g * c[h];
}

// ---- Side pots (unequal stacks) -------------------------------------------
// Mirrors side_pot_value() on the CPU. Expectation is linear in the pots, so
// each pot pays amount x (chance of the best hand among its eligible seats).
// Pot k of side-pot terminal t is amount[k], mask[k] for k in start[t]..start[t+1];
// amounts already carry the terminal's rake scale. Heads-up pots use the
// symmetrized pairwise table (bal), so they conserve chips; 3+ way pots use
// the legacy pairwise product (eqtab) or, when the coupled model is on,
// pf_side_pot_multiway adds them after each particle batch. This kernel runs
// after pf_terminal and overwrites these terminals' values.
kernel void pf_side_pot_terminal(
    device const u32* terms [[buffer(0)]], constant int& p [[buffer(1)]],
    constant int& np [[buffer(2)]],
    device const int* live [[buffer(3)]], device const float* invested [[buffer(4)]],
    device const u32* start [[buffer(5)]], device const float* amount [[buffer(6)]],
    device const int* mask [[buffer(7)]], device const float* bal [[buffer(8)]],
    device const float* eqtab [[buffer(9)]], device const u32* reach_src [[buffer(10)]],
    device const float* reach [[buffer(11)]], device const float* reach_mass [[buffer(12)]],
    constant int& coupled [[buffer(13)]], constant int& table [[buffer(14)]],
    device const float* ew [[buffer(15)]], device const float* w [[buffer(16)]],
    device const u32* val_slot [[buffer(17)]], device float* val [[buffer(18)]], TG1)
{
    u32 nd = terms[bx];
    threadgroup float prob;
    if (tx == 0) {
        float value = 1.f;
        for (int q = 0; q < np; q++)
            if (q != p) value *= reach_mass[reach_src[(u64)nd * np + q]];
        prob = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int lv = live[nd];
    float invp = invested[(u64)nd * np + p];
    u32 first = start[bx], last = start[bx + 1];
    for (int h = tx; h < NC; h += bdim) {
        float v;
        if (prob <= 0.f) {
            v = 0.f;
        } else if (!((lv >> p) & 1)) {
            v = prob * (-invp);
        } else {
            float won = 0.f;
            for (u32 k = first; k < last; k++) {
                int m = mask[k];
                if (!((m >> p) & 1)) continue;
                int others = popcount((u32)m) - 1;
                if (others == 2 && table) {
                    u32 pair[2]; int c = 0;
                    for (int q = 0; q < np; q++)
                        if (q != p && ((m >> q) & 1)) pair[c++] = reach_src[(u64)nd * np + q];
                    won += amount[k] * pf_three_way_share(h, ew, w, reach + (u64)pair[0] * NC,
                        reach_mass[pair[0]], reach + (u64)pair[1] * NC, reach_mass[pair[1]]);
                    continue;
                }
                if (others >= 2 && coupled) continue;
                device const float* table_ = others == 1 ? bal : eqtab;
                float share = 1.f;
                for (int q = 0; q < np; q++) {
                    if (q == p || !((m >> q) & 1)) continue;
                    u32 block = reach_src[(u64)nd * np + q];
                    device const float* rq = reach + (u64)block * NC;
                    float d = 0.f;
                    for (int j = 0; j < NC; j++) d += table_[(u32)j * NC + h] * rq[j];
                    share *= d / reach_mass[block];
                }
                won += amount[k] * share;
            }
            v = prob * (won - invp);
        }
        val[(u64)val_slot[nd] * NC + h] = v;
    }
}

// Adds each 3+ way pot's coupled-model share to the side-pot terminals'
// values, one particle batch at a time (the same Gauss-Legendre tie-sharing
// integral as pf_multiway_sum). terms/start are the first entries of the
// side-pot list, the terminals with three or more live seats.
kernel void pf_side_pot_multiway(
    device const u32* terms [[buffer(0)]], constant int& p [[buffer(1)]],
    constant int& np [[buffer(2)]],
    device const int* live [[buffer(3)]], device const u32* start [[buffer(4)]],
    device const float* amount [[buffer(5)]], device const int* mask [[buffer(6)]],
    device const u32* reach_src [[buffer(7)]], device const float* reach_mass [[buffer(8)]],
    device const u32* slots [[buffer(9)]], device const u32* compact_slots [[buffer(10)]],
    constant u32& union_slots [[buffer(11)]], constant int& compact [[buffer(12)]],
    device const float* cdf [[buffer(13)]],
    device const u32* lower [[buffer(14)]], device const u32* upper [[buffer(15)]],
    constant u32& sample_start [[buffer(16)]], constant u32& sample_count [[buffer(17)]],
    constant u32& batch_capacity [[buffer(18)]], constant u32& samples [[buffer(19)]],
    constant int& table [[buffer(20)]], device const u32* val_slot [[buffer(21)]],
    device float* val [[buffer(22)]], TG1)
{
    u32 nd = terms[bx];
    if (!((live[nd] >> p) & 1)) return;
    threadgroup float prob;
    threadgroup u64 pot_bases[9];
    threadgroup int pot_opponents;
    if (tx == 0) {
        float value = 1.f;
        for (int q = 0; q < np; q++)
            if (q != p) value *= reach_mass[reach_src[(u64)nd * np + q]];
        prob = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (prob <= 0.f) return;
    for (u32 k = start[bx]; k < start[bx + 1]; k++) {
        int m = mask[k];
        if (!((m >> p) & 1) || popcount((u32)m) < 3 || (table && popcount((u32)m) == 3)) continue;
        threadgroup_barrier(mem_flags::mem_threadgroup); // the previous pot's readers are done with pot_bases
        if (tx == 0) {
            int c = 0;
            for (int q = 0; q < np; q++) {
                if (q == p || !((m >> q) & 1)) continue;
                u32 global_slot = slots[reach_src[(u64)nd * np + q]];
                u32 cdf_slot = compact
                    ? compact_slots[(u64)p * union_slots + global_slot] : global_slot;
                pot_bases[c++] = (u64)cdf_slot * batch_capacity * (NC + 1);
            }
            pot_opponents = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float scale = prob * amount[k];
        for (u32 h = tx; h < NC; h += bdim) {
            float sum = pf_multiway_any(pot_opponents, h, pot_bases, cdf, lower, upper, sample_start, sample_count);
            val[(u64)val_slot[nd] * NC + h] += scale * sum / (float)samples;
        }
    }
}

// ---- Exact 3-way table: single-pot terminals --------------------------------
// Pot-share terminals with exactly three live seats and one pot. Runs after
// pf_terminal and overwrites the live traverser's values.
kernel void pf_three_way_terminal(
    device const u32* terms [[buffer(0)]], constant int& p [[buffer(1)]],
    constant int& np [[buffer(2)]],
    device const int* live [[buffer(3)]], device const float* pots [[buffer(4)]],
    device const float* invested [[buffer(5)]], device const float* ew [[buffer(6)]],
    device const float* w [[buffer(7)]], device const u32* reach_src [[buffer(8)]],
    device const float* reach [[buffer(9)]], device const float* reach_mass [[buffer(10)]],
    device const u32* val_slot [[buffer(11)]], device float* val [[buffer(12)]], TG1)
{
    u32 nd = terms[bx];
    int lv = live[nd];
    if (!((lv >> p) & 1)) return; // pf_terminal already wrote -invested
    threadgroup float prob;
    threadgroup u32 opp[2];
    if (tx == 0) {
        float value = 1.f;
        int c = 0;
        for (int q = 0; q < np; q++) {
            if (q == p) continue;
            u32 block = reach_src[(u64)nd * np + q];
            value *= reach_mass[block];
            if ((lv >> q) & 1) opp[c++] = block;
        }
        prob = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float invp = invested[(u64)nd * np + p];
    for (int h = tx; h < NC; h += bdim) {
        float v = 0.f;
        if (prob > 0.f) {
            float share = pf_three_way_share(h, ew, w, reach + (u64)opp[0] * NC, reach_mass[opp[0]],
                reach + (u64)opp[1] * NC, reach_mass[opp[1]]);
            v = prob * (pots[nd] * share - invp);
        }
        val[(u64)val_slot[nd] * NC + h] = v;
    }
}

// Metal only: the device-to-device copy CUDA does with cuMemcpyDtoD (root
// values into the evaluation roots), as a kernel in the same command buffer.
kernel void pf_copy(
    device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant u32& n [[buffer(2)]], TG1)
{
    for (u32 i = bx * bdim + tx; i < n; i += gdim * bdim) dst[i] = src[i];
}
