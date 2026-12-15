// Level-synchronous vector CFR kernels for the heads-up solver, ported one
// for one from gpu/kernels.cu (same arguments in the same order, buffer
// index = CUDA argument index). Keep the two files in step: every deviation
// from the CPU math is a bug by definition. One deliberate difference:
// up_show takes the card-removal sums from per-card running sums (a binary
// search per hand) instead of walking both card lists per hand, so its
// above-the-hand correction is a difference of sums, equal to CUDA's up to
// float rounding.
//
// Conventions:
//  - reach0/reach1: densely packed reach vectors; rsrc[p][n] is the physical
//    slot of node n's nearest writing ancestor (see plan.rs).
//  - cfv: counterfactual values for the current traverser p, packed by
//    cfv_slot[n]; only visited nodes have physical storage.
//  - Regret matching mirrors the CPU: sigma = max(r,0)/sum, uniform if sum<=1e-12.
//  - One threadgroup per work item (a CUDA block); `tpg` threads stride the hands.

#include <metal_stdlib>
using namespace metal;

typedef uint u32;
typedef ulong u64;

#define SENTINEL 0xFFFFFFFFu

#define TG uint tg [[threadgroup_position_in_grid]], \
           uint tid [[thread_position_in_threadgroup]], \
           uint tpg [[threads_per_threadgroup]], \
           uint ntg [[threadgroups_per_grid]]

// Initialize the root node's reach with the range weights.
kernel void copy_root(
    device const float* w0 [[buffer(0)]], device const float* w1 [[buffer(1)]],
    device float* reach0 [[buffer(2)]], device float* reach1 [[buffer(3)]],
    constant int& nh0 [[buffer(4)]], constant int& nh1 [[buffer(5)]],
    TG)
{
    int i = tg * tpg + tid;
    int stride = ntg * tpg;
    for (int k = i; k < nh0; k += stride) reach0[k] = w0[k];
    for (int k = i; k < nh1; k += stride) reach1[k] = w1[k];
}

// Down sweep, action nodes at one level: write each child's actor-side reach
// (parent reach x current sigma). The non-actor side is not copied; children
// read it via reach_src.
template<int NA>
inline void down_action_impl(
    device const u32* nodes, int start, int count,
    device const int* node_player,
    device const int* node_na,
    device const u64* node_data_off,
    device const u32* node_children_start,
    device const u32* children,
    device const u32* rsrc0, device const u32* rsrc1,
    device const float* regrets0, device const float* regrets1,
    device const long* lock_off,
    device const float* lock_sigma,
    device float* reach0, device float* reach1,
    int nh0, int nh1, uint b, uint tid, uint tpg)
{
    u32 n = nodes[start + b];
    int actor = node_player[n];
    const int na = NA == 0 ? node_na[n] : NA;
    u64 doff = node_data_off[n];
    u32 cs = node_children_start[n];
    device const float* regs = actor == 0 ? regrets0 : regrets1;
    device float* reach_a = actor == 0 ? reach0 : reach1;
    int nh_a = actor == 0 ? nh0 : nh1;
    u32 src = actor == 0 ? rsrc0[n] : rsrc1[n];
    device const float* parent_reach = reach_a + (u64)src * nh_a;

    long loff = lock_off[n];
    if (loff >= 0) {
        // locked node: play the fixed sigma
        device const float* sig = lock_sigma + loff;
        for (int i = tid; i < nh_a; i += tpg) {
            float pr = parent_reach[i];
            for (int a = 0; a < na; a++) {
                u32 child = children[cs + a];
                reach_a[(u64)(actor == 0 ? rsrc0[child] : rsrc1[child]) * nh_a + i] = pr * sig[a * nh_a + i];
            }
        }
        return;
    }

    float rc[8];
    bool small = na <= 8;
    for (int i = tid; i < nh_a; i += tpg) {
        float sum = 0.f;
        for (int a = 0; a < na; a++) {
            float r = regs[doff + (u64)a * nh_a + i];
            if (small) rc[a] = r;
            sum += r > 0.f ? r : 0.f;
        }
        float pr = parent_reach[i];
        float uni = pr / (float)na;
        for (int a = 0; a < na; a++) {
            u32 child = children[cs + a];
            float r = small ? rc[a] : regs[doff + (u64)a * nh_a + i];
            float v;
            if (sum > 1e-12f) {
                v = pr * ((r > 0.f ? r : 0.f) / sum);
            } else {
                v = uni;
            }
            reach_a[(u64)(actor == 0 ? rsrc0[child] : rsrc1[child]) * nh_a + i] = v;
        }
    }
}

kernel void down_action(
    device const u32* nodes [[buffer(0)]], constant int& start [[buffer(1)]], constant int& count [[buffer(2)]],
    device const int* node_player [[buffer(3)]],
    device const int* node_na [[buffer(4)]],
    device const u64* node_data_off [[buffer(5)]],
    device const u32* node_children_start [[buffer(6)]],
    device const u32* children [[buffer(7)]],
    device const u32* rsrc0 [[buffer(8)]], device const u32* rsrc1 [[buffer(9)]],
    device const float* regrets0 [[buffer(10)]], device const float* regrets1 [[buffer(11)]],
    device const long* lock_off [[buffer(12)]],
    device const float* lock_sigma [[buffer(13)]],
    device float* reach0 [[buffer(14)]], device float* reach1 [[buffer(15)]],
    constant int& nh0 [[buffer(16)]], constant int& nh1 [[buffer(17)]],
    TG)
{
    if (tg >= (u32)count) return;
    const int na = node_na[nodes[start + tg]];
    if (na == 2) down_action_impl<2>(nodes, start, count, node_player, node_na, node_data_off, node_children_start, children, rsrc0, rsrc1, regrets0, regrets1, lock_off, lock_sigma, reach0, reach1, nh0, nh1, tg, tid, tpg);
    else if (na == 3) down_action_impl<3>(nodes, start, count, node_player, node_na, node_data_off, node_children_start, children, rsrc0, rsrc1, regrets0, regrets1, lock_off, lock_sigma, reach0, reach1, nh0, nh1, tg, tid, tpg);
    else if (na == 4) down_action_impl<4>(nodes, start, count, node_player, node_na, node_data_off, node_children_start, children, rsrc0, rsrc1, regrets0, regrets1, lock_off, lock_sigma, reach0, reach1, nh0, nh1, tg, tid, tpg);
    else down_action_impl<0>(nodes, start, count, node_player, node_na, node_data_off, node_children_start, children, rsrc0, rsrc1, regrets0, regrets1, lock_off, lock_sigma, reach0, reach1, nh0, nh1, tg, tid, tpg);
}

// Down sweep, chance edges at one level: child reach = parent reach with
// hands containing the dealt card zeroed (both players).
kernel void down_chance(
    device const u32* parents [[buffer(0)]], device const u32* childs [[buffer(1)]],
    device const u32* cards [[buffer(2)]], constant int& start [[buffer(3)]], constant int& count [[buffer(4)]],
    device const u32* rsrc0 [[buffer(5)]], device const u32* rsrc1 [[buffer(6)]],
    device const u64* mask0 [[buffer(7)]], device const u64* mask1 [[buffer(8)]],
    device float* reach0 [[buffer(9)]], device float* reach1 [[buffer(10)]],
    constant int& nh0 [[buffer(11)]], constant int& nh1 [[buffer(12)]],
    TG)
{
    int e = tg;
    if (e >= count) return;
    u32 pn = parents[start + e], cn = childs[start + e];
    u64 cm = 1ul << cards[start + e];
    device const float* pr0 = reach0 + (u64)rsrc0[pn] * nh0;
    device const float* pr1 = reach1 + (u64)rsrc1[pn] * nh1;
    for (int i = tid; i < nh0; i += tpg)
        reach0[(u64)rsrc0[cn] * nh0 + i] = (mask0[i] & cm) ? 0.f : pr0[i];
    for (int j = tid; j < nh1; j += tpg)
        reach1[(u64)rsrc1[cn] * nh1 + j] = (mask1[j] & cm) ? 0.f : pr1[j];
}

// Up sweep, fold terminals: cfv[i] = amount * (compatible opponent reach).
kernel void up_fold(
    device const u32* nodes [[buffer(0)]], constant int& start [[buffer(1)]], constant int& count [[buffer(2)]],
    constant int& p [[buffer(3)]],
    device const int* node_player [[buffer(4)]],
    device const float* node_twin [[buffer(5)]], device const float* node_tlose [[buffer(6)]],
    device const u32* rsrc0 [[buffer(7)]], device const u32* rsrc1 [[buffer(8)]],
    device const float* reach0 [[buffer(9)]], device const float* reach1 [[buffer(10)]],
    device const u32* pc1 [[buffer(11)]], device const u32* pc2 [[buffer(12)]],
    device const u32* card_off [[buffer(13)]], device const u32* card_idx [[buffer(14)]],
    device const u32* same_p [[buffer(15)]],
    device const u32* cfv_slot [[buffer(16)]], device float* cfv [[buffer(17)]],
    constant int& nh_p [[buffer(18)]], constant int& nh_o [[buffer(19)]], constant int& nh_max [[buffer(20)]],
    threadgroup float* local_reach [[threadgroup(0)]],
    TG)
{
    threadgroup float s[52];
    threadgroup float total_parts[256];
    int b = tg;
    if (b >= count) return;
    u32 n = nodes[start + b];
    device const float* global_reach = (p == 0 ? reach1 : reach0)
        + (u64)(p == 0 ? rsrc1[n] : rsrc0[n]) * nh_o;
    for (int j = tid; j < nh_o; j += tpg)
        local_reach[j] = global_reach[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float* ro = local_reach;
    // Card lists preserve opponent hand order; all sums use the existing f32 precision.
    // Each card has one writer, so no atomic order noise or contention.
    for (int card = tid; card < 52; card += tpg) {
        float sum = 0.0;
        for (u32 k = card_off[card]; k < card_off[card + 1]; k++)
            sum += (float)ro[card_idx[k]];
        s[card] = sum;
    }
    float partial = 0.0;
    for (int j = tid; j < nh_o; j += tpg)
        partial += (float)ro[j];
    total_parts[tid] = partial;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = tpg >> 1; step > 0; step >>= 1) {
        if (tid < (u32)step)
            total_parts[tid] += total_parts[tid + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float T = total_parts[0];
    float amount = node_player[n] == p ? node_tlose[n] : node_twin[n];
    for (int i = tid; i < nh_p; i += tpg) {
        u32 sc = same_p[i];
        float same_r = sc != SENTINEL ? ro[sc] : 0.f;
        float valid = (float)(T - s[pc1[i]] - s[pc2[i]]) + same_r;
        cfv[(u64)cfv_slot[n] * nh_max + i] = amount * valid;
    }
}

// Up sweep, showdown terminals: sorted-order sweep with card-removal
// corrections, one threadgroup per terminal. Strength boundaries are
// precomputed per river; threadgroup memory holds reach values and an
// inclusive reach prefix.
kernel void up_show(
    device const u32* nodes [[buffer(0)]], constant int& start [[buffer(1)]], constant int& count [[buffer(2)]],
    device const float* node_twin [[buffer(3)]], device const float* node_tlose [[buffer(4)]],
    device const float* node_ttie [[buffer(5)]],
    device const int* node_river_slot [[buffer(6)]],
    device const u32* rsrc_o [[buffer(7)]],
    device const float* reach_o_buf [[buffer(8)]],
    device const u32* p_off [[buffer(9)]], device const u32* p_cnt [[buffer(10)]],
    device const u32* p_idx [[buffer(11)]],
    device const u32* p_lower [[buffer(12)]], device const u32* p_upper [[buffer(13)]],
    device const u32* o_off [[buffer(14)]], device const u32* o_cnt [[buffer(15)]],
    device const u32* o_idx [[buffer(16)]],
    device const u32* o_card_off [[buffer(17)]], device const u32* o_card_pos [[buffer(18)]],
    device const u32* same_p [[buffer(19)]],
    device const u32* pc1 [[buffer(20)]], device const u32* pc2 [[buffer(21)]],
    device const u32* cfv_slot [[buffer(22)]], device float* cfv [[buffer(23)]],
    constant int& nh_p [[buffer(24)]], constant int& nh_o [[buffer(25)]], constant int& nh_max [[buffer(26)]],
    threadgroup char* shraw [[threadgroup(0)]],
    TG)
{
    threadgroup float chunk_sum[257];
    int b = tg;
    if (b >= count) return;
    u32 n = nodes[start + b];
    int slot = node_river_slot[n];
    int m_o = o_cnt[slot];
    u32 ob = o_off[slot];
    threadgroup float* ro_sh = (threadgroup float*)shraw; // nh_o entries, original hand order
    threadgroup float* reach_sh = (threadgroup float*)(shraw + sizeof(float) * nh_o);
    threadgroup float* prefix = (threadgroup float*)(shraw + sizeof(float) * (nh_o + m_o));
    // Metal: per-card running sums of the opponent reach in card-list
    // order replace CUDA's per-hand walk over both card lists; each hand
    // then binary-searches its strength bounds in the (ascending) list.
    threadgroup float* card_prefix = prefix + m_o; // 2*m_o
    device const u32* card_pos = o_card_pos + o_card_off[(u64)slot * 53];
    device const u32* card_off = o_card_off + (u64)slot * 53;
    u32 card_base = card_off[0];
    device const float* ro_g = reach_o_buf + (u64)rsrc_o[n] * nh_o;

    for (int j = tid; j < nh_o; j += tpg) ro_sh[j] = ro_g[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const float* ro = ro_sh;
    for (int k = tid; k < m_o; k += tpg) {
        reach_sh[k] = ro[o_idx[ob + k]];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int card = tid; card < 52; card += tpg) {
        float acc = 0.f;
        for (u32 t = card_off[card] - card_base; t < card_off[card + 1] - card_base; t++) {
            acc += reach_sh[card_pos[t]];
            card_prefix[t] = acc;
        }
    }
    // zero my full cfv span (hands missing from this river's sorted list stay 0)
    for (int i = tid; i < nh_p; i += tpg)
        cfv[(u64)cfv_slot[n] * nh_max + i] = 0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Blocked inclusive scan: per-thread chunk scan, thread-0 scans chunk
    // totals, then chunk offsets are added back.
    {
        int chunk = (m_o + (int)tpg - 1) / (int)tpg;
        int lo_k = tid * chunk;
        int hi_k = min(lo_k + chunk, m_o);
        float acc = 0.f;
        for (int k = lo_k; k < hi_k; k++) {
            acc += reach_sh[k];
            prefix[k] = acc;
        }
        chunk_sum[tid + 1] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            chunk_sum[0] = 0.f;
            for (int t = 1; t <= (int)tpg; t++) chunk_sum[t] += chunk_sum[t - 1];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float base = chunk_sum[tid];
        for (int k = lo_k; k < hi_k; k++) prefix[k] += base;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = m_o > 0 ? prefix[m_o - 1] : 0.f;
    float win = node_twin[n], lose = node_tlose[n], tie = node_ttie[n];

    int m_p = p_cnt[slot];
    u32 pb = p_off[slot];
    for (int k = tid; k < m_p; k += tpg) {
        u32 i = p_idx[pb + k];
        u32 lb = p_lower[pb + k], ub = p_upper[pb + k];
        float lower = lb > 0 ? prefix[lb - 1] : 0.f;
        float higher = total - (ub > 0 ? prefix[ub - 1] : 0.f);
        float tot_c = 0.f, lower_c = 0.f, higher_c = 0.f;
        u32 cc[2] = { pc1[i], pc2[i] };
        for (int x = 0; x < 2; x++) {
            u32 c0 = card_off[cc[x]] - card_base;
            u32 c1 = card_off[cc[x] + 1] - card_base;
            if (c0 == c1) continue;
            // first entries at or above lb / ub (positions ascend in a card list)
            u32 a = c0, z = c1;
            while (a < z) { u32 m = (a + z) >> 1; if (card_pos[m] < lb) a = m + 1; else z = m; }
            u32 t_lb = a;
            z = c1;
            while (a < z) { u32 m = (a + z) >> 1; if (card_pos[m] < ub) a = m + 1; else z = m; }
            u32 t_ub = a;
            float all = card_prefix[c1 - 1];
            float below_ub = t_ub > c0 ? card_prefix[t_ub - 1] : 0.f;
            tot_c += all;
            lower_c += t_lb > c0 ? card_prefix[t_lb - 1] : 0.f;
            higher_c += all - below_ub;
        }
        u32 sc = same_p[i];
        float same_r = sc != SENTINEL ? ro[sc] : 0.f;
        float valid = total - tot_c + same_r;
        lower -= lower_c;
        higher -= higher_c;
        float tied = valid - lower - higher;
        cfv[(u64)cfv_slot[n] * nh_max + i] = win * lower + lose * higher + tie * tied;
    }
}

// Up sweep, chance nodes: cfv = (1/divisor) * sum over valid cards of the
// orbit-representative child's cfv, gathered through the suit-permutation
// hand table (identity for the representative itself), skipping hands that
// contain the dealt card. Mirrors the CPU chance_node merge exactly.
kernel void up_chance(
    device const u32* nodes [[buffer(0)]], constant int& start [[buffer(1)]], constant int& count [[buffer(2)]],
    device const u32* cc_start [[buffer(3)]], device const u32* cc_count [[buffer(4)]],
    device const u32* cc_card [[buffer(5)]], device const u32* cc_child [[buffer(6)]],
    device const u32* cc_perm [[buffer(7)]],
    device const float* node_cdiv [[buffer(8)]],
    device const u64* mask_p [[buffer(9)]],
    device const u32* hand_perm_p [[buffer(10)]], // perm k at [k*nh_p, (k+1)*nh_p)
    device const u32* cfv_slot [[buffer(11)]], device float* cfv [[buffer(12)]],
    constant int& nh_p [[buffer(13)]], constant int& nh_max [[buffer(14)]],
    TG)
{
    int b = tg;
    if (b >= count) return;
    u32 n = nodes[start + b];
    u32 t0 = cc_start[n];
    u32 t1 = t0 + cc_count[n];
    float inv = node_cdiv[n];
    for (int i = tid; i < nh_p; i += tpg) {
        u64 hm = mask_p[i];
        float acc = 0.f;
        for (u32 t = t0; t < t1; t++) {
            u64 cm = 1ul << cc_card[t];
            if (hm & cm) continue;
            u32 k = cc_perm[t];
            int idx = k == 0 ? i : (int)hand_perm_p[(u64)k * nh_p + i];
            acc += cfv[(u64)cfv_slot[cc_child[t]] * nh_max + idx];
        }
        cfv[(u64)cfv_slot[n] * nh_max + i] = acc * inv;
    }
}

// Up sweep, action nodes: traverser nodes combine children with the current
// sigma and apply the DCFR/CFR+ update; opponent nodes sum children.
template<int NA>
inline void up_action_impl(
    device const u32* nodes, int start, int count, int p,
    device const int* node_player, device const int* node_na,
    device const u64* node_data_off,
    device const u32* node_children_start,
    device const u32* children,
    device float* regrets_p, device float* strat_p,
    device const u32* rsrc_p,
    device const float* reach_p_buf,
    device const long* lock_off,
    device const float* lock_sigma,
    device const u32* cfv_slot, device float* cfv,
    constant float* disc, // [pos, neg, strat], bound per iteration
    int nh_p, int nh_max, uint b, uint tid, uint tpg)
{
    float pos = disc[0], neg = disc[1], ds = disc[2];
    u32 n = nodes[start + b];
    const int na = NA == 0 ? node_na[n] : NA;
    u32 cs = node_children_start[n];
    if (node_player[n] == p) {
        long loff = lock_off[n];
        if (loff >= 0) {
            // locked: fixed sigma, no regret/strategy update
            device const float* sig = lock_sigma + loff;
            for (int i = tid; i < nh_p; i += tpg) {
                float out = 0.f;
                for (int a = 0; a < na; a++)
                    out += sig[a * nh_p + i] * cfv[(u64)cfv_slot[children[cs + a]] * nh_max + i];
                cfv[(u64)cfv_slot[n] * nh_max + i] = out;
            }
            return;
        }
        u64 doff = node_data_off[n];
        device const float* rp = reach_p_buf + (u64)rsrc_p[n] * nh_p;
        // register-cache regrets and child values for the common small-na case
        float rc[8], vc[8];
        bool small = na <= 8;
        for (int i = tid; i < nh_p; i += tpg) {
            float sum = 0.f;
            for (int a = 0; a < na; a++) {
                float r = regrets_p[doff + (u64)a * nh_p + i];
                if (small) rc[a] = r;
                sum += r > 0.f ? r : 0.f;
            }
            float uni = 1.f / (float)na;
            float reach = rp[i];
            float out = 0.f;
            for (int a = 0; a < na; a++) {
                float r = small ? rc[a] : regrets_p[doff + (u64)a * nh_p + i];
                float sig = sum > 1e-12f ? (r > 0.f ? r : 0.f) / sum : uni;
                float v = cfv[(u64)cfv_slot[children[cs + a]] * nh_max + i];
                if (small) vc[a] = v;
                out += sig * v;
                // Independent of the completed node value: use this action's
                // original sigma while it is already available.
                u64 idx = doff + (u64)a * nh_p + i;
                strat_p[idx] = strat_p[idx] * ds + reach * sig;
            }
            for (int a = 0; a < na; a++) {
                u64 idx = doff + (u64)a * nh_p + i;
                float val = small ? vc[a] : cfv[(u64)cfv_slot[children[cs + a]] * nh_max + i];
                float r = small ? rc[a] : regrets_p[idx];
                float d = r > 0.f ? pos : neg;
                regrets_p[idx] = r * d + (val - out);
            }
            cfv[(u64)cfv_slot[n] * nh_max + i] = out;
        }
    } else {
        for (int i = tid; i < nh_p; i += tpg) {
            float acc = 0.f;
            for (int a = 0; a < na; a++)
                acc += cfv[(u64)cfv_slot[children[cs + a]] * nh_max + i];
            cfv[(u64)cfv_slot[n] * nh_max + i] = acc;
        }
    }
}

kernel void up_action(
    device const u32* nodes [[buffer(0)]], constant int& start [[buffer(1)]], constant int& count [[buffer(2)]],
    constant int& p [[buffer(3)]],
    device const int* node_player [[buffer(4)]], device const int* node_na [[buffer(5)]],
    device const u64* node_data_off [[buffer(6)]],
    device const u32* node_children_start [[buffer(7)]],
    device const u32* children [[buffer(8)]],
    device float* regrets_p [[buffer(9)]], device float* strat_p [[buffer(10)]],
    device const u32* rsrc_p [[buffer(11)]],
    device const float* reach_p_buf [[buffer(12)]],
    device const long* lock_off [[buffer(13)]],
    device const float* lock_sigma [[buffer(14)]],
    device const u32* cfv_slot [[buffer(15)]], device float* cfv [[buffer(16)]],
    constant float* disc [[buffer(17)]],
    constant int& nh_p [[buffer(18)]], constant int& nh_max [[buffer(19)]],
    TG)
{
    if (tg >= (u32)count) return;
    const int na = node_na[nodes[start + tg]];
    // Compile-time common action counts keep working arrays in registers.
    // The generic implementation retains arbitrary action-menu support.
    if (na == 2) up_action_impl<2>(nodes, start, count, p, node_player, node_na, node_data_off, node_children_start, children, regrets_p, strat_p, rsrc_p, reach_p_buf, lock_off, lock_sigma, cfv_slot, cfv, disc, nh_p, nh_max, tg, tid, tpg);
    else if (na == 3) up_action_impl<3>(nodes, start, count, p, node_player, node_na, node_data_off, node_children_start, children, regrets_p, strat_p, rsrc_p, reach_p_buf, lock_off, lock_sigma, cfv_slot, cfv, disc, nh_p, nh_max, tg, tid, tpg);
    else if (na == 4) up_action_impl<4>(nodes, start, count, p, node_player, node_na, node_data_off, node_children_start, children, regrets_p, strat_p, rsrc_p, reach_p_buf, lock_off, lock_sigma, cfv_slot, cfv, disc, nh_p, nh_max, tg, tid, tpg);
    else up_action_impl<0>(nodes, start, count, p, node_player, node_na, node_data_off, node_children_start, children, regrets_p, strat_p, rsrc_p, reach_p_buf, lock_off, lock_sigma, cfv_slot, cfv, disc, nh_p, nh_max, tg, tid, tpg);
}

// Copy the first n floats (used to extract the root cfv span).
kernel void copy_span(
    device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
    constant int& n [[buffer(2)]],
    TG)
{
    int i = tg * tpg + tid;
    int stride = ntg * tpg;
    for (int k = i; k < n; k += stride) dst[k] = src[k];
}

// Evaluation up sweep for action nodes (no updates). mode 0: traverser plays
// a best response (max over children; locked nodes are constraints). mode 1:
// traverser plays the average strategy (normalized cumulative strategy).
// Opponent nodes sum children (their average sigma was folded into reach on
// the way down).
kernel void up_action_eval(
    device const u32* nodes [[buffer(0)]], constant int& start [[buffer(1)]], constant int& count [[buffer(2)]],
    constant int& p [[buffer(3)]], constant int& mode_in [[buffer(4)]],
    device const int* node_player [[buffer(5)]], device const int* node_na [[buffer(6)]],
    device const u64* node_data_off [[buffer(7)]],
    device const u32* node_children_start [[buffer(8)]],
    device const u32* children [[buffer(9)]],
    device const float* strat_p [[buffer(10)]],
    device const long* lock_off [[buffer(11)]],
    device const float* lock_sigma [[buffer(12)]],
    device const u32* cfv_slot [[buffer(13)]], device float* cfv [[buffer(14)]],
    constant int& nh_p [[buffer(15)]], constant int& nh_max [[buffer(16)]],
    TG)
{
    int b = tg;
    if (b >= count) return;
    int mode = mode_in;
    u32 n = nodes[start + b];
    int na = node_na[n];
    u32 cs = node_children_start[n];
    if (node_player[n] != p) {
        for (int i = tid; i < nh_p; i += tpg) {
            float acc = 0.f;
            for (int a = 0; a < na; a++)
                acc += cfv[(u64)cfv_slot[children[cs + a]] * nh_max + i];
            cfv[(u64)cfv_slot[n] * nh_max + i] = acc;
        }
        return;
    }
    long loff = lock_off[n];
    // A running least-exploitable fit (loff == -2) is the lock it will
    // become: its average strategy, fixed for the best responder too.
    if (loff == -2) mode = 1;
    if (loff >= 0) {
        // locked: fixed sigma in both modes (the best responder cannot
        // deviate at locked nodes)
        device const float* sig = lock_sigma + loff;
        for (int i = tid; i < nh_p; i += tpg) {
            float out = 0.f;
            for (int a = 0; a < na; a++)
                out += sig[a * nh_p + i] * cfv[(u64)cfv_slot[children[cs + a]] * nh_max + i];
            cfv[(u64)cfv_slot[n] * nh_max + i] = out;
        }
        return;
    }
    if (mode == 0) {
        for (int i = tid; i < nh_p; i += tpg) {
            float best = cfv[(u64)cfv_slot[children[cs]] * nh_max + i];
            for (int a = 1; a < na; a++) {
                float v = cfv[(u64)cfv_slot[children[cs + a]] * nh_max + i];
                if (v > best) best = v;
            }
            cfv[(u64)cfv_slot[n] * nh_max + i] = best;
        }
    } else {
        u64 doff = node_data_off[n];
        for (int i = tid; i < nh_p; i += tpg) {
            float sum = 0.f;
            for (int a = 0; a < na; a++) {
                float s = strat_p[doff + (u64)a * nh_p + i];
                sum += s > 0.f ? s : 0.f;
            }
            float uni = 1.f / (float)na;
            float out = 0.f;
            for (int a = 0; a < na; a++) {
                float s = strat_p[doff + (u64)a * nh_p + i];
                float sig = sum > 1e-12f ? (s > 0.f ? s : 0.f) / sum : uni;
                out += sig * cfv[(u64)cfv_slot[children[cs + a]] * nh_max + i];
            }
            cfv[(u64)cfv_slot[n] * nh_max + i] = out;
        }
    }
}

// ---------------------------------------------------------------------------
// Least-exploitable fits (see fit.rs). Each fit owns FIT_STRIDE floats:
//   [0,8) target | [8,16) bounty | [16,24) push | [24,32) frequency sums |
//   32 reach sum | [33,41) last frequency | 41 pot | 42 steps | 43 opponent range mass
// Bounty and push are per unit of the opponent's whole range at the node
// (FitConstraint::mass); the value added to every hand's action-a
// counterfactual value is (bounty[a] + push[a]) * mass. Mirrors
// FitConstraint on the CPU.
// ---------------------------------------------------------------------------
#define FIT_STRIDE 48
#define FIT_NA 8
#define FIT_STEP_POT 0.05f
#define FIT_PUSH_POT 1.0f
#define FIT_BOUNTY_CAP_POT 4.0f

// One threadgroup (128 threads) per fit owned by traverser p at this level,
// launched right before up_action there: records the current-iterate
// frequency and biases the child values up_action is about to combine.
kernel void fit_apply(
    device const u32* fit_order [[buffer(0)]], constant int& start [[buffer(1)]], constant int& count [[buffer(2)]],
    device const u32* fit_node [[buffer(3)]], device float* fit [[buffer(4)]],
    device const int* node_na [[buffer(5)]],
    device const u64* node_data_off [[buffer(6)]],
    device const u32* node_children_start [[buffer(7)]],
    device const u32* children [[buffer(8)]],
    device const float* regrets_p [[buffer(9)]],
    device const u32* rsrc_p [[buffer(10)]], device const float* reach_p_buf [[buffer(11)]],
    device const u32* cfv_slot [[buffer(12)]], device float* cfv [[buffer(13)]],
    constant int& nh_p [[buffer(14)]], constant int& nh_max [[buffer(15)]],
    TG)
{
    threadgroup float red[FIT_NA + 1][128];
    threadgroup float bias[FIT_NA];
    int b = tg;
    if (b >= count) return;
    u32 k = fit_order[start + b];
    u32 n = fit_node[k];
    device float* F = fit + (u64)k * FIT_STRIDE;
    int na = node_na[n];
    if (na > FIT_NA) return;
    u64 doff = node_data_off[n];
    u32 cs = node_children_start[n];
    device const float* rp = reach_p_buf + (u64)rsrc_p[n] * nh_p;
    int t = tid;

    float acc[FIT_NA];
    for (int a = 0; a < FIT_NA; a++) acc[a] = 0.f;
    float rsum = 0.f;
    for (int i = t; i < nh_p; i += tpg) {
        float sum = 0.f;
        for (int a = 0; a < na; a++) {
            float r = regrets_p[doff + (u64)a * nh_p + i];
            sum += r > 0.f ? r : 0.f;
        }
        float r_i = rp[i];
        rsum += r_i;
        for (int a = 0; a < na; a++) {
            float r = regrets_p[doff + (u64)a * nh_p + i];
            float sig = sum > 1e-12f ? (r > 0.f ? r : 0.f) / sum : 1.f / (float)na;
            acc[a] += r_i * sig;
        }
    }
    for (int a = 0; a < FIT_NA; a++) red[a][t] = acc[a];
    red[FIT_NA][t] = rsum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int step = tpg >> 1; step > 0; step >>= 1) {
        if (t < step)
            for (int q = 0; q < FIT_NA + 1; q++) red[q][t] += red[q][t + step];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (t == 0) {
        for (int a = 0; a < na; a++) F[24 + a] += red[a][0];
        F[32] += red[FIT_NA][0];
    }
    threadgroup_barrier(mem_flags::mem_device);
    // bounty in chips per unit of the opponent's whole range at the node
    if (t < na) bias[t] = (F[8 + t] + F[16 + t]) * F[43];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int a = 0; a < na; a++) {
        float add = bias[a];
        if (add == 0.f) continue;
        device float* v = cfv + (u64)cfv_slot[children[cs + a]] * nh_max;
        for (int i = t; i < nh_p; i += tpg) v[i] += add;
    }
}

// After both sweeps of an iteration: one damped dual-ascent step per fit
// (FitConstraint::step_from), then clear the frequency sums.
kernel void fit_dual(
    device float* fit [[buffer(0)]], device const u32* fit_node [[buffer(1)]],
    device const int* node_na [[buffer(2)]], constant int& count [[buffer(3)]],
    TG)
{
    int k = tg * tpg + tid;
    if (k >= count) return;
    device float* F = fit + (u64)k * FIT_STRIDE;
    int na = node_na[fit_node[k]];
    if (na > FIT_NA) return;
    float reach = F[32];
    if (reach > 1e-12f) {
        float pot = F[41];
        float cb = 0.f, cp = 0.f;
        for (int a = 0; a < na; a++) {
            float f = F[24 + a] / reach;
            float err = F[a] - f;
            F[33 + a] = f;
            F[8 + a] += FIT_STEP_POT * pot * err;
            F[16 + a] = FIT_PUSH_POT * pot * err;
            cb += F[8 + a] * F[a];
            cp += F[16 + a] * F[a];
        }
        float cap = FIT_BOUNTY_CAP_POT * fmax(pot, 1e-9f);
        for (int a = 0; a < na; a++) {
            F[8 + a] = fmin(fmax(F[8 + a] - cb, -cap), cap);
            F[16 + a] -= cp;
        }
        F[42] += 1.f;
    }
    for (int a = 0; a < FIT_NA; a++) F[24 + a] = 0.f;
    F[32] = 0.f;
}

// ---------------------------------------------------------------------------
// "Trust the read" (rnr.rs). The read villain's reach is a second down sweep
// into its own buffer (same slot layout as the villain's reach); before the
// hero's up sweep the villain's (free) reach becomes the reach the hero faces:
//   free = trust * read + (1 - trust) * free.
// Terminal values are linear in the opponent reach, so this is exact.
// ---------------------------------------------------------------------------
kernel void rnr_mix(
    device float* free_reach [[buffer(0)]], device const float* read [[buffer(1)]],
    constant float& trust [[buffer(2)]], constant long& n [[buffer(3)]],
    TG)
{
    float rest = 1.f - trust;
    long i = (long)tg * tpg + tid;
    long stride = (long)ntg * tpg;
    for (long k = i; k < n; k += stride)
        free_reach[k] = trust * read[k] + rest * free_reach[k];
}

// A new trust level restarts the average strategy (Solver::restart_averages)
// except at locked nodes (lock_off >= 0): nothing learns there, and they keep
// the pre-lock average a re-applied profile rakes from.
kernel void restart_strat(
    device const u32* nodes [[buffer(0)]], constant int& count [[buffer(1)]], constant int& p [[buffer(2)]],
    device const int* node_player [[buffer(3)]],
    device const int* node_na [[buffer(4)]],
    device const u64* node_data_off [[buffer(5)]],
    device const long* lock_off [[buffer(6)]],
    device float* strat [[buffer(7)]], constant int& nh [[buffer(8)]],
    TG)
{
    for (int k = tg; k < count; k += ntg) {
        const u32 n = nodes[k];
        if (node_player[n] != p || lock_off[n] >= 0) continue;
        const u64 off = node_data_off[n];
        if (off == ~0ul) continue;
        const long len = (long)node_na[n] * nh;
        for (long i = tid; i < len; i += tpg) strat[off + i] = 0.f;
    }
}
