// Level-synchronous three-player CFR kernels, ported one for one from
// multiway/kernels.cu. Keep the two files in step: every deviation from the
// CPU math is a bug by definition.
//
// Arguments: a kernel takes CUDA's argument list, in CUDA's order, as one
// struct at buffer 0 (pointers are GPU addresses; the host marks every
// buffer resident). The three-player kernels take up to 41 arguments and
// Metal binds at most 31 buffers, so the CUDA list cannot be bound index by
// index. Each kernel copies the struct into locals named like CUDA's
// parameters and then runs CUDA's body.
//
// Metal differences, none in the arithmetic:
//  - mw_up_fold: CUDA adds the per-card sums Sq / Sr with shared-memory
//    float atomics (threadgroup atomic_float does not exist in MSL). Here
//    each card has one writer that sums its row of Pq / Pr after the pair
//    tables are built: the same terms, in card order instead of atomic order.
//  - mw_up_show / mw_icm_order: Apple GPUs give a threadgroup 32 KB, less
//    than the lean layout needs on wide ranges. A third layout ("spill")
//    keeps Pq / Pr in threadgroup memory and the prefix arrays in a device
//    scratch region per threadgroup; a grid of at most a few hundred
//    threadgroups strides over the terminals. Same numbers, slower reads.
//
// Conventions (from kernels.cu):
//  - reachK (K = 0, 1, 2): one f32 vector of nhK entries per reach slot;
//    rsK[n] is the slot holding player K's reach at node n.
//  - cfv: counterfactual values of the current traverser p, nh_max floats
//    per slot; cs[n] is node n's slot (levels alternate between two halves,
//    so a level's values live until its parent level has read them).
//  - Arenas are f32, action-major per node: regrets[off + a * nh + i].
//  - Terminal values follow multiway/eval.rs exactly: cfv(h) is a sum of
//    C[X][Y] * M(X, Y)(h) over the cumulative sets L / Q / A of the two
//    opponents, with M computed by inclusion-exclusion over shared cards.

#include <metal_stdlib>
using namespace metal;

typedef uint u32;
typedef ulong u64;
typedef short i16;
typedef ushort u16;
#define SENT 0xffffffffu

#define TG uint tg [[threadgroup_position_in_grid]], \
           uint tid [[thread_position_in_threadgroup]], \
           uint tpg [[threads_per_threadgroup]], \
           uint ntg [[threadgroups_per_grid]]

// CUDA's __syncthreads. Kernels whose shared arrays may live in device
// scratch (the spill layout) also order device memory.
#define SYNC threadgroup_barrier(mem_flags::mem_threadgroup)
#define SYNC_ALL threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device)

inline device float* pick(device float* x0, device float* x1, device float* x2, int k) {
    return k == 0 ? x0 : (k == 1 ? x1 : x2);
}
inline device const float* pickc(device const float* x0, device const float* x1, device const float* x2, int k) {
    return k == 0 ? x0 : (k == 1 ? x1 : x2);
}
inline device const u32* picku(device const u32* x0, device const u32* x1, device const u32* x2, int k) {
    return k == 0 ? x0 : (k == 1 ? x1 : x2);
}

// Root reach = range weights.
struct CopyRootArgs {
    device const float* w0; device const float* w1; device const float* w2;
    device float* r0; device float* r1; device float* r2; int nh0; int nh1; int nh2;
};
kernel void mw_copy_root(constant CopyRootArgs& A [[buffer(0)]], TG)
{
    device const float* w0 = A.w0; device const float* w1 = A.w1; device const float* w2 = A.w2;
    device float* r0 = A.r0; device float* r1 = A.r1; device float* r2 = A.r2;
    int nh0 = A.nh0, nh1 = A.nh1, nh2 = A.nh2;
    for (int i = tg * tpg + tid; i < nh0 + nh1 + nh2; i += ntg * tpg) {
        if (i < nh0) r0[i] = w0[i];
        else if (i < nh0 + nh1) r1[i - nh0] = w1[i - nh0];
        else r2[i - nh0 - nh1] = w2[i - nh0 - nh1];
    }
}

// Strategy of hand i at an action node. mode 0: current (regret matching,
// PCFR+ adds the prediction); mode 1: average (normalized strategy sums).
inline float sigma_sum(
    device const float* reg, device const float* prd, device const float* str, int mode, u64 off, int na, int nh, int i)
{
    float s = 0.f;
    for (int a = 0; a < na; a++) {
        u64 k = off + (u64)a * nh + i;
        float v = mode == 0 ? (prd ? fmax(fmax(reg[k], 0.f) + prd[k], 0.f) : fmax(reg[k], 0.f)) : str[k];
        s += v;
    }
    return s;
}
inline float sigma_at(
    device const float* reg, device const float* prd, device const float* str, int mode, u64 off, int na, int nh, int i, int a, float sum)
{
    if (!(sum > (mode == 0 ? 1e-12f : 0.f))) return 1.f / na;
    u64 k = off + (u64)a * nh + i;
    float v = mode == 0 ? (prd ? fmax(fmax(reg[k], 0.f) + prd[k], 0.f) : fmax(reg[k], 0.f)) : str[k];
    return v / sum;
}

// Down sweep, action nodes: child reach of the actor = reach x sigma.
// only >= 0 restricts the sweep to that player's nodes (its reach is the
// only one that changed since the last sweep).
struct DownActionArgs {
    device const u32* nodes; int start; int count; int mode; int only;
    device const int* node_player; device const int* node_na;
    device const u64* node_off; device const u32* node_cs;
    device const u32* children;
    device const u32* rs0; device const u32* rs1; device const u32* rs2;
    device const float* reg0; device const float* reg1; device const float* reg2;
    device const float* prd0; device const float* prd1; device const float* prd2;
    device const float* str0; device const float* str1; device const float* str2;
    device const float* lock_sigma; device const long* lock_off;
    device float* reach0; device float* reach1; device float* reach2;
    int nh0; int nh1; int nh2;
};
kernel void mw_down_action(constant DownActionArgs& A [[buffer(0)]], TG)
{
    device const u32* nodes = A.nodes; int start = A.start; int count = A.count; int mode = A.mode; int only = A.only;
    device const int* node_player = A.node_player; device const int* node_na = A.node_na;
    device const u64* node_off = A.node_off; device const u32* node_cs = A.node_cs;
    device const u32* children = A.children;
    device const float* lock_sigma = A.lock_sigma; device const long* lock_off = A.lock_off;
    int nh0 = A.nh0, nh1 = A.nh1, nh2 = A.nh2;
    int b = tg;
    if (b >= count) return;
    u32 n = nodes[start + b];
    int k = node_player[n];
    if (only >= 0 && k != only) return;
    int na = node_na[n];
    int nh = k == 0 ? nh0 : (k == 1 ? nh1 : nh2);
    device const u32* rs = picku(A.rs0, A.rs1, A.rs2, k);
    device float* reach = pick(A.reach0, A.reach1, A.reach2, k);
    device const float* reg = pickc(A.reg0, A.reg1, A.reg2, k);
    device const float* prd = pickc(A.prd0, A.prd1, A.prd2, k);
    device const float* str = pickc(A.str0, A.str1, A.str2, k);
    u64 off = node_off[n];
    long lo = lock_off[n];
    device const float* src = reach + (u64)rs[n] * nh;
    for (int i = tid; i < nh; i += tpg) {
        float r = src[i];
        float sum = lo >= 0 ? 0.f : sigma_sum(reg, prd, str, mode, off, na, nh, i);
        for (int a = 0; a < na; a++) {
            float sg = lo >= 0 ? lock_sigma[lo + (long)a * nh + i]
                               : sigma_at(reg, prd, str, mode, off, na, nh, i, a, sum);
            u32 c = children[node_cs[n] + a];
            reach[(u64)rs[c] * nh + i] = r * sg;
        }
    }
}

// Down sweep, chance edges: child reach = parent reach without hands that
// hold the dealt card, for all three players (or only player `only`).
struct DownChanceArgs {
    device const u32* par; device const u32* chi; device const u32* card;
    int start; int count; int only;
    device const u32* rs0; device const u32* rs1; device const u32* rs2;
    device const u64* m0; device const u64* m1; device const u64* m2;
    device float* reach0; device float* reach1; device float* reach2; int nh0; int nh1; int nh2;
};
kernel void mw_down_chance(constant DownChanceArgs& A [[buffer(0)]], TG)
{
    device const u32* par = A.par; device const u32* chi = A.chi; device const u32* card = A.card;
    int start = A.start, count = A.count, only = A.only;
    device const u32* rs0 = A.rs0; device const u32* rs1 = A.rs1; device const u32* rs2 = A.rs2;
    device const u64* m0 = A.m0; device const u64* m1 = A.m1; device const u64* m2 = A.m2;
    device float* reach0 = A.reach0; device float* reach1 = A.reach1; device float* reach2 = A.reach2;
    int nh0 = A.nh0, nh1 = A.nh1, nh2 = A.nh2;
    int b = tg;
    if (b >= count) return;
    u32 p = par[start + b], c = chi[start + b];
    u64 cm = 1ul << card[start + b];
    int lo = only < 0 ? 0 : (only == 0 ? 0 : (only == 1 ? nh0 : nh0 + nh1));
    int hi = only < 0 ? nh0 + nh1 + nh2 : (only == 0 ? nh0 : (only == 1 ? nh0 + nh1 : nh0 + nh1 + nh2));
    for (int t = lo + tid; t < hi; t += tpg) {
        if (t < nh0) {
            reach0[(u64)rs0[c] * nh0 + t] = (m0[t] & cm) ? 0.f : reach0[(u64)rs0[p] * nh0 + t];
        } else if (t < nh0 + nh1) {
            int i = t - nh0;
            reach1[(u64)rs1[c] * nh1 + i] = (m1[i] & cm) ? 0.f : reach1[(u64)rs1[p] * nh1 + i];
        } else {
            int i = t - nh0 - nh1;
            reach2[(u64)rs2[c] * nh2 + i] = (m2[i] & cm) ? 0.f : reach2[(u64)rs2[p] * nh2 + i];
        }
    }
}

// Block-wide inclusive scan of a[0..n) in shared memory (or the device
// scratch of the spill layout). blockDim must be a multiple of 32 (at most
// 1024); chunk_sum holds at least 32 floats. Apple SIMD-groups are 32 wide,
// so lane / warp are CUDA's.
template<typename P>
inline void block_scan(P a, int n, threadgroup float* chunk_sum, uint tid, uint tpg) {
    int chunk = (n + (int)tpg - 1) / (int)tpg;
    int lo = tid * chunk;
    int hi = min(lo + chunk, n);
    float acc = 0.f;
    for (int k = lo; k < hi; k++) { acc += a[k]; a[k] = acc; }
    uint lane = tid & 31, warp = tid >> 5;
    float x = acc;
    for (ushort o = 1; o < 32; o <<= 1) {
        float y = simd_shuffle_up(x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) chunk_sum[warp] = x;
    SYNC_ALL;
    if (warp == 0) {
        uint nw = tpg >> 5;
        float w = lane < nw ? chunk_sum[lane] : 0.f;
        for (ushort o = 1; o < 32; o <<= 1) {
            float y = simd_shuffle_up(w, o);
            if (lane >= o) w += y;
        }
        if (lane < nw) chunk_sum[lane] = w;
    }
    SYNC_ALL;
    float base = x - acc + (warp > 0 ? chunk_sum[warp - 1] : 0.f);
    for (int k = lo; k < hi; k++) a[k] += base;
    SYNC_ALL;
}

inline float block_sum(float v, threadgroup float* scratch, uint tid, uint tpg) {
    scratch[tid] = v;
    SYNC;
    for (int s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < (u32)s) scratch[tid] += scratch[tid + s];
        SYNC;
    }
    float r = scratch[0];
    SYNC;
    return r;
}

// Strength-independent terminals: cfv(h) = C_AA * M(A, A)(h).
// Shared: Pq[2704], Pr[2704], Sq[52], Sr[52].
struct UpFoldArgs {
    device const u32* nodes; int start; int count; int p; int q; int r;
    device const int* node_class; device const float* coef;
    device const u32* rsq; device const u32* rsr;
    device const float* reach_q_buf; device const float* reach_r_buf;
    device const u32* c1p; device const u32* c2p;
    device const u32* c1q; device const u32* c2q;
    device const u32* c1r; device const u32* c2r;
    device const u32* same_qr;
    device const u32* cs; device float* cfv; int nh_p; int nh_q; int nh_r; int nh_max;
};
kernel void mw_up_fold(constant UpFoldArgs& A [[buffer(0)]],
                       threadgroup float* sh [[threadgroup(0)]], TG)
{
    device const u32* nodes = A.nodes; int start = A.start; int count = A.count; int p = A.p;
    device const int* node_class = A.node_class; device const float* coef = A.coef;
    device const u32* rsq = A.rsq; device const u32* rsr = A.rsr;
    device const float* reach_q_buf = A.reach_q_buf; device const float* reach_r_buf = A.reach_r_buf;
    device const u32* c1p = A.c1p; device const u32* c2p = A.c2p;
    device const u32* c1q = A.c1q; device const u32* c2q = A.c2q;
    device const u32* c1r = A.c1r; device const u32* c2r = A.c2r;
    device const u32* same_qr = A.same_qr;
    device const u32* cs = A.cs; device float* cfv = A.cfv;
    int nh_p = A.nh_p, nh_q = A.nh_q, nh_r = A.nh_r, nh_max = A.nh_max;
    threadgroup float* Pq = sh;
    threadgroup float* Pr = sh + 2704;
    threadgroup float Sq[52], Sr[52];
    threadgroup float red[256];
    int b = tg;
    if (b >= count) return;
    u32 n = nodes[start + b];
    float amount = coef[((u64)node_class[n] * 3 + p) * 9 + 8];
    device const float* rq = reach_q_buf + (u64)rsq[n] * nh_q;
    device const float* rr = reach_r_buf + (u64)rsr[n] * nh_r;
    device float* out = cfv + (u64)cs[n] * nh_max;
    for (int k = tid; k < 2 * 2704; k += tpg) sh[k] = 0.f;
    SYNC;
    float tq = 0.f, tr = 0.f, kk = 0.f;
    for (int j = tid; j < nh_q; j += tpg) {
        float w = rq[j];
        if (w != 0.f) {
            u32 a = c1q[j], c = c2q[j];
            Pq[a * 52 + c] = w; Pq[c * 52 + a] = w;
            tq += w;
            u32 s = same_qr[j];
            if (s != SENT) kk += w * rr[s];
        }
    }
    for (int j = tid; j < nh_r; j += tpg) {
        float w = rr[j];
        if (w != 0.f) {
            u32 a = c1r[j], c = c2r[j];
            Pr[a * 52 + c] = w; Pr[c * 52 + a] = w;
            tr += w;
        }
    }
    tq = block_sum(tq, red, tid, tpg);
    tr = block_sum(tr, red, tid, tpg);
    kk = block_sum(kk, red, tid, tpg);
    // Sq[c] / Sr[c]: the reach of the hands holding card c, one writer per
    // card (CUDA: atomicAdd while filling the tables).
    for (int t = tid; t < 104; t += tpg) {
        int c = t % 52;
        threadgroup const float* row = (t < 52 ? Pq : Pr) + c * 52;
        float s = 0.f;
        for (int x = 0; x < 52; x++) s += row[x];
        if (t < 52) Sq[c] = s; else Sr[c] = s;
    }
    SYNC;
    if (tq == 0.f || tr == 0.f || amount == 0.f) {
        for (int i = tid; i < nh_p; i += tpg) out[i] = 0.f;
        return;
    }
    for (int i = tid; i < nh_p; i += tpg) {
        u32 a = c1p[i], bb = c2p[i];
        threadgroup const float* qa = Pq + a * 52; threadgroup const float* qb = Pq + bb * 52;
        threadgroup const float* ra = Pr + a * 52; threadgroup const float* rb = Pr + bb * 52;
        float txq = tq - Sq[a] - Sq[bb] + qa[bb];
        float txr = tr - Sr[a] - Sr[bb] + ra[bb];
        float dot = 0.f, z = 0.f;
        for (int c = 0; c < 52; c++) {
            z += qa[c] * ra[c] + qb[c] * rb[c];
            if (c != (int)a && c != (int)bb)
                dot += (Sq[c] - qa[c] - qb[c]) * (Sr[c] - ra[c] - rb[c]);
        }
        out[i] = amount * (txq * txr - dot + kk - z + qa[bb] * ra[bb]);
    }
}

inline int lower_bound_u32(device const u32* a, int n, u32 v) {
    int lo = 0, hi = n;
    while (lo < hi) { int m = (lo + hi) >> 1; if (a[m] < v) lo = m + 1; else hi = m; }
    return lo;
}
inline int upper_bound_u32(device const u32* a, int n, u32 v) {
    int lo = 0, hi = n;
    while (lo < hi) { int m = (lo + hi) >> 1; if (a[m] <= v) lo = m + 1; else hi = m; }
    return lo;
}
// Number of entries in sorted positions pos[0..n) that are < lim.
template<typename UP>
inline int count_below(UP pos, int n, u32 lim) {
    int lo = 0, hi = n;
    while (lo < hi) { int m = (lo + hi) >> 1; if (pos[m] < lim) lo = m + 1; else hi = m; }
    return lo;
}

// River showdowns. One block per terminal.
// River slot data per player K: srt_offK[slot] .. srt_offK[slot+1] index
// sorted (strength srt_strK, hand srt_idxK) entries; card lists
// cpos_offK[slot*53 + c] .. [+1] hold positions (relative to the slot's
// sorted list) of hands containing card c, ascending.
// Shared: Pq[2704], Pr[2704], rank[2704], preq[mq], kpre[mq], cpreq[2mq],
// prer[mr], cprer[2mr], posq[2mq], posr[2mr]. Launched with up to 256
// threads.
// lean != 0: rank, posq and posr are only copies of device arrays, so they
// are read where they lie and shared holds Pq, Pr, preq, kpre, cpreq, prer,
// cprer. lean == 2 (Metal's spill layout): preq .. cprer live in device
// scratch too. The arithmetic is the same.
struct UpShowArgs {
    device const u32* nodes; int start; int count; int p; int q; int r;
    device const int* node_class; device const float* coef;
    device const int* node_river;
    device const u32* rsq; device const u32* rsr;
    device const float* reach_q_buf; device const float* reach_r_buf;
    device const u32* srt_offp; device const u32* srt_strp; device const u32* srt_idxp;
    device const u32* srt_offq; device const u32* srt_strq; device const u32* srt_idxq;
    device const u32* srt_offr; device const u32* srt_strr; device const u32* srt_idxr;
    device const u32* cpos_offq; device const u32* cposq;
    device const u32* cpos_offr; device const u32* cposr;
    device const u32* rank_pair;
    device const u32* c1p; device const u32* c2p;
    device const u32* c1q; device const u32* c2q;
    device const u32* c1r; device const u32* c2r;
    device const u32* same_qr;
    device const u32* cs; device float* cfv; int nh_p; int nh_q; int nh_r; int nh_max; int lean;
    // Metal: the spill layout's scratch and its floats per threadgroup.
    device float* spill; int spill_stride;
};

// One showdown terminal. preq: where the prefix arrays start (shared
// memory, or this threadgroup's device scratch); rks / posq / posr: the rank
// table and the card lists (the shared copies when `copy`, else device).
template<typename FP, typename UP>
inline void up_show_one(constant UpShowArgs& A, int b, FP preq, UP rks, UP posq, UP posr,
                        threadgroup u32* rks_sh, threadgroup u32* posq_sh, threadgroup u32* posr_sh, bool copy,
                        threadgroup float* chunk_sum, threadgroup float* coefs,
                        threadgroup u32* cqo, threadgroup u32* cro, threadgroup int* need,
                        threadgroup float* sh, uint tid, uint tpg)
{
    device const u32* nodes = A.nodes; int start = A.start; int p = A.p;
    device const int* node_class = A.node_class; device const float* coef = A.coef;
    device const int* node_river = A.node_river;
    device const u32* rsq = A.rsq; device const u32* rsr = A.rsr;
    device const float* reach_q_buf = A.reach_q_buf; device const float* reach_r_buf = A.reach_r_buf;
    device const u32* srt_offp = A.srt_offp; device const u32* srt_strp = A.srt_strp; device const u32* srt_idxp = A.srt_idxp;
    device const u32* srt_offq = A.srt_offq; device const u32* srt_strq = A.srt_strq; device const u32* srt_idxq = A.srt_idxq;
    device const u32* srt_offr = A.srt_offr; device const u32* srt_strr = A.srt_strr; device const u32* srt_idxr = A.srt_idxr;
    device const u32* cpos_offq = A.cpos_offq; device const u32* cposq = A.cposq;
    device const u32* cpos_offr = A.cpos_offr; device const u32* cposr = A.cposr;
    device const u32* rank_pair = A.rank_pair;
    device const u32* c1p = A.c1p; device const u32* c2p = A.c2p;
    device const u32* c1q = A.c1q; device const u32* c2q = A.c2q;
    device const u32* c1r = A.c1r; device const u32* c2r = A.c2r;
    device const u32* same_qr = A.same_qr;
    device const u32* cs = A.cs; device float* cfv = A.cfv;
    int nh_p = A.nh_p, nh_q = A.nh_q, nh_r = A.nh_r, nh_max = A.nh_max;

    u32 n = nodes[start + b];
    int slot = node_river[n];
    device const float* rq = reach_q_buf + (u64)rsq[n] * nh_q;
    device const float* rr = reach_r_buf + (u64)rsr[n] * nh_r;
    device float* out = cfv + (u64)cs[n] * nh_max;
    u32 oq = srt_offq[slot], orr = srt_offr[slot], op = srt_offp[slot];
    int mq = srt_offq[slot + 1] - oq, mr = srt_offr[slot + 1] - orr, mp = srt_offp[slot + 1] - op;
    device const u32* strq = srt_strq + oq; device const u32* idxq = srt_idxq + oq;
    device const u32* strr = srt_strr + orr; device const u32* idxr = srt_idxr + orr;
    device const u32* cq_off = cpos_offq + (u64)slot * 53; device const u32* cr_off = cpos_offr + (u64)slot * 53;
    u32 cq_base = cq_off[0], cr_base = cr_off[0];
    device const u32* rk = rank_pair + (u64)slot * 2704;

    threadgroup float* Pq = sh;
    threadgroup float* Pr = Pq + 2704;
    FP kpre = preq + mq;
    FP cpreq = kpre + mq;
    FP prer = cpreq + 2 * mq;
    FP cprer = prer + mr;

    if (tid < 9) coefs[tid] = coef[((u64)node_class[n] * 3 + p) * 9 + tid];
    for (int k = tid; k < 2 * 2704; k += tpg) sh[k] = 0.f;
    for (int k = tid; k < 53; k += tpg) { cqo[k] = cq_off[k] - cq_base; cro[k] = cr_off[k] - cr_base; }
    if (copy) {
        for (int k = tid; k < 2704; k += tpg) rks_sh[k] = rk[k];
        for (int k = tid; k < 2 * mq; k += tpg) posq_sh[k] = cposq[cq_base + k];
        for (int k = tid; k < 2 * mr; k += tpg) posr_sh[k] = cposr[cr_base + k];
    }
    for (int i = tid; i < nh_p; i += tpg) out[i] = 0.f;
    SYNC_ALL;
    if (tid < 3) {
        int x = tid;
        need[x] = (coefs[x * 3] != 0.f) || (coefs[x * 3 + 1] != 0.f) || (coefs[x * 3 + 2] != 0.f);
        need[3 + x] = (coefs[x] != 0.f) || (coefs[3 + x] != 0.f) || (coefs[6 + x] != 0.f);
    }
    for (int k = tid; k < mq; k += tpg) {
        u32 j = idxq[k];
        float w = rq[j];
        preq[k] = w;
        u32 s = same_qr[j];
        kpre[k] = (s != SENT) ? w * rr[s] : 0.f;
        if (w != 0.f) { u32 a = c1q[j], c = c2q[j]; Pq[a * 52 + c] = w; Pq[c * 52 + a] = w; }
    }
    for (int k = tid; k < mr; k += tpg) {
        u32 j = idxr[k];
        float w = rr[j];
        prer[k] = w;
        if (w != 0.f) { u32 a = c1r[j], c = c2r[j]; Pr[a * 52 + c] = w; Pr[c * 52 + a] = w; }
    }
    SYNC_ALL;
    // Per-card running sums in card-list order (deterministic, no atomics).
    for (int t = tid; t < 104; t += tpg) {
        int c = t % 52;
        bool isq = t < 52;
        threadgroup const u32* off = isq ? cqo : cro;
        UP pos = isq ? posq : posr;
        device const u32* idx = isq ? idxq : idxr;
        device const float* rch = isq ? rq : rr;
        FP dst = isq ? cpreq : cprer;
        float acc = 0.f;
        for (u32 e = off[c]; e < off[c + 1]; e++) {
            acc += rch[idx[pos[e]]];
            dst[e] = acc;
        }
    }
    block_scan(preq, mq, chunk_sum, tid, tpg);
    block_scan(kpre, mq, chunk_sum, tid, tpg);
    block_scan(prer, mr, chunk_sum, tid, tpg);
    float tq_all = mq > 0 ? preq[mq - 1] : 0.f;
    float tr_all = mr > 0 ? prer[mr - 1] : 0.f;
    if (tq_all == 0.f || tr_all == 0.f) return;
    float k_all = kpre[mq - 1];
    bool nq0 = need[0], nq1 = need[1], nr0 = need[3], nr1 = need[4];

    for (int k = tid; k < mp; k += tpg) {
        u32 i = srt_idxp[op + k];
        u32 s = srt_strp[op + k];
        u32 a = c1p[i], bb = c2p[i];
        int lbq = lower_bound_u32(strq, mq, s), ubq = upper_bound_u32(strq, mq, s);
        int lbr = lower_bound_u32(strr, mr, s), ubr = upper_bound_u32(strr, mr, s);
        float T[2][3], K[3];
        T[0][0] = lbq > 0 ? preq[lbq - 1] : 0.f; T[0][1] = ubq > 0 ? preq[ubq - 1] : 0.f; T[0][2] = tq_all;
        T[1][0] = lbr > 0 ? prer[lbr - 1] : 0.f; T[1][1] = ubr > 0 ? prer[ubr - 1] : 0.f; T[1][2] = tr_all;
        K[0] = lbq > 0 ? kpre[lbq - 1] : 0.f; K[1] = ubq > 0 ? kpre[ubq - 1] : 0.f; K[2] = k_all;
        // Card sums of the opponents' sets at cards a and b (for T') are
        // gathered inside the loop below as Sx[a], Sx[b].
        float Sa[2][3], Sb[2][3];
        float dot[9], z[9];
        for (int t = 0; t < 9; t++) { dot[t] = 0.f; z[t] = 0.f; }
        threadgroup const float* qa = Pq + a * 52; threadgroup const float* qb = Pq + bb * 52;
        threadgroup const float* ra = Pr + a * 52; threadgroup const float* rb = Pr + bb * 52;
        UP ka = rks + a * 52; UP kb = rks + bb * 52;
        for (int c = 0; c < 52; c++) {
            // Opponent card sums for each kind at card c.
            float sq[3], sr[3];
            {
                u32 o0 = cqo[c], o1 = cqo[c + 1];
                int len = o1 - o0;
                UP ps = posq + o0;
                sq[2] = len > 0 ? cpreq[o1 - 1] : 0.f;
                if (nq0) { int m = count_below(ps, len, (u32)lbq); sq[0] = m > 0 ? cpreq[o0 + m - 1] : 0.f; } else sq[0] = 0.f;
                if (nq1) { int m = count_below(ps, len, (u32)ubq); sq[1] = m > 0 ? cpreq[o0 + m - 1] : 0.f; } else sq[1] = 0.f;
            }
            {
                u32 o0 = cro[c], o1 = cro[c + 1];
                int len = o1 - o0;
                UP ps = posr + o0;
                sr[2] = len > 0 ? cprer[o1 - 1] : 0.f;
                if (nr0) { int m = count_below(ps, len, (u32)lbr); sr[0] = m > 0 ? cprer[o0 + m - 1] : 0.f; } else sr[0] = 0.f;
                if (nr1) { int m = count_below(ps, len, (u32)ubr); sr[1] = m > 0 ? cprer[o0 + m - 1] : 0.f; } else sr[1] = 0.f;
            }
            if (c == (int)a) { for (int x = 0; x < 3; x++) { Sa[0][x] = sq[x]; Sa[1][x] = sr[x]; } }
            if (c == (int)bb) { for (int x = 0; x < 3; x++) { Sb[0][x] = sq[x]; Sb[1][x] = sr[x]; } }
            float wqa = qa[c], wqb = qb[c], wra = ra[c], wrb = rb[c];
            u32 kca = ka[c], kcb = kb[c];
            float xa[3], xb[3], ya[3], yb[3];
            xa[0] = kca < s ? wqa : 0.f; xa[1] = kca <= s ? wqa : 0.f; xa[2] = wqa;
            xb[0] = kcb < s ? wqb : 0.f; xb[1] = kcb <= s ? wqb : 0.f; xb[2] = wqb;
            ya[0] = kca < s ? wra : 0.f; ya[1] = kca <= s ? wra : 0.f; ya[2] = wra;
            yb[0] = kcb < s ? wrb : 0.f; yb[1] = kcb <= s ? wrb : 0.f; yb[2] = wrb;
            bool inh = (c == (int)a) || (c == (int)bb);
            for (int x = 0; x < 3; x++) {
                for (int y = 0; y < 3; y++) {
                    if (coefs[x * 3 + y] == 0.f) continue;
                    z[x * 3 + y] += xa[x] * ya[y] + xb[x] * yb[y];
                    if (!inh) dot[x * 3 + y] += (sq[x] - xa[x] - xb[x]) * (sr[y] - ya[y] - yb[y]);
                }
            }
        }
        float v = 0.f;
        for (int x = 0; x < 3; x++) {
            for (int y = 0; y < 3; y++) {
                float cxy = coefs[x * 3 + y];
                if (cxy == 0.f) continue;
                // P_X[a][b] / P_Y[a][b]: the combo ab itself, filtered by kind.
                u32 kab = ka[bb];
                float pq_ab = qa[bb], pr_ab = ra[bb];
                float pxab = x == 0 ? (kab < s ? pq_ab : 0.f) : (x == 1 ? (kab <= s ? pq_ab : 0.f) : pq_ab);
                float pyab = y == 0 ? (kab < s ? pr_ab : 0.f) : (y == 1 ? (kab <= s ? pr_ab : 0.f) : pr_ab);
                float tx = T[0][x] - Sa[0][x] - Sb[0][x] + pxab;
                float ty = T[1][y] - Sa[1][y] - Sb[1][y] + pyab;
                v += cxy * (tx * ty - dot[x * 3 + y] + K[x < y ? x : y] - z[x * 3 + y] + pxab * pyab);
            }
        }
        out[i] = v;
    }
}

kernel void mw_up_show(constant UpShowArgs& A [[buffer(0)]],
                       threadgroup float* sh [[threadgroup(0)]], TG)
{
    threadgroup float chunk_sum[257];
    threadgroup float coefs[9];
    threadgroup u32 cqo[53], cro[53];
    threadgroup int need[6];
    threadgroup float* Pr = sh + 2704;
    threadgroup u32* rks_sh = (threadgroup u32*)(Pr + 2704);
    // One terminal per threadgroup (grid = count), or in the spill layout a
    // few hundred threadgroups striding over the terminals.
    for (int b = tg; b < A.count; b += ntg) {
        SYNC_ALL;
        u32 n = A.nodes[A.start + b];
        int slot = A.node_river[n];
        int mq = A.srt_offq[slot + 1] - A.srt_offq[slot], mr = A.srt_offr[slot + 1] - A.srt_offr[slot];
        device const u32* rk = A.rank_pair + (u64)slot * 2704;
        device const u32* posq = A.cposq + A.cpos_offq[(u64)slot * 53];
        device const u32* posr = A.cposr + A.cpos_offr[(u64)slot * 53];
        if (A.lean == 0) {
            // fast: preq .. cprer after the rank table, then the card lists
            threadgroup float* preq = (threadgroup float*)(rks_sh + 2704);
            threadgroup u32* posq_sh = (threadgroup u32*)(preq + 4 * mq + 3 * mr);
            threadgroup u32* posr_sh = posq_sh + 2 * mq;
            up_show_one(A, b, preq, (threadgroup const u32*)rks_sh, (threadgroup const u32*)posq_sh,
                        (threadgroup const u32*)posr_sh, rks_sh, posq_sh, posr_sh, true,
                        chunk_sum, coefs, cqo, cro, need, sh, tid, tpg);
        } else if (A.lean == 1) {
            up_show_one(A, b, Pr + 2704, rk, posq, posr, rks_sh, rks_sh, rks_sh, false,
                        chunk_sum, coefs, cqo, cro, need, sh, tid, tpg);
        } else {
            up_show_one(A, b, A.spill + (u64)tg * A.spill_stride, rk, posq, posr, rks_sh, rks_sh, rks_sh, false,
                        chunk_sum, coefs, cqo, cro, need, sh, tid, tpg);
        }
    }
}

// Up sweep, chance nodes: average over dealt cards of the child values,
// skipping hands that hold the card.
struct UpChanceArgs {
    device const u32* nodes; int start; int count;
    device const u32* node_cs; device const u32* children;
    device const float* node_cdiv; device const u64* mp_;
    device const u32* cs; device float* cfv; int nh_p; int nh_max;
};
kernel void mw_up_chance(constant UpChanceArgs& A [[buffer(0)]], TG)
{
    device const u32* nodes = A.nodes; int start = A.start; int count = A.count;
    device const u32* node_cs = A.node_cs; device const u32* children = A.children;
    device const float* node_cdiv = A.node_cdiv; device const u64* mp_ = A.mp_;
    device const u32* cs = A.cs; device float* cfv = A.cfv; int nh_p = A.nh_p, nh_max = A.nh_max;
    int b = tg;
    if (b >= count) return;
    u32 n = nodes[start + b];
    device const u32* ch = children + node_cs[n];
    float inv = node_cdiv[n];
    for (int i = tid; i < nh_p; i += tpg) {
        u64 hm = mp_[i];
        float v = 0.f;
        for (int c = 0; c < 52; c++) {
            u32 cn = ch[c];
            if (cn == SENT || (hm >> c) & 1ul) continue;
            v += cfv[(u64)cs[cn] * nh_max + i];
        }
        cfv[(u64)cs[n] * nh_max + i] = v * inv;
    }
}

// Up sweep, action nodes. mode 0: CFR (traverser combines children with the
// current sigma and updates regrets / strategy sums); mode 1: best response
// (max over children); mode 2: average strategy. Opponent nodes sum.
struct UpActionArgs {
    device const u32* nodes; int start; int count; int p; int mode;
    device const int* node_player; device const int* node_na;
    device const u64* node_off; device const u32* node_cs;
    device const u32* children;
    device float* reg; device float* prd; device float* str;
    device const float* lock_sigma; device const long* lock_off;
    device const u32* rsp; device const float* reach_p;
    // {pos, neg, strat, iteration bits}: by value (CUDA: a device buffer the
    // captured graphs read; here every iteration records its own dispatches).
    float disc[4];
    device const u32* cs; device float* cfv; int nh_p; int nh_max;
};
kernel void mw_up_action(constant UpActionArgs& A [[buffer(0)]], TG)
{
    device const u32* nodes = A.nodes; int start = A.start; int count = A.count; int p = A.p; int mode = A.mode;
    device const int* node_player = A.node_player; device const int* node_na = A.node_na;
    device const u64* node_off = A.node_off; device const u32* node_cs = A.node_cs;
    device const u32* children = A.children;
    device float* reg = A.reg; device float* prd = A.prd; device float* str = A.str;
    device const float* lock_sigma = A.lock_sigma; device const long* lock_off = A.lock_off;
    device const u32* rsp = A.rsp; device const float* reach_p = A.reach_p;
    constant float* disc = A.disc;
    device const u32* cs = A.cs; device float* cfv = A.cfv; int nh_p = A.nh_p, nh_max = A.nh_max;
    int b = tg;
    if (b >= count) return;
    u32 n = nodes[start + b];
    int na = node_na[n];
    device const u32* ch = children + node_cs[n];
    if (node_player[n] != p) {
        for (int i = tid; i < nh_p; i += tpg) {
            float v = 0.f;
            for (int a = 0; a < na; a++) v += cfv[(u64)cs[ch[a]] * nh_max + i];
            cfv[(u64)cs[n] * nh_max + i] = v;
        }
        return;
    }
    u64 off = node_off[n];
    long lo = lock_off[n];
    float dpos = disc[0], dneg = disc[1], dstr = disc[2];
    device const float* rp = reach_p + (u64)rsp[n] * nh_p;
    for (int i = tid; i < nh_p; i += tpg) {
        float v;
        if (mode == 1 && lo < 0) {
            v = -3.0e38f;
            for (int a = 0; a < na; a++) v = fmax(v, cfv[(u64)cs[ch[a]] * nh_max + i]);
        } else {
            int smode = mode == 2 ? 1 : 0;
            float sum = lo >= 0 ? 0.f : sigma_sum(reg, prd, str, smode, off, na, nh_p, i);
            v = 0.f;
            for (int a = 0; a < na; a++) {
                float sg = lo >= 0 ? lock_sigma[lo + (long)a * nh_p + i]
                                   : sigma_at(reg, prd, str, smode, off, na, nh_p, i, a, sum);
                v += sg * cfv[(u64)cs[ch[a]] * nh_max + i];
            }
            if (mode == 0 && lo < 0) {
                float rr = rp[i];
                for (int a = 0; a < na; a++) {
                    u64 k = off + (u64)a * nh_p + i;
                    float sg = sigma_at(reg, prd, str, 0, off, na, nh_p, i, a, sum);
                    float d = cfv[(u64)cs[ch[a]] * nh_max + i] - v;
                    float rg = reg[k];
                    reg[k] = rg * (rg > 0.f ? dpos : dneg) + d;
                    str[k] = str[k] * dstr + rr * sg;
                    if (prd) prd[k] = d;
                }
            }
        }
        cfv[(u64)cs[n] * nh_max + i] = v;
    }
}

// ---------------------------------------------------------------------------
// Compressed arenas: i16 regrets / predictions and u16 strategy sums with a
// per-node scale (the block max), quantized exactly like store.rs: one
// counter-based rounding threshold per node, unbiased rounding, saturating
// max entries.

inline float rounding_uniform(u64 seed) {
    u64 bits = seed + 0x9E3779B97F4A7C15ul;
    bits = (bits ^ (bits >> 30)) * 0xBF58476D1CE4E5B9ul;
    bits = (bits ^ (bits >> 27)) * 0x94D049BB133111EBul;
    bits ^= bits >> 31;
    return (float)(bits >> 40) * (1.0f / 16777216.0f);
}

inline float round_unbiased(float v, float u) {
    float f = floor(v);
    return f + (u < v - f ? 1.f : 0.f);
}

// Unnormalized current-strategy weight (mode 0) or strategy sum (mode 1).
inline float qweight(
    device const i16* rq, device const i16* pq, device const u16* sq, float kr, float kp, int mode, u64 k)
{
    if (mode == 1) return (float)sq[k];
    if (pq) return fmax(fmax((float)rq[k], 0.f) * kr + (float)pq[k] * kp, 0.f);
    return fmax((float)rq[k], 0.f);
}

struct DownActionQArgs {
    device const u32* nodes; int start; int count; int mode; int only;
    device const int* node_player; device const int* node_na;
    device const u64* node_off; device const u32* node_cs;
    device const u32* children;
    device const u32* rs0; device const u32* rs1; device const u32* rs2;
    device const i16* rq0; device const i16* rq1; device const i16* rq2;
    device const i16* pq0; device const i16* pq1; device const i16* pq2;
    device const u16* sq0; device const u16* sq1; device const u16* sq2;
    device const float* rsc0; device const float* rsc1; device const float* rsc2;
    device const float* psc0; device const float* psc1; device const float* psc2;
    device float* reach0; device float* reach1; device float* reach2;
    int nh0; int nh1; int nh2;
};
kernel void mw_down_action_q(constant DownActionQArgs& A [[buffer(0)]], TG)
{
    device const u32* nodes = A.nodes; int start = A.start; int count = A.count; int mode = A.mode; int only = A.only;
    device const int* node_player = A.node_player; device const int* node_na = A.node_na;
    device const u64* node_off = A.node_off; device const u32* node_cs = A.node_cs;
    device const u32* children = A.children;
    int nh0 = A.nh0, nh1 = A.nh1, nh2 = A.nh2;
    int b = tg;
    if (b >= count) return;
    u32 n = nodes[start + b];
    int k = node_player[n];
    if (only >= 0 && k != only) return;
    int na = node_na[n];
    int nh = k == 0 ? nh0 : (k == 1 ? nh1 : nh2);
    device const u32* rs = picku(A.rs0, A.rs1, A.rs2, k);
    device float* reach = pick(A.reach0, A.reach1, A.reach2, k);
    device const i16* rq = k == 0 ? A.rq0 : (k == 1 ? A.rq1 : A.rq2);
    device const i16* pq = k == 0 ? A.pq0 : (k == 1 ? A.pq1 : A.pq2);
    device const u16* sq = k == 0 ? A.sq0 : (k == 1 ? A.sq1 : A.sq2);
    float kr = 0.f, kp = 0.f;
    if (pq) {
        kr = (k == 0 ? A.rsc0 : (k == 1 ? A.rsc1 : A.rsc2))[n] / 32767.f;
        kp = (k == 0 ? A.psc0 : (k == 1 ? A.psc1 : A.psc2))[n] / 32767.f;
    }
    u64 off = node_off[n];
    device const float* src = reach + (u64)rs[n] * nh;
    for (int i = tid; i < nh; i += tpg) {
        float r = src[i];
        float sum = 0.f;
        for (int a = 0; a < na; a++) sum += qweight(rq, pq, sq, kr, kp, mode, off + (u64)a * nh + i);
        bool uni = !(sum > (mode == 0 ? 1e-12f : 0.f));
        for (int a = 0; a < na; a++) {
            float sg = uni ? 1.f / na : qweight(rq, pq, sq, kr, kp, mode, off + (u64)a * nh + i) / sum;
            u32 c = children[node_cs[n] + a];
            reach[(u64)rs[c] * nh + i] = r * sg;
        }
    }
}

inline float block_max(float v, threadgroup float* scratch, uint tid, uint tpg) {
    scratch[tid] = v;
    SYNC;
    for (int s = tpg >> 1; s > 0; s >>= 1) {
        if (tid < (u32)s) scratch[tid] = fmax(scratch[tid], scratch[tid + s]);
        SYNC;
    }
    float r = scratch[0];
    SYNC;
    return r;
}

// Up sweep on compressed arenas; same modes as mw_up_action. The CFR update
// runs twice per hand: once to find the block maxima, once to quantize.
struct UpActionQArgs {
    device const u32* nodes; int start; int count; int p; int mode;
    device const int* node_player; device const int* node_na;
    device const u64* node_off; device const u32* node_cs;
    device const u32* children;
    device i16* rq; device i16* pq; device u16* sq; device float* rsc; device float* psc; device float* ssc;
    device const u32* rsp; device const float* reach_p;
    // {pos, neg, strat, iteration bits}: by value (CUDA: a device buffer the
    // captured graphs read; here every iteration records its own dispatches).
    float disc[4];
    device const u32* cs; device float* cfv; int nh_p; int nh_max;
};
kernel void mw_up_action_q(constant UpActionQArgs& A [[buffer(0)]], TG)
{
    device const u32* nodes = A.nodes; int start = A.start; int count = A.count; int p = A.p; int mode = A.mode;
    device const int* node_player = A.node_player; device const int* node_na = A.node_na;
    device const u64* node_off = A.node_off; device const u32* node_cs = A.node_cs;
    device const u32* children = A.children;
    device i16* rq = A.rq; device i16* pq = A.pq; device u16* sq = A.sq;
    device float* rsc = A.rsc; device float* psc = A.psc; device float* ssc = A.ssc;
    device const u32* rsp = A.rsp; device const float* reach_p = A.reach_p;
    constant float* disc = A.disc;
    device const u32* cs = A.cs; device float* cfv = A.cfv; int nh_p = A.nh_p, nh_max = A.nh_max;
    threadgroup float red[256];
    // disc = {pos, neg, strat, iteration (bits)}
    uint iteration = as_type<uint>(disc[3]);
    int b = tg;
    if (b >= count) return;
    u32 n = nodes[start + b];
    int na = node_na[n];
    device const u32* ch = children + node_cs[n];
    if (node_player[n] != p) {
        for (int i = tid; i < nh_p; i += tpg) {
            float v = 0.f;
            for (int a = 0; a < na; a++) v += cfv[(u64)cs[ch[a]] * nh_max + i];
            cfv[(u64)cs[n] * nh_max + i] = v;
        }
        return;
    }
    u64 off = node_off[n];
    float kr = rsc[n] / 32767.f;
    float kp = pq ? psc[n] / 32767.f : 0.f;
    float dpos = disc[0], dneg = disc[1], dstr = disc[2];
    float kss = ssc[n] / 65535.f * dstr;
    device const float* rp = reach_p + (u64)rsp[n] * nh_p;
    int smode = mode == 2 ? 1 : 0;
    float rmax = 0.f, smax = 0.f, pmax = 0.f;
    for (int i = tid; i < nh_p; i += tpg) {
        float v;
        if (mode == 1) {
            v = -3.0e38f;
            for (int a = 0; a < na; a++) v = fmax(v, cfv[(u64)cs[ch[a]] * nh_max + i]);
        } else {
            float sum = 0.f;
            for (int a = 0; a < na; a++) sum += qweight(rq, pq, sq, kr, kp, smode, off + (u64)a * nh_p + i);
            bool uni = !(sum > (smode == 0 ? 1e-12f : 0.f));
            v = 0.f;
            for (int a = 0; a < na; a++) {
                float sg = uni ? 1.f / na : qweight(rq, pq, sq, kr, kp, smode, off + (u64)a * nh_p + i) / sum;
                v += sg * cfv[(u64)cs[ch[a]] * nh_max + i];
            }
            if (mode == 0) {
                float rr = rp[i];
                for (int a = 0; a < na; a++) {
                    u64 k = off + (u64)a * nh_p + i;
                    float sg = uni ? 1.f / na : qweight(rq, pq, sq, kr, kp, 0, k) / sum;
                    float d = cfv[(u64)cs[ch[a]] * nh_max + i] - v;
                    float q = (float)rq[k];
                    float nr = q * kr * (q > 0.f ? dpos : dneg) + d;
                    float s = (float)sq[k] * kss + rr * sg;
                    rmax = fmax(rmax, fabs(nr));
                    smax = fmax(smax, s);
                    pmax = fmax(pmax, fabs(d));
                }
            }
        }
        cfv[(u64)cs[n] * nh_max + i] = v;
    }
    if (mode != 0) return;
    rmax = block_max(rmax, red, tid, tpg);
    smax = block_max(smax, red, tid, tpg);
    if (pq) pmax = block_max(pmax, red, tid, tpg);
    u64 seed = ((u64)iteration << 32) | (u64)n;
    float ur = rounding_uniform(seed);
    float us = rounding_uniform(seed ^ 0xD1B54A32D192ED03ul);
    bool rok = rmax > 0.f && isfinite(rmax), sok = smax > 0.f && isfinite(smax), pok = pmax > 0.f && isfinite(pmax);
    float rk = rok ? 32767.f / rmax : 0.f, sk = sok ? 65535.f / smax : 0.f, pk = pok ? 32767.f / pmax : 0.f;
    for (int i = tid; i < nh_p; i += tpg) {
        float v = cfv[(u64)cs[n] * nh_max + i];
        float sum = 0.f;
        for (int a = 0; a < na; a++) sum += qweight(rq, pq, sq, kr, kp, 0, off + (u64)a * nh_p + i);
        bool uni = !(sum > 1e-12f);
        float rr = rp[i];
        // Every action's new values are computed from the old ones before
        // any entry of this hand is overwritten.
        float nrs[16], ss[16], ds[16];
        for (int a = 0; a < na; a++) {
            u64 k = off + (u64)a * nh_p + i;
            float sg = uni ? 1.f / na : qweight(rq, pq, sq, kr, kp, 0, k) / sum;
            float d = cfv[(u64)cs[ch[a]] * nh_max + i] - v;
            float q = (float)rq[k];
            nrs[a] = q * kr * (q > 0.f ? dpos : dneg) + d;
            ss[a] = (float)sq[k] * kss + rr * sg;
            ds[a] = d;
        }
        for (int a = 0; a < na; a++) {
            u64 k = off + (u64)a * nh_p + i;
            float nr = nrs[a], s = ss[a];
            rq[k] = !rok ? 0 : (nr == rmax ? 32767 : (nr == -rmax ? -32767 : (i16)round_unbiased(nr * rk, ur)));
            sq[k] = !sok ? 0 : (s == smax ? 65535 : (u16)round_unbiased(fmax(s, 0.f) * sk, us));
            if (pq) pq[k] = !pok ? 0 : (i16)rint(ds[a] * pk);
        }
    }
    if (tid == 0) {
        rsc[n] = rok ? rmax : 0.f;
        ssc[n] = sok ? smax : 0.f;
        if (pq) psc[n] = pok ? pmax : 0.f;
    }
}

// ---------------------------------------------------------------------------
// ICM: opponents' order (multiway/icm.rs, eval.rs order_masses). Adds, for
// each hand h of p, sum over intervals of dw * W + dt * T, where W / T are
// the reach of disjoint opponent pairs (a of q, b of r) strictly inside the
// interval with a stronger than / tied with b. Intervals: above h, below h
// (p live) or everything (p folded). Coefficients per class and player:
// ocoef[(class * 3 + p) * 6 + {above w, above t, below w, below t, all w, all t}].
// Shared: Pq[2704], Pr[2704], preq[mq], cpreq[2mq], prer[mr], cprer[2mr],
// upre[mr], cupre[2mr], utpre[mr], cutpre[2mr] (in the spill layout all but
// Pq / Pr live in device scratch).

#define ICM_INF (1L << 40)

inline int lb_ll(device const u32* a, int n, long v) {
    if (v <= 0) return 0;
    if (v > 0xffffffffL) return n;
    return lower_bound_u32(a, n, (u32)v);
}
// Sum of a sorted list's weights with strength < t (pre: inclusive prefix).
template<typename FP>
inline float all_below(device const u32* str, int n, FP pre, long t) {
    int k = lb_ll(str, n, t);
    return k > 0 ? pre[k - 1] : 0.f;
}
// Same, over the hands holding card c (pos: their sorted positions,
// ascending; cpre: inclusive prefix along the card list).
template<typename FP>
inline float card_below(device const u32* str, int n, device const u32* pos, threadgroup const u32* off,
                        FP cpre, int c, long t) {
    int k = lb_ll(str, n, t);
    u32 o0 = off[c], o1 = off[c + 1];
    int m = count_below(pos + o0, (int)(o1 - o0), (u32)k);
    return m > 0 ? cpre[o0 + m - 1] : 0.f;
}

template<typename FP>
struct IcmSide {
    device const u32* str; int n; FP pre; device const u32* pos; threadgroup const u32* off; FP cpre;
    float below(long t) const { return all_below(str, n, pre, t); }
    float cbelow(int c, long t) const { return card_below(str, n, pos, off, cpre, c, t); }
    float range(long lo, long hi) const { return hi <= lo + 1 ? 0.f : below(hi) - below(lo + 1); }
    float crange(int c, long lo, long hi) const { return hi <= lo + 1 ? 0.f : cbelow(c, hi) - cbelow(c, lo + 1); }
    float eq(long t) const { return below(t + 1) - below(t); }
    float ceq(int c, long t) const { return cbelow(c, t + 1) - cbelow(c, t); }
    float from(long t) const { return (n > 0 ? pre[n - 1] : 0.f) - below(t); }
    float cfrom(int c, long t) const {
        u32 o0 = off[c], o1 = off[c + 1];
        return (o1 > o0 ? cpre[o1 - 1] : 0.f) - cbelow(c, t);
    }
};

// CUDA's lambdas in icm_order_pair, as functions.
template<typename FP>
inline float icm_rh_range(thread const IcmSide<FP>& R, int h1, int h2, long sh, float prh, long lo, long t) {
    return R.range(lo, t) - R.crange(h1, lo, t) - R.crange(h2, lo, t) + ((lo < sh && sh < t) ? prh : 0.f);
}
template<typename FP>
inline float icm_rh_eq(thread const IcmSide<FP>& R, int h1, int h2, long sh, float prh, long t) {
    return R.eq(t) - R.ceq(h1, t) - R.ceq(h2, t) + (sh == t ? prh : 0.f);
}

// (W, T) for hand (h1, h2) of strength sh over the interval (lo, hi).
template<typename FP>
inline void icm_order_pair(thread const IcmSide<FP>& Q, thread const IcmSide<FP>& R,
                           thread const IcmSide<FP>& U, thread const IcmSide<FP>& UT,
                           threadgroup const float* Pq, threadgroup const float* Pr, device const u32* rk,
                           int h1, int h2, long sh, long lo, long hi, thread float* W, thread float* T) {
#define inside(t) (lo < (t) && (t) < hi)
    float prh = Pr[h1 * 52 + h2], pqh = Pq[h1 * 52 + h2];
    float w = U.range(lo, hi) - U.crange(h1, lo, hi) - U.crange(h2, lo, hi);
    float t = UT.range(lo, hi) - UT.crange(h1, lo, hi) - UT.crange(h2, lo, hi);
    if (prh != 0.f && inside(sh)) {
        // r's own copy of h: its u and ut, as for any hand of r.
        w += prh * (Q.from(sh + 1) - Q.cfrom(h1, sh + 1) - Q.cfrom(h2, sh + 1));
        t += prh * (Q.eq(sh) - Q.ceq(h1, sh) - Q.ceq(h2, sh) + pqh);
    }
    if (hi < ICM_INF) {
        w -= Q.from(hi) * icm_rh_range(R, h1, h2, sh, prh, lo, hi);
        for (int c = 0; c < 52; c++) {
            if (c == h1 || c == h2) continue;
            float qa = Q.cfrom(c, hi);
            if (qa == 0.f) continue;
            float rb = R.crange(c, lo, hi);
            if (inside((long)rk[c * 52 + h1])) rb -= Pr[c * 52 + h1];
            if (inside((long)rk[c * 52 + h2])) rb -= Pr[c * 52 + h2];
            w += qa * rb;
        }
    }
    // a holds a card of h.
    for (int j = 0; j < 2; j++) {
        int hj = j == 0 ? h1 : h2;
        u32 o0 = Q.off[hj], o1 = Q.off[hj + 1];
        for (u32 e = o0; e < o1; e++) {
            u32 ps = Q.pos[e];
            long sa = Q.str[ps];
            if (!inside(sa)) continue;
            float wa = Q.cpre[e] - (e > o0 ? Q.cpre[e - 1] : 0.f);
            if (wa == 0.f) continue;
            w -= wa * icm_rh_range(R, h1, h2, sh, prh, lo, sa);
            t -= wa * icm_rh_eq(R, h1, h2, sh, prh, sa);
        }
    }
    if (pqh != 0.f && inside(sh)) {
        w += pqh * icm_rh_range(R, h1, h2, sh, prh, lo, sh);
        t += pqh * icm_rh_eq(R, h1, h2, sh, prh, sh);
    }
    // a pairs a card x of b with a card of h.
    for (int j = 0; j < 2; j++) {
        int hj = j == 0 ? h1 : h2;
        for (int x = 0; x < 52; x++) {
            if (x == h1 || x == h2) continue;
            float wa = Pq[x * 52 + hj];
            if (wa == 0.f) continue;
            long ta = rk[x * 52 + hj];
            if (!inside(ta)) continue;
            float rb = R.crange(x, lo, ta), re = R.ceq(x, ta);
            for (int k = 0; k < 2; k++) {
                int hk = k == 0 ? h1 : h2;
                long tb = rk[x * 52 + hk];
                if (lo < tb && tb < ta) rb -= Pr[x * 52 + hk];
                if (tb == ta) re -= Pr[x * 52 + hk];
            }
            w += wa * rb;
            t += wa * re;
        }
    }
#undef inside
    *W = w;
    *T = t;
}

struct IcmOrderArgs {
    device const u32* nodes; int start; int count; int p;
    device const int* node_class; device const float* ocoef;
    device const int* node_river;
    device const u32* rsq; device const u32* rsr;
    device const float* reach_q_buf; device const float* reach_r_buf;
    device const u32* srt_offp; device const u32* srt_strp; device const u32* srt_idxp;
    device const u32* srt_offq; device const u32* srt_strq; device const u32* srt_idxq;
    device const u32* srt_offr; device const u32* srt_strr; device const u32* srt_idxr;
    device const u32* cpos_offq; device const u32* cposq;
    device const u32* cpos_offr; device const u32* cposr;
    device const u32* rank_pair;
    device const u32* c1p; device const u32* c2p;
    device const u32* c1q; device const u32* c2q;
    device const u32* c1r; device const u32* c2r;
    device const u32* cs; device float* cfv; int nh_q; int nh_r; int nh_max;
    // Metal: the spill layout's scratch (null: shared memory holds it all)
    // and its floats per threadgroup.
    device float* spill; int spill_stride;
};

template<typename FP>
inline void icm_order_one(constant IcmOrderArgs& A, int b, FP base,
                          threadgroup float* chunk_sum, threadgroup float* oc,
                          threadgroup u32* cqo, threadgroup u32* cro,
                          threadgroup float* sh, uint tid, uint tpg)
{
    device const u32* nodes = A.nodes; int start = A.start; int p = A.p;
    device const int* node_class = A.node_class; device const float* ocoef = A.ocoef;
    device const int* node_river = A.node_river;
    device const u32* rsq = A.rsq; device const u32* rsr = A.rsr;
    device const float* reach_q_buf = A.reach_q_buf; device const float* reach_r_buf = A.reach_r_buf;
    device const u32* srt_offp = A.srt_offp; device const u32* srt_strp = A.srt_strp; device const u32* srt_idxp = A.srt_idxp;
    device const u32* srt_offq = A.srt_offq; device const u32* srt_strq = A.srt_strq; device const u32* srt_idxq = A.srt_idxq;
    device const u32* srt_offr = A.srt_offr; device const u32* srt_strr = A.srt_strr; device const u32* srt_idxr = A.srt_idxr;
    device const u32* cpos_offq = A.cpos_offq; device const u32* cposq = A.cposq;
    device const u32* cpos_offr = A.cpos_offr; device const u32* cposr = A.cposr;
    device const u32* rank_pair = A.rank_pair;
    device const u32* c1p = A.c1p; device const u32* c2p = A.c2p;
    device const u32* c1q = A.c1q; device const u32* c2q = A.c2q;
    device const u32* c1r = A.c1r; device const u32* c2r = A.c2r;
    device const u32* cs = A.cs; device float* cfv = A.cfv;
    int nh_q = A.nh_q, nh_r = A.nh_r, nh_max = A.nh_max;

    u32 n = nodes[start + b];
    if (tid < 6) oc[tid] = ocoef[((u64)node_class[n] * 3 + p) * 6 + tid];
    SYNC;
    bool any = false;
    for (int k = 0; k < 6; k++) any |= oc[k] != 0.f;
    if (!any) return;
    int slot = node_river[n];
    device const float* rq = reach_q_buf + (u64)rsq[n] * nh_q;
    device const float* rr = reach_r_buf + (u64)rsr[n] * nh_r;
    device float* out = cfv + (u64)cs[n] * nh_max;
    u32 oq = srt_offq[slot], orr = srt_offr[slot], op = srt_offp[slot];
    int mq = srt_offq[slot + 1] - oq, mr = srt_offr[slot + 1] - orr, mp = srt_offp[slot + 1] - op;
    device const u32* strq = srt_strq + oq; device const u32* idxq = srt_idxq + oq;
    device const u32* strr = srt_strr + orr; device const u32* idxr = srt_idxr + orr;
    device const u32* cq_off = cpos_offq + (u64)slot * 53; device const u32* cr_off = cpos_offr + (u64)slot * 53;
    u32 cq_base = cq_off[0], cr_base = cr_off[0];
    device const u32* posq = cposq + cq_base;
    device const u32* posr = cposr + cr_base;
    device const u32* rk = rank_pair + (u64)slot * 2704;

    threadgroup float* Pq = sh;
    threadgroup float* Pr = Pq + 2704;
    FP preq = base;
    FP cpreq = preq + mq;
    FP prer = cpreq + 2 * mq;
    FP cprer = prer + mr;
    FP upre = cprer + 2 * mr;
    FP cupre = upre + mr;
    FP utpre = cupre + 2 * mr;
    FP cutpre = utpre + mr;

    for (int k = tid; k < 2 * 2704; k += tpg) sh[k] = 0.f;
    for (int k = tid; k < 53; k += tpg) { cqo[k] = cq_off[k] - cq_base; cro[k] = cr_off[k] - cr_base; }
    SYNC_ALL;
    for (int k = tid; k < mq; k += tpg) {
        u32 j = idxq[k];
        float w = rq[j];
        preq[k] = w;
        if (w != 0.f) { u32 a = c1q[j], c = c2q[j]; Pq[a * 52 + c] = w; Pq[c * 52 + a] = w; }
    }
    for (int k = tid; k < mr; k += tpg) {
        u32 j = idxr[k];
        float w = rr[j];
        prer[k] = w;
        if (w != 0.f) { u32 a = c1r[j], c = c2r[j]; Pr[a * 52 + c] = w; Pr[c * 52 + a] = w; }
    }
    SYNC_ALL;
    for (int t = tid; t < 104; t += tpg) {
        int c = t % 52;
        bool isq = t < 52;
        threadgroup const u32* off = isq ? cqo : cro;
        device const u32* pos = isq ? posq : posr;
        FP raw = isq ? preq : prer;
        FP dst = isq ? cpreq : cprer;
        float acc = 0.f;
        for (u32 e = off[c]; e < off[c + 1]; e++) { acc += raw[pos[e]]; dst[e] = acc; }
    }
    SYNC_ALL;
    block_scan(preq, mq, chunk_sum, tid, tpg);
    block_scan(prer, mr, chunk_sum, tid, tpg);
    if (mq == 0 || mr == 0 || preq[mq - 1] == 0.f || prer[mr - 1] == 0.f) return;
    IcmSide<FP> Q = { strq, mq, preq, posq, cqo, cpreq };
    IcmSide<FP> R = { strr, mr, prer, posr, cro, cprer };
    // Per hand b of r: reach times the q mass above b (u) and tied with b
    // (ut), avoiding b's cards.
    for (int k = tid; k < mr; k += tpg) {
        u32 j = idxr[k];
        float w = rr[j];
        long s = strr[k];
        int b1 = c1r[j], b2 = c2r[j];
        float u = 0.f, ut = 0.f;
        if (w != 0.f) {
            u = w * (Q.from(s + 1) - Q.cfrom(b1, s + 1) - Q.cfrom(b2, s + 1));
            ut = w * (Q.eq(s) - Q.ceq(b1, s) - Q.ceq(b2, s) + Pq[b1 * 52 + b2]);
        }
        upre[k] = u;
        utpre[k] = ut;
    }
    SYNC_ALL;
    for (int t = tid; t < 104; t += tpg) {
        int c = t % 52;
        bool isu = t < 52;
        FP raw = isu ? upre : utpre;
        FP dst = isu ? cupre : cutpre;
        float acc = 0.f;
        for (u32 e = cro[c]; e < cro[c + 1]; e++) { acc += raw[posr[e]]; dst[e] = acc; }
    }
    SYNC_ALL;
    block_scan(upre, mr, chunk_sum, tid, tpg);
    block_scan(utpre, mr, chunk_sum, tid, tpg);
    IcmSide<FP> U = { strr, mr, upre, posr, cro, cupre };
    IcmSide<FP> UT = { strr, mr, utpre, posr, cro, cutpre };

    for (int k = tid; k < mp; k += tpg) {
        u32 i = srt_idxp[op + k];
        long s = srt_strp[op + k];
        int h1 = c1p[i], h2 = c2p[i];
        float v = 0.f, W, T;
        if (oc[0] != 0.f || oc[1] != 0.f) {
            icm_order_pair(Q, R, U, UT, Pq, Pr, rk, h1, h2, s, s, ICM_INF, &W, &T);
            v += oc[0] * W + oc[1] * T;
        }
        if (oc[2] != 0.f || oc[3] != 0.f) {
            icm_order_pair(Q, R, U, UT, Pq, Pr, rk, h1, h2, s, -1, s, &W, &T);
            v += oc[2] * W + oc[3] * T;
        }
        if (oc[4] != 0.f || oc[5] != 0.f) {
            icm_order_pair(Q, R, U, UT, Pq, Pr, rk, h1, h2, s, -1, ICM_INF, &W, &T);
            v += oc[4] * W + oc[5] * T;
        }
        out[i] += v;
    }
}

kernel void mw_icm_order(constant IcmOrderArgs& A [[buffer(0)]],
                         threadgroup float* sh [[threadgroup(0)]], TG)
{
    threadgroup float chunk_sum[257];
    threadgroup float oc[6];
    threadgroup u32 cqo[53], cro[53];
    for (int b = tg; b < A.count; b += ntg) {
        SYNC_ALL;
        if (A.spill) {
            icm_order_one(A, b, A.spill + (u64)tg * A.spill_stride, chunk_sum, oc, cqo, cro, sh, tid, tpg);
        } else {
            icm_order_one(A, b, sh + 2 * 2704, chunk_sum, oc, cqo, cro, sh, tid, tpg);
        }
    }
}
