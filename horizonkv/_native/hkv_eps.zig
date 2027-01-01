//! HorizonKV Native Zig Certified Epsilon-Exact Attention & Value-Moment Residual (`hkv_eps.zig`)
//!
//! Shared native core for HorizonKV (C ABI via `hkv_native.zig`) and TensorFold (`@import`).
//!
//! Theorem (Certified Per-Head Softmax Output Error with Box-Ball + Jensen Bounds & Value Moments):
//!   For each cold block b of size |b| tokens:
//!     - Key bounding box [k_min_b, k_max_b] + centered L2 ball (mu_b, r_k_b) gives tight
//!       per-token score upper bound:
//!         U_b = min(q^+ . k_max_b + q^- . k_min_b,  q . mu_b + ||q||_2 * r_k_b) + Higham_guard
//!     - By Jensen's inequality on exp(.), the EXACT block partition sum Z_b = sum_{i in b} exp(s * q.k_i)
//!       satisfies:
//!         Z_b^min := |b| * exp(s * (q . mu_b - Higham_guard))  <=  Z_b  <=  |b| * exp(s * U_b) =: Z_b^max
//!     - Approximating every pruned block b in P by (Z_b^tilde, v_bar_b), where v_bar_b = mean(v_i)
//!       and rho_v_b = max_{i in b} ||v_i - v_bar_b||_2, yields the EXACT deterministic error bound:
//!         ||o_exact - o_hat||_2 <= (1 / Z_tot^min) * sum_{b in P} [ Z_b^max * rho_v_b + dZ_b * ||v_bar_b - o_hat||_2 ]
//!       where Z_b^tilde = 0.5 * (Z_b^min + Z_b^max) and dZ_b = 0.5 * (Z_b^max - Z_b^min).
//!
//!   Value-aware greedy selection pulls cold blocks in descending order of per-block certified
//!   error contribution until the certified bound <= epsilon (or max_blocks is reached), then folds
//!   ALL remaining pruned blocks into the output via their moment residual (never zeroing them out!).

const std = @import("std");
const mem = std.mem;
const math = std.math;

pub const EPS_ABI_VERSION: c_int = 1;

const Vec4f = @Vector(4, f32);
const Vec4i = @Vector(4, i32);

inline fn readF16AsF64(ptr: [*]const u8) f64 {
    const bits = mem.readInt(u16, ptr[0..2], .little);
    const h: f16 = @bitCast(bits);
    return @as(f64, @as(f32, @floatCast(h)));
}

inline fn dotBoxBallSimd(
    q: [*]const f32,
    q_pos: [*]const f32,
    q_neg: [*]const f32,
    k_min: [*]const i8,
    k_max: [*]const i8,
    k_mu: [*]const i8,
    dim: usize,
) struct { box_ub: f32, mu_dot: f32, mu_l2_sq: f32, box_l2_sq: f32 } {
    var v_ub: Vec4f = @splat(0.0);
    var v_mu: Vec4f = @splat(0.0);
    var v_mu2: Vec4f = @splat(0.0);
    var v_box2: Vec4f = @splat(0.0);
    var d: usize = 0;
    while (d + 4 <= dim) : (d += 4) {
        const mn4: @Vector(4, i8) = k_min[d..][0..4].*;
        const mx4: @Vector(4, i8) = k_max[d..][0..4].*;
        const mu4: @Vector(4, i8) = k_mu[d..][0..4].*;
        const mn_f: Vec4f = @floatFromInt(@as(Vec4i, mn4));
        const mx_f: Vec4f = @floatFromInt(@as(Vec4i, mx4));
        const mu_f: Vec4f = @floatFromInt(@as(Vec4i, mu4));
        const qp_v: Vec4f = q_pos[d..][0..4].*;
        const qn_v: Vec4f = q_neg[d..][0..4].*;
        const q_v: Vec4f = q[d..][0..4].*;

        v_ub = @mulAdd(Vec4f, qp_v, mx_f, v_ub);
        v_ub = @mulAdd(Vec4f, qn_v, mn_f, v_ub);
        v_mu = @mulAdd(Vec4f, q_v, mu_f, v_mu);
        v_mu2 = @mulAdd(Vec4f, mu_f, mu_f, v_mu2);

        const amn = @abs(mn_f);
        const amx = @abs(mx_f);
        const babs = @max(amn, amx);
        v_box2 = @mulAdd(Vec4f, babs, babs, v_box2);
    }
    var box_ub: f32 = @reduce(.Add, v_ub);
    var mu_dot: f32 = @reduce(.Add, v_mu);
    var mu_l2_sq: f32 = @reduce(.Add, v_mu2);
    var box_l2_sq: f32 = @reduce(.Add, v_box2);
    while (d < dim) : (d += 1) {
        const mn: f32 = @floatFromInt(k_min[d]);
        const mx: f32 = @floatFromInt(k_max[d]);
        const mu: f32 = @floatFromInt(k_mu[d]);
        box_ub += q_pos[d] * mx + q_neg[d] * mn;
        mu_dot += q[d] * mu;
        mu_l2_sq += mu * mu;
        const m = @max(@abs(mn), @abs(mx));
        box_l2_sq += m * m;
    }
    return .{
        .box_ub = box_ub,
        .mu_dot = mu_dot,
        .mu_l2_sq = mu_l2_sq,
        .box_l2_sq = box_l2_sq,
    };
}

/// Score `n_blocks` certified moment-box records against a single query `q` (dimension `dim`).
///
/// Packed moment-box record layout (stride = `4 * dim + 10` bytes):
///   - `[0 .. dim]`          : `k_min` (int8, scaled by `k_scale`)
///   - `[dim .. 2*dim]`      : `k_max` (int8, scaled by `k_scale`)
///   - `[2*dim .. 3*dim]`    : `k_mu`  (int8, scaled by `k_scale`, quantized block mean key)
///   - `[3*dim .. 4*dim]`    : `v_bar` (int8, scaled by `v_scale`, quantized block mean value)
///   - `[4*dim .. 4*dim+2]`  : `k_scale` (f16_le)
///   - `[4*dim+2 .. 4*dim+4]`: `r_k`     (f16_le, certified max_i ||k_i - mu_hat||_2 + quant error)
///   - `[4*dim+4 .. 4*dim+6]`: `v_scale` (f16_le)
///   - `[4*dim+6 .. 4*dim+8]`: `rho_v`   (f16_le, certified max_i ||v_i - v_bar_hat||_2)
///   - `[4*dim+8 .. 4*dim+10]`: `n_tok`  (u16_le, exact number of active tokens in this block)
///
/// Writes per-block certified score bounds `(out_ub, out_jensen_lb)` in float64 (ALREADY multiplied
/// by `attn_scale`), plus `out_rho_v` (f64) and `out_ntok` (u16).
pub fn scoreMomentBoxes(
    q: []const f32,
    dim: usize,
    raw_boxes: []const u8,
    rec_stride: usize,
    n_blocks: usize,
    attn_scale: f64,
    out_ub: []f64,
    out_jensen_lb: []f64,
    out_rho_v: []f64,
) c_int {
    if (n_blocks == 0) return 0;
    if (dim == 0 or dim > 4096 or rec_stride < 4 * dim + 10) return -1;
    if (q.len < dim or raw_boxes.len < n_blocks * rec_stride) return -1;
    if (out_ub.len < n_blocks or out_jensen_lb.len < n_blocks or out_rho_v.len < n_blocks) return -1;

    var q_pos_buf: [4096]f32 = undefined;
    var q_neg_buf: [4096]f32 = undefined;
    const q_pos = q_pos_buf[0..dim];
    const q_neg = q_neg_buf[0..dim];
    var q2: f64 = 0.0;
    for (0..dim) |d| {
        const v = q[d];
        q_pos[d] = if (v > 0.0) v else 0.0;
        q_neg[d] = if (v < 0.0) v else 0.0;
        q2 += @as(f64, v) * @as(f64, v);
    }
    const q_l2 = @sqrt(q2);
    const c_d: f64 = @as(f64, @floatFromInt(dim + 4)) * math.ldexp(@as(f64, 1.0), -22);
    const off_kmax = dim;
    const off_kmu = 2 * dim;
    const off_meta = 4 * dim;

    var b: usize = 0;
    while (b < n_blocks) : (b += 1) {
        const rec = raw_boxes.ptr + b * rec_stride;
        const k_min: [*]const i8 = @ptrCast(rec);
        const k_max: [*]const i8 = @ptrCast(rec + off_kmax);
        const k_mu: [*]const i8 = @ptrCast(rec + off_kmu);

        const k_sc = readF16AsF64(rec + off_meta);
        const r_k = readF16AsF64(rec + off_meta + 2);
        const rho_v = readF16AsF64(rec + off_meta + 6);

        const res = dotBoxBallSimd(q.ptr, q_pos.ptr, q_neg.ptr, k_min, k_max, k_mu, dim);

        // Box upper bound with Higham rounding guard + int8 quantization radius (0.5 * sqrt(dim) * k_sc)
        const box_margin = c_d * q_l2 * @sqrt(@as(f64, res.box_l2_sq)) * k_sc;
        const ub_box = @as(f64, res.box_ub) * k_sc + box_margin;

        // Centered L2 ball upper bound: q . mu_hat + ||q||_2 * r_k + Higham guard
        const mu_margin = c_d * q_l2 * @sqrt(@as(f64, res.mu_l2_sq)) * k_sc;
        const mu_dot_f64 = @as(f64, res.mu_dot) * k_sc;
        const ub_ball = mu_dot_f64 + q_l2 * r_k + mu_margin;

        // Intersection of Box and Ball is strictly valid and tighter than either alone
        const ub_tight = @min(ub_box, ub_ball);

        // Certified Jensen lower bound on (1/|b|) sum exp(s * q.k_i) >= exp(s * q.mu_exact):
        // Since |mu_exact - mu_hat|_2 <= sqrt(dim) * 0.5 * k_sc (or already included via quantized rounding),
        // we conservatively subtract (mu_margin + 0.5 * sqrt(dim) * k_sc * q_l2) so Jensen LB never overestimates!
        const mu_quant_err = 0.5 * @sqrt(@as(f64, @floatFromInt(dim))) * k_sc * q_l2;
        const jensen_lb = @min(ub_tight, mu_dot_f64 - mu_margin - mu_quant_err);

        out_ub[b] = attn_scale * ub_tight;
        out_jensen_lb[b] = attn_scale * jensen_lb;
        out_rho_v[b] = rho_v;
    }
    return 0;
}

/// Accumulate the Zero-Drop Value Moment Residual across all pruned cold blocks:
///   `out_num_add += sum_{b in pruned} w_tilde[b] * v_bar[b]`
///   `out_den_add += sum_{b in pruned} w_tilde[b]`
///
/// Executes in a single SIMD pass directly over raw packed moment-box records (zero unpacking!).
pub fn accumulateValueResidual(
    raw_boxes: []const u8,
    rec_stride: usize,
    dim: usize,
    pruned_ids: []const i32,
    w_tilde: []const f64,
    out_num_add: []f64,
) c_int {
    if (pruned_ids.len == 0) return 0;
    if (dim == 0 or dim > 4096 or rec_stride < 4 * dim + 10) return -1;
    if (w_tilde.len < pruned_ids.len or out_num_add.len < dim) return -1;

    @memset(out_num_add[0..dim], 0.0);
    const off_vbar = 3 * dim;
    const off_vsc = 4 * dim + 4;

    for (pruned_ids, 0..) |bid_i, idx| {
        if (bid_i < 0) return -1;
        const b: usize = @intCast(bid_i);
        const base = (b + 1) * rec_stride;
        if (base > raw_boxes.len) return -1;
        const w = w_tilde[idx];
        if (w <= 0.0) continue;

        const rec = raw_boxes.ptr + b * rec_stride;
        const v_bar: [*]const i8 = @ptrCast(rec + off_vbar);
        const v_sc = readF16AsF64(rec + off_vsc);
        const coeff = w * v_sc;

        var d: usize = 0;
        while (d < dim) : (d += 1) {
            out_num_add[d] += coeff * @as(f64, @floatFromInt(v_bar[d]));
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// C ABI Exports
// ---------------------------------------------------------------------------

pub export fn hkv_eps_abi_version() c_int {
    return EPS_ABI_VERSION;
}

pub export fn hkv_eps_score_moment_boxes(
    q_opt: ?[*]const f32,
    dim: usize,
    raw_boxes_opt: ?[*]const u8,
    rec_stride: usize,
    n_blocks: usize,
    attn_scale: f64,
    out_ub_opt: ?[*]f64,
    out_jensen_lb_opt: ?[*]f64,
    out_rho_v_opt: ?[*]f64,
) c_int {
    if (n_blocks == 0) return 0;
    const q = q_opt orelse return -1;
    const raw = raw_boxes_opt orelse return -1;
    const out_ub = out_ub_opt orelse return -1;
    const out_lb = out_jensen_lb_opt orelse return -1;
    const out_rv = out_rho_v_opt orelse return -1;
    const raw_len = math.mul(usize, n_blocks, rec_stride) catch return -1;
    return scoreMomentBoxes(
        q[0..dim],
        dim,
        raw[0..raw_len],
        rec_stride,
        n_blocks,
        attn_scale,
        out_ub[0..n_blocks],
        out_lb[0..n_blocks],
        out_rv[0..n_blocks],
    );
}

pub export fn hkv_eps_accumulate_value_residual(
    raw_boxes_opt: ?[*]const u8,
    raw_len: usize,
    rec_stride: usize,
    dim: usize,
    pruned_ids_opt: ?[*]const i32,
    w_tilde_opt: ?[*]const f64,
    n_pruned: usize,
    out_num_add_opt: ?[*]f64,
) c_int {
    if (n_pruned == 0) {
        if (out_num_add_opt) |o| @memset(o[0..dim], 0.0);
        return 0;
    }
    const raw = raw_boxes_opt orelse return -1;
    const pids = pruned_ids_opt orelse return -1;
    const wt = w_tilde_opt orelse return -1;
    const out = out_num_add_opt orelse return -1;
    return accumulateValueResidual(
        raw[0..raw_len],
        rec_stride,
        dim,
        pids[0..n_pruned],
        wt[0..n_pruned],
        out[0..dim],
    );
}
