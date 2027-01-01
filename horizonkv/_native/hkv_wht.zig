//! HorizonKV Native Zig Fast Walsh-Hadamard & Low-Bit Quantization Kernels (`hkv_wht.zig`)
//!
//! Shared native core for HorizonKV (C ABI via `hkv_native.zig`) and TensorFold (`@import`).
//! Implements zero-allocation, SIMD-accelerated randomized Fast Walsh-Hadamard Transform
//! (`O(d log d)` additions/subtractions, zero multiplications in butterfly passes) and
//! optimal Gaussian Lloyd-Max 2-bit / 3-bit / 4-bit scalar quantization with optional
//! 1-bit QJL unbiased inner-product residual coding.
//!
//! Mathematical invariance:
//!   Let Q = (1 / sqrt(d)) * H_d * diag(s), where s in {-1, +1}^d is a deterministic
//!   Rademacher sign vector. Since Q^T Q = I_d:
//!     - <Q q, Q k> = <q, k> exactly (attention scores unchanged before quantization)
//!     - sum_i alpha_i v_i = Q^T (sum_i alpha_i (Q v_i)) (invert WHT ONCE on attention output!)
//!   Rotating KV channels eliminates heavy-tailed outlier channels (kurtosis -> ~3), making
//!   2-bit / 3-bit / 4-bit cold NVMe KV storage 2x-4x smaller than int8 (4x-8x smaller than fp16).

const std = @import("std");
const mem = std.mem;
const math = std.math;

pub const WHT_ABI_VERSION: c_int = 1;

// Optimal symmetric Lloyd-Max quantization centroids for N(0, 1)
// 2-bit (4 levels): MSE = 0.1175, SNR = 9.30 dB
pub const LLOYD_2BIT: [4]f32 = .{
    -1.5104176, -0.4527800, 0.4527800, 1.5104176,
};
pub const THRESH_2BIT: [3]f32 = .{
    -0.9815988, 0.0, 0.9815988,
};

// 3-bit (8 levels): MSE = 0.0345, SNR = 14.62 dB
pub const LLOYD_3BIT: [8]f32 = .{
    -2.1519457, -1.3439093, -0.7560052, -0.2450942,
    0.2450942,  0.7560052,  1.3439093,  2.1519457,
};
pub const THRESH_3BIT: [7]f32 = .{
    -1.7479275, -1.0499572, -0.5005497, 0.0,
    0.5005497,  1.0499572,  1.7479275,
};

// 4-bit (16 levels): MSE = 0.0095, SNR = 20.22 dB
pub const LLOYD_4BIT: [16]f32 = .{
    -2.732589, -2.069015, -1.618048, -1.256157,
    -0.942343, -0.656756, -0.388049, -0.128400,
    0.128400,  0.388049,  0.656756,  0.942343,
    1.256157,  1.618048,  2.069015,  2.732589,
};
pub const THRESH_4BIT: [15]f32 = .{
    -2.400802, -1.843531, -1.437102, -1.099250,
    -0.799550, -0.522403, -0.258225, 0.0,
    0.258225,  0.522403,  0.799550,  1.099250,
    1.437102,  1.843531,  2.400802,
};

const Vec4f = @Vector(4, f32);

inline fn isPowerOfTwo(n: usize) bool {
    return n > 0 and (n & (n - 1)) == 0;
}

/// Deterministic splitmix64 Rademacher sign (+1.0 or -1.0) for coordinate `idx` and `seed`.
pub inline fn rademacherSign(seed: u64, idx: usize) f32 {
    var z: u64 = seed +% (@as(u64, @intCast(idx)) *% 0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)) *% 0xBF58476D1CE4E5B9;
    z = (z ^ (z >> 27)) *% 0x94D049BB133111EB;
    z = z ^ (z >> 31);
    return if ((z & 1) == 0) 1.0 else -1.0;
}

/// In-place normalized Fast Walsh-Hadamard Transform (self-inverse: H_d * H_d = I_d).
/// Requires `isPowerOfTwo(vec.len)`.
pub fn fwhtInplace(vec: []f32) void {
    const d = vec.len;
    if (d <= 1) return;

    // Butterfly stage 1 (stride 1)
    var i: usize = 0;
    while (i < d) : (i += 2) {
        const a = vec[i];
        const b = vec[i + 1];
        vec[i] = a + b;
        vec[i + 1] = a - b;
    }
    if (d >= 4) {
        // Butterfly stage 2 (stride 2)
        i = 0;
        while (i < d) : (i += 4) {
            const a0 = vec[i];
            const a1 = vec[i + 1];
            const b0 = vec[i + 2];
            const b1 = vec[i + 3];
            vec[i] = a0 + b0;
            vec[i + 1] = a1 + b1;
            vec[i + 2] = a0 - b0;
            vec[i + 3] = a1 - b1;
        }
    }
    // Butterfly stages >= 4 vectorized with @Vector(4, f32)
    var half: usize = 4;
    while (half < d) : (half <<= 1) {
        const step = half << 1;
        i = 0;
        while (i < d) : (i += step) {
            var j: usize = 0;
            while (j < half) : (j += 4) {
                const va: Vec4f = vec[i + j ..][0..4].*;
                const vb: Vec4f = vec[i + j + half ..][0..4].*;
                vec[i + j ..][0..4].* = va + vb;
                vec[i + j + half ..][0..4].* = va - vb;
            }
        }
    }

    const inv_sqrt_d: f32 = @floatCast(1.0 / @sqrt(@as(f64, @floatFromInt(d))));
    const vs: Vec4f = @splat(inv_sqrt_d);
    i = 0;
    while (i + 4 <= d) : (i += 4) {
        const v: Vec4f = vec[i..][0..4].*;
        vec[i..][0..4].* = v * vs;
    }
    while (i < d) : (i += 1) {
        vec[i] *= inv_sqrt_d;
    }
}

/// Forward randomized Hadamard transform: `y = H_d * diag(s) * x`.
pub fn forwardRhtInplace(vec: []f32, seed: u64) void {
    for (vec, 0..) |*v, idx| {
        v.* *= rademacherSign(seed, idx);
    }
    fwhtInplace(vec);
}

/// Inverse randomized Hadamard transform: `x = diag(s) * H_d * y` (exact inverse of `forwardRhtInplace`).
pub fn inverseRhtInplace(vec: []f32, seed: u64) void {
    fwhtInplace(vec);
    for (vec, 0..) |*v, idx| {
        v.* *= rademacherSign(seed, idx);
    }
}

inline fn quantizeScalar2(x: f32) u8 {
    if (x < THRESH_2BIT[1]) {
        return if (x < THRESH_2BIT[0]) 0 else 1;
    } else {
        return if (x < THRESH_2BIT[2]) 2 else 3;
    }
}

inline fn quantizeScalar3(x: f32) u8 {
    var lo: usize = 0;
    var hi: usize = 7;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (x < THRESH_3BIT[mid]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return @intCast(lo);
}

inline fn quantizeScalar4(x: f32) u8 {
    var lo: usize = 0;
    var hi: usize = 15;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (x < THRESH_4BIT[mid]) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    return @intCast(lo);
}

inline fn writeF16Le(dst: [*]u8, val: f32) void {
    const h: f16 = @floatCast(val);
    const bits: u16 = @bitCast(h);
    mem.writeInt(u16, dst[0..2], bits, .little);
}

inline fn readF16Le(src: [*]const u8) f32 {
    const bits = mem.readInt(u16, src[0..2], .little);
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

/// Packed bytes per row for `bits` in {2, 3, 4} (power-of-2 `dim >= 8`).
pub fn packedPayloadBytes(dim: usize, bits: u8) usize {
    return (dim * @as(usize, bits) + 7) / 8;
}

/// Quantize `n_rows` vectors of power-of-2 dimension `dim` with RHT + Lloyd-Max `bits` in {2, 3, 4}.
/// Optionally appends 1-bit QJL sign sketch (`dim / 8` bytes + `f16` residual norm) when `with_qjl != 0`.
///
/// Record layout per row:
///   - `2B f16_le`: RMS scale `sigma = sqrt(mean(x^2))`
///   - `packedPayloadBytes(dim, bits)` bytes: packed little-endian `bits`-bit codes
///   - If `with_qjl != 0`: `2B f16_le` residual L2 norm `||r||_2` + `dim / 8` bytes packed QJL sign bits
pub fn quantizeRhtBatch(
    in_f32: []const f32,
    n_rows: usize,
    dim: usize,
    bits: u8,
    seed: u64,
    with_qjl: bool,
    qjl_seed: u64,
    out_bytes: []u8,
) c_int {
    if (n_rows == 0) return 0;
    if (!isPowerOfTwo(dim) or dim < 8 or dim > 4096) return -1;
    if (bits != 2 and bits != 3 and bits != 4) return -1;
    if (in_f32.len < n_rows * dim) return -1;

    const payload_b = packedPayloadBytes(dim, bits);
    const qjl_sign_b: usize = if (with_qjl) dim / 8 else 0;
    const rec_stride: usize = 2 + payload_b + (if (with_qjl) 2 + qjl_sign_b else 0);
    if (out_bytes.len < n_rows * rec_stride) return -1;

    var rot_buf: [4096]f32 = undefined;
    var res_buf: [4096]f32 = undefined;
    const rot = rot_buf[0..dim];
    const res = res_buf[0..dim];

    var row: usize = 0;
    while (row < n_rows) : (row += 1) {
        const src = in_f32[row * dim ..][0..dim];
        @memcpy(rot, src);
        forwardRhtInplace(rot, seed);

        // Compute RMS sigma = ||rot||_2 / sqrt(dim)
        var s2: f64 = 0.0;
        for (rot) |v| {
            s2 += @as(f64, v) * @as(f64, v);
        }
        const sigma_raw: f32 = @floatCast(@sqrt(s2 / @as(f64, @floatFromInt(dim))));
        const sigma_h: f16 = @floatCast(if (sigma_raw < 1e-7) @as(f32, 1e-7) else sigma_raw);
        const sigma: f32 = @floatCast(sigma_h);
        const inv_sigma: f32 = 1.0 / sigma;

        const dst = out_bytes[row * rec_stride ..][0..rec_stride];
        writeF16Le(dst.ptr, sigma);
        const code_dst = dst[2 .. 2 + payload_b];
        @memset(code_dst, 0);

        var r2: f64 = 0.0;
        if (bits == 2) {
            var j: usize = 0;
            while (j < dim) : (j += 4) {
                const c0 = quantizeScalar2(rot[j] * inv_sigma);
                const c1 = quantizeScalar2(rot[j + 1] * inv_sigma);
                const c2 = quantizeScalar2(rot[j + 2] * inv_sigma);
                const c3 = quantizeScalar2(rot[j + 3] * inv_sigma);
                code_dst[j >> 2] = c0 | (c1 << 2) | (c2 << 4) | (c3 << 6);
                if (with_qjl) {
                    const e0 = rot[j] - LLOYD_2BIT[c0] * sigma;
                    const e1 = rot[j + 1] - LLOYD_2BIT[c1] * sigma;
                    const e2 = rot[j + 2] - LLOYD_2BIT[c2] * sigma;
                    const e3 = rot[j + 3] - LLOYD_2BIT[c3] * sigma;
                    res[j] = e0;
                    res[j + 1] = e1;
                    res[j + 2] = e2;
                    res[j + 3] = e3;
                    r2 += @as(f64, e0) * e0 + @as(f64, e1) * e1 + @as(f64, e2) * e2 + @as(f64, e3) * e3;
                }
            }
        } else if (bits == 4) {
            var j: usize = 0;
            while (j < dim) : (j += 2) {
                const c0 = quantizeScalar4(rot[j] * inv_sigma);
                const c1 = quantizeScalar4(rot[j + 1] * inv_sigma);
                code_dst[j >> 1] = c0 | (c1 << 4);
                if (with_qjl) {
                    const e0 = rot[j] - LLOYD_4BIT[c0] * sigma;
                    const e1 = rot[j + 1] - LLOYD_4BIT[c1] * sigma;
                    res[j] = e0;
                    res[j + 1] = e1;
                    r2 += @as(f64, e0) * e0 + @as(f64, e1) * e1;
                }
            }
        } else {
            // 3-bit packing: 8 values -> 24 bits -> 3 bytes
            var j: usize = 0;
            var boff: usize = 0;
            while (j < dim) : ({
                j += 8;
                boff += 3;
            }) {
                var acc: u32 = 0;
                var k: usize = 0;
                while (k < 8) : (k += 1) {
                    const ck = quantizeScalar3(rot[j + k] * inv_sigma);
                    acc |= (@as(u32, ck) << @intCast(3 * k));
                    if (with_qjl) {
                        const ek = rot[j + k] - LLOYD_3BIT[ck] * sigma;
                        res[j + k] = ek;
                        r2 += @as(f64, ek) * ek;
                    }
                }
                code_dst[boff] = @intCast(acc & 0xFF);
                code_dst[boff + 1] = @intCast((acc >> 8) & 0xFF);
                code_dst[boff + 2] = @intCast((acc >> 16) & 0xFF);
            }
        }

        if (with_qjl) {
            const rnorm: f32 = @floatCast(@sqrt(r2));
            const qjl_off = 2 + payload_b;
            writeF16Le(dst.ptr + qjl_off, rnorm);
            // Project residual via second Rademacher-Hadamard transform and pack sign bits
            forwardRhtInplace(res, qjl_seed);
            const sign_dst = dst[qjl_off + 2 .. qjl_off + 2 + qjl_sign_b];
            var b_idx: usize = 0;
            while (b_idx < qjl_sign_b) : (b_idx += 1) {
                var byte: u8 = 0;
                var bit: usize = 0;
                while (bit < 8) : (bit += 1) {
                    if (res[b_idx * 8 + bit] >= 0.0) {
                        byte |= (@as(u8, 1) << @intCast(bit));
                    }
                }
                sign_dst[b_idx] = byte;
            }
        }
    }
    return 0;
}

/// Dequantize `n_rows` packed RHT records back to original space (or rotated space if `invert_rht == false`).
/// Note: when scoring queries or accumulating V, staying in rotated space avoids per-token inverse WHT!
pub fn dequantizeRhtBatch(
    in_bytes: []const u8,
    n_rows: usize,
    dim: usize,
    bits: u8,
    seed: u64,
    with_qjl: bool,
    invert_rht: bool,
    out_f32: []f32,
) c_int {
    if (n_rows == 0) return 0;
    if (!isPowerOfTwo(dim) or dim < 8 or dim > 4096) return -1;
    if (bits != 2 and bits != 3 and bits != 4) return -1;

    const payload_b = packedPayloadBytes(dim, bits);
    const qjl_sign_b: usize = if (with_qjl) dim / 8 else 0;
    const rec_stride: usize = 2 + payload_b + (if (with_qjl) 2 + qjl_sign_b else 0);
    if (in_bytes.len < n_rows * rec_stride or out_f32.len < n_rows * dim) return -1;

    var row: usize = 0;
    while (row < n_rows) : (row += 1) {
        const src = in_bytes[row * rec_stride ..][0..rec_stride];
        const sigma = readF16Le(src.ptr);
        const codes = src[2 .. 2 + payload_b];
        const dst = out_f32[row * dim ..][0..dim];

        if (bits == 2) {
            var j: usize = 0;
            while (j < dim) : (j += 4) {
                const b = codes[j >> 2];
                dst[j] = LLOYD_2BIT[b & 3] * sigma;
                dst[j + 1] = LLOYD_2BIT[(b >> 2) & 3] * sigma;
                dst[j + 2] = LLOYD_2BIT[(b >> 4) & 3] * sigma;
                dst[j + 3] = LLOYD_2BIT[(b >> 6) & 3] * sigma;
            }
        } else if (bits == 4) {
            var j: usize = 0;
            while (j < dim) : (j += 2) {
                const b = codes[j >> 1];
                dst[j] = LLOYD_4BIT[b & 0xF] * sigma;
                dst[j + 1] = LLOYD_4BIT[(b >> 4) & 0xF] * sigma;
            }
        } else {
            var j: usize = 0;
            var boff: usize = 0;
            while (j < dim) : ({
                j += 8;
                boff += 3;
            }) {
                const acc: u32 = @as(u32, codes[boff]) |
                    (@as(u32, codes[boff + 1]) << 8) |
                    (@as(u32, codes[boff + 2]) << 16);
                var k: usize = 0;
                while (k < 8) : (k += 1) {
                    const ck: usize = @intCast((acc >> @intCast(3 * k)) & 7);
                    dst[j + k] = LLOYD_3BIT[ck] * sigma;
                }
            }
        }
        if (invert_rht) {
            inverseRhtInplace(dst, seed);
        }
    }
    return 0;
}

/// Fast inner products `<q, k_i>` directly from packed RHT (+ optional unbiased 1-bit QJL residual)
/// records WITHOUT unpacking full float32 matrices!
///
/// For `with_qjl == true`:
///   E[ sqrt(pi / 2) / sqrt(d) * ||r||_2 * <Q_qjl q_rot, sign(Q_qjl r)> ] = <q_rot, r>
///   giving an unbiased estimator of the exact inner product `<q, k>`!
pub fn scoreRhtKeys(
    q_in: []const f32,
    n_queries: usize,
    dim: usize,
    in_bytes: []const u8,
    n_keys: usize,
    bits: u8,
    seed: u64,
    with_qjl: bool,
    qjl_seed: u64,
    out_scores: []f32,
) c_int {
    if (n_queries == 0 or n_keys == 0) return 0;
    if (!isPowerOfTwo(dim) or dim < 8 or dim > 4096) return -1;
    if (bits != 2 and bits != 3 and bits != 4) return -1;

    const payload_b = packedPayloadBytes(dim, bits);
    const qjl_sign_b: usize = if (with_qjl) dim / 8 else 0;
    const rec_stride: usize = 2 + payload_b + (if (with_qjl) 2 + qjl_sign_b else 0);
    if (q_in.len < n_queries * dim or in_bytes.len < n_keys * rec_stride or out_scores.len < n_queries * n_keys) {
        return -1;
    }

    const qjl_coeff: f32 = @floatCast(@sqrt(math.pi * 0.5) / @sqrt(@as(f64, @floatFromInt(dim))));

    var q_rot_buf: [4096]f32 = undefined;
    var q_qjl_buf: [4096]f32 = undefined;
    const q_rot = q_rot_buf[0..dim];
    const q_qjl = q_qjl_buf[0..dim];

    var qi: usize = 0;
    while (qi < n_queries) : (qi += 1) {
        @memcpy(q_rot, q_in[qi * dim ..][0..dim]);
        forwardRhtInplace(q_rot, seed);
        if (with_qjl) {
            @memcpy(q_qjl, q_rot);
            forwardRhtInplace(q_qjl, qjl_seed);
        }

        var ki: usize = 0;
        while (ki < n_keys) : (ki += 1) {
            const src = in_bytes[ki * rec_stride ..][0..rec_stride];
            const sigma = readF16Le(src.ptr);
            const codes = src[2 .. 2 + payload_b];
            var dot: f32 = 0.0;

            if (bits == 2) {
                var j: usize = 0;
                while (j < dim) : (j += 4) {
                    const b = codes[j >> 2];
                    const kv: Vec4f = .{
                        LLOYD_2BIT[b & 3],
                        LLOYD_2BIT[(b >> 2) & 3],
                        LLOYD_2BIT[(b >> 4) & 3],
                        LLOYD_2BIT[(b >> 6) & 3],
                    };
                    const qv: Vec4f = q_rot[j..][0..4].*;
                    dot += @reduce(.Add, qv * kv);
                }
            } else if (bits == 4) {
                var j: usize = 0;
                while (j < dim) : (j += 4) {
                    const b0 = codes[j >> 1];
                    const b1 = codes[(j >> 1) + 1];
                    const kv: Vec4f = .{
                        LLOYD_4BIT[b0 & 0xF],
                        LLOYD_4BIT[(b0 >> 4) & 0xF],
                        LLOYD_4BIT[b1 & 0xF],
                        LLOYD_4BIT[(b1 >> 4) & 0xF],
                    };
                    const qv: Vec4f = q_rot[j..][0..4].*;
                    dot += @reduce(.Add, qv * kv);
                }
            } else {
                var j: usize = 0;
                var boff: usize = 0;
                while (j < dim) : ({
                    j += 8;
                    boff += 3;
                }) {
                    const acc: u32 = @as(u32, codes[boff]) |
                        (@as(u32, codes[boff + 1]) << 8) |
                        (@as(u32, codes[boff + 2]) << 16);
                    const kv0: Vec4f = .{
                        LLOYD_3BIT[acc & 7],
                        LLOYD_3BIT[(acc >> 3) & 7],
                        LLOYD_3BIT[(acc >> 6) & 7],
                        LLOYD_3BIT[(acc >> 9) & 7],
                    };
                    const kv1: Vec4f = .{
                        LLOYD_3BIT[(acc >> 12) & 7],
                        LLOYD_3BIT[(acc >> 15) & 7],
                        LLOYD_3BIT[(acc >> 18) & 7],
                        LLOYD_3BIT[(acc >> 21) & 7],
                    };
                    const qv0: Vec4f = q_rot[j..][0..4].*;
                    const qv1: Vec4f = q_rot[j + 4 ..][0..4].*;
                    dot += @reduce(.Add, qv0 * kv0) + @reduce(.Add, qv1 * kv1);
                }
            }
            var total = dot * sigma;

            if (with_qjl) {
                const qjl_off = 2 + payload_b;
                const rnorm = readF16Le(src.ptr + qjl_off);
                if (rnorm > 0.0) {
                    const sign_src = src[qjl_off + 2 .. qjl_off + 2 + qjl_sign_b];
                    var sdot: f32 = 0.0;
                    var b_idx: usize = 0;
                    while (b_idx < qjl_sign_b) : (b_idx += 1) {
                        const sb = sign_src[b_idx];
                        const base = b_idx * 8;
                        const s0: Vec4f = .{
                            if ((sb & 1) != 0) 1.0 else -1.0,
                            if ((sb & 2) != 0) 1.0 else -1.0,
                            if ((sb & 4) != 0) 1.0 else -1.0,
                            if ((sb & 8) != 0) 1.0 else -1.0,
                        };
                        const s1: Vec4f = .{
                            if ((sb & 16) != 0) 1.0 else -1.0,
                            if ((sb & 32) != 0) 1.0 else -1.0,
                            if ((sb & 64) != 0) 1.0 else -1.0,
                            if ((sb & 128) != 0) 1.0 else -1.0,
                        };
                        const qq0: Vec4f = q_qjl[base..][0..4].*;
                        const qq1: Vec4f = q_qjl[base + 4 ..][0..4].*;
                        sdot += @reduce(.Add, qq0 * s0) + @reduce(.Add, qq1 * s1);
                    }
                    total += qjl_coeff * rnorm * sdot;
                }
            }
            out_scores[qi * n_keys + ki] = total;
        }
    }
    return 0;
}

// ---------------------------------------------------------------------------
// C ABI Exports
// ---------------------------------------------------------------------------

pub export fn hkv_wht_abi_version() c_int {
    return WHT_ABI_VERSION;
}

pub export fn hkv_wht_rht_forward(
    data_opt: ?[*]f32,
    n_rows: usize,
    dim: usize,
    seed: u64,
) c_int {
    if (n_rows == 0) return 0;
    const ptr = data_opt orelse return -1;
    if (!isPowerOfTwo(dim) or dim < 2 or dim > 4096) return -1;
    var r: usize = 0;
    while (r < n_rows) : (r += 1) {
        forwardRhtInplace(ptr[r * dim ..][0..dim], seed);
    }
    return 0;
}

pub export fn hkv_wht_rht_inverse(
    data_opt: ?[*]f32,
    n_rows: usize,
    dim: usize,
    seed: u64,
) c_int {
    if (n_rows == 0) return 0;
    const ptr = data_opt orelse return -1;
    if (!isPowerOfTwo(dim) or dim < 2 or dim > 4096) return -1;
    var r: usize = 0;
    while (r < n_rows) : (r += 1) {
        inverseRhtInplace(ptr[r * dim ..][0..dim], seed);
    }
    return 0;
}

pub export fn hkv_wht_quantize_batch(
    in_f32_opt: ?[*]const f32,
    n_rows: usize,
    dim: usize,
    bits: c_int,
    seed: u64,
    with_qjl: c_int,
    qjl_seed: u64,
    out_bytes_opt: ?[*]u8,
    out_len: usize,
) c_int {
    if (n_rows == 0) return 0;
    const in_ptr = in_f32_opt orelse return -1;
    const out_ptr = out_bytes_opt orelse return -1;
    if (bits != 2 and bits != 3 and bits != 4) return -1;
    const total_in = math.mul(usize, n_rows, dim) catch return -1;
    return quantizeRhtBatch(
        in_ptr[0..total_in],
        n_rows,
        dim,
        @intCast(bits),
        seed,
        with_qjl != 0,
        qjl_seed,
        out_ptr[0..out_len],
    );
}

pub export fn hkv_wht_dequantize_batch(
    in_bytes_opt: ?[*]const u8,
    in_len: usize,
    n_rows: usize,
    dim: usize,
    bits: c_int,
    seed: u64,
    with_qjl: c_int,
    invert_rht: c_int,
    out_f32_opt: ?[*]f32,
) c_int {
    if (n_rows == 0) return 0;
    const in_ptr = in_bytes_opt orelse return -1;
    const out_ptr = out_f32_opt orelse return -1;
    if (bits != 2 and bits != 3 and bits != 4) return -1;
    const total_out = math.mul(usize, n_rows, dim) catch return -1;
    return dequantizeRhtBatch(
        in_ptr[0..in_len],
        n_rows,
        dim,
        @intCast(bits),
        seed,
        with_qjl != 0,
        invert_rht != 0,
        out_ptr[0..total_out],
    );
}

pub export fn hkv_wht_score_keys(
    q_in_opt: ?[*]const f32,
    n_queries: usize,
    dim: usize,
    in_bytes_opt: ?[*]const u8,
    in_len: usize,
    n_keys: usize,
    bits: c_int,
    seed: u64,
    with_qjl: c_int,
    qjl_seed: u64,
    out_scores_opt: ?[*]f32,
) c_int {
    if (n_queries == 0 or n_keys == 0) return 0;
    const q_ptr = q_in_opt orelse return -1;
    const in_ptr = in_bytes_opt orelse return -1;
    const out_ptr = out_scores_opt orelse return -1;
    if (bits != 2 and bits != 3 and bits != 4) return -1;
    const q_tot = math.mul(usize, n_queries, dim) catch return -1;
    const s_tot = math.mul(usize, n_queries, n_keys) catch return -1;
    return scoreRhtKeys(
        q_ptr[0..q_tot],
        n_queries,
        dim,
        in_ptr[0..in_len],
        n_keys,
        @intCast(bits),
        seed,
        with_qjl != 0,
        qjl_seed,
        out_ptr[0..s_tot],
    );
}
