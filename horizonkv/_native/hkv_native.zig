//! HorizonKV Native Zig Engine (`hkv_native.zig`)
//!
//! Shared native core for BOTH HorizonKV (Python via C ABI) and TensorFold (direct `@import`).
//! Zero external library dependencies (no OpenSSL/libcrypto required):
//!   1. Hardware-accelerated AES-256-GCM batch record AEAD via Zig stdlib
//!      `std.crypto.aead.aes_gcm.Aes256Gcm` (ARMv8 Crypto / x86-64 AES-NI+PCLMULQDQ),
//!      100% wire-exact with `horizonkv/crypto.py` (`[4B BE epoch | ciphertext | 16B tag]`),
//!      multi-threaded with `std.Thread`, anti-rollback epoch enforcement, and fail-closed
//!      `secureZero` on authentication failure.
//!   2. Multi-threaded POSIX `pread()` striping (up to 16 threads, 4 KiB sector-aligned chunks,
//!      zero Python GIL) for high-QD NVMe bandwidth on macOS and Linux.
//!   3. Zero-unpack `@Vector` SIMD float32 Higham-certified Super-Box and MLA DC-Box scoring
//!      directly over packed `int8` + hardware `f16` structured records.
//!
//! Build shared library (Zig 0.17+):
//!   zig build-lib -dynamic -OReleaseFast -mcpu=native -lc horizonkv/_native/hkv_native.zig

const std = @import("std");
const builtin = @import("builtin");
const crypto = std.crypto;
const Aes256Gcm = crypto.aead.aes_gcm.Aes256Gcm;
const mem = std.mem;
const math = std.math;
const Thread = std.Thread;

pub const radix = @import("hkv_radix.zig");
pub const wht = @import("hkv_wht.zig");
pub const eps_attn = @import("hkv_eps.zig");
comptime {
    _ = radix;
    _ = wht;
    _ = eps_attn;
}

extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;

const HEADER_BYTES: usize = 20; // 4-byte BE uint32 epoch + 16-byte GCM tag
const MAX_AEAD_THREADS: usize = 8;
const MAX_PREAD_THREADS: usize = 16;
const MAX_SCORE_THREADS: usize = 12;

// ---------------------------------------------------------------------------
// Public Capabilities & Version Exports
// ---------------------------------------------------------------------------

pub export fn hkv_native_version() c_int {
    return 600; // v0.6.0 (adds hkv_wht.zig RHT 2/3/4-bit + QJL & hkv_eps.zig certified eps-exact moment residual)
}

pub export fn hkv_has_simd() c_int {
    return switch (builtin.cpu.arch) {
        .aarch64, .aarch64_be, .x86_64 => 1,
        else => 0,
    };
}

pub export fn hkv_has_aead() c_int {
    return 1; // Built-in std.crypto.aead.aes_gcm.Aes256Gcm (zero OpenSSL dep)
}

// ---------------------------------------------------------------------------
// 1. Multi-Threaded AES-256-GCM Batch Record Encryption & Decryption
// ---------------------------------------------------------------------------

const EncJob = struct {
    key: [32]u8,
    aad_prefix: []const u8,
    epoch: u32,
    start_idx: u64,
    i_lo: usize,
    i_hi: usize,
    plain_rec_bytes: usize,
    in_plain: [*]const u8,
    out_enc: [*]u8,
    status: c_int = 0,
};

fn encWorker(job: *EncJob) void {
    const aad_len = job.aad_prefix.len + 12;
    var stack_aad: [256]u8 = undefined;
    var heap_aad: ?[]u8 = null;
    const aad: []u8 = if (aad_len <= stack_aad.len)
        stack_aad[0..aad_len]
    else blk: {
        const buf = std.heap.c_allocator.alloc(u8, aad_len) catch {
            job.status = -1;
            return;
        };
        heap_aad = buf;
        break :blk buf;
    };
    defer {
        crypto.secureZero(u8, aad);
        if (heap_aad) |b| std.heap.c_allocator.free(b);
    }

    @memcpy(aad[0..job.aad_prefix.len], job.aad_prefix);
    const nonce_slice = aad[job.aad_prefix.len..][0..12];

    const plain_sz = job.plain_rec_bytes;
    const disk_sz = plain_sz + HEADER_BYTES;
    var i: usize = job.i_lo;
    while (i < job.i_hi) : (i += 1) {
        const rec_id: u64 = job.start_idx + @as(u64, @intCast(i));
        mem.writeInt(u32, nonce_slice[0..4], job.epoch, .big);
        mem.writeInt(u64, nonce_slice[4..12], rec_id, .big);

        const src = job.in_plain[i * plain_sz ..][0..plain_sz];
        const dst = job.out_enc[i * disk_sz ..][0..disk_sz];
        mem.writeInt(u32, dst[0..4], job.epoch, .big);

        const ct_dst = dst[4 .. 4 + plain_sz];
        const tag_dst: *[16]u8 = dst[4 + plain_sz ..][0..16];
        Aes256Gcm.encrypt(ct_dst, tag_dst, src, aad, nonce_slice.*, job.key);
    }
    job.status = 0;
}

/// Idiomatic Zig API: encrypt `count` contiguous fixed-size records starting at `start_idx`.
pub fn encryptRecordsBatch(
    key: [32]u8,
    aad_prefix: []const u8,
    epoch: u32,
    start_idx: u64,
    count: usize,
    plain_rec_bytes: usize,
    in_plain: []const u8,
    out_enc: []u8,
    num_threads: usize,
) c_int {
    if (count == 0) return 0;
    if (plain_rec_bytes == 0 or plain_rec_bytes > 0x3FFFFFFF or aad_prefix.len > 1024) return -1;
    if (in_plain.len < count * plain_rec_bytes) return -1;
    if (out_enc.len < count * (plain_rec_bytes + HEADER_BYTES)) return -1;

    var nt: usize = @min(@max(num_threads, 1), MAX_AEAD_THREADS);
    if (count < 24 or nt == 1) {
        var job = EncJob{
            .key = key,
            .aad_prefix = aad_prefix,
            .epoch = epoch,
            .start_idx = start_idx,
            .i_lo = 0,
            .i_hi = count,
            .plain_rec_bytes = plain_rec_bytes,
            .in_plain = in_plain.ptr,
            .out_enc = out_enc.ptr,
        };
        defer crypto.secureZero(u8, &job.key);
        encWorker(&job);
        return job.status;
    }
    if (nt > count) nt = count;

    var threads: [MAX_AEAD_THREADS]Thread = undefined;
    var jobs: [MAX_AEAD_THREADS]EncJob = undefined;
    const step = (count + nt - 1) / nt;
    var launched: usize = 0;
    var rc: c_int = 0;
    var t: usize = 0;
    while (t < nt) : (t += 1) {
        const lo = t * step;
        if (lo >= count) break;
        const hi = @min(lo + step, count);
        jobs[launched] = EncJob{
            .key = key,
            .aad_prefix = aad_prefix,
            .epoch = epoch,
            .start_idx = start_idx,
            .i_lo = lo,
            .i_hi = hi,
            .plain_rec_bytes = plain_rec_bytes,
            .in_plain = in_plain.ptr,
            .out_enc = out_enc.ptr,
        };
        threads[launched] = Thread.spawn(.{}, encWorker, .{&jobs[launched]}) catch {
            encWorker(&jobs[launched]);
            crypto.secureZero(u8, &jobs[launched].key);
            if (jobs[launched].status != 0 and rc == 0) rc = jobs[launched].status;
            continue;
        };
        launched += 1;
    }

    var j_idx: usize = 0;
    while (j_idx < launched) : (j_idx += 1) {
        threads[j_idx].join();
        crypto.secureZero(u8, &jobs[j_idx].key);
        if (jobs[j_idx].status != 0 and rc == 0) rc = jobs[j_idx].status;
    }
    return rc;
}

pub export fn hkv_aead_encrypt_records(
    key32: ?[*]const u8,
    aad_prefix: ?[*]const u8,
    aad_prefix_len: usize,
    epoch: u32,
    start_idx: u64,
    count: usize,
    plain_rec_bytes: usize,
    in_plain: ?[*]const u8,
    out_enc: ?[*]u8,
    num_threads: c_int,
) c_int {
    if (count == 0) return 0;
    const k_ptr = key32 orelse return -1;
    const a_ptr = aad_prefix orelse return -1;
    const in_ptr = in_plain orelse return -1;
    const out_ptr = out_enc orelse return -1;
    if (plain_rec_bytes == 0 or plain_rec_bytes > 0x3FFFFFFF or aad_prefix_len > 1024) return -1;
    const in_total = math.mul(usize, count, plain_rec_bytes) catch return -1;
    const out_total = math.mul(usize, count, plain_rec_bytes + HEADER_BYTES) catch return -1;
    _ = math.add(u64, start_idx, @as(u64, @intCast(count))) catch return -1;

    var key: [32]u8 = k_ptr[0..32].*;
    defer crypto.secureZero(u8, &key);
    const nt: usize = if (num_threads <= 1) 1 else @intCast(num_threads);
    return encryptRecordsBatch(
        key,
        a_ptr[0..aad_prefix_len],
        epoch,
        start_idx,
        count,
        plain_rec_bytes,
        in_ptr[0..in_total],
        out_ptr[0..out_total],
        nt,
    );
}

const DecJob = struct {
    key: [32]u8,
    aad_prefix: []const u8,
    max_epoch: u32,
    floor_cuts: ?[*]const i64,
    floor_eps: ?[*]const u32,
    n_floors: usize,
    span_start_idx: u64,
    span_count: usize,
    rel_indices: ?[*]const i32,
    i_lo: usize,
    i_hi: usize,
    plain_rec_bytes: usize,
    in_enc: [*]const u8,
    out_plain: [*]u8,
    status: c_int = 0,
    failed_rec_id: u64 = 0,
};

inline fn checkEpoch(
    rec_id: u64,
    ep: u32,
    max_epoch: u32,
    floor_cuts: ?[*]const i64,
    floor_eps: ?[*]const u32,
    n_floors: usize,
) c_int {
    if (ep > max_epoch) return -2;
    if (n_floors > 0) {
        const cuts = floor_cuts orelse return -1;
        const eps = floor_eps orelse return -1;
        var min_ep: u32 = 0;
        var f: usize = 0;
        while (f < n_floors) : (f += 1) {
            if (cuts[f] >= 0 and rec_id >= @as(u64, @intCast(cuts[f])) and eps[f] > min_ep) {
                min_ep = eps[f];
            }
        }
        if (ep < min_ep) return -2;
    }
    return 0;
}

fn decWorker(job: *DecJob) void {
    const aad_len = job.aad_prefix.len + 12;
    var stack_aad: [256]u8 = undefined;
    var heap_aad: ?[]u8 = null;
    const aad: []u8 = if (aad_len <= stack_aad.len)
        stack_aad[0..aad_len]
    else blk: {
        const buf = std.heap.c_allocator.alloc(u8, aad_len) catch {
            job.status = -1;
            return;
        };
        heap_aad = buf;
        break :blk buf;
    };
    defer {
        crypto.secureZero(u8, aad);
        if (heap_aad) |b| std.heap.c_allocator.free(b);
    }

    @memcpy(aad[0..job.aad_prefix.len], job.aad_prefix);
    const nonce_slice = aad[job.aad_prefix.len..][0..12];

    const plain_sz = job.plain_rec_bytes;
    const disk_sz = plain_sz + HEADER_BYTES;
    var i: usize = job.i_lo;
    while (i < job.i_hi) : (i += 1) {
        var rel: usize = i;
        if (job.rel_indices) |rels| {
            const r32 = rels[i];
            if (r32 < 0 or @as(usize, @intCast(r32)) >= job.span_count) {
                job.status = -4;
                job.failed_rec_id = @intCast(i);
                return;
            }
            rel = @intCast(r32);
        }
        const rec_id: u64 = job.span_start_idx + @as(u64, @intCast(rel));
        const src = job.in_enc[rel * disk_sz ..][0..disk_sz];
        const dst = job.out_plain[i * plain_sz ..][0..plain_sz];

        const ep = mem.readInt(u32, src[0..4], .big);
        const ep_rc = checkEpoch(rec_id, ep, job.max_epoch, job.floor_cuts, job.floor_eps, job.n_floors);
        if (ep_rc != 0) {
            crypto.secureZero(u8, dst);
            job.status = ep_rc;
            job.failed_rec_id = rec_id;
            return;
        }

        mem.writeInt(u32, nonce_slice[0..4], ep, .big);
        mem.writeInt(u64, nonce_slice[4..12], rec_id, .big);

        const ct_src = src[4 .. 4 + plain_sz];
        const tag: [16]u8 = src[4 + plain_sz ..][0..16].*;
        Aes256Gcm.decrypt(dst, ct_src, tag, aad, nonce_slice.*, job.key) catch {
            crypto.secureZero(u8, dst);
            job.status = -3;
            job.failed_rec_id = rec_id;
            return;
        };
    }
    job.status = 0;
}

pub export fn hkv_aead_decrypt_records(
    key32: ?[*]const u8,
    aad_prefix: ?[*]const u8,
    aad_prefix_len: usize,
    max_epoch: u32,
    floor_cuts: ?[*]const i64,
    floor_eps: ?[*]const u32,
    n_floors: usize,
    span_start_idx: u64,
    span_count: usize,
    rel_indices: ?[*]const i32,
    out_count: usize,
    plain_rec_bytes: usize,
    in_enc: ?[*]const u8,
    out_plain: ?[*]u8,
    num_threads: c_int,
    out_failed_rec_id: ?*u64,
) c_int {
    if (out_count == 0) return 0;
    const k_ptr = key32 orelse return -1;
    const a_ptr = aad_prefix orelse return -1;
    const in_ptr = in_enc orelse return -1;
    const out_ptr = out_plain orelse return -1;
    if (plain_rec_bytes == 0 or plain_rec_bytes > 0x3FFFFFFF or aad_prefix_len > 1024) return -1;
    if (rel_indices == null and out_count > span_count) return -4;
    const out_total = math.mul(usize, out_count, plain_rec_bytes) catch return -1;
    _ = math.mul(usize, span_count, plain_rec_bytes + HEADER_BYTES) catch return -1;
    _ = math.add(u64, span_start_idx, @as(u64, @intCast(span_count))) catch return -1;

    var key: [32]u8 = k_ptr[0..32].*;
    defer crypto.secureZero(u8, &key);

    var nt: usize = if (num_threads <= 1) 1 else @min(@as(usize, @intCast(num_threads)), MAX_AEAD_THREADS);
    if (out_count < 24 or nt == 1) {
        var job = DecJob{
            .key = key,
            .aad_prefix = a_ptr[0..aad_prefix_len],
            .max_epoch = max_epoch,
            .floor_cuts = floor_cuts,
            .floor_eps = floor_eps,
            .n_floors = n_floors,
            .span_start_idx = span_start_idx,
            .span_count = span_count,
            .rel_indices = rel_indices,
            .i_lo = 0,
            .i_hi = out_count,
            .plain_rec_bytes = plain_rec_bytes,
            .in_enc = in_ptr,
            .out_plain = out_ptr,
        };
        defer crypto.secureZero(u8, &job.key);
        decWorker(&job);
        if (job.status != 0) {
            crypto.secureZero(u8, out_ptr[0..out_total]);
            if (out_failed_rec_id) |p| p.* = job.failed_rec_id;
        }
        return job.status;
    }
    if (nt > out_count) nt = out_count;

    var threads: [MAX_AEAD_THREADS]Thread = undefined;
    var jobs: [MAX_AEAD_THREADS]DecJob = undefined;
    const step = (out_count + nt - 1) / nt;
    var launched: usize = 0;
    var rc: c_int = 0;
    var fail_id: u64 = 0;
    var t: usize = 0;
    while (t < nt) : (t += 1) {
        const lo = t * step;
        if (lo >= out_count) break;
        const hi = @min(lo + step, out_count);
        jobs[launched] = DecJob{
            .key = key,
            .aad_prefix = a_ptr[0..aad_prefix_len],
            .max_epoch = max_epoch,
            .floor_cuts = floor_cuts,
            .floor_eps = floor_eps,
            .n_floors = n_floors,
            .span_start_idx = span_start_idx,
            .span_count = span_count,
            .rel_indices = rel_indices,
            .i_lo = lo,
            .i_hi = hi,
            .plain_rec_bytes = plain_rec_bytes,
            .in_enc = in_ptr,
            .out_plain = out_ptr,
        };
        threads[launched] = Thread.spawn(.{}, decWorker, .{&jobs[launched]}) catch {
            decWorker(&jobs[launched]);
            crypto.secureZero(u8, &jobs[launched].key);
            if (jobs[launched].status != 0 and rc == 0) {
                rc = jobs[launched].status;
                fail_id = jobs[launched].failed_rec_id;
            }
            continue;
        };
        launched += 1;
    }

    var j_idx: usize = 0;
    while (j_idx < launched) : (j_idx += 1) {
        threads[j_idx].join();
        crypto.secureZero(u8, &jobs[j_idx].key);
        if (jobs[j_idx].status != 0 and rc == 0) {
            rc = jobs[j_idx].status;
            fail_id = jobs[j_idx].failed_rec_id;
        }
    }
    if (rc != 0) {
        crypto.secureZero(u8, out_ptr[0..out_total]);
        if (out_failed_rec_id) |p| p.* = fail_id;
    }
    return rc;
}

// ---------------------------------------------------------------------------
// 2. Multi-Threaded POSIX pread() Striping (4 KiB aligned, zero Python GIL)
// ---------------------------------------------------------------------------

const PreadJob = struct {
    fd: c_int,
    dst: [*]u8,
    len: usize,
    off: i64,
    status: c_int = 0,
};

fn preadWorker(job: *PreadJob) void {
    var done: usize = 0;
    while (done < job.len) {
        const n = pread(job.fd, job.dst + done, job.len - done, job.off + @as(i64, @intCast(done)));
        if (n < 0) {
            if (std.c._errno().* == @intFromEnum(std.posix.E.INTR)) continue;
            job.status = -5; // EIO
            return;
        }
        if (n == 0) {
            job.status = -5; // Unexpected EOF
            return;
        }
        done += @intCast(n);
    }
    job.status = 0;
}

pub export fn hkv_pread_parallel(
    fd: c_int,
    out_buf: ?[*]u8,
    length: usize,
    offset: i64,
    num_threads: c_int,
) c_int {
    if (length == 0) return 0;
    const dst = out_buf orelse return -22;
    if (fd < 0 or offset < 0) return -22;
    _ = math.add(i64, offset, @as(i64, @intCast(length))) catch return -22;

    const nt: usize = if (num_threads <= 1) 1 else @min(@as(usize, @intCast(num_threads)), MAX_PREAD_THREADS);
    if (length < 524288 or nt == 1) {
        var job = PreadJob{ .fd = fd, .dst = dst, .len = length, .off = offset };
        preadWorker(&job);
        return job.status;
    }

    var chunk = (length + nt - 1) / nt;
    chunk = ((chunk + 4095) / 4096) * 4096;

    var threads: [MAX_PREAD_THREADS]Thread = undefined;
    var jobs: [MAX_PREAD_THREADS]PreadJob = undefined;
    var launched: usize = 0;
    var rc: c_int = 0;
    var pos: usize = 0;
    var t: usize = 0;
    while (t < nt and pos < length) : (t += 1) {
        const take = @min(chunk, length - pos);
        jobs[launched] = PreadJob{
            .fd = fd,
            .dst = dst + pos,
            .len = take,
            .off = offset + @as(i64, @intCast(pos)),
        };
        threads[launched] = Thread.spawn(.{}, preadWorker, .{&jobs[launched]}) catch {
            preadWorker(&jobs[launched]);
            if (jobs[launched].status != 0 and rc == 0) {
                rc = jobs[launched].status;
                break; // ALWAYS fall through to join already-spawned threads!
            }
            pos += take;
            continue;
        };
        launched += 1;
        pos += take;
    }

    var j_idx: usize = 0;
    while (j_idx < launched) : (j_idx += 1) {
        threads[j_idx].join();
        if (jobs[j_idx].status != 0 and rc == 0) rc = jobs[j_idx].status;
    }
    return rc;
}

// ---------------------------------------------------------------------------
// 3. Zero-Unpack Portable @Vector SIMD Higham-Certified Box Scoring
// ---------------------------------------------------------------------------

const Vec4f = @Vector(4, f32);
const Vec4i = @Vector(4, i32);

inline fn readF16AsF32(ptr: [*]const u8) f32 {
    const bits = mem.readInt(u16, ptr[0..2], .little);
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

inline fn dotI8PairSimd(
    qp: [*]const f32,
    qn: [*]const f32,
    qf: [*]const f32,
    bmin: [*]const i8,
    bmax: [*]const i8,
    dim: usize,
) struct { ub: f32, mid: f32 } {
    var v_ub: Vec4f = @splat(0.0);
    var v_mid: Vec4f = @splat(0.0);
    const v_half: Vec4f = @splat(0.5);
    var d: usize = 0;
    while (d + 4 <= dim) : (d += 4) {
        const mn4: @Vector(4, i8) = bmin[d..][0..4].*;
        const mx4: @Vector(4, i8) = bmax[d..][0..4].*;
        const mn_f: Vec4f = @floatFromInt(@as(Vec4i, mn4));
        const mx_f: Vec4f = @floatFromInt(@as(Vec4i, mx4));
        const qp_v: Vec4f = qp[d..][0..4].*;
        const qn_v: Vec4f = qn[d..][0..4].*;
        const qf_v: Vec4f = qf[d..][0..4].*;
        v_ub = @mulAdd(Vec4f, qp_v, mx_f, v_ub);
        v_ub = @mulAdd(Vec4f, qn_v, mn_f, v_ub);
        v_mid = @mulAdd(Vec4f, qf_v, (mn_f + mx_f) * v_half, v_mid);
    }
    var ub_s: f32 = @reduce(.Add, v_ub);
    var mid_s: f32 = @reduce(.Add, v_mid);
    while (d < dim) : (d += 1) {
        const mn: f32 = @floatFromInt(bmin[d]);
        const mx: f32 = @floatFromInt(bmax[d]);
        ub_s += qp[d] * mx + qn[d] * mn;
        mid_s += qf[d] * (0.5 * (mn + mx));
    }
    return .{ .ub = ub_s, .mid = mid_s };
}

inline fn boxMaxL2F64(bmin: [*]const i8, bmax: [*]const i8, dim: usize) f64 {
    var s2: f64 = 0.0;
    var d: usize = 0;
    while (d < dim) : (d += 1) {
        const a: u32 = @abs(@as(i32, bmin[d]));
        const b: u32 = @abs(@as(i32, bmax[d]));
        const m: f64 = @floatFromInt(@max(a, b));
        s2 += m * m;
    }
    return @sqrt(s2);
}

const MlaBoxJob = struct {
    qc_pos: [*]const f32,
    qc_neg: [*]const f32,
    qc: [*]const f32,
    qpe_pos: [*]const f32,
    qpe_neg: [*]const f32,
    qpe: [*]const f32,
    qc_l2: [*]const f64,
    qpe_l2: [*]const f64,
    nq: usize,
    d_c: usize,
    d_pe: usize,
    raw_boxes: [*]const u8,
    rec_stride: usize,
    b_lo: usize,
    b_hi: usize,
    n_boxes: usize,
    c_dc: f64,
    c_dpe: f64,
    out_ub: [*]f32,
    out_mid: [*]f32,
};

fn mlaBoxWorker(job: *MlaBoxJob) void {
    const d_c = job.d_c;
    const d_pe = job.d_pe;
    const off_bmax_c = d_c;
    const off_bmin_pe = 2 * d_c;
    const off_bmax_pe = 2 * d_c + d_pe;
    const off_sc_c = 2 * d_c + 2 * d_pe;
    const off_sc_pe = off_sc_c + 2;

    var b: usize = job.b_lo;
    while (b < job.b_hi) : (b += 1) {
        const rec = job.raw_boxes + b * job.rec_stride;
        const bmin_c: [*]const i8 = @ptrCast(rec);
        const bmax_c: [*]const i8 = @ptrCast(rec + off_bmax_c);
        const bmin_pe: [*]const i8 = @ptrCast(rec + off_bmin_pe);
        const bmax_pe: [*]const i8 = @ptrCast(rec + off_bmax_pe);
        const sc_c = readF16AsF32(rec + off_sc_c);
        const sc_pe = readF16AsF32(rec + off_sc_pe);

        const kc_term = job.c_dc * boxMaxL2F64(bmin_c, bmax_c, d_c) * @as(f64, sc_c);
        const kpe_term = job.c_dpe * boxMaxL2F64(bmin_pe, bmax_pe, d_pe) * @as(f64, sc_pe);

        var q: usize = 0;
        while (q < job.nq) : (q += 1) {
            const rc = dotI8PairSimd(
                job.qc_pos + q * d_c,
                job.qc_neg + q * d_c,
                job.qc + q * d_c,
                bmin_c,
                bmax_c,
                d_c,
            );
            const rpe = dotI8PairSimd(
                job.qpe_pos + q * d_pe,
                job.qpe_neg + q * d_pe,
                job.qpe + q * d_pe,
                bmin_pe,
                bmax_pe,
                d_pe,
            );
            const margin: f32 = @floatCast(job.qc_l2[q] * kc_term + job.qpe_l2[q] * kpe_term);
            const idx = q * job.n_boxes + b;
            job.out_ub[idx] = rc.ub * sc_c + rpe.ub * sc_pe + margin;
            job.out_mid[idx] = rc.mid * sc_c + rpe.mid * sc_pe;
        }
    }
}

pub export fn hkv_dcbox_score_mla(
    qc_opt: ?[*]const f32,
    qpe_opt: ?[*]const f32,
    nq_i: c_int,
    d_c_i: c_int,
    d_pe_i: c_int,
    raw_boxes_opt: ?[*]const u8,
    rec_stride: usize,
    n_boxes: usize,
    out_ub_opt: ?[*]f32,
    out_mid_opt: ?[*]f32,
    num_threads: c_int,
) c_int {
    if (n_boxes == 0) return 0;
    const qc = qc_opt orelse return -1;
    const qpe = qpe_opt orelse return -1;
    const raw_boxes = raw_boxes_opt orelse return -1;
    const out_ub = out_ub_opt orelse return -1;
    const out_mid = out_mid_opt orelse return -1;
    if (nq_i <= 0 or d_c_i <= 0 or d_pe_i <= 0) return -1;

    const nq: usize = @intCast(nq_i);
    const d_c: usize = @intCast(d_c_i);
    const d_pe: usize = @intCast(d_pe_i);
    if (rec_stride < 2 * d_c + 2 * d_pe + 4) return -1;

    const alloc = std.heap.c_allocator;
    const qc_pos = alloc.alloc(f32, nq * d_c) catch return -1;
    defer alloc.free(qc_pos);
    const qc_neg = alloc.alloc(f32, nq * d_c) catch return -1;
    defer alloc.free(qc_neg);
    const qpe_pos = alloc.alloc(f32, nq * d_pe) catch return -1;
    defer alloc.free(qpe_pos);
    const qpe_neg = alloc.alloc(f32, nq * d_pe) catch return -1;
    defer alloc.free(qpe_neg);
    const qc_l2 = alloc.alloc(f64, nq) catch return -1;
    defer alloc.free(qc_l2);
    const qpe_l2 = alloc.alloc(f64, nq) catch return -1;
    defer alloc.free(qpe_l2);

    var q: usize = 0;
    while (q < nq) : (q += 1) {
        var sc2: f64 = 0.0;
        var d: usize = 0;
        while (d < d_c) : (d += 1) {
            const v = qc[q * d_c + d];
            qc_pos[q * d_c + d] = if (v > 0.0) v else 0.0;
            qc_neg[q * d_c + d] = if (v < 0.0) v else 0.0;
            sc2 += @as(f64, v) * @as(f64, v);
        }
        qc_l2[q] = @sqrt(sc2);

        var spe2: f64 = 0.0;
        d = 0;
        while (d < d_pe) : (d += 1) {
            const v = qpe[q * d_pe + d];
            qpe_pos[q * d_pe + d] = if (v > 0.0) v else 0.0;
            qpe_neg[q * d_pe + d] = if (v < 0.0) v else 0.0;
            spe2 += @as(f64, v) * @as(f64, v);
        }
        qpe_l2[q] = @sqrt(spe2);
    }

    const pow2_m22: f64 = math.ldexp(@as(f64, 1.0), -22);
    const c_dc: f64 = @as(f64, @floatFromInt(d_c + 4)) * pow2_m22;
    const c_dpe: f64 = @as(f64, @floatFromInt(d_pe + 4)) * pow2_m22;

    var nt: usize = if (num_threads <= 1) 1 else @min(@as(usize, @intCast(num_threads)), MAX_SCORE_THREADS);
    if (n_boxes < 256 or nt == 1) {
        var job = MlaBoxJob{
            .qc_pos = qc_pos.ptr,
            .qc_neg = qc_neg.ptr,
            .qc = qc,
            .qpe_pos = qpe_pos.ptr,
            .qpe_neg = qpe_neg.ptr,
            .qpe = qpe,
            .qc_l2 = qc_l2.ptr,
            .qpe_l2 = qpe_l2.ptr,
            .nq = nq,
            .d_c = d_c,
            .d_pe = d_pe,
            .raw_boxes = raw_boxes,
            .rec_stride = rec_stride,
            .b_lo = 0,
            .b_hi = n_boxes,
            .n_boxes = n_boxes,
            .c_dc = c_dc,
            .c_dpe = c_dpe,
            .out_ub = out_ub,
            .out_mid = out_mid,
        };
        mlaBoxWorker(&job);
        return 0;
    }
    if (nt > n_boxes) nt = n_boxes;

    var threads: [MAX_SCORE_THREADS]Thread = undefined;
    var jobs: [MAX_SCORE_THREADS]MlaBoxJob = undefined;
    const step = (n_boxes + nt - 1) / nt;
    var launched: usize = 0;
    var t: usize = 0;
    while (t < nt) : (t += 1) {
        const lo = t * step;
        if (lo >= n_boxes) break;
        const hi = @min(lo + step, n_boxes);
        jobs[launched] = MlaBoxJob{
            .qc_pos = qc_pos.ptr,
            .qc_neg = qc_neg.ptr,
            .qc = qc,
            .qpe_pos = qpe_pos.ptr,
            .qpe_neg = qpe_neg.ptr,
            .qpe = qpe,
            .qc_l2 = qc_l2.ptr,
            .qpe_l2 = qpe_l2.ptr,
            .nq = nq,
            .d_c = d_c,
            .d_pe = d_pe,
            .raw_boxes = raw_boxes,
            .rec_stride = rec_stride,
            .b_lo = lo,
            .b_hi = hi,
            .n_boxes = n_boxes,
            .c_dc = c_dc,
            .c_dpe = c_dpe,
            .out_ub = out_ub,
            .out_mid = out_mid,
        };
        threads[launched] = Thread.spawn(.{}, mlaBoxWorker, .{&jobs[launched]}) catch {
            mlaBoxWorker(&jobs[launched]);
            continue;
        };
        launched += 1;
    }
    var j_idx: usize = 0;
    while (j_idx < launched) : (j_idx += 1) {
        threads[j_idx].join();
    }
    return 0;
}

pub export fn hkv_sbox_score_qwen4(
    q_f_opt: ?[*]const f32,
    h_idx_i: c_int,
    di_i: c_int,
    raw_sboxes_opt: ?[*]const u8,
    rec_stride: usize,
    n_sboxes: usize,
    inv_sq: f32,
    out_ub_opt: ?[*]f32,
    out_mid_opt: ?[*]f32,
) c_int {
    if (n_sboxes == 0) return 0;
    const q_f = q_f_opt orelse return -1;
    const raw_sboxes = raw_sboxes_opt orelse return -1;
    const out_ub = out_ub_opt orelse return -1;
    const out_mid = out_mid_opt orelse return -1;
    if (h_idx_i <= 0 or di_i <= 0) return -1;

    const h_idx: usize = @intCast(h_idx_i);
    const di: usize = @intCast(di_i);
    if (rec_stride < 2 * di + 2) return -1;

    const alloc = std.heap.c_allocator;
    const q_pos = alloc.alloc(f32, h_idx * di) catch return -1;
    defer alloc.free(q_pos);
    const q_neg = alloc.alloc(f32, h_idx * di) catch return -1;
    defer alloc.free(q_neg);
    const q_l2 = alloc.alloc(f64, h_idx) catch return -1;
    defer alloc.free(q_l2);

    var h: usize = 0;
    while (h < h_idx) : (h += 1) {
        var s2: f64 = 0.0;
        var d: usize = 0;
        while (d < di) : (d += 1) {
            const v = q_f[h * di + d];
            q_pos[h * di + d] = if (v > 0.0) v else 0.0;
            q_neg[h * di + d] = if (v < 0.0) v else 0.0;
            s2 += @as(f64, v) * @as(f64, v);
        }
        q_l2[h] = @sqrt(s2);
    }

    const c_d: f64 = @as(f64, @floatFromInt(di + 4)) * math.ldexp(@as(f64, 1.0), -22);
    const off_bmax = di;
    const off_bs = 2 * di;

    var b: usize = 0;
    while (b < n_sboxes) : (b += 1) {
        const rec = raw_sboxes + b * rec_stride;
        const bmin: [*]const i8 = @ptrCast(rec);
        const bmax: [*]const i8 = @ptrCast(rec + off_bmax);
        const bs = readF16AsF32(rec + off_bs);
        const k_term = c_d * boxMaxL2F64(bmin, bmax, di) * @as(f64, bs);

        var acc_ub: f32 = 0.0;
        var acc_mid: f32 = 0.0;
        h = 0;
        while (h < h_idx) : (h += 1) {
            const r = dotI8PairSimd(
                q_pos.ptr + h * di,
                q_neg.ptr + h * di,
                q_f + h * di,
                bmin,
                bmax,
                di,
            );
            const u = r.ub * bs + @as(f32, @floatCast(q_l2[h] * k_term));
            const m = r.mid * bs;
            if (u > 0.0) acc_ub += u;
            if (m > 0.0) acc_mid += m;
        }
        const ub_base: f32 = acc_ub * inv_sq;
        const sum_guard: f32 = @floatCast(@as(f64, @floatFromInt(h_idx + 2)) * math.ldexp(@as(f64, 1.0), -22));
        out_ub[b] = ub_base + sum_guard * ub_base;
        out_mid[b] = acc_mid * inv_sq;
    }
    return 0;
}
