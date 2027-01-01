// Portable HIP (AMD ROCm wave32) / CUDA (NVIDIA warp32) Split-K INT8 GQA FlashDecode kernel.
// Supports head_dim in {64, 128, 256} via vectorized char2/char4 loads, wave32 warp-shuffle
// reductions, shared-memory GQA KV-reuse for long active sets, and optional fused 1-slot
// Zero-Drop Value Moment Residual accumulation in Stage 2. Verified on AMD ROCm gfx1201 (wave32);
// CDNA (wave64) and NVIDIA CUDA paths are structurally supported.

#include <torch/extension.h>
#include <c10/core/DeviceGuard.h>
#include <cmath>
#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <ATen/hip/HIPContext.h>
#include <c10/hip/HIPException.h>
#define HKV_DEVICE_GUARD(dev) const c10::DeviceGuard _hkv_guard(dev)
#define HKV_CURRENT_STREAM() at::hip::getCurrentHIPStream().stream()
#define HKV_KERNEL_CHECK() C10_HIP_CHECK(hipGetLastError())
__device__ __forceinline__ float hkv_warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, 32);
    }
    return v;
}
__device__ __forceinline__ float hkv_warp_bcast0(float v) {
    return __shfl(v, 0, 32);
}
#else
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#define HKV_DEVICE_GUARD(dev) const c10::DeviceGuard _hkv_guard(dev)
#define HKV_CURRENT_STREAM() at::cuda::getCurrentCUDAStream().stream()
#define HKV_KERNEL_CHECK() C10_CUDA_KERNEL_LAUNCH_CHECK()
__device__ __forceinline__ float hkv_warp_sum32(float v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}
__device__ __forceinline__ float hkv_warp_bcast0(float v) {
    return __shfl_sync(0xffffffffu, v, 0);
}
#endif

// Minimum active KV footprint (elements per KV head) to dispatch shared-memory GQA KV-reuse.
// Equals 4096 tokens at head_dim=128 (8192 at D=64, 2048 at D=256); below ~1 MiB per KV head,
// L2 cache already holds K/V and 1-warp-per-Q-head avoids __syncthreads() overhead.
constexpr int64_t HKV_GQA_REUSE_MIN_ELEMENTS = int64_t(4096) * 128;

template <int HEAD_DIM>
struct HkvDimTraits;

template <>
struct HkvDimTraits<64> {
    using qvec_t = float2;
    using kvvec_t = char2;
    static constexpr int N_VECS = 1;
    static constexpr size_t Q_ALIGN = 8;
    static constexpr size_t KV_ALIGN = 2;
};

template <>
struct HkvDimTraits<128> {
    using qvec_t = float4;
    using kvvec_t = char4;
    static constexpr int N_VECS = 1;
    static constexpr size_t Q_ALIGN = 16;
    static constexpr size_t KV_ALIGN = 4;
};

template <>
struct HkvDimTraits<256> {
    using qvec_t = float4;
    using kvvec_t = char4;
    static constexpr int N_VECS = 2;
    static constexpr size_t Q_ALIGN = 16;
    static constexpr size_t KV_ALIGN = 4;
};

__device__ __forceinline__ float2 hkv_zero_vec(float2*) { return make_float2(0.0f, 0.0f); }
__device__ __forceinline__ float4 hkv_zero_vec(float4*) { return make_float4(0.0f, 0.0f, 0.0f, 0.0f); }

__device__ __forceinline__ float hkv_vec_dot(float2 q, char2 k) {
    return q.x * float(k.x) + q.y * float(k.y);
}
__device__ __forceinline__ float hkv_vec_dot(float4 q, char4 k) {
    return q.x * float(k.x) + q.y * float(k.y) + q.z * float(k.z) + q.w * float(k.w);
}

__device__ __forceinline__ void hkv_vec_acc(float2& a, float alpha, float bvs, char2 v) {
    a.x = a.x * alpha + bvs * float(v.x);
    a.y = a.y * alpha + bvs * float(v.y);
}
__device__ __forceinline__ void hkv_vec_acc(float4& a, float alpha, float bvs, char4 v) {
    a.x = a.x * alpha + bvs * float(v.x);
    a.y = a.y * alpha + bvs * float(v.y);
    a.z = a.z * alpha + bvs * float(v.z);
    a.w = a.w * alpha + bvs * float(v.w);
}

// Stage 1: Vectorized char2/char4 + wave32 Split-K INT8 FlashDecode (HEAD_DIM in {64, 128, 256})
// Grid: (n_q_heads, split_k), Block: 32 threads (1 wave32; each lane owns HEAD_DIM/32 dims)
template <int HEAD_DIM>
__global__ void hkv_splitk_flash_decode_kernel(
    float* __restrict__ part_out,     // [n_q_heads, split_k, HEAD_DIM]
    float* __restrict__ part_m,       // [n_q_heads, split_k]
    float* __restrict__ part_l,       // [n_q_heads, split_k]
    const float* __restrict__ q,      // [n_q_heads, HEAD_DIM]
    const int8_t* __restrict__ k_q,   // [n_active, n_kv_heads, HEAD_DIM]
    const int8_t* __restrict__ v_q,   // [n_active, n_kv_heads, HEAD_DIM]
    const float* __restrict__ k_sc,   // [n_active, n_kv_heads]
    const float* __restrict__ v_sc,   // [n_active, n_kv_heads]
    int n_kv_heads,
    int gqa_group,
    int n_active,
    int split_k,
    float sm_scale)
{
    using Traits = HkvDimTraits<HEAD_DIM>;
    using qvec_t = typename Traits::qvec_t;
    using kvvec_t = typename Traits::kvvec_t;
    constexpr int N_VECS = Traits::N_VECS;

    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int kv_h = h / gqa_group;

    const qvec_t* q_row = reinterpret_cast<const qvec_t*>(q + (size_t)h * HEAD_DIM);
    qvec_t qv[N_VECS];
    qvec_t acc[N_VECS];
    #pragma unroll
    for (int vi = 0; vi < N_VECS; ++vi) {
        qv[vi] = q_row[vi * 32 + lane];
        acc[vi] = hkv_zero_vec(static_cast<qvec_t*>(nullptr));
    }

    const int chunk = (n_active + split_k - 1) / split_k;
    const int t_start = sp * chunk;
    const int t_end = min(n_active, t_start + chunk);

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        const size_t sc_off = (size_t)t * n_kv_heads + kv_h;
        const size_t kv_base = sc_off * HEAD_DIM;

        const kvvec_t* k_row = reinterpret_cast<const kvvec_t*>(k_q + kv_base);
        float dot_lane = 0.0f;
        #pragma unroll
        for (int vi = 0; vi < N_VECS; ++vi) {
            dot_lane += hkv_vec_dot(qv[vi], k_row[vi * 32 + lane]);
        }
        dot_lane *= k_sc[sc_off];

        float score = hkv_warp_sum32(dot_lane) * sm_scale;
        score = hkv_warp_bcast0(score);

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float beta = expf(score - m_new);

        const kvvec_t* v_row = reinterpret_cast<const kvvec_t*>(v_q + kv_base);
        const float bvs = beta * v_sc[sc_off];
        #pragma unroll
        for (int vi = 0; vi < N_VECS; ++vi) {
            hkv_vec_acc(acc[vi], alpha, bvs, v_row[vi * 32 + lane]);
        }
        l_i = l_i * alpha + beta;
        m_i = m_new;
    }

    qvec_t* po_row = reinterpret_cast<qvec_t*>(part_out + ((size_t)h * split_k + sp) * HEAD_DIM);
    #pragma unroll
    for (int vi = 0; vi < N_VECS; ++vi) {
        po_row[vi * 32 + lane] = acc[vi];
    }
    if (lane == 0) {
        part_m[(size_t)h * split_k + sp] = m_i;
        part_l[(size_t)h * split_k + sp] = l_i;
    }
}

// Stage 1b: GQA KV-reuse Split-K INT8 FlashDecode (1 < gqa_group <= 8, HEAD_DIM in {64, 128, 256})
// Grid: (n_kv_heads, split_k), Block: 32 * gqa_group threads (gqa_group wave32 warps).
// Warp 0 loads each token's K/V/scales once into shared memory; all gqa_group warps reuse them.
template <int HEAD_DIM>
__global__ void hkv_splitk_flash_decode_gqa_kernel(
    float* __restrict__ part_out,     // [n_q_heads, split_k, HEAD_DIM]
    float* __restrict__ part_m,       // [n_q_heads, split_k]
    float* __restrict__ part_l,       // [n_q_heads, split_k]
    const float* __restrict__ q,      // [n_q_heads, HEAD_DIM]
    const int8_t* __restrict__ k_q,   // [n_active, n_kv_heads, HEAD_DIM]
    const int8_t* __restrict__ v_q,   // [n_active, n_kv_heads, HEAD_DIM]
    const float* __restrict__ k_sc,   // [n_active, n_kv_heads]
    const float* __restrict__ v_sc,   // [n_active, n_kv_heads]
    int n_kv_heads,
    int gqa_group,
    int n_active,
    int split_k,
    float sm_scale)
{
    using Traits = HkvDimTraits<HEAD_DIM>;
    using qvec_t = typename Traits::qvec_t;
    using kvvec_t = typename Traits::kvvec_t;
    constexpr int N_VECS = Traits::N_VECS;

    __shared__ kvvec_t sh_k[N_VECS * 32];
    __shared__ kvvec_t sh_v[N_VECS * 32];
    __shared__ float sh_ks;
    __shared__ float sh_vs;

    const int kv_h = blockIdx.x;
    const int sp = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int h = kv_h * gqa_group + warp;

    const qvec_t* q_row = reinterpret_cast<const qvec_t*>(q + (size_t)h * HEAD_DIM);
    qvec_t qv[N_VECS];
    qvec_t acc[N_VECS];
    #pragma unroll
    for (int vi = 0; vi < N_VECS; ++vi) {
        qv[vi] = q_row[vi * 32 + lane];
        acc[vi] = hkv_zero_vec(static_cast<qvec_t*>(nullptr));
    }

    const int chunk = (n_active + split_k - 1) / split_k;
    const int t_start = sp * chunk;
    const int t_end = min(n_active, t_start + chunk);

    float m_i = -INFINITY;
    float l_i = 0.0f;

    for (int t = t_start; t < t_end; ++t) {
        if (warp == 0) {
            const size_t sc_off = (size_t)t * n_kv_heads + kv_h;
            const size_t kv_base = sc_off * HEAD_DIM;
            const kvvec_t* k_row = reinterpret_cast<const kvvec_t*>(k_q + kv_base);
            const kvvec_t* v_row = reinterpret_cast<const kvvec_t*>(v_q + kv_base);
            #pragma unroll
            for (int vi = 0; vi < N_VECS; ++vi) {
                sh_k[vi * 32 + lane] = k_row[vi * 32 + lane];
                sh_v[vi * 32 + lane] = v_row[vi * 32 + lane];
            }
            if (lane == 0) {
                sh_ks = k_sc[sc_off];
                sh_vs = v_sc[sc_off];
            }
        }
        __syncthreads();

        float dot_lane = 0.0f;
        #pragma unroll
        for (int vi = 0; vi < N_VECS; ++vi) {
            dot_lane += hkv_vec_dot(qv[vi], sh_k[vi * 32 + lane]);
        }
        dot_lane *= sh_ks;

        float score = hkv_warp_sum32(dot_lane) * sm_scale;
        score = hkv_warp_bcast0(score);

        const float m_new = fmaxf(m_i, score);
        const float alpha = (m_i == -INFINITY) ? 0.0f : expf(m_i - m_new);
        const float beta = expf(score - m_new);

        const float bvs = beta * sh_vs;
        #pragma unroll
        for (int vi = 0; vi < N_VECS; ++vi) {
            hkv_vec_acc(acc[vi], alpha, bvs, sh_v[vi * 32 + lane]);
        }
        l_i = l_i * alpha + beta;
        m_i = m_new;
        __syncthreads();
    }

    qvec_t* po_row = reinterpret_cast<qvec_t*>(part_out + ((size_t)h * split_k + sp) * HEAD_DIM);
    #pragma unroll
    for (int vi = 0; vi < N_VECS; ++vi) {
        po_row[vi * 32 + lane] = acc[vi];
    }
    if (lane == 0) {
        part_m[(size_t)h * split_k + sp] = m_i;
        part_l[(size_t)h * split_k + sp] = l_i;
    }
}

// Stage 2: Exact log-sum-exp combine across split_k partials (+ optional 1-slot Zero-Drop Value Moment Residual)
// Grid: n_q_heads, Block: HEAD_DIM threads (64, 128, or 256)
template <int HEAD_DIM>
__global__ void hkv_splitk_combine_kernel(
    float* __restrict__ out,
    const float* __restrict__ part_out,
    const float* __restrict__ part_m,
    const float* __restrict__ part_l,
    const float* __restrict__ res_v,       // optional [n_q_heads, HEAD_DIM] or nullptr
    const float* __restrict__ res_log_z,   // optional [n_q_heads] or nullptr (-inf disables per head)
    int split_k)
{
    const int h = blockIdx.x;
    const int d = threadIdx.x;

    float m_max = -INFINITY;
    for (int sp = 0; sp < split_k; ++sp) {
        m_max = fmaxf(m_max, part_m[(size_t)h * split_k + sp]);
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    if (m_max > -INFINITY) {
        for (int sp = 0; sp < split_k; ++sp) {
            const float pm = part_m[(size_t)h * split_k + sp];
            if (pm == -INFINITY) continue;
            const float w = expf(pm - m_max);
            l_sum += part_l[(size_t)h * split_k + sp] * w;
            acc += part_out[((size_t)h * split_k + sp) * HEAD_DIM + d] * w;
        }
    }
    if (res_v != nullptr && res_log_z != nullptr) {
        const float rlz = res_log_z[h];
        if (isfinite(rlz)) {
            const float m_both = (l_sum > 0.0f) ? fmaxf(m_max, rlz) : rlz;
            const float scale_e = (l_sum > 0.0f) ? expf(m_max - m_both) : 0.0f;
            const float w_r = expf(rlz - m_both);
            acc = acc * scale_e + res_v[(size_t)h * HEAD_DIM + d] * w_r;
            l_sum = l_sum * scale_e + w_r;
        }
    }
    out[(size_t)h * HEAD_DIM + d] = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
}

static inline torch::Tensor ensure_aligned(const torch::Tensor& t, size_t alignment) {
    if ((reinterpret_cast<uintptr_t>(t.data_ptr()) % alignment) == 0) {
        return t;
    }
    return t.clone(torch::MemoryFormat::Contiguous);
}

template <int HEAD_DIM>
static torch::Tensor flash_decode_int8_impl(
    torch::Tensor q,
    torch::Tensor k_q,
    torch::Tensor v_q,
    torch::Tensor k_sc,
    torch::Tensor v_sc,
    double sm_scale,
    int64_t split_k,
    const torch::Tensor* res_v_opt,
    const torch::Tensor* res_log_z_opt)
{
    using Traits = HkvDimTraits<HEAD_DIM>;

    TORCH_CHECK(q.is_cuda(), "q must be on CUDA/ROCm device");
    const auto dev = q.device();
    TORCH_CHECK(k_q.device() == dev && v_q.device() == dev && k_sc.device() == dev && v_sc.device() == dev,
                "all input tensors must reside on the same CUDA/ROCm device as q");
    TORCH_CHECK(k_q.scalar_type() == torch::kInt8 && v_q.scalar_type() == torch::kInt8,
                "k_q and v_q must have dtype torch.int8");
    TORCH_CHECK(q.dim() == 2 && q.size(1) == HEAD_DIM, "q must be [n_q_heads, ", HEAD_DIM, "]");
    TORCH_CHECK(k_q.dim() == 3 && k_q.size(2) == HEAD_DIM, "k_q must be [n_active, n_kv_heads, ", HEAD_DIM, "]");
    TORCH_CHECK(v_q.sizes() == k_q.sizes(), "v_q shape must match k_q");
    TORCH_CHECK(k_sc.dim() == 2 && k_sc.size(0) == k_q.size(0) && k_sc.size(1) == k_q.size(1),
                "k_sc must be [n_active, n_kv_heads]");
    TORCH_CHECK(v_sc.sizes() == k_sc.sizes(), "v_sc shape must match k_sc");

    HKV_DEVICE_GUARD(dev);

    const int n_q_heads = static_cast<int>(q.size(0));
    const int n_active = static_cast<int>(k_q.size(0));
    const int n_kv_heads = static_cast<int>(k_q.size(1));
    TORCH_CHECK(n_q_heads > 0 && n_kv_heads > 0 && (n_q_heads % n_kv_heads) == 0,
                "n_q_heads must be a positive multiple of n_kv_heads");
    const int gqa_group = n_q_heads / n_kv_heads;

    const bool has_res = (res_v_opt != nullptr && res_log_z_opt != nullptr);
    torch::Tensor rv_f, rlz_f;
    const float* rv_ptr = nullptr;
    const float* rlz_ptr = nullptr;
    if (has_res) {
        TORCH_CHECK(res_v_opt->device() == dev && res_log_z_opt->device() == dev,
                    "res_v and res_log_z must reside on the same CUDA/ROCm device as q");
        TORCH_CHECK(res_v_opt->dim() == 2 && res_v_opt->size(0) == n_q_heads && res_v_opt->size(1) == HEAD_DIM,
                    "res_v must be [n_q_heads, ", HEAD_DIM, "]");
        TORCH_CHECK(res_log_z_opt->numel() == n_q_heads, "res_log_z must have n_q_heads elements");
        rv_f = res_v_opt->to(torch::kFloat32).contiguous();
        rlz_f = res_log_z_opt->to(torch::kFloat32).reshape({n_q_heads}).contiguous();
        rv_ptr = rv_f.data_ptr<float>();
        rlz_ptr = rlz_f.data_ptr<float>();
    }

    torch::Tensor q_f = ensure_aligned(q.to(torch::kFloat32).contiguous(), Traits::Q_ALIGN);
    auto opts = q_f.options();
    torch::Tensor out = torch::empty({n_q_heads, HEAD_DIM}, opts);
    if (n_active == 0) {
        if (has_res) {
            auto valid = torch::isfinite(rlz_f).unsqueeze(-1);
            out.copy_(torch::where(valid, rv_f, torch::zeros_like(rv_f)));
        } else {
            out.zero_();
        }
        return out;
    }

    const int sk = static_cast<int>(
        std::max<int64_t>(1, std::min<int64_t>({split_k, std::max<int64_t>(1, n_active), int64_t(65535)})));

    torch::Tensor kq_c = ensure_aligned(k_q.contiguous(), Traits::KV_ALIGN);
    torch::Tensor vq_c = ensure_aligned(v_q.contiguous(), Traits::KV_ALIGN);
    torch::Tensor ksc_f = k_sc.to(torch::kFloat32).contiguous();
    torch::Tensor vsc_f = v_sc.to(torch::kFloat32).contiguous();

    torch::Tensor part_out = torch::empty({n_q_heads, sk, HEAD_DIM}, opts);
    torch::Tensor part_m = torch::empty({n_q_heads, sk}, opts);
    torch::Tensor part_l = torch::empty({n_q_heads, sk}, opts);

    float* part_out_ptr = part_out.data_ptr<float>();
    float* part_m_ptr = part_m.data_ptr<float>();
    float* part_l_ptr = part_l.data_ptr<float>();
    float* out_ptr = out.data_ptr<float>();
    const float* q_ptr = q_f.data_ptr<float>();
    const int8_t* kq_ptr = kq_c.data_ptr<int8_t>();
    const int8_t* vq_ptr = vq_c.data_ptr<int8_t>();
    const float* ksc_ptr = ksc_f.data_ptr<float>();
    const float* vsc_ptr = vsc_f.data_ptr<float>();

    auto stream = HKV_CURRENT_STREAM();
    if (gqa_group > 1 && gqa_group <= 8 &&
        static_cast<int64_t>(n_active) * HEAD_DIM >= HKV_GQA_REUSE_MIN_ELEMENTS) {
        dim3 grid(n_kv_heads, sk);
        hkv_splitk_flash_decode_gqa_kernel<HEAD_DIM><<<grid, 32 * gqa_group, 0, stream>>>(
            part_out_ptr,
            part_m_ptr,
            part_l_ptr,
            q_ptr,
            kq_ptr,
            vq_ptr,
            ksc_ptr,
            vsc_ptr,
            n_kv_heads,
            gqa_group,
            n_active,
            sk,
            static_cast<float>(sm_scale));
    } else {
        dim3 grid(n_q_heads, sk);
        hkv_splitk_flash_decode_kernel<HEAD_DIM><<<grid, 32, 0, stream>>>(
            part_out_ptr,
            part_m_ptr,
            part_l_ptr,
            q_ptr,
            kq_ptr,
            vq_ptr,
            ksc_ptr,
            vsc_ptr,
            n_kv_heads,
            gqa_group,
            n_active,
            sk,
            static_cast<float>(sm_scale));
    }
    HKV_KERNEL_CHECK();

    hkv_splitk_combine_kernel<HEAD_DIM><<<n_q_heads, HEAD_DIM, 0, stream>>>(
        out_ptr,
        part_out_ptr,
        part_m_ptr,
        part_l_ptr,
        rv_ptr,
        rlz_ptr,
        sk);
    HKV_KERNEL_CHECK();

    return out;
}

static torch::Tensor flash_decode_int8_dispatch(
    torch::Tensor q,
    torch::Tensor k_q,
    torch::Tensor v_q,
    torch::Tensor k_sc,
    torch::Tensor v_sc,
    double sm_scale,
    int64_t split_k,
    const torch::Tensor* res_v_opt,
    const torch::Tensor* res_log_z_opt)
{
    TORCH_CHECK(q.dim() == 2, "q must be 2D [n_q_heads, head_dim]");
    const int64_t head_dim = q.size(1);
    switch (head_dim) {
        case 64:
            return flash_decode_int8_impl<64>(q, k_q, v_q, k_sc, v_sc, sm_scale, split_k, res_v_opt, res_log_z_opt);
        case 128:
            return flash_decode_int8_impl<128>(q, k_q, v_q, k_sc, v_sc, sm_scale, split_k, res_v_opt, res_log_z_opt);
        case 256:
            return flash_decode_int8_impl<256>(q, k_q, v_q, k_sc, v_sc, sm_scale, split_k, res_v_opt, res_log_z_opt);
        default:
            TORCH_CHECK(false, "Unsupported head_dim=", head_dim, "; native HIP/CUDA kernel supports {64, 128, 256}");
    }
}

torch::Tensor flash_decode_int8(
    torch::Tensor q,
    torch::Tensor k_q,
    torch::Tensor v_q,
    torch::Tensor k_sc,
    torch::Tensor v_sc,
    double sm_scale,
    int64_t split_k)
{
    return flash_decode_int8_dispatch(q, k_q, v_q, k_sc, v_sc, sm_scale, split_k, nullptr, nullptr);
}

torch::Tensor flash_decode_int8_res(
    torch::Tensor q,
    torch::Tensor k_q,
    torch::Tensor v_q,
    torch::Tensor k_sc,
    torch::Tensor v_sc,
    torch::Tensor res_v,
    torch::Tensor res_log_z,
    double sm_scale,
    int64_t split_k)
{
    return flash_decode_int8_dispatch(q, k_q, v_q, k_sc, v_sc, sm_scale, split_k, &res_v, &res_log_z);
}

torch::Tensor flash_decode_int8_d128(
    torch::Tensor q,
    torch::Tensor k_q,
    torch::Tensor v_q,
    torch::Tensor k_sc,
    torch::Tensor v_sc,
    double sm_scale,
    int64_t split_k)
{
    return flash_decode_int8_impl<128>(q, k_q, v_q, k_sc, v_sc, sm_scale, split_k, nullptr, nullptr);
}

torch::Tensor flash_decode_int8_d128_res(
    torch::Tensor q,
    torch::Tensor k_q,
    torch::Tensor v_q,
    torch::Tensor k_sc,
    torch::Tensor v_sc,
    torch::Tensor res_v,
    torch::Tensor res_log_z,
    double sm_scale,
    int64_t split_k)
{
    return flash_decode_int8_impl<128>(q, k_q, v_q, k_sc, v_sc, sm_scale, split_k, &res_v, &res_log_z);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_decode_int8", &flash_decode_int8,
          "Portable HIP/CUDA Split-K INT8 GQA FlashDecode (head_dim in {64, 128, 256})");
    m.def("flash_decode_int8_res", &flash_decode_int8_res,
          "Portable HIP/CUDA Split-K INT8 GQA FlashDecode with fused 1-slot Zero-Drop Value Moment Residual (head_dim in {64, 128, 256})");
    m.def("flash_decode_int8_d128", &flash_decode_int8_d128,
          "Portable HIP/CUDA Split-K INT8 GQA FlashDecode (head_dim=128)");
    m.def("flash_decode_int8_d128_res", &flash_decode_int8_d128_res,
          "Portable HIP/CUDA Split-K INT8 GQA FlashDecode with fused 1-slot Zero-Drop Value Moment Residual (head_dim=128)");
}
