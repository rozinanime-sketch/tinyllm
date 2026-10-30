// Ядра CUDA — те же, что шейдеры Vulkan в ../shaders (один в один по смыслу и параметрам):
// бэкенд для машин, где Vulkan в контейнере недоступен (Kaggle, Colab). Собирается в PTX
// (build.rs, nvcc -ptx, compute_75: Turing и новее — GTX 1650, T4, L4, A100), под конкретную
// видеокарту его доводит драйвер.
//
// Параметры — одной структурой Args: адреса буферов (binding 0…) и слова push-констант,
// как у шейдера. Блок — 256 потоков (local_size шейдеров), у умножения — 16×16.
// Слой совместимости ниже позволяет переносить тела шейдеров почти дословно; числа — с f,
// иначе C++ считает в double (на обычных видеокартах в десятки раз медленнее).

#include <mma.h>
#include <cuda_fp16.h>
#include <type_traits>
using namespace nvcuda;

typedef unsigned int uint;

struct Args {
    unsigned long long b[8];
    uint p[16];
};

struct uvec4 {
    uint x, y, z, w;
    __device__ uvec4() {}
    __device__ uvec4(uint a, uint b, uint c, uint d) : x(a), y(b), z(c), w(d) {}
};

#define WG 256u
#define BUF(T, name, i) T* __restrict__ name = (T*)args.b[i]
// push-константы шейдера — как структура над словами args.p
#define PUSH(T) const T& P = *reinterpret_cast<const T*>(args.p)
#define FOR_EACH(n) for (uint i = blockIdx.x * 256u + threadIdx.x; i < (n); i += gridDim.x * 256u)
#define FOR_ROWS(rows) for (uint row = blockIdx.x; row < (rows); row += gridDim.x)
#define FOR_COLS(d) for (uint j = threadIdx.x; j < (d); j += WG)
#define NEG_INF (-__int_as_float(0x7f800000))

__device__ float group_sum(float v) {
    __shared__ float red[256];
    uint l = threadIdx.x;
    red[l] = v;
    __syncthreads();
    for (uint s = WG / 2u; s > 0u; s >>= 1u) {
        if (l < s) red[l] += red[l + s];
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

__device__ float group_max(float v) {
    __shared__ float red[256];
    uint l = threadIdx.x;
    red[l] = v;
    __syncthreads();
    for (uint s = WG / 2u; s > 0u; s >>= 1u) {
        if (l < s) red[l] = fmaxf(red[l], red[l + s]);
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

// операции подгруппы шейдеров — операции варпа (32 потока)
__device__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ uvec4 coords(uint i, uvec4 shape) {
    uvec4 c;
    c.w = i % shape.w; i /= shape.w;
    c.z = i % shape.z; i /= shape.z;
    c.y = i % shape.y; i /= shape.y;
    c.x = i;
    return c;
}
__device__ uvec4 contiguous_strides(uvec4 shape) {
    return uvec4(shape.y * shape.z * shape.w, shape.z * shape.w, shape.w, 1u);
}

__device__ float sigm(float v) { return 1.0f / (1.0f + expf(-v)); }
__device__ float tanh_safe(float v) { return 1.0f - 2.0f / (expf(2.0f * v) + 1.0f); }
__device__ float pow_rs(float x, float p) {
    if (x >= 0.0f) return powf(x, p);
    if (p != floorf(p)) return __int_as_float(0x7fc00000);
    float r = powf(-x, p);
    return fmodf(p, 2.0f) == 1.0f ? -r : r;
}
#define GELU_C 0.7978846f
#define GELU_A 0.044715f
__device__ float gelu(float x) { return 0.5f * x * (1.0f + tanh_safe(GELU_C * (x + GELU_A * x * x * x))); }
__device__ float gelu_grad(float x) {
    float t = tanh_safe(GELU_C * (x + GELU_A * x * x * x));
    return 0.5f * (1.0f + t) + 0.5f * x * (1.0f - t * t) * GELU_C * (1.0f + 3.0f * GELU_A * x * x);
}

// Умножение на тензорных ядрах (WMMA, sm_70+): в памяти fp32, в общей памяти блока — fp16,
// сумма — fp32 (как fp16-путь шейдеров). Блок 256 потоков = 8 варпов считает плитку 128×128:
// варпы 2×4, у каждого 64×32 = 4×2 фрагмента 16×16. По k — шагами по 32.
// Все размеры кратны 4 (как у T128H шейдеров): из памяти — по 4 числа подряд. Плитки лежат в
// общей памяти так же, как в видеопамяти (транспонированная A — по столбцам, col_major у WMMA):
// и чтение, и запись подряд при любом транспонировании. Следующая плитка читается в регистры,
// пока считается текущая. У целых плиток результат пишется фрагментами прямо в память, а
// «прибавить к C» — это C в накопителе до цикла; у краевых — через буфер варпа.
#define TC_BM 128
#define TC_BN 128
#define TC_BK 32
#define TC_PAD 8
// плитка A: [128][32+8] без транспонирования или [32][128+8] с ним; B — наоборот
#define TC_SMEM (TC_BK * (TC_BM + TC_PAD) > TC_BM * (TC_BK + TC_PAD) ? TC_BK * (TC_BM + TC_PAD) : TC_BM * (TC_BK + TC_PAD))

// Четыре числа — в общую память подряд (два half2)
__device__ void put4(half* p, float4 v) {
    *(half2*)p = __floats2half2_rn(v.x, v.y);
    *(half2*)(p + 2) = __floats2half2_rn(v.z, v.w);
}

// Общая память — одна на ядро (у каждого варианта шаблона своя сложилась бы: 4 × 28 КБ).
// A без транспонирования: As[r][kk], ldm 40; с ним: As[kk][r], ldm 136. B — так же.
struct TcSmem {
    half As[TC_SMEM];
    half Bs[TC_SMEM];
    float stage[8][16 * 16];
};

template <bool AT, bool BT>
__device__ void gemm_tc_body(TcSmem& sm, const float* a, const float* b, float* c, uint m, uint k, uint n, bool add) {
    half* As = sm.As;
    half* Bs = sm.Bs;
    float (*stage)[16 * 16] = sm.stage;
    const uint lda = AT ? TC_BM + TC_PAD : TC_BK + TC_PAD;
    const uint ldb = BT ? TC_BK + TC_PAD : TC_BN + TC_PAD;
    using LA = typename std::conditional<AT, wmma::col_major, wmma::row_major>::type;
    using LB = typename std::conditional<BT, wmma::col_major, wmma::row_major>::type;
    uint tid = threadIdx.x, warp = tid / 32u, lane = tid % 32u;
    uint wm = warp / 4u, wn = warp % 4u;  // варп: строки wm·64, столбцы wn·32
    uint m0 = blockIdx.y * TC_BM, n0 = blockIdx.x * TC_BN;
    bool full = m0 + TC_BM <= m && n0 + TC_BN <= n;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[4][2];
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 2; j++) {
            if (full && add) {
                size_t o = (size_t)(m0 + wm * 64u + i * 16) * n + n0 + wn * 32u + j * 16;
                wmma::load_matrix_sync(acc[i][j], c + o, n, wmma::mem_row_major);
            } else {
                wmma::fill_fragment(acc[i][j], 0.0f);
            }
        }
    const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 ra[4], rb[4];
    // плитка шага k0 в регистры: 128·32 чисел A и 32·128 B — по 4 float4 на поток, подряд по памяти
    auto load = [&](uint k0) {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint idx = tid + 256u * q;
            if (!AT) {  // A [m][k]
                uint r = idx / 8u, kk = (idx % 8u) * 4u;
                ra[q] = m0 + r < m && k0 + kk < k ? *(const float4*)&a[(size_t)(m0 + r) * k + k0 + kk] : zero;
            } else {    // A [k][m]
                uint kk = idx / 32u, r = (idx % 32u) * 4u;
                ra[q] = k0 + kk < k && m0 + r < m ? *(const float4*)&a[(size_t)(k0 + kk) * m + m0 + r] : zero;
            }
            if (!BT) {  // B [k][n]
                uint kk = idx / 32u, cc = (idx % 32u) * 4u;
                rb[q] = k0 + kk < k && n0 + cc < n ? *(const float4*)&b[(size_t)(k0 + kk) * n + n0 + cc] : zero;
            } else {    // B [n][k]
                uint cc = idx / 8u, kk = (idx % 8u) * 4u;
                rb[q] = n0 + cc < n && k0 + kk < k ? *(const float4*)&b[(size_t)(n0 + cc) * k + k0 + kk] : zero;
            }
        }
    };
    // в общую память в той же раскладке — подряд
    auto store = [&]() {
        #pragma unroll
        for (int q = 0; q < 4; q++) {
            uint idx = tid + 256u * q;
            if (!AT) put4(&As[(idx / 8u) * lda + (idx % 8u) * 4u], ra[q]);
            else put4(&As[(idx / 32u) * lda + (idx % 32u) * 4u], ra[q]);
            if (!BT) put4(&Bs[(idx / 32u) * ldb + (idx % 32u) * 4u], rb[q]);
            else put4(&Bs[(idx / 8u) * ldb + (idx % 8u) * 4u], rb[q]);
        }
    };
    load(0);
    for (uint k0 = 0; k0 < k; k0 += TC_BK) {
        store();
        __syncthreads();
        if (k0 + TC_BK < k) load(k0 + TC_BK);
        #pragma unroll
        for (uint kk = 0; kk < TC_BK; kk += 16u) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, LA> fa[4];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, LB> fb[2];
            #pragma unroll
            for (int i = 0; i < 4; i++) {
                uint r = wm * 64u + i * 16;
                // фрагмент (r, kk): по строкам — As[r][kk], по столбцам — As[kk][r]
                wmma::load_matrix_sync(fa[i], AT ? &As[kk * lda + r] : &As[r * lda + kk], lda);
            }
            #pragma unroll
            for (int j = 0; j < 2; j++) {
                uint cc = wn * 32u + j * 16;
                wmma::load_matrix_sync(fb[j], BT ? &Bs[cc * ldb + kk] : &Bs[kk * ldb + cc], ldb);
            }
            #pragma unroll
            for (int i = 0; i < 4; i++)
                #pragma unroll
                for (int j = 0; j < 2; j++) wmma::mma_sync(acc[i][j], fa[i], fb[j], acc[i][j]);
        }
        __syncthreads();
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 2; j++) {
            uint r0 = m0 + wm * 64u + i * 16, c0 = n0 + wn * 32u + j * 16;
            if (full) {
                wmma::store_matrix_sync(c + (size_t)r0 * n + c0, acc[i][j], n, wmma::mem_row_major);
                continue;
            }
            wmma::store_matrix_sync(stage[warp], acc[i][j], 16, wmma::mem_row_major);
            __syncwarp();
            for (uint e = lane; e < 256u; e += 32u) {
                uint gr = r0 + e / 16u, gc = c0 + e % 16u;
                if (gr < m && gc < n) {
                    size_t o = (size_t)gr * n + gc;
                    float v = stage[warp][e];
                    c[o] = add ? c[o] + v : v;
                }
            }
            __syncwarp();
        }
    }
}

extern "C" {

__global__ void add(Args args) {
    BUF(const float, a, 0); BUF(const float, b, 1); BUF(float, c, 2);
    struct Pc { uint n; }; PUSH(Pc);
    uint i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < P.n) c[i] = a[i] + b[i];
}

__global__ void fill(Args args) {
    BUF(float, x, 0);
    struct Pc { uint n; float value; }; PUSH(Pc);
    FOR_EACH(P.n) x[i] = P.value;
}

__global__ void unary(Args args) {
    BUF(const float, x, 0); BUF(float, y, 1);
    struct Pc { uint n, op; float s; }; PUSH(Pc);
    FOR_EACH(P.n) {
        float v = x[i], r;
        switch (P.op) {
            case 0u: r = -v; break;
            case 1u: r = v * P.s; break;
            case 2u: r = v + P.s; break;
            case 3u: r = pow_rs(v, P.s); break;
            case 4u: r = expf(v); break;
            case 5u: r = logf(v); break;
            case 6u: r = tanh_safe(v); break;
            case 7u: r = fmaxf(v, 0.0f); break;
            case 8u: r = gelu(v); break;
            default: r = v * sigm(v); break;
        }
        y[i] = r;
    }
}

__global__ void unary_grad(Args args) {
    BUF(const float, g, 0); BUF(const float, x, 1); BUF(const float, y, 2); BUF(float, dx, 3);
    struct Pc { uint n, op; float s; uint acc; }; PUSH(Pc);
    float s = P.s;
    FOR_EACH(P.n) {
        float gv = g[i], v = x[i], r;
        switch (P.op) {
            case 0u: r = -gv; break;
            case 1u: r = gv * s; break;
            case 2u: r = gv; break;
            case 3u: r = gv * s * pow_rs(v, s - 1.0f); break;
            case 4u: r = gv * y[i]; break;
            case 5u: r = gv / v; break;
            case 6u: r = gv * (1.0f - y[i] * y[i]); break;
            case 7u: r = v > 0.0f ? gv : 0.0f; break;
            case 8u: r = gv * gelu_grad(v); break;
            default: { float sg = sigm(v); r = gv * sg * (1.0f + v * (1.0f - sg)); }
        }
        dx[i] = P.acc != 0u ? dx[i] + r : r;
    }
}

__global__ void binary(Args args) {
    BUF(const float, a, 0); BUF(const float, b, 1); BUF(float, o, 2);
    struct Pc { uvec4 shape, sa, sb; uint n, op; }; PUSH(Pc);
    uvec4 sa = P.sa, sb = P.sb;
    FOR_EACH(P.n) {
        uvec4 c = coords(i, P.shape);
        uint ia = c.x * sa.x + c.y * sa.y + c.z * sa.z + c.w * sa.w;
        uint ib = c.x * sb.x + c.y * sb.y + c.z * sb.z + c.w * sb.w;
        float u = a[ia], v = b[ib], r;
        switch (P.op) {
            case 0u: r = u + v; break;
            case 1u: r = u - v; break;
            case 2u: r = u * v; break;
            default: r = u / v; break;
        }
        o[i] = r;
    }
}

__device__ float bin_grad(uint code, float gv, float xv, float yv) {
    switch (code) {
        case 0u: return gv;
        case 1u: return -gv;
        case 2u: return gv * yv;
        case 3u: return gv / yv;
        default: return -gv * yv / (xv * xv);
    }
}

struct BinGradP { uvec4 shape, xs, sy; uint n, op, acc; };

__global__ void binary_grad(Args args) {
    BUF(const float, g, 0); BUF(const float, x, 1); BUF(const float, y, 2); BUF(float, dx, 3);
    PUSH(BinGradP);
    uvec4 shape = P.shape, xs = P.xs, sy = P.sy;
    if (P.op >= 8u) {
        uint code = P.op - 8u;
        FOR_EACH(P.n) {
            float d = bin_grad(code, g[i], x[i], y[i]);
            dx[i] = P.acc != 0u ? dx[i] + d : d;
        }
        return;
    }
    uvec4 so = contiguous_strides(shape);
    uvec4 red = uvec4(xs.x == 1u && shape.x > 1u, xs.y == 1u && shape.y > 1u,
                      xs.z == 1u && shape.z > 1u, xs.w == 1u && shape.w > 1u);
    uvec4 rs = uvec4(red.x != 0u ? shape.x : 1u, red.y != 0u ? shape.y : 1u,
                     red.z != 0u ? shape.z : 1u, red.w != 0u ? shape.w : 1u);
    uint count = rs.x * rs.y * rs.z * rs.w;
    FOR_EACH(P.n) {
        uvec4 cx = coords(i, xs);
        float xv = x[i], sum = 0.0f;
        for (uint r = 0; r < count; r++) {
            uvec4 cr = coords(r, rs);
            uvec4 c = uvec4(red.x != 0u ? cr.x : cx.x, red.y != 0u ? cr.y : cx.y,
                            red.z != 0u ? cr.z : cx.z, red.w != 0u ? cr.w : cx.w);
            uint io = c.x * so.x + c.y * so.y + c.z * so.z + c.w * so.w;
            uint iy = c.x * sy.x + c.y * sy.y + c.z * sy.z + c.w * sy.w;
            float gv = g[io], yv = y[iy];
            switch (P.op) {
                case 0u: sum += gv; break;
                case 1u: sum -= gv; break;
                case 2u: sum += gv * yv; break;
                case 3u: sum += gv / yv; break;
                default: sum -= gv * yv / (xv * xv); break;
            }
        }
        dx[i] = P.acc != 0u ? dx[i] + sum : sum;
    }
}

__global__ void binary_grad_red(Args args) {
    BUF(const float, g, 0); BUF(const float, x, 1); BUF(const float, y, 2); BUF(float, dx, 3);
    PUSH(BinGradP);
    uvec4 shape = P.shape, xs = P.xs, sy = P.sy;
    uvec4 so = contiguous_strides(shape);
    uvec4 red = uvec4(xs.x == 1u && shape.x > 1u, xs.y == 1u && shape.y > 1u,
                      xs.z == 1u && shape.z > 1u, xs.w == 1u && shape.w > 1u);
    uvec4 rs = uvec4(red.x != 0u ? shape.x : 1u, red.y != 0u ? shape.y : 1u,
                     red.z != 0u ? shape.z : 1u, red.w != 0u ? shape.w : 1u);
    uint count = rs.x * rs.y * rs.z * rs.w;
    FOR_ROWS(P.n) {
        uvec4 cx = coords(row, xs);
        float xv = x[row], sum = 0.0f;
        for (uint r = threadIdx.x; r < count; r += WG) {
            uvec4 cr = coords(r, rs);
            uvec4 c = uvec4(red.x != 0u ? cr.x : cx.x, red.y != 0u ? cr.y : cx.y,
                            red.z != 0u ? cr.z : cx.z, red.w != 0u ? cr.w : cx.w);
            uint io = c.x * so.x + c.y * so.y + c.z * so.z + c.w * so.w;
            uint iy = c.x * sy.x + c.y * sy.y + c.z * sy.z + c.w * sy.w;
            float gv = g[io], yv = y[iy];
            switch (P.op) {
                case 0u: sum += gv; break;
                case 1u: sum -= gv; break;
                case 2u: sum += gv * yv; break;
                case 3u: sum += gv / yv; break;
                default: sum -= gv * yv / (xv * xv); break;
            }
        }
        sum = group_sum(sum);
        if (threadIdx.x == 0u) dx[row] = P.acc != 0u ? dx[row] + sum : sum;
    }
}

__global__ void sum_slices(Args args) {
    BUF(const float, t, 0); BUF(float, c, 1);
    struct Pc { uint len, slices, acc; }; PUSH(Pc);
    FOR_EACH(P.len) {
        float s = P.acc != 0u ? c[i] : 0.0f;
        for (uint k = 0u; k < P.slices; k++) s += t[k * P.len + i];
        c[i] = s;
    }
}

__global__ void permute(Args args) {
    BUF(const float, src, 0); BUF(float, o, 1);
    struct Pc { uvec4 shape, st; uint n, acc; }; PUSH(Pc);
    uvec4 st = P.st;
    FOR_EACH(P.n) {
        uvec4 c = coords(i, P.shape);
        float v = src[c.x * st.x + c.y * st.y + c.z * st.z + c.w * st.w];
        o[i] = P.acc != 0u ? o[i] + v : v;
    }
}

__global__ void expand_rows(Args args) {
    BUF(const float, g, 0); BUF(float, dx, 1);
    struct Pc { uint n, d, acc; }; PUSH(Pc);
    FOR_EACH(P.n) {
        float v = g[i / P.d];
        dx[i] = P.acc != 0u ? dx[i] + v : v;
    }
}

__global__ void sum_rows(Args args) {
    BUF(const float, x, 0); BUF(float, o, 1);
    struct Pc { uint rows, d, sq, off; }; PUSH(Pc);
    uint d = P.d;
    FOR_ROWS(P.rows) {
        float s = 0.0f;
        FOR_COLS(d) {
            float v = x[row * d + j];
            s += P.sq != 0u ? v * v : v;
        }
        s = group_sum(s);
        if (threadIdx.x == 0u) o[P.off + row] = s;
    }
}

__global__ void softmax(Args args) {
    BUF(const float, x, 0); BUF(float, y, 1);
    struct Pc { uint rows, d; }; PUSH(Pc);
    uint d = P.d;
    FOR_ROWS(P.rows) {
        uint o = row * d;
        float m = NEG_INF;
        FOR_COLS(d) m = fmaxf(m, x[o + j]);
        m = group_max(m);
        float s = 0.0f;
        FOR_COLS(d) s += expf(x[o + j] - m);
        s = group_sum(s);
        FOR_COLS(d) y[o + j] = expf(x[o + j] - m) / s;
    }
}

__global__ void softmax_grad(Args args) {
    BUF(const float, g, 0); BUF(const float, y, 1); BUF(float, dx, 2);
    struct Pc { uint rows, d, acc; }; PUSH(Pc);
    uint d = P.d;
    FOR_ROWS(P.rows) {
        uint o = row * d;
        float s = 0.0f;
        FOR_COLS(d) s += g[o + j] * y[o + j];
        s = group_sum(s);
        FOR_COLS(d) {
            float v = y[o + j] * (g[o + j] - s);
            dx[o + j] = P.acc != 0u ? dx[o + j] + v : v;
        }
    }
}

// строка — на варп (8 строк на блок), как подгруппа у шейдера
__global__ void causal_softmax(Args args) {
    BUF(const float, x, 0); BUF(float, y, 1);
    struct Pc { uint rows, t; float scale; }; PUSH(Pc);
    uint lane = threadIdx.x % 32u, warps = blockDim.x / 32u, t = P.t;
    float scale = P.scale;
    for (uint row = blockIdx.x * warps + threadIdx.x / 32u; row < P.rows; row += gridDim.x * warps) {
        uint o = row * t, seen = row % t + 1u;
        float m = NEG_INF;
        for (uint j = lane; j < seen; j += 32u) m = fmaxf(m, x[o + j] * scale);
        m = warp_max(m);
        float s = 0.0f;
        for (uint j = lane; j < seen; j += 32u) s += expf(x[o + j] * scale - m);
        s = 1.0f / warp_sum(s);
        for (uint j = lane; j < t; j += 32u) y[o + j] = j < seen ? expf(x[o + j] * scale - m) * s : 0.0f;
    }
}

__global__ void causal_softmax_grad(Args args) {
    BUF(const float, g, 0); BUF(const float, y, 1); BUF(float, dx, 2);
    struct Pc { uint rows, t; float scale; uint acc; }; PUSH(Pc);
    uint lane = threadIdx.x % 32u, warps = blockDim.x / 32u, t = P.t;
    for (uint row = blockIdx.x * warps + threadIdx.x / 32u; row < P.rows; row += gridDim.x * warps) {
        uint o = row * t, seen = row % t + 1u;
        float s = 0.0f;
        for (uint j = lane; j < seen; j += 32u) s += g[o + j] * y[o + j];
        s = warp_sum(s);
        for (uint j = lane; j < t; j += 32u) {
            float v = j < seen ? P.scale * y[o + j] * (g[o + j] - s) : 0.0f;
            dx[o + j] = P.acc != 0u ? dx[o + j] + v : v;
        }
    }
}

__global__ void cross_entropy(Args args) {
    BUF(const float, x, 0); BUF(const uint, t, 1); BUF(float, lse, 2); BUF(float, loss, 3);
    struct Pc { uint rows, v; }; PUSH(Pc);
    uint v = P.v;
    FOR_ROWS(P.rows) {
        uint tg = t[row];
        if (tg == 0xFFFFFFFFu) {
            if (threadIdx.x == 0u) { lse[row] = 0.0f; loss[row] = 0.0f; }
            continue;
        }
        uint o = row * v;
        float m = NEG_INF;
        for (uint j = threadIdx.x; j < v; j += WG) m = fmaxf(m, x[o + j]);
        m = group_max(m);
        float s = 0.0f;
        for (uint j = threadIdx.x; j < v; j += WG) s += expf(x[o + j] - m);
        s = group_sum(s);
        if (threadIdx.x == 0u) {
            float l = m + logf(s);
            lse[row] = l;
            loss[row] = l - x[o + tg];
        }
    }
}

__global__ void cross_entropy_grad(Args args) {
    BUF(const float, x, 0); BUF(const uint, t, 1); BUF(const float, lse, 2); BUF(const float, gloss, 3); BUF(float, dx, 4);
    struct Pc { uint n, v; float inv_counted; uint acc; }; PUSH(Pc);
    float scale = gloss[0] * P.inv_counted;
    uint v = P.v;
    FOR_EACH(P.n) {
        uint row = i / v, col = i % v, tg = t[row];
        float r = 0.0f;
        if (tg != 0xFFFFFFFFu) r = (expf(x[i] - lse[row]) - (col == tg ? 1.0f : 0.0f)) * scale;
        dx[i] = P.acc != 0u ? dx[i] + r : r;
    }
}

__global__ void embedding(Args args) {
    BUF(const float, w, 0); BUF(const uint, ids, 1); BUF(float, o, 2);
    struct Pc { uint n, d; }; PUSH(Pc);
    uint d = P.d;
    FOR_EACH(P.n) o[i] = w[ids[i / d] * d + i % d];
}

__global__ void embedding_grad(Args args) {
    BUF(const float, g, 0); BUF(const uint, starts, 1); BUF(const uint, rows, 2); BUF(float, dw, 3);
    struct Pc { uint n, d, acc; }; PUSH(Pc);
    uint d = P.d;
    FOR_EACH(P.n) {
        uint tok = i / d, j = i % d;
        float s = 0.0f;
        for (uint k = starts[tok]; k < starts[tok + 1u]; k++) s += g[rows[k] * d + j];
        dw[i] = P.acc != 0u ? dw[i] + s : s;
    }
}

__global__ void adamw(Args args) {
    BUF(float, w, 0); BUF(const float, g, 1); BUF(float, m, 2); BUF(float, v, 3);
    struct Pc { uint n; float lr, beta1, beta2, eps, decay, bc1, bc2, gs; }; PUSH(Pc);
    FOR_EACH(P.n) {
        float gv = g[i] * P.gs;
        float mi = P.beta1 * m[i] + (1.0f - P.beta1) * gv;
        float vi = P.beta2 * v[i] + (1.0f - P.beta2) * gv * gv;
        m[i] = mi;
        v[i] = vi;
        w[i] -= P.lr * ((mi / P.bc1) / (sqrtf(vi / P.bc2) + P.eps) + P.decay * w[i]);
    }
}

__global__ void scatter_cols(Args args) {
    BUF(const float, a, 0); BUF(const uint, pos, 1); BUF(const uint, ustart, 2); BUF(const uint, uid, 3); BUF(float, o, 4);
    struct Pc { uint b, t, s, v, bstart_off; }; PUSH(Pc);
    uint t = P.t, s = P.s, v = P.v;
    FOR_ROWS(P.b * t) {
        uint bi = row / t;
        FOR_COLS(v) o[row * v + j] = 0.0f;
        __syncthreads();
        uint k0 = ustart[P.bstart_off + bi], k1 = ustart[P.bstart_off + bi + 1u];
        for (uint k = k0 + threadIdx.x; k < k1; k += WG) {
            float sum = 0.0f;
            for (uint p = ustart[k]; p < ustart[k + 1u]; p++) sum += a[row * s + pos[p]];
            o[row * v + uid[k]] = sum;
        }
        __syncthreads();
    }
}

__global__ void scatter_cols_grad(Args args) {
    BUF(const float, g, 0); BUF(const uint, ids, 1); BUF(float, da, 2);
    struct Pc { uint n, t, s, v, acc; }; PUSH(Pc);
    uint t = P.t, s = P.s, v = P.v;
    FOR_EACH(P.n) {
        uint row = i / s, si = i % s, bi = row / t;
        float r = g[row * v + ids[bi * s + si]];
        da[i] = P.acc != 0u ? da[i] + r : r;
    }
}

__global__ void pointer_mix(Args args) {
    BUF(const float, z, 0); BUF(const float, gate, 1); BUF(const float, c, 2); BUF(float, y, 3);
    struct Pc { uint rows, v; float eps; }; PUSH(Pc);
    uint v = P.v;
    FOR_ROWS(P.rows) {
        uint o = row * v;
        float g = 1.0f / (1.0f + expf(-gate[row]));
        float m = NEG_INF;
        FOR_COLS(v) m = fmaxf(m, z[o + j]);
        m = group_max(m);
        float s = 0.0f;
        FOR_COLS(v) s += expf(z[o + j] - m);
        s = group_sum(s);
        FOR_COLS(v) y[o + j] = logf(g * expf(z[o + j] - m) / s + (1.0f - g) * c[o + j] + P.eps);
    }
}

__global__ void pointer_mix_grad(Args args) {
    BUF(const float, gy, 0); BUF(const float, z, 1); BUF(const float, gate, 2); BUF(const float, c, 3);
    BUF(float, dz, 4); BUF(float, dc, 5); BUF(float, dg, 6);
    struct Pc { uint rows, v; float eps; uint acc; }; PUSH(Pc);
    uint v = P.v;
    float eps = P.eps;
    FOR_ROWS(P.rows) {
        uint o = row * v;
        float g = 1.0f / (1.0f + expf(-gate[row]));
        float m = NEG_INF;
        FOR_COLS(v) m = fmaxf(m, z[o + j]);
        m = group_max(m);
        float s = 0.0f;
        FOR_COLS(v) s += expf(z[o + j] - m);
        s = group_sum(s);
        float dot = 0.0f, dgate = 0.0f;
        FOR_COLS(v) {
            float pv = expf(z[o + j] - m) / s, cv = c[o + j];
            float u = gy[o + j] / (g * pv + (1.0f - g) * cv + eps);
            dot += g * u * pv;
            dgate += u * (pv - cv);
        }
        dot = group_sum(dot);
        dgate = group_sum(dgate);
        FOR_COLS(v) {
            float pv = expf(z[o + j] - m) / s, cv = c[o + j];
            float u = gy[o + j] / (g * pv + (1.0f - g) * cv + eps);
            float rz = pv * (g * u - dot), rc = (1.0f - g) * u;
            dz[o + j] = P.acc != 0u ? dz[o + j] + rz : rz;
            dc[o + j] = P.acc != 0u ? dc[o + j] + rc : rc;
        }
        if (threadIdx.x == 0u) {
            float rg = g * (1.0f - g) * dgate;
            dg[row] = P.acc != 0u ? dg[row] + rg : rg;
        }
    }
}

__global__ void rms_norm(Args args) {
    BUF(const float, x, 0); BUF(const float, gamma, 1); BUF(float, y, 2); BUF(float, inv, 3);
    struct Pc { uint rows, d; float eps; }; PUSH(Pc);
    uint d = P.d;
    FOR_ROWS(P.rows) {
        uint o = row * d;
        float ss = 0.0f;
        FOR_COLS(d) ss += x[o + j] * x[o + j];
        float r = rsqrtf(group_sum(ss) / (float)d + P.eps);
        if (threadIdx.x == 0u) inv[row] = r;
        FOR_COLS(d) y[o + j] = x[o + j] * r * gamma[j];
    }
}

__global__ void rms_norm_grad(Args args) {
    BUF(const float, g, 0); BUF(const float, x, 1); BUF(const float, gamma, 2); BUF(const float, inv, 3); BUF(float, dx, 4);
    struct Pc { uint rows, d, acc; }; PUSH(Pc);
    uint d = P.d;
    FOR_ROWS(P.rows) {
        uint o = row * d;
        float r = inv[row], dot = 0.0f;
        FOR_COLS(d) dot += g[o + j] * gamma[j] * x[o + j] * r;
        dot = group_sum(dot) / (float)d;
        FOR_COLS(d) {
            float v = r * (g[o + j] * gamma[j] - x[o + j] * r * dot);
            dx[o + j] = P.acc != 0u ? dx[o + j] + v : v;
        }
    }
}

__global__ void rms_norm_grad_gamma(Args args) {
    BUF(const float, g, 0); BUF(const float, x, 1); BUF(const float, inv, 2); BUF(float, part, 3);
    struct Pc { uint rows, d, block; }; PUSH(Pc);
    uint rows = P.rows, d = P.d, block = P.block;
    uint blocks = (rows + block - 1u) / block;
    FOR_EACH(blocks * d) {
        uint b = i / d, j = i % d;
        uint r1 = min(rows, (b + 1u) * block);
        float s = 0.0f;
        for (uint r = b * block; r < r1; r++) s += g[r * d + j] * x[r * d + j] * inv[r];
        part[i] = s;
    }
}

__global__ void col_sum(Args args) {
    BUF(const float, x, 0); BUF(float, o, 1);
    struct Pc { uint rows, d, acc; }; PUSH(Pc);
    uint d = P.d;
    FOR_EACH(d) {
        float s = 0.0f;
        for (uint r = 0u; r < P.rows; r++) s += x[r * d + i];
        o[i] = P.acc != 0u ? o[i] + s : s;
    }
}

__global__ void rope(Args args) {
    BUF(const float, x, 0); BUF(const float, cs, 1); BUF(const float, sn, 2); BUF(float, o, 3);
    struct Pc { uint n, d, cn, back, acc, heads, t; }; PUSH(Pc);
    uint d = P.d, h = d / 2u, heads = P.heads, t = P.t;
    FOR_EACH(P.n) {
        uint j = i % d, src = i;
        uint ci = i % P.cn;
        if (heads > 0u) {
            uint row = i / d, tt = row % t, hh = (row / t) % heads, b = row / (t * heads);
            src = ((b * t + tt) * heads + hh) * d + j;
            ci = tt * d + j;
        }
        uint pc = j < h ? ci + h : ci - h;
        if (P.back == 0u) {
            float rot = j < h ? -x[src + h] : x[src - h];
            float v = x[src] * cs[ci] + rot * sn[ci];
            o[i] = P.acc != 0u ? o[i] + v : v;
        } else {
            float rot = j < h ? x[i + h] * sn[pc] : -x[i - h] * sn[pc];
            float v = x[i] * cs[ci] + rot;
            o[src] = P.acc != 0u ? o[src] + v : v;
        }
    }
}

__global__ void silu_mul(Args args) {
    BUF(const float, a, 0); BUF(const float, b, 1); BUF(const float, g, 2); BUF(float, o, 3);
    struct Pc { uint n, mode, acc; }; PUSH(Pc);
    FOR_EACH(P.n) {
        float s = sigm(a[i]), v;
        if (P.mode == 0u) v = a[i] * s * b[i];
        else if (P.mode == 1u) v = g[i] * b[i] * s * (1.0f + a[i] * (1.0f - s));
        else v = g[i] * a[i] * s;
        o[i] = P.acc != 0u ? o[i] + v : v;
    }
}

__global__ void silu_mul_grad(Args args) {
    BUF(const float, a, 0); BUF(const float, b, 1); BUF(const float, g, 2); BUF(float, da, 3); BUF(float, db, 4);
    struct Pc { uint n, acc_a, acc_b; }; PUSH(Pc);
    FOR_EACH(P.n) {
        float s = sigm(a[i]), gv = g[i];
        float va = gv * b[i] * s * (1.0f + a[i] * (1.0f - s)), vb = gv * a[i] * s;
        da[i] = P.acc_a != 0u ? da[i] + va : va;
        db[i] = P.acc_b != 0u ? db[i] + vb : vb;
    }
}

__global__ void write_rows(Args args) {
    BUF(float, dst, 0); BUF(const float, src, 1); BUF(const uint, at, 2);
    struct Pc { uint n, h, t, d, dst_t; }; PUSH(Pc);
    uint h = P.h, t = P.t, d = P.d;
    FOR_EACH(P.n * h * t * d) {
        uint dd = i % d, j = (i / d) % t, hh = (i / (d * t)) % h, s = i / (d * t * h);
        dst[((at[2u * s] * h + hh) * P.dst_t + at[2u * s + 1u] + j) * d + dd] = src[i];
    }
}

#define MAX_T 2048u
__global__ void attn_decode(Args args) {
    BUF(const float, q, 0); BUF(const float, k, 1); BUF(const float, v, 2); BUF(const uint, pos, 3); BUF(float, o, 4);
    struct Pc { uint b, h_q, h_kv, t, d; float scale; }; PUSH(Pc);
    __shared__ float sc[MAX_T];
    uint l = threadIdx.x, b = P.b, h_q = P.h_q, h_kv = P.h_kv == 0u ? P.h_q : P.h_kv, t = P.t, d = P.d;
    uint g = h_q / h_kv;
    FOR_ROWS(b * h_q) {
        uint bi = row / h_q;
        uint hi = row % h_q;
        uint hkv_i = hi / g;
        uint n = min(pos[bi] + 1u, t);
        uint qo = row * d;
        uint ko = (bi * h_kv + hkv_i) * t * d;
        float m = -3.4e38f;
        for (uint j = l; j < n; j += WG) {
            float s = 0.0f;
            for (uint e = 0u; e < d; e++) s += q[qo + e] * k[ko + j * d + e];
            s *= P.scale;
            sc[j] = s;
            m = fmaxf(m, s);
        }
        m = group_max(m);
        float sum = 0.0f;
        for (uint j = l; j < n; j += WG) {
            float e = expf(sc[j] - m);
            sc[j] = e;
            sum += e;
        }
        sum = group_sum(sum);
        __syncthreads();
        for (uint c = l; c < d; c += WG) {
            float acc = 0.0f;
            for (uint j = 0u; j < n; j++) acc += sc[j] * v[ko + j * d + c];
            o[qo + c] = acc / sum;
        }
        __syncthreads();
    }
}

__global__ void repeat_kv(Args args) {
    BUF(const float, src, 0); BUF(float, o, 1);
    struct Pc { uint n, block, groups; }; PUSH(Pc);
    uint block = P.block, groups = P.groups;
    FOR_EACH(P.n) {
        uint e = i % block;
        uint b_out = i / block;
        uint b_in = b_out / groups;
        o[i] = src[b_in * block + e];
    }
}

__global__ void repeat_kv_grad(Args args) {
    BUF(const float, g, 0); BUF(float, dx, 1);
    struct Pc { uint n, block, groups, acc; }; PUSH(Pc);
    uint block = P.block, groups = P.groups;
    FOR_EACH(P.n) {
        uint e = i % block;
        uint b_in = i / block;
        uint b_out_base = b_in * groups;
        float sum = 0.0f;
        for (uint gi = 0u; gi < groups; gi++) {
            sum += g[(b_out_base + gi) * block + e];
        }
        dx[i] = P.acc != 0u ? dx[i] + sum : sum;
    }
}

// FlashAttention: онлайн-софтмакс плитками в shared memory, без выгрузки T×T в глобальную память
#define MAX_DH 256u
__global__ void flash_attn_causal(Args args) {
    BUF(const float, q, 0); BUF(const float, k, 1); BUF(const float, v, 2); BUF(float, o, 3);
    struct Pc { uint b, h_q, h_kv, t, d; float scale; }; PUSH(Pc);
    __shared__ float sc[MAX_T];
    __shared__ float q_smem[MAX_DH];
    uint b = P.b, h_q = P.h_q, h_kv = P.h_kv == 0u ? P.h_q : P.h_kv, t = P.t, d = P.d;
    uint g = h_q / h_kv;
    uint l = threadIdx.x;
    FOR_ROWS(b * h_q * t) {
        uint i = row % t;
        uint head_row = row / t;
        uint bi = head_row / h_q;
        uint hi = head_row % h_q;
        uint hkv_i = hi / g;
        uint qo = row * d;
        uint ko = (bi * h_kv + hkv_i) * t * d;
        uint n = i + 1u;

        // Коалесцированная загрузка вектора запроса q в shared memory
        for (uint e = l; e < d; e += WG) {
            q_smem[e] = q[qo + e];
        }
        __syncthreads();

        // Нахождение максимума и сохранение скалярных произведений в sc
        float m = -3.4e38f;
        for (uint j = l; j < n; j += WG) {
            float s = 0.0f;
            for (uint e = 0u; e < d; e++) s += q_smem[e] * k[ko + j * d + e];
            s *= P.scale;
            sc[j] = s;
            m = fmaxf(m, s);
        }
        m = group_max(m);

        // Вычисление весов экспонент в shared memory
        float sum = 0.0f;
        for (uint j = l; j < n; j += WG) {
            float e = expf(sc[j] - m);
            sc[j] = e;
            sum += e;
        }
        sum = group_sum(sum);
        __syncthreads();

        // Накопление выхода из sc без повторного вычисления dot(q, k)
        for (uint c = l; c < d; c += WG) {
            float acc = 0.0f;
            for (uint j = 0u; j < n; j++) {
                acc += sc[j] * v[ko + j * d + c];
            }
            o[qo + c] = acc / sum;
        }
        __syncthreads();
    }
}

__global__ void flash_attn_causal_grad(Args args) {
    BUF(const float, q, 0); BUF(const float, k, 1); BUF(const float, v, 2);
    BUF(const float, o, 3); BUF(const float, do_, 4);
    BUF(float, dq, 5); BUF(float, dk, 6); BUF(float, dv, 7);
    struct Pc { uint b, h_q, h_kv, t, d; float scale; }; PUSH(Pc);
    __shared__ float sc[MAX_T];
    __shared__ float p_smem[MAX_T];
    __shared__ float q_smem[MAX_DH];
    __shared__ float do_smem[MAX_DH];
    __shared__ float o_smem[MAX_DH];

    uint b = P.b, h_q = P.h_q, h_kv = P.h_kv == 0u ? P.h_q : P.h_kv, t = P.t, d = P.d;
    uint g = h_q / h_kv;
    uint l = threadIdx.x;

    FOR_ROWS(b * h_q * t) {
        uint i = row % t;
        uint head_row = row / t;
        uint bi = head_row / h_q;
        uint hi = head_row % h_q;
        uint hkv_i = hi / g;
        uint qo = row * d;
        uint ko = (bi * h_kv + hkv_i) * t * d;
        uint n = i + 1u;

        // Коалесцированная загрузка Q, dO, O в shared memory
        for (uint e = l; e < d; e += WG) {
            q_smem[e] = q[qo + e];
            do_smem[e] = do_[qo + e];
            o_smem[e] = o[qo + e];
        }
        __syncthreads();

        // 1. Расчет D_i = sum(do_smem * o_smem)
        float di_local = 0.0f;
        for (uint e = l; e < d; e += WG) {
            di_local += do_smem[e] * o_smem[e];
        }
        float di = group_sum(di_local);

        // 2. Расчет скоров внимания sc и нахождение максимума
        float m = -3.4e38f;
        for (uint j = l; j < n; j += WG) {
            float s = 0.0f;
            for (uint e = 0u; e < d; e++) s += q_smem[e] * k[ko + j * d + e];
            s *= P.scale;
            sc[j] = s;
            m = fmaxf(m, s);
        }
        m = group_max(m);

        // 3. Вычисление софтмакса P_ij
        float sum = 0.0f;
        for (uint j = l; j < n; j += WG) {
            float e = expf(sc[j] - m);
            sc[j] = e;
            sum += e;
        }
        sum = group_sum(sum);
        float inv_sum = 1.0f / fmaxf(sum, 1e-9f);

        for (uint j = l; j < n; j += WG) {
            p_smem[j] = sc[j] * inv_sum;
        }
        __syncthreads();

        // 4. Расчет dP_ij = do_i · v_j и dS_ij = P_ij * (dP_ij - D_i) * scale
        for (uint j = l; j < n; j += WG) {
            float dp = 0.0f;
            for (uint e = 0u; e < d; e++) {
                dp += do_smem[e] * v[ko + j * d + e];
            }
            float ds = p_smem[j] * (dp - di) * P.scale;
            sc[j] = ds; // сохраняем dS_ij в sc
        }
        __syncthreads();

        // 5. Аккумуляция dQ_i = sum(dS_ij * k_j)
        for (uint c = l; c < d; c += WG) {
            float acc_dq = 0.0f;
            for (uint j = 0u; j < n; j++) {
                acc_dq += sc[j] * k[ko + j * d + c];
            }
            dq[qo + c] = acc_dq;
        }

        // 6. Аккумуляция dK_j и dV_j через atomicAdd
        for (uint j = 0u; j < n; j++) {
            float ds = sc[j];
            float p_val = p_smem[j];
            for (uint c = l; c < d; c += WG) {
                atomicAdd(&dk[ko + j * d + c], ds * q_smem[c]);
                atomicAdd(&dv[ko + j * d + c], p_val * do_smem[c]);
            }
        }
        __syncthreads();
    }
}

// C (+)= op(A) · op(B), пакет по blockIdx.z. op(A): m×k (при транспонировании хранится k×m),
// op(B): k×n (хранится n×k). Блок 16×16 потоков считает плитку 64×64, поток — 4×4 числа
// (строки ty + 16·r, столбцы tx + 16·q: соседние потоки пишут соседние числа).
// По k — шагами по 16 через общую память.
#define TILE 64
#define BK 16
__global__ void gemm(Args args) {
    BUF(const float, A, 0); BUF(const float, B, 1); BUF(float, C, 2);
    struct Pc { uint m, k, n, flags, sa, sb, sc; }; PUSH(Pc);
    uint m = P.m, k = P.k, n = P.n;
    bool at = (P.flags & 1u) != 0u, bt = (P.flags & 2u) != 0u, add = (P.flags & 4u) != 0u;
    const float* a = A + (size_t)blockIdx.z * P.sa;
    const float* b = B + (size_t)blockIdx.z * P.sb;
    float* c = C + (size_t)blockIdx.z * P.sc;
    __shared__ float As[BK][TILE + 1];
    __shared__ float Bs[BK][TILE + 1];
    uint tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16u + tx;
    uint m0 = blockIdx.y * TILE, n0 = blockIdx.x * TILE;
    float acc[4][4];
    for (int r = 0; r < 4; r++) for (int q = 0; q < 4; q++) acc[r][q] = 0.0f;
    for (uint k0 = 0; k0 < k; k0 += BK) {
        // 64×16 чисел A и 16×64 чисел B на 256 потоков — по 4 каждого
        for (uint e = tid; e < TILE * BK; e += 256u) {
            uint r, kk;
            if (at) { kk = e / TILE; r = e % TILE; } else { r = e / BK; kk = e % BK; }
            uint gr = m0 + r, gk = k0 + kk;
            float va = 0.0f;
            if (gr < m && gk < k) va = at ? a[(size_t)gk * m + gr] : a[(size_t)gr * k + gk];
            As[kk][r] = va;
            uint cc, kb;
            if (bt) { cc = e / BK; kb = e % BK; } else { kb = e / TILE; cc = e % TILE; }
            uint gc = n0 + cc, gkb = k0 + kb;
            float vb = 0.0f;
            if (gc < n && gkb < k) vb = bt ? b[(size_t)gc * k + gkb] : b[(size_t)gkb * n + gc];
            Bs[kb][cc] = vb;
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < BK; kk++) {
            float av[4], bv[4];
            #pragma unroll
            for (int r = 0; r < 4; r++) av[r] = As[kk][ty + 16 * r];
            #pragma unroll
            for (int q = 0; q < 4; q++) bv[q] = Bs[kk][tx + 16 * q];
            #pragma unroll
            for (int r = 0; r < 4; r++)
                #pragma unroll
                for (int q = 0; q < 4; q++) acc[r][q] += av[r] * bv[q];
        }
        __syncthreads();
    }
    for (int r = 0; r < 4; r++) {
        uint gr = m0 + ty + 16 * r;
        if (gr >= m) continue;
        for (int q = 0; q < 4; q++) {
            uint gc = n0 + tx + 16 * q;
            if (gc >= n) continue;
            size_t o = (size_t)gr * n + gc;
            c[o] = add ? c[o] + acc[r][q] : acc[r][q];
        }
    }
}

__global__ void gemm_tc(Args args) {
    BUF(const float, A, 0); BUF(const float, B, 1); BUF(float, C, 2);
    struct Pc { uint m, k, n, flags, sa, sb, sc; }; PUSH(Pc);
    bool at = (P.flags & 1u) != 0u, bt = (P.flags & 2u) != 0u, add = (P.flags & 4u) != 0u;
    const float* a = A + (size_t)blockIdx.z * P.sa;
    const float* b = B + (size_t)blockIdx.z * P.sb;
    float* c = C + (size_t)blockIdx.z * P.sc;
    __shared__ __align__(32) TcSmem sm;
    // раскладка фрагментов — при компиляции: четыре варианта, выбор по флагам
    if (!at && !bt) gemm_tc_body<false, false>(sm, a, b, c, P.m, P.k, P.n, add);
    else if (!at && bt) gemm_tc_body<false, true>(sm, a, b, c, P.m, P.k, P.n, add);
    else if (at && !bt) gemm_tc_body<true, false>(sm, a, b, c, P.m, P.k, P.n, add);
    else gemm_tc_body<true, true>(sm, a, b, c, P.m, P.k, P.n, add);
}

}  // extern "C"
