#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>

static void run_case(ggml_backend_t dev, int n_kv, int nt) {
    const int dk = 256, nq = 16, nkv = 2, n_sel = 2112;
    auto run_arm = [&](int st_mode, double & avg_ms) -> std::vector<float> {
        char buf_st[8]; snprintf(buf_st, sizeof(buf_st), "%d", st_mode);
        setenv("GGML_METAL_FA_SPARSE_TENSOR", buf_st, 1);
        setenv("GGML_METAL_FA_DIRECT_IDX", "1", 1);

        size_t sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        std::vector<uint8_t> mem(sz);
        ggml_init_params p = { sz, mem.data(), true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, dk, nt, nq, 1);
        ggml_tensor * K = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, dk, n_kv, nkv, 1);
        ggml_tensor * V = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, dk, n_kv, nkv, 1);
        ggml_tensor * keep = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_kv), 0.0f);
        ggml_tensor * topk = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 32, nt);
        ggml_tensor * pool = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 64, n_kv / 64);
        ggml_tensor * tail = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 64, nt);
        ggml_tensor * sel  = ggml_top_k_mask(ctx, keep, topk, nullptr, pool, tail);
        sel = ggml_reshape_4d(ctx, sel, n_kv, nt, 1, 1);
        ggml_tensor * out  = ggml_flash_attn_ext(ctx, Q, K, V, sel, 1.0f / sqrtf((float)dk), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_n_kv_max(out, n_sel);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, dev);
        std::vector<float> hq((size_t)dk*nt*nq);
        for (size_t i = 0; i < hq.size(); ++i) hq[i] = sinf((float)i * 0.031f) * 0.5f;
        ggml_backend_tensor_set(Q, hq.data(), 0, hq.size()*sizeof(float));

        std::vector<uint8_t> hkv(ggml_nbytes(K));
        for (size_t i = 0; i < hkv.size(); ++i) hkv[i] = (uint8_t)((i * 37 + 11) & 0xFF);
        // Set valid fp16 scales on each 18-byte Q4_0 block
        ggml_fp16_t sc = ggml_fp32_to_fp16(0.05f);
        for (size_t off = 0; off < hkv.size(); off += 18) memcpy(&hkv[off], &sc, 2);
        ggml_backend_tensor_set(K, hkv.data(), 0, hkv.size());
        ggml_backend_tensor_set(V, hkv.data(), 0, hkv.size());

        int n_pool = n_kv / 64;
        std::vector<int32_t> hpool(64 * n_pool);
        for (int i = 0; i < n_pool; ++i) for (int j = 0; j < 64; ++j) hpool[i*64 + j] = i*64 + j;
        std::vector<int32_t> htopk(32 * nt), htail(64 * nt);
        for (int t = 0; t < nt; ++t) {
            for (int k = 0; k < 32; ++k) htopk[t*32 + k] = (t / 8 + k * 5) % n_pool;
            for (int j = 0; j < 64; ++j) htail[t*64 + j] = (n_kv - 64) + j;
        }
        ggml_backend_tensor_set(pool, hpool.data(), 0, hpool.size()*sizeof(int32_t));
        ggml_backend_tensor_set(topk, htopk.data(), 0, htopk.size()*sizeof(int32_t));
        ggml_backend_tensor_set(tail, htail.data(), 0, htail.size()*sizeof(int32_t));

        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 6; ++r) ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t1 = std::chrono::high_resolution_clock::now();
        avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 6.0;

        std::vector<float> res((size_t)dk*nq*nt);
        ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
        ggml_backend_buffer_free(b);
        ggml_free(ctx);
        return res;
    };

    double ms1 = 0, ms2 = 0;
    auto r1 = run_arm(1, ms1);
    auto r2 = run_arm(2, ms2);
    float max_err = 0.0f;
    for (size_t i = 0; i < r1.size(); ++i) {
        float e = fabsf(r1[i] - r2[i]);
        if (e > max_err) max_err = e;
    }
    printf("  n_kv=%6d nt=%3d | ST1=%6.3f ms -> ST2(occ2)=%6.3f ms (%.2fx, 10L save=%+6.2f ms) | max_err=%.2e\n",
           n_kv, nt, ms1, ms2, ms1 / std::max(ms2, 1e-6), (ms1 - ms2) * 10.0, max_err);
}

int main() {
    ggml_backend_t dev = ggml_backend_metal_init();
    run_case(dev, 16384, 512);
    run_case(dev, 32768, 512);
    ggml_backend_free(dev);
    return 0;
}
