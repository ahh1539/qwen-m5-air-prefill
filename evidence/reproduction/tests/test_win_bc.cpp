#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
extern "C" uint64_t ggml_metal_get_direct_idx_count(void);
extern "C" uint64_t ggml_metal_get_hc_fuse_count(void);

static double bench_gf(ggml_backend_t mtl, ggml_cgraph * gf, int warmup, int reps) {
    for (int i = 0; i < warmup; ++i)
        if (ggml_backend_graph_compute(mtl, gf) != GGML_STATUS_SUCCESS) return -1.0;
    ggml_backend_synchronize(mtl);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < reps; ++i)
        if (ggml_backend_graph_compute(mtl, gf) != GGML_STATUS_SUCCESS) return -1.0;
    ggml_backend_synchronize(mtl);
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
}

static int test_win_c_depth(ggml_backend_t mtl, int n_kv, int n_tokens, int seed) {
    const int kpool = 4, n_pool = n_kv / kpool, n_top_pool = std::min(n_pool, 512), n_tail = 6;
    const int dk = 256, n_head = 16, n_head_kv = 2;
    size_t ctx_sz = ggml_tensor_overhead() * 64 + ggml_graph_overhead() * 4;
    ggml_context * ctx = ggml_init({ ctx_sz, nullptr, true });

    ggml_tensor * keep      = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F16, n_kv), 0.0f);
    ggml_tensor * top_k     = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_top_pool, n_tokens);
    ggml_tensor * score     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_pool, n_tokens);
    ggml_tensor * pool_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kpool, n_pool);
    ggml_tensor * tail_idxs = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_tail, n_tokens);

    ggml_tensor * sel = ggml_top_k_mask(ctx, keep, top_k, score, pool_idxs, tail_idxs);
    ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  dk, n_tokens, n_head,    1);
    ggml_tensor * K = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, dk, n_kv,     n_head_kv, 1);
    ggml_tensor * V = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, dk, n_kv,     n_head_kv, 1);
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, Q, K, V, sel, 1.0f / std::sqrt((float)dk), 0.0f, 0.0f);
    int32_t hint = 2048;
    memcpy(((int32_t *) fa->op_params) + 4, &hint, sizeof(hint));

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, mtl);
    if (!buf) { printf("ALLOC FAIL\n"); ggml_free(ctx); return 1; }

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> h_q(dk * n_tokens * n_head), h_k(dk * n_kv * n_head_kv), h_v(dk * n_kv * n_head_kv);
    for (auto & x : h_q) x = nd(rng);
    for (auto & x : h_k) x = nd(rng);
    for (auto & x : h_v) x = nd(rng);
    std::vector<uint8_t> kq(ggml_nbytes(K)), vq(ggml_nbytes(V));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, h_k.data(), kq.data(), 0, n_kv * n_head_kv, dk, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, h_v.data(), vq.data(), 0, n_kv * n_head_kv, dk, nullptr);

    // Adversarial pools/picks/scores/tail: NaN, +inf, -inf, duplicates, OOB, sentinels!
    std::vector<int32_t> h_pidxs(kpool * n_pool);
    for (int p = 0; p < n_pool; ++p)
        for (int k = 0; k < kpool; ++k)
            h_pidxs[p * kpool + k] = (p == 0 && k == 3) ? -2 : ((p == 1 && k == 2) ? n_kv + 5 : p * kpool + k);
    std::vector<int32_t> h_topk(n_top_pool * n_tokens);
    std::vector<float> h_score(n_pool * n_tokens);
    const float sc_vals[5] = { -INFINITY, std::numeric_limits<float>::quiet_NaN(), 0.0f, 1.5f, INFINITY };
    for (int t = 0; t < n_tokens; ++t) {
        for (int p = 0; p < n_pool; ++p) h_score[t * n_pool + p] = sc_vals[(p + t) % 5];
        for (int i = 0; i < n_top_pool; ++i) {
            if (i == 0) h_topk[t * n_top_pool + i] = -1; // OOB negative
            else if (i == 1) h_topk[t * n_top_pool + i] = n_pool + 3; // OOB high
            else if (i == 2) h_topk[t * n_top_pool + i] = 3; // duplicate with i==3
            else h_topk[t * n_top_pool + i] = (i * std::max(1, n_pool / n_top_pool) + t) % n_pool;
        }
    }
    std::vector<int32_t> h_tidxs(n_tail * n_tokens);
    for (int t = 0; t < n_tokens; ++t) {
        h_tidxs[t * n_tail + 0] = 0;
        h_tidxs[t * n_tail + 1] = n_kv - 1;
        h_tidxs[t * n_tail + 2] = n_kv; // sentinel
        h_tidxs[t * n_tail + 3] = -1;   // negative
        h_tidxs[t * n_tail + 4] = 12;   // duplicate with pool 3
        h_tidxs[t * n_tail + 5] = 12;   // duplicate with itself
    }

    ggml_backend_tensor_set(Q, h_q.data(), 0, ggml_nbytes(Q));
    ggml_backend_tensor_set(K, kq.data(),  0, ggml_nbytes(K));
    ggml_backend_tensor_set(V, vq.data(),  0, ggml_nbytes(V));
    ggml_backend_tensor_set(top_k, h_topk.data(), 0, ggml_nbytes(top_k));
    ggml_backend_tensor_set(score, h_score.data(), 0, ggml_nbytes(score));
    ggml_backend_tensor_set(pool_idxs, h_pidxs.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(tail_idxs, h_tidxs.data(), 0, ggml_nbytes(tail_idxs));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fa);

    setenv("GGML_METAL_FA_SPARSE_TENSOR", "1", 1);
    setenv("GGML_METAL_FA_DIRECT_IDX", "0", 1);
    double ms_ref = bench_gf(mtl, gf, 1, 5);
    std::vector<float> out_ref(ggml_nelements(fa));
    ggml_backend_tensor_get(fa, out_ref.data(), 0, ggml_nbytes(fa));

    setenv("GGML_METAL_FA_DIRECT_IDX", "1", 1);
    double ms_dir = bench_gf(mtl, gf, 1, 5);
    std::vector<float> out_dir(ggml_nelements(fa));
    ggml_backend_tensor_get(fa, out_dir.data(), 0, ggml_nbytes(fa));

    float max_e = 0.0f;
    int n_nan = 0;
    for (size_t i = 0; i < out_ref.size(); ++i) {
        if (!std::isfinite(out_ref[i]) || !std::isfinite(out_dir[i])) { n_nan++; continue; }
        max_e = std::max(max_e, std::fabs(out_ref[i] - out_dir[i]));
    }
    bool ok = (n_nan == 0 && max_e == 0.0f);
    printf("  [WIN C] n_kv=%6d nt=%3d | ref=%6.2f ms -> dir=%6.2f ms (10L save=%5.1f ms) | max_err=%.2e nan=%d -> %s\n",
        n_kv, n_tokens, ms_ref, ms_dir, 10.0 * (ms_ref - ms_dir), max_e, n_nan, ok ? "BIT-EXACT PASS" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? 0 : 1;
}

static int test_win_b(ggml_backend_t mtl) {
    const int n_embd = 2048, nt = 512, hc = 4;
    size_t ctx_sz = ggml_tensor_overhead() * 64 + ggml_graph_overhead() * 4;
    ggml_context * ctx = ggml_init({ ctx_sz, nullptr, true });

    ggml_tensor * x   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, nt);
    ggml_tensor * res = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, nt);
    ggml_tensor * inj = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hc, nt);

    ggml_tensor * w = ggml_sigmoid(ctx, inj);
    w = ggml_scale(ctx, w, 2.0f);
    ggml_tensor * out = ggml_dsv4_hc_post(ctx, x, res, w, nullptr);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, mtl);
    std::mt19937 rng(77); std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> hx(n_embd*nt), hr(n_embd*hc*nt), hi(hc*nt);
    for (auto & v : hx) v = nd(rng);
    for (auto & v : hr) v = nd(rng);
    for (auto & v : hi) v = nd(rng);
    ggml_backend_tensor_set(x, hx.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(res, hr.data(), 0, ggml_nbytes(res));
    ggml_backend_tensor_set(inj, hi.data(), 0, ggml_nbytes(inj));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    setenv("GGML_METAL_FUSE_HC_POST", "0", 1);
    double ms0 = bench_gf(mtl, gf, 2, 10);
    std::vector<float> o0(ggml_nelements(out));
    ggml_backend_tensor_get(out, o0.data(), 0, ggml_nbytes(out));

    setenv("GGML_METAL_FUSE_HC_POST", "1", 1);
    double ms1 = bench_gf(mtl, gf, 2, 10);
    std::vector<float> o1(ggml_nelements(out));
    ggml_backend_tensor_get(out, o1.data(), 0, ggml_nbytes(out));

    float max_e = 0.0f;
    for (size_t i = 0; i < o0.size(); ++i) max_e = std::max(max_e, std::fabs(o0[i] - o1[i]));
    bool ok = (max_e <= 1e-6f);
    printf("  [WIN B] 1-op HC_POST(512x2048) | unfused=%5.3f ms -> fused=%5.3f ms (80x/ub save=%5.2f ms) | max_err=%.2e -> %s\n",
        ms0, ms1, 80.0 * (ms0 - ms1), max_e, ok ? "PASS" : "FAIL");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok ? 0 : 1;
}

int main() {
    ggml_backend_t mtl = ggml_backend_metal_init();
    if (!mtl) return 1;
    int fails = 0;
    fails += test_win_b(mtl);
    for (int d : { 4160, 8192, 32768, 86000, 150407, 163840 }) {
        fails += test_win_c_depth(mtl, d, d <= 32768 ? 512 : 128, 100 + d);
    }
    ggml_backend_free(mtl);
    printf("DISPATCH_COUNTS: direct_idx=%llu hc_fuse=%llu\n", (unsigned long long)ggml_metal_get_direct_idx_count(), (unsigned long long)ggml_metal_get_hc_fuse_count());
    if (ggml_metal_get_direct_idx_count() == 0 || ggml_metal_get_hc_fuse_count() == 0) fails++;
    printf("WIN_BC_SUMMARY: failures=%d\n", fails);
    return fails == 0 ? 0 : 1;
}
