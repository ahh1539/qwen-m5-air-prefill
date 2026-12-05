#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-metal.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

extern "C" uint64_t ggml_metal_fa_get_sparse_tensor_count(void);
extern "C" uint64_t ggml_metal_fa_get_vec_sparse_count(void);

struct TestCase {
    const char * name;
    int ne01;
    int n_head;
    int n_head_kv;
    int n_kv;
    int n_kv_max;
    int pattern; // 0=qsa_realistic, 1=isolated_single, 2=holes_in_blocks, 3=fully_masked_blocks, 4=long_dist_exact_2048, 5=fully_masked_row
    bool expect_st_dispatch;
};

static bool run_fa(
    ggml_backend_t backend,
    const std::vector<float> & q_data,
    const std::vector<float> & k_f32,
    const std::vector<float> & v_f32,
    const std::vector<ggml_fp16_t> & mask_f16,
    int ne01, int n_head, int n_head_kv, int dk, int n_kv, int n_kv_max, float scale,
    std::vector<float> & res_out)
{
    size_t ctx_size = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    ggml_init_params ip = { ctx_size, nullptr, true };
    ggml_context * ctx = ggml_init(ip);

    ggml_tensor * Q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,  dk, ne01, n_head,    1);
    ggml_tensor * K = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, dk, n_kv, n_head_kv, 1);
    ggml_tensor * V = ggml_new_tensor_4d(ctx, GGML_TYPE_Q4_0, dk, n_kv, n_head_kv, 1);
    ggml_tensor * M = ggml_new_tensor_4d(ctx, GGML_TYPE_F16,  n_kv, ne01, 1,       1);

    ggml_tensor * out = ggml_flash_attn_ext(ctx, Q, K, V, M, scale, 0.0f, 0.0f);
    int32_t hint = n_kv_max;
    memcpy(((int32_t *) out->op_params) + 4, &hint, sizeof(hint));

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return false; }

    std::vector<uint8_t> k_q(ggml_nbytes(K)), v_q(ggml_nbytes(V));
    ggml_quantize_chunk(GGML_TYPE_Q4_0, k_f32.data(), k_q.data(), 0, n_kv * n_head_kv, dk, nullptr);
    ggml_quantize_chunk(GGML_TYPE_Q4_0, v_f32.data(), v_q.data(), 0, n_kv * n_head_kv, dk, nullptr);

    ggml_backend_tensor_set(Q, q_data.data(), 0, ggml_nbytes(Q));
    ggml_backend_tensor_set(K, k_q.data(),    0, ggml_nbytes(K));
    ggml_backend_tensor_set(V, v_q.data(),    0, ggml_nbytes(V));
    ggml_backend_tensor_set(M, mask_f16.data(), 0, ggml_nbytes(M));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    enum ggml_status ec = ggml_backend_graph_compute(backend, gf);
    ggml_backend_synchronize(backend);

    res_out.resize(ggml_nelements(out));
    ggml_backend_tensor_get(out, res_out.data(), 0, ggml_nbytes(out));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ec == GGML_STATUS_SUCCESS;
}

static bool compare_check(const char * label, const std::vector<float> & a, const std::vector<float> & b,
                          float max_tol, double min_cos) {
    if (a.size() != b.size() || a.empty()) {
        printf("  %-28s | FAIL size mismatch\n", label);
        return false;
    }
    std::vector<float> errs(a.size());
    double dot = 0, na = 0, nb = 0;
    float max_e = 0.0f;
    int n_nan = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { n_nan++; continue; }
        float e = std::fabs(a[i] - b[i]);
        errs[i] = e;
        if (e > max_e) max_e = e;
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    std::sort(errs.begin(), errs.end());
    auto q = [&](double p) { return errs[std::min(errs.size() - 1, (size_t)(p * errs.size()))]; };
    double cos = (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : ((na == 0 && nb == 0) ? 1.0 : 0.0);
    bool ok = (n_nan == 0) && (max_e <= max_tol) && (cos >= min_cos);
    printf("  %-28s | p50=%.2e p95=%.2e p99=%.2e max=%.2e cos=%.7f nan=%d -> %s\n",
        label, q(0.50), q(0.95), q(0.99), max_e, cos, n_nan, ok ? "PASS" : "FAIL");
    return ok;
}

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_t mtl = ggml_backend_metal_init();
    if (!mtl || !cpu) { fprintf(stderr, "Backend init failed\n"); return 1; }

    const int dk = 256;
    const float scale = 1.0f / std::sqrt((float)dk);
    const ggml_fp16_t h_zero = ggml_fp32_to_fp16(0.0f);
    const ggml_fp16_t h_ninf = ggml_fp32_to_fp16(-INFINITY);

    // Predeclared strict tolerances:
    //   sparse_tensor vs fa_vec:  max_abs <= 2.5e-4, cos >= 0.999990 (baseline fa_vec vs CPU_f32 is ~5.2e-4)
    //   metal vs CPU_f32 (same quantized Q4_0 K/V): max_abs <= 1.0e-3, cos >= 0.999990
    const float TOL_ST_VS_VEC = 2.5e-4f;
    const float TOL_VS_CPU    = 1.0e-3f;
    const double MIN_COS      = 0.999990;

    std::vector<TestCase> cases = {
        {"1_isolated_single_511",      17, 16, 2,   511,   64, 1, true},
        {"2_holes_in_blocks_2047",     33, 16, 2,  2047,  512, 2, true},
        {"3_boundary_2048",            32, 16, 2,  2048, 2048, 0, true},
        {"4_boundary_2049",            33, 16, 2,  2049, 2048, 0, true},
        {"5_fully_masked_blks_4096",   64, 16, 2,  4096,  512, 3, true},
        {"6_long_exact_2048_in_16384", 32, 16, 2, 16384, 2048, 4, true},
        {"7_fully_masked_rows_2048",   24, 16, 2,  2048,  512, 5, true},
        {"8_partial_last_511",        511, 16, 2,  4096, 2048, 0, true},
        {"9_fallback_short_ne01_8",     8, 16, 2,  2048,  512, 0, false},
        {"10_fallback_gqa4_heads_8",   32,  8, 2,  2048,  512, 0, false},
        {"11_fallback_gqa16_heads_32", 32, 32, 2,  2048,  512, 0, false},
        {"12_extreme_selective_rescl", 32, 16, 2,  2048, 2048, 6, true},
    };

    const int seeds[3] = {42, 1337, 9999};
    int failures = 0;

    for (const auto & tc : cases) {
        // Run all 3 seeds on compact cases, 1 seed on huge 511-row / 16K cases
        int n_seeds = (tc.ne01 <= 64 && tc.n_kv <= 4096) ? 3 : 1;
        for (int si = 0; si < n_seeds; ++si) {
            int seed = seeds[si];
            printf("\n=== CASE: %s (seed=%d ne01=%d H=%d/%d n_kv=%d hint=%d expect_st=%d) ===\n",
                tc.name, seed, tc.ne01, tc.n_head, tc.n_head_kv, tc.n_kv, tc.n_kv_max, (int)tc.expect_st_dispatch);

            std::mt19937 rng(seed);
            std::normal_distribution<float> nd(0.0f, 0.5f);
            std::vector<float> q(dk * tc.ne01 * tc.n_head);
            std::vector<float> k(dk * tc.n_kv * tc.n_head_kv);
            std::vector<float> v(dk * tc.n_kv * tc.n_head_kv);
            for (auto & x : q) x = nd(rng);
            for (auto & x : k) x = nd(rng);
            for (auto & x : v) x = nd(rng);
            if (tc.pattern == 6) {
                // Extreme selective rescale: boost head 0..3 queries & late K keys so heads 0..3 rescale by >+25 in later blocks while heads 4..7 stay small!
                for (int iq = 0; iq < tc.ne01; ++iq) {
                    for (int h = 0; h < 4; ++h) {
                        for (int d = 0; d < dk; ++d) q[((size_t)h * tc.ne01 + iq) * dk + d] = (d < 32) ? 6.0f : 0.0f;
                    }
                    for (int h = 4; h < 8; ++h) {
                        for (int d = 0; d < dk; ++d) q[((size_t)h * tc.ne01 + iq) * dk + d] = 0.05f * nd(rng);
                    }
                }
                for (int ik = 1024; ik < tc.n_kv; ++ik) {
                    for (int d = 0; d < 32; ++d) k[(size_t)ik * dk + d] = 2.5f;
                }
            }

            std::vector<ggml_fp16_t> mask(tc.n_kv * tc.ne01, h_ninf);
            for (int iq = 0; iq < tc.ne01; ++iq) {
                auto set_valid = [&](int ik) {
                    if (ik >= 0 && ik < tc.n_kv) mask[(size_t)iq * tc.n_kv + ik] = h_zero;
                };
                if (tc.pattern == 1) {
                    set_valid((iq * 37 + 13 + seed) % tc.n_kv);
                } else if (tc.pattern == 2) {
                    for (int b = 0; b < tc.n_kv; b += 128) {
                        set_valid(b + (iq % 7));
                        set_valid(b + 15);
                        set_valid(b + 31);
                    }
                } else if (tc.pattern == 3) {
                    for (int ik = 0; ik < 64; ++ik) set_valid(ik);
                    for (int ik = tc.n_kv - 64; ik < tc.n_kv; ++ik) set_valid(ik);
                    set_valid(2049);
                } else if (tc.pattern == 4) {
                    // EXACTLY 2048 valid entries spread across [0..16383] (including 0, 17, 16383)
                    int cnt = 0;
                    int anchors[5] = {0, 17, 4095, 8191, tc.n_kv - 1};
                    for (int a : anchors) {
                        if (mask[(size_t)iq * tc.n_kv + a] == h_ninf) { set_valid(a); cnt++; }
                    }
                    int stride = tc.n_kv / 2048;
                    for (int p = 0; p < tc.n_kv && cnt < 2048; p += stride) {
                        int idx = (p + iq * 3) % tc.n_kv;
                        if (mask[(size_t)iq * tc.n_kv + idx] == h_ninf) { set_valid(idx); cnt++; }
                    }
                    for (int p = 0; p < tc.n_kv && cnt < 2048; ++p) {
                        if (mask[(size_t)iq * tc.n_kv + p] == h_ninf) { set_valid(p); cnt++; }
                    }
                } else if (tc.pattern == 5) {
                    // Mix of fully masked rows (even iq) and valid rows (odd iq)
                    if (iq % 2 == 1) {
                        for (int ik = 0; ik < 64; ++ik) set_valid(ik);
                    }
                } else {
                    int count = 0;
                    for (int ik = std::max(0, tc.n_kv - 512); ik < tc.n_kv && count < tc.n_kv_max; ++ik, ++count) set_valid(ik);
                    for (int p = 0; p < tc.n_kv - 512 && count + 4 <= tc.n_kv_max; p += 16) {
                        if (((p / 16) + iq) % 3 == 0) {
                            for (int t = 0; t < 4; ++t) { set_valid(p + t); ++count; }
                        }
                    }
                }
            }

            std::vector<float> out_vec, out_st;
            uint64_t st0 = ggml_metal_fa_get_sparse_tensor_count();
            uint64_t vc0 = ggml_metal_fa_get_vec_sparse_count();
            setenv("GGML_METAL_FA_SPARSE_TENSOR", "0", 1);
            if (!run_fa(mtl, q, k, v, mask, tc.ne01, tc.n_head, tc.n_head_kv, dk, tc.n_kv, tc.n_kv_max, scale, out_vec)) {
                printf("  FAIL: fa_vec compute error\n"); failures++; continue;
            }
            uint64_t st1 = ggml_metal_fa_get_sparse_tensor_count();
            uint64_t vc1 = ggml_metal_fa_get_vec_sparse_count();

            setenv("GGML_METAL_FA_SPARSE_TENSOR", "1", 1);
            if (!run_fa(mtl, q, k, v, mask, tc.ne01, tc.n_head, tc.n_head_kv, dk, tc.n_kv, tc.n_kv_max, scale, out_st)) {
                printf("  FAIL: sparse_tensor compute error\n"); failures++; continue;
            }
            uint64_t st2 = ggml_metal_fa_get_sparse_tensor_count();
            uint64_t vc2 = ggml_metal_fa_get_vec_sparse_count();

            uint64_t d_st_ctrl = st1 - st0, d_vc_ctrl = vc1 - vc0;
            uint64_t d_st_cand = st2 - st1, d_vc_cand = vc2 - vc1;
            bool dispatch_ok = (d_st_ctrl == 0 && d_vc_ctrl == 1) &&
                (tc.expect_st_dispatch ? (d_st_cand == 1 && d_vc_cand == 0) : (d_st_cand == 0 && d_vc_cand == 1));
            printf("  dispatch ctrl(st=%llu,vec=%llu) cand(st=%llu,vec=%llu) -> %s\n",
                (unsigned long long)d_st_ctrl, (unsigned long long)d_vc_ctrl,
                (unsigned long long)d_st_cand, (unsigned long long)d_vc_cand,
                dispatch_ok ? "PASS" : "FAIL");
            if (!dispatch_ok) failures++;

            if (!compare_check("sparse_tensor vs fa_vec", out_st, out_vec, TOL_ST_VS_VEC, MIN_COS)) failures++;

            if (tc.ne01 <= 64 && tc.n_kv <= 4096 && si == 0) {
                std::vector<float> out_cpu;
                if (!run_fa(cpu, q, k, v, mask, tc.ne01, tc.n_head, tc.n_head_kv, dk, tc.n_kv, tc.n_kv_max, scale, out_cpu)) {
                    printf("  FAIL: CPU compute error\n"); failures++;
                } else {
                    if (!compare_check("fa_vec vs CPU_q4 (ref)", out_vec, out_cpu, TOL_VS_CPU, MIN_COS)) failures++;
                    if (!compare_check("sparse_tensor vs CPU_q4", out_st, out_cpu, TOL_VS_CPU, MIN_COS)) failures++;
                }
            }
        }
    }

    // Negative control: verify harness detects a 1e-2 perturbation!
    printf("\n=== NEGATIVE CONTROL (perturbed output must FAIL check) ===\n");
    std::vector<float> a(256, 0.25f), b(256, 0.25f);
    b[7] += 1e-2f;
    bool neg_detected = !compare_check("neg_ctrl_perturbed_1e-2", a, b, TOL_ST_VS_VEC, MIN_COS);
    printf("  negative_control_detected = %s\n", neg_detected ? "PASS" : "FAIL");
    if (!neg_detected) failures++;

    ggml_backend_free(mtl);
    ggml_backend_free(cpu);
    printf("\nSUMMARY: failures=%d\n", failures);
    return failures == 0 ? 0 : 1;
}
