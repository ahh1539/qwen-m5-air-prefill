#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>

extern "C" uint64_t ggml_metal_get_cont_ssm_conv_count(void);
extern "C" uint64_t ggml_metal_get_tiled_tr_count(void);

static int test_ssm_conv(ggml_backend_t dev, int C, int T, int nc, int n_seqs, bool silu) {
    auto run_once = [&](bool enable_fuse, double & avg_ms) -> std::vector<float> {
        setenv("GGML_METAL_FUSE_CONT_SSM_CONV", enable_fuse ? "1" : "0", 1);
        setenv("GGML_METAL_TILED_TRANSPOSE", "0", 1);
        size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> buf(ctx_sz);
        ggml_init_params params = { ctx_sz, buf.data(), true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * cols = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T + nc - 1, n_seqs);
        ggml_tensor * kern = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
        ggml_tensor * tr   = ggml_transpose(ctx, cols);
        ggml_tensor * ci   = ggml_cont(ctx, tr);
        ggml_tensor * cv   = ggml_ssm_conv(ctx, ci, kern);
        ggml_tensor * out  = silu ? ggml_silu(ctx, cv) : cv;
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, dev);
        std::vector<float> h_cols((size_t)C * (T + nc - 1) * n_seqs);
        std::vector<float> h_kern((size_t)nc * C);
        for (size_t i = 0; i < h_cols.size(); ++i) h_cols[i] = sinf((float)i * 0.137f) * 1.7f;
        for (size_t i = 0; i < h_kern.size(); ++i) h_kern[i] = cosf((float)i * 0.291f) * 0.5f;
        ggml_backend_tensor_set(cols, h_cols.data(), 0, h_cols.size() * sizeof(float));
        ggml_backend_tensor_set(kern, h_kern.data(), 0, h_kern.size() * sizeof(float));

        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        int reps = (C >= 4096 && T >= 512) ? 10 : 2;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < reps; ++r) {
            ggml_backend_graph_compute(dev, gf);
        }
        ggml_backend_synchronize(dev);
        auto t1 = std::chrono::high_resolution_clock::now();
        avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

        std::vector<float> res((size_t)C * T * n_seqs);
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
        ggml_backend_buffer_free(b);
        ggml_free(ctx);
        return res;
    };

    double ms_ref = 0, ms_opt = 0;
    auto r0 = run_once(false, ms_ref);
    uint64_t c0 = ggml_metal_get_cont_ssm_conv_count();
    auto r1 = run_once(true,  ms_opt);
    uint64_t c1 = ggml_metal_get_cont_ssm_conv_count();

    float max_err = 0.0f;
    int bit_diffs = 0;
    for (size_t i = 0; i < r0.size(); ++i) {
        if (memcmp(&r0[i], &r1[i], sizeof(float)) != 0) bit_diffs++;
        float e = fabsf(r0[i] - r1[i]);
        if (e > max_err) max_err = e;
    }
    bool ok = (max_err == 0.0f && bit_diffs == 0 && c1 > c0);
    printf("  [WIN D] C=%4d T=%3d nc=%d s=%d silu=%d | ref=%6.3f ms -> opt=%6.3f ms (%.2fx) | max_err=%.2e bit_diffs=%d dc=+%llu -> %s\n",
           C, T, nc, n_seqs, (int)silu, ms_ref, ms_opt, ms_ref / std::max(ms_opt, 1e-6),
           max_err, bit_diffs, (unsigned long long)(c1 - c0), ok ? "BIT-EXACT PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_tiled_tr(ggml_backend_t dev, int W, int H, int D) {
    auto run_once = [&](bool enable_tr, double & avg_ms) -> std::vector<float> {
        setenv("GGML_METAL_FUSE_CONT_SSM_CONV", "0", 1);
        setenv("GGML_METAL_TILED_TRANSPOSE", enable_tr ? "1" : "0", 1);
        size_t ctx_sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> buf(ctx_sz);
        ggml_init_params params = { ctx_sz, buf.data(), true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, H, W, D);
        ggml_tensor * out = ggml_cont(ctx, ggml_transpose(ctx, x)); // shape [W, H, D]
        ggml_cgraph * gf  = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, dev);
        std::vector<float> hx((size_t)W * H * D);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = (float)((int)(i * 2654435761u) & 0xFFFF) * 0.001f;
        ggml_backend_tensor_set(x, hx.data(), 0, hx.size() * sizeof(float));

        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        int reps = (W * H >= 2000000) ? 10 : 2;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t1 = std::chrono::high_resolution_clock::now();
        avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

        std::vector<float> res((size_t)W * H * D);
        ggml_backend_tensor_get(out, res.data(), 0, res.size() * sizeof(float));
        ggml_backend_buffer_free(b);
        ggml_free(ctx);
        return res;
    };

    double ms_ref = 0, ms_opt = 0;
    auto r0 = run_once(false, ms_ref);
    uint64_t c0 = ggml_metal_get_tiled_tr_count();
    auto r1 = run_once(true,  ms_opt);
    uint64_t c1 = ggml_metal_get_tiled_tr_count();

    int bit_diffs = 0;
    for (size_t i = 0; i < r0.size(); ++i) if (memcmp(&r0[i], &r1[i], sizeof(float)) != 0) bit_diffs++;
    bool ok = (bit_diffs == 0 && c1 > c0);
    printf("  [WIN E] %4dx%4dx%d | ref=%6.3f ms -> opt=%6.3f ms (%.2fx) | bit_diffs=%d dc=+%llu -> %s\n",
           W, H, D, ms_ref, ms_opt, ms_ref / std::max(ms_opt, 1e-6), bit_diffs, (unsigned long long)(c1 - c0),
           ok ? "BIT-EXACT PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    ggml_backend_t dev = ggml_backend_metal_init();
    int fails = 0;
    fails += test_ssm_conv(dev, 8192, 512, 4, 1, true);
    fails += test_ssm_conv(dev, 8192, 512, 4, 1, false);
    fails += test_ssm_conv(dev, 8192, 1,   4, 1, true);
    fails += test_ssm_conv(dev, 131,  37,  4, 2, true);
    fails += test_ssm_conv(dev, 257,  73,  3, 1, true);
    fails += test_ssm_conv(dev, 256,  65,  8, 1, true);
    fails += test_tiled_tr(dev, 515,  8192, 1);
    fails += test_tiled_tr(dev, 521,  8192, 1);
    fails += test_tiled_tr(dev, 4096, 512,  1);
    fails += test_tiled_tr(dev, 37,   131,  3);
    printf("WIN_DE_SUMMARY: failures=%d\n", fails);
    ggml_backend_free(dev);
    return fails ? 1 : 0;
}
