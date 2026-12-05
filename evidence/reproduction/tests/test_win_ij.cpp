#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>

extern "C" uint64_t ggml_metal_get_concat_ssm_count(void);
extern "C" uint64_t ggml_metal_get_cpy_f4_count(void);

static int test_concat_ssm(ggml_backend_t dev, int C, int T, int nc, int n_seqs, bool silu) {
    auto run_once = [&](bool enable_fuse, double & avg_ms) -> std::vector<float> {
        setenv("GGML_METAL_FUSE_CONCAT_SSM_CONV", enable_fuse ? "1" : "0", 1);
        setenv("GGML_METAL_FUSE_CONT_SSM_CONV", "0", 1);
        size_t sz = ggml_tensor_overhead() * 24 + ggml_graph_overhead();
        std::vector<uint8_t> buf(sz);
        ggml_init_params p = { sz, buf.data(), true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * st   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, nc - 1, n_seqs);
        ggml_tensor * x    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, C, T, n_seqs);
        ggml_tensor * kern = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, nc, C);
        ggml_tensor * cols = ggml_concat(ctx, st, x, 1);
        ggml_tensor * tr   = ggml_transpose(ctx, cols);
        ggml_tensor * ci   = ggml_cont(ctx, tr);
        ggml_tensor * cv   = ggml_ssm_conv(ctx, ci, kern);
        ggml_tensor * out  = silu ? ggml_silu(ctx, cv) : cv;
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, dev);
        std::vector<float> hst((size_t)C*(nc-1)*n_seqs), hx((size_t)C*T*n_seqs), hk((size_t)nc*C);
        for (size_t i = 0; i < hst.size(); ++i) hst[i] = sinf((float)i * 0.17f);
        for (size_t i = 0; i < hx.size(); ++i)  hx[i]  = cosf((float)i * 0.11f) * 1.4f;
        for (size_t i = 0; i < hk.size(); ++i)  hk[i]  = sinf((float)i * 0.31f) * 0.5f;
        ggml_backend_tensor_set(st,   hst.data(), 0, hst.size()*sizeof(float));
        ggml_backend_tensor_set(x,    hx.data(),  0, hx.size()*sizeof(float));
        ggml_backend_tensor_set(kern, hk.data(),  0, hk.size()*sizeof(float));

        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        int reps = (C >= 4096 && T >= 512) ? 10 : 2;
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < reps; ++r) ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t1 = std::chrono::high_resolution_clock::now();
        avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;

        std::vector<float> res((size_t)C*T*n_seqs);
        ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
        ggml_backend_buffer_free(b);
        ggml_free(ctx);
        return res;
    };

    double ms0 = 0, ms1 = 0;
    auto r0 = run_once(false, ms0);
    uint64_t c0 = ggml_metal_get_concat_ssm_count();
    auto r1 = run_once(true,  ms1);
    uint64_t c1 = ggml_metal_get_concat_ssm_count();

    int bit_diffs = 0; float max_err = 0.0f;
    for (size_t i = 0; i < r0.size(); ++i) {
        if (memcmp(&r0[i], &r1[i], sizeof(float)) != 0) bit_diffs++;
        float e = fabsf(r0[i] - r1[i]);
        if (e > max_err) max_err = e;
    }
    bool ok = (bit_diffs == 0 && max_err == 0.0f && c1 > c0);
    printf("  [WIN I] C=%4d T=%3d nc=%d s=%d silu=%d | ref=%6.3f ms -> opt=%6.3f ms (%.2fx) | bit_diffs=%d dc=+%llu -> %s\n",
           C, T, nc, n_seqs, (int)silu, ms0, ms1, ms0/std::max(ms1,1e-6), bit_diffs, (unsigned long long)(c1 - c0),
           ok ? "BIT-EXACT PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_cpy_f4(ggml_backend_t dev) {
    auto run_once = [&](bool enable_f4, double & avg_ms) -> std::vector<float> {
        setenv("GGML_METAL_CPY_F4", enable_f4 ? "1" : "0", 1);
        size_t sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> buf(sz);
        ggml_init_params p = { sz, buf.data(), true };
        ggml_context * ctx = ggml_init(p);

        // Exact QSA gate slice: view_3d(Qcur_full[8192, 512], 256, 16, 512, 2048, 32768, 1024) -> cont_2d(4096, 512)
        ggml_tensor * full = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 8192, 512);
        ggml_tensor * gate = ggml_view_3d(ctx, full, 256, 16, 512, 256*2*4, 256*2*16*4, 256*4);
        ggml_tensor * out  = ggml_cont_2d(ctx, gate, 4096, 512);
        ggml_cgraph * gf   = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, dev);
        std::vector<float> hf((size_t)8192*512);
        for (size_t i = 0; i < hf.size(); ++i) hf[i] = sinf((float)i * 0.017f);
        ggml_backend_tensor_set(full, hf.data(), 0, hf.size()*sizeof(float));

        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 10; ++r) ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t1 = std::chrono::high_resolution_clock::now();
        avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;

        std::vector<float> res((size_t)4096*512);
        ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
        ggml_backend_buffer_free(b);
        ggml_free(ctx);
        return res;
    };

    double ms0 = 0, ms1 = 0;
    auto r0 = run_once(false, ms0);
    uint64_t c0 = ggml_metal_get_cpy_f4_count();
    auto r1 = run_once(true,  ms1);
    uint64_t c1 = ggml_metal_get_cpy_f4_count();
    int bit_diffs = 0;
    for (size_t i = 0; i < r0.size(); ++i) if (memcmp(&r0[i], &r1[i], sizeof(float)) != 0) bit_diffs++;
    bool ok = (bit_diffs == 0 && c1 > c0);
    printf("  [WIN J] QSA gate 4096x512 | ref=%6.3f ms -> opt=%6.3f ms (%.2fx) | bit_diffs=%d dc=+%llu -> %s\n",
           ms0, ms1, ms0/std::max(ms1,1e-6), bit_diffs, (unsigned long long)(c1 - c0), ok ? "BIT-EXACT PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    ggml_backend_t dev = ggml_backend_metal_init();
    int fails = 0;
    fails += test_concat_ssm(dev, 8192, 512, 4, 1, true);
    fails += test_concat_ssm(dev, 8192, 512, 4, 1, false);
    fails += test_concat_ssm(dev, 8192, 1,   4, 1, true);
    fails += test_concat_ssm(dev, 131,  37,  4, 2, true);
    fails += test_concat_ssm(dev, 257,  73,  3, 1, true);
    fails += test_cpy_f4(dev);
    printf("WIN_IJ_SUMMARY: failures=%d\n", fails);
    ggml_backend_free(dev);
    return fails ? 1 : 0;
}
