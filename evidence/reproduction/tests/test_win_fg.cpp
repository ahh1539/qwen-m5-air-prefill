#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>

extern "C" uint64_t ggml_metal_get_mmid_reuse_count(void);
extern "C" uint64_t ggml_metal_get_mmid_zskip_count(void);
extern "C" uint64_t ggml_metal_get_sig_mul_count(void);

static int test_mmid_gate_up_down(ggml_backend_t dev, bool with_neg1) {
    auto run_once = [&](bool enable_opt, double & avg_ms) -> std::vector<float> {
        setenv("GGML_METAL_MMID_OPT", enable_opt ? "1" : "0", 1);
        size_t sz = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
        std::vector<uint8_t> buf(sz);
        ggml_init_params p = { sz, buf.data(), true };
        ggml_context * ctx = ggml_init(p);

        const int ne00 = 256, ne01 = 128, ne02 = 64, topk = 8, nt = 128;
        ggml_tensor * wg = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, ne00, ne01, ne02);
        ggml_tensor * wu = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, ne00, ne01, ne02);
        ggml_tensor * wd = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, ne01, ne00, ne02);
        ggml_tensor * x  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne00, 1, nt);
        ggml_tensor * ids = nullptr;
        ggml_tensor * logits = nullptr;
        if (!with_neg1) {
            logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne02, nt);
            ggml_tensor * as = ggml_argsort(ctx, logits, GGML_SORT_ORDER_DESC);
            ids = ggml_view_2d(ctx, as, topk, nt, as->nb[1], 0);
        } else {
            ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk, nt);
        }
        ggml_tensor * g = ggml_mul_mat_id(ctx, wg, x, ids);
        ggml_tensor * u = ggml_mul_mat_id(ctx, wu, x, ids);
        ggml_tensor * h = ggml_swiglu_split(ctx, g, u);
        ggml_tensor * d = ggml_mul_mat_id(ctx, wd, h, ids);

        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, d);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, dev);

        std::vector<ggml_fp16_t> hwg((size_t)ne00*ne01*ne02), hwu((size_t)ne00*ne01*ne02), hwd((size_t)ne01*ne00*ne02);
        for (size_t i = 0; i < hwg.size(); ++i) {
            hwg[i] = ggml_fp32_to_fp16(sinf((float)i * 0.013f) * 0.1f);
            hwu[i] = ggml_fp32_to_fp16(cosf((float)i * 0.017f) * 0.1f);
            hwd[i] = ggml_fp32_to_fp16(sinf((float)i * 0.019f) * 0.1f);
        }
        std::vector<float> hx((size_t)ne00*nt);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = cosf((float)i * 0.071f);
        ggml_backend_tensor_set(wg, hwg.data(), 0, hwg.size()*sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(wu, hwu.data(), 0, hwu.size()*sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(wd, hwd.data(), 0, hwd.size()*sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(x,  hx.data(),  0, hx.size()*sizeof(float));
        if (!with_neg1) {
            std::vector<float> hl((size_t)ne02*nt);
            for (size_t i = 0; i < hl.size(); ++i) hl[i] = sinf((float)i * 0.37f);
            ggml_backend_tensor_set(logits, hl.data(), 0, hl.size()*sizeof(float));
        } else {
            std::vector<int32_t> hi((size_t)topk*nt);
            for (int t = 0; t < nt; ++t) for (int k = 0; k < topk; ++k)
                hi[t*topk + k] = (k == 3 || (t % 7 == 0 && k == 0)) ? -1 : ((t*5 + k*11) % ne02);
            ggml_backend_tensor_set(ids, hi.data(), 0, hi.size()*sizeof(int32_t));
        }

        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 10; ++r) ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t1 = std::chrono::high_resolution_clock::now();
        avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;

        std::vector<float> res((size_t)ne00*topk*nt);
        ggml_backend_tensor_get(d, res.data(), 0, res.size()*sizeof(float));
        ggml_backend_buffer_free(b);
        ggml_free(ctx);
        return res;
    };

    double ms0 = 0, ms1 = 0;
    auto r0 = run_once(false, ms0);
    uint64_t cr0 = ggml_metal_get_mmid_reuse_count(), cz0 = ggml_metal_get_mmid_zskip_count();
    auto r1 = run_once(true,  ms1);
    uint64_t cr1 = ggml_metal_get_mmid_reuse_count(), cz1 = ggml_metal_get_mmid_zskip_count();

    int bit_diffs = 0; float max_err = 0.0f;
    for (size_t i = 0; i < r0.size(); ++i) {
        if (memcmp(&r0[i], &r1[i], sizeof(float)) != 0) bit_diffs++;
        float e = fabsf(r0[i] - r1[i]);
        if (e > max_err) max_err = e;
    }
    bool ok = (bit_diffs == 0 && max_err == 0.0f && (cr1 > cr0) && (with_neg1 ? (cz1 == cz0) : (cz1 > cz0)));
    printf("  [WIN F] neg1=%d | ref=%.3f ms -> opt=%.3f ms | max_err=%.2e bit_diffs=%d reuse=+%llu zskip=+%llu -> %s\n",
           (int)with_neg1, ms0, ms1, max_err, bit_diffs,
           (unsigned long long)(cr1 - cr0), (unsigned long long)(cz1 - cz0),
           ok ? "BIT-EXACT PASS" : "FAIL");
    return ok ? 0 : 1;
}

static int test_sigmoid_mul(ggml_backend_t dev, int ne0, int ne1, int ne2, bool bcast_g, bool strided_g) {
    auto run_once = [&](bool enable_opt, double & avg_ms) -> std::vector<float> {
        setenv("GGML_METAL_FUSE_SIGMOID_MUL", enable_opt ? "1" : "0", 1);
        size_t sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> buf(sz);
        ggml_init_params p = { sz, buf.data(), true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, ne0, ne1, ne2);
        ggml_tensor * g_base = nullptr;
        ggml_tensor * g = nullptr;
        if (strided_g) {
            g_base = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0 * ne1 * 3, ne2);
            g = ggml_view_3d(ctx, g_base, ne0, ne1, ne2, ne0 * sizeof(float), g_base->nb[1], ne0 * ne1 * 2 * sizeof(float));
        } else {
            g_base = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, bcast_g ? 1 : ne0, ne1, ne2);
            g = g_base;
        }
        ggml_tensor * sg = ggml_sigmoid(ctx, g);
        ggml_tensor * out = ggml_mul(ctx, x, sg);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);
        ggml_backend_buffer_t b = ggml_backend_alloc_ctx_tensors(ctx, dev);

        std::vector<float> hx((size_t)ne0*ne1*ne2), hg(ggml_nelements(g_base));
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = sinf((float)i * 0.13f);
        for (size_t i = 0; i < hg.size(); ++i) hg[i] = cosf((float)i * 0.29f) * 3.0f;
        ggml_backend_tensor_set(x, hx.data(), 0, hx.size()*sizeof(float));
        ggml_backend_tensor_set(g_base, hg.data(), 0, hg.size()*sizeof(float));

        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 10; ++r) ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t1 = std::chrono::high_resolution_clock::now();
        avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;

        std::vector<float> res((size_t)ne0*ne1*ne2);
        ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
        ggml_backend_buffer_free(b);
        ggml_free(ctx);
        return res;
    };

    double ms0 = 0, ms1 = 0;
    auto r0 = run_once(false, ms0);
    uint64_t cs0 = ggml_metal_get_sig_mul_count();
    auto r1 = run_once(true,  ms1);
    uint64_t cs1 = ggml_metal_get_sig_mul_count();

    int bit_diffs = 0; float max_err = 0.0f;
    for (size_t i = 0; i < r0.size(); ++i) {
        if (memcmp(&r0[i], &r1[i], sizeof(float)) != 0) bit_diffs++;
        float e = fabsf(r0[i] - r1[i]);
        if (e > max_err) max_err = e;
    }
    bool ok = (bit_diffs == 0 && max_err == 0.0f && cs1 > cs0);
    printf("  [WIN G] %4dx%2dx%3d bcast=%d strided=%d | ref=%.3f ms -> opt=%.3f ms (%.2fx) | bit_diffs=%d dc=+%llu -> %s\n",
           ne0, ne1, ne2, (int)bcast_g, (int)strided_g, ms0, ms1, ms0/std::max(ms1,1e-6),
           bit_diffs, (unsigned long long)(cs1 - cs0), ok ? "BIT-EXACT PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    ggml_backend_t dev = ggml_backend_metal_init();
    int fails = 0;
    fails += test_mmid_gate_up_down(dev, false);
    fails += test_mmid_gate_up_down(dev, true);
    fails += test_sigmoid_mul(dev, 128,  32, 512, false, true);  // GDN build_norm_gated strided z_2d
    fails += test_sigmoid_mul(dev, 4096, 512, 1,  false, false); // QSA output gate
    fails += test_sigmoid_mul(dev, 2048, 512, 1,  true,  false); // Shared expert broadcast gate
    printf("WIN_FG_SUMMARY: failures=%d\n", fails);
    ggml_backend_free(dev);
    return fails ? 1 : 0;
}
