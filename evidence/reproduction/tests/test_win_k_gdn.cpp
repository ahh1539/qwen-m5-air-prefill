#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-metal.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <chrono>

int main() {
    ggml_backend_t dev = ggml_backend_metal_init();
    const int Sv = 128, Hk = 16, Hv = 32, T = 512, B = 1;
    auto run_once = [&](bool enable_r4, double & avg_ms) -> std::vector<float> {
        setenv("GGML_METAL_GDN_R4", enable_r4 ? "1" : "0", 1);
        size_t sz = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
        std::vector<uint8_t> buf(sz);
        ggml_init_params p = { sz, buf.data(), true };
        ggml_context * ctx = ggml_init(p);

        ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Sv, Hk, T, B);
        ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Sv, Hk, T, B);
        ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Sv, Hv, T, B);
        ggml_tensor * g = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,  Hv, T, B);
        ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1,  Hv, T, B);
        ggml_tensor * s = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, Sv, Sv, Hv, B);
        ggml_tensor * out = ggml_gated_delta_net(ctx, q, k, v, g, b, s, 1);
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, out);

        ggml_backend_buffer_t mb = ggml_backend_alloc_ctx_tensors(ctx, dev);
        auto fill = [&](ggml_tensor * t, float sc, float off) {
            std::vector<float> h(ggml_nelements(t));
            for (size_t i = 0; i < h.size(); ++i) h[i] = sinf((float)i * 0.137f + off) * sc;
            ggml_backend_tensor_set(t, h.data(), 0, h.size()*sizeof(float));
        };
        fill(q, 0.2f, 0.1f); fill(k, 0.2f, 0.2f); fill(v, 0.5f, 0.3f);
        fill(g, 0.15f, 0.0f); { std::vector<float> hg(ggml_nelements(g)); for(size_t i=0;i<hg.size();++i) hg[i] = -0.05f - 0.25f * fabsf(sinf((float)i*0.13f)); ggml_backend_tensor_set(g, hg.data(), 0, hg.size()*4); } { std::vector<float> hb(ggml_nelements(b)); for(size_t i=0;i<hb.size();++i) hb[i] = 0.05f + 0.3f * fabsf(cosf((float)i*0.17f)); ggml_backend_tensor_set(b, hb.data(), 0, hb.size()*4); } fill(s, 0.1f, 0.7f);

        ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t0 = std::chrono::high_resolution_clock::now();
        for (int r = 0; r < 10; ++r) ggml_backend_graph_compute(dev, gf);
        ggml_backend_synchronize(dev);
        auto t1 = std::chrono::high_resolution_clock::now();
        avg_ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / 10.0;

        std::vector<float> res(ggml_nelements(out));
        ggml_backend_tensor_get(out, res.data(), 0, res.size()*sizeof(float));
        ggml_backend_buffer_free(mb);
        ggml_free(ctx);
        return res;
    };

    double ms0 = 0, ms1 = 0;
    auto r0 = run_once(false, ms0);
    auto r1 = run_once(true,  ms1);
    int bit_diffs = 0; float max_err = 0.0f;
    for (size_t i = 0; i < r0.size(); ++i) {
        if (memcmp(&r0[i], &r1[i], sizeof(float)) != 0) { if (bit_diffs < 10) printf("  DIFF i=%zu (t=%zu h=%zu r=%zu) r0=%.9g r1=%.9g ulp=%d\n", i, i/(128*32), (i/128)%32, i%128, r0[i], r1[i], abs(*(int*)&r0[i] - *(int*)&r1[i])); bit_diffs++; }
        float e = fabsf(r0[i] - r1[i]);
        if (e > max_err) max_err = e;
    }
    for(size_t i=0;i<r0.size() && i<8;++i) printf("  i=%zu r0=%.6f r1=%.6f\n", i, r0[i], r1[i]);
    printf("[WIN K GDN_R4] Sv=128 Hv=32 T=512 | ref=%.3f ms -> r4=%.3f ms (%.2fx, 30L save=%+.2f ms) | max_err=%.2e bit_diffs=%d -> %s\n",
           ms0, ms1, ms0/std::max(ms1,1e-6), (ms0 - ms1)*30.0, max_err, bit_diffs,
           (bit_diffs == 0 && max_err == 0.0f) ? "BIT-EXACT PASS" : "FAIL");
    ggml_backend_free(dev);
    return (bit_diffs == 0 && max_err == 0.0f) ? 0 : 1;
}
