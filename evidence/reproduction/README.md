# Reproducible Build & Benchmark Kit (`evidence/reproduction`)

This directory contains the pinned source patches, portable build script, standalone differential kernel tests, model/corpus download manifests, and portable benchmark replay client for both the **installed `v2` control (`ST=1`)** and the **candidate (`cand_st2_ACDEFHIJK`)** `llama-server` runtimes built on `ggml-org/llama.cpp@c3e91d61a262592ee475a3f8fd4c48253a0e4432`.

## Contents
- `pinned_llama_cpp_commit.txt` — pinned upstream `ggml-org/llama.cpp` commit (`c3e91d61a262592ee475a3f8fd4c48253a0e4432`)
- `patches/01_st1_control.patch` — exact patch producing `installed_v2_ctrl` (`ST=1` GQA-8 sparse TensorOps FA + PR `#33695` `qwen4exp.cpp`)
- `patches/02_cand_acdefhijk_delta_over_st1.patch` — exact incremental diff from `ST=1` control to `cand_st2_ACDEFHIJK`
- `patches/02_cand_acdefhijk_full.patch` — exact combined patch from upstream `c3e91d61a` to `cand_st2_ACDEFHIJK`
- `build.sh` — portable checkout, patch, CMake (`Release`, `GGML_METAL_EMBED_LIBRARY=ON`, `LLAMA_BUILD_UI=OFF`, `LLAMA_BUILD_MTMD=OFF`), `telemetry` helper build, and optional kernel differential test runner
- `run_omlx_32k_replay.py` — portable benchmark & live replay client implementing exact oMLX `v0.8.5` `code_mixed.txt` (`1,602,480` bytes, `32,768` raw token IDs, `BENCH-{uuid4.hex}` prefix, `cache_prompt=False`, `n_predict=128`, `temperature=0.0`, `top_p=1.0`, `ignore_eos=True`) with identical server flags (including `--mmproj`, `--no-mmproj-offload`, `--image-max-tokens 1024`), prompt/output SHA-256 verification, historical or fresh UUID modes, and retained raw power/thermal telemetry logs
- `telemetry.m` — standalone macOS IOReport GPU power (`gpu_w`), interval (`dt`), thermal pressure (`therm`), `rss_mib`, and `swap_mb` sampler (`argv`: `<interval_s> <count> <pid>`)
- `tests/` — standalone Metal differential tests (`test_sparse_tensor_fa.cpp`, `test_win_bc.cpp`, `test_win_de.cpp`, `test_win_fg.cpp`, `test_win_ij.cpp`, `test_win_k_gdn.cpp`, `test_st2.cpp`)
- `MODELS.md` & `MODEL_SHA256SUMS.txt` — pinned Hugging Face & GitHub URLs, SHA-256 digests, and source-vs-installed-vs-candidate binary provenance

## Quick Start

### 1. Download & Verify Models, Projector & Corpus
```bash
mkdir -p ./models && cd ./models
curl -L --fail -C - -o Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf
curl -L --fail -C - -o Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf
curl -L --fail -C - -o mmproj-F16.gguf \
  https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-F16.gguf
curl -L --fail -C - -o Qwen4-35B-A3B-DFlash2-Q8_0.gguf \
  https://huggingface.co/dzannotti/Qwen4-35B-A3B-DFlash2-GGUF/resolve/cfeef2476d79442f79b58afd85beabdc940724e8/Qwen4-35B-A3B-DFlash2-Q8_0.gguf
curl -L --fail -o omlx_code_mixed.txt \
  https://raw.githubusercontent.com/jundot/omlx/v0.8.5/omlx/admin/bench_corpora/code_mixed.txt
shasum -a 256 -c ../MODEL_SHA256SUMS.txt
cd ..
```

### 2. Build Control (`ctrl`) and Candidate (`cand`)
```bash
./build.sh --variant ctrl --workdir ./work_builds
./build.sh --variant cand --workdir ./work_builds --run-tests
```

### 3. Run Paired Exact `pp32768 / tg128` Benchmark Replay
Fresh UUIDs:
```bash
./run_omlx_32k_replay.py \
  --ctrl-bin ./work_builds/llama_ctrl/build/bin/llama-server \
  --cand-bin ./work_builds/llama_cand/build/bin/llama-server \
  --model ./models/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf \
  --mmproj ./models/mmproj-F16.gguf \
  --draft ./models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf \
  --corpus ./models/omlx_code_mixed.txt \
  --telemetry-bin ./work_builds/telemetry \
  --port 19877 \
  --pairs 3 \
  --out-dir ./replay_out
```
Exact historical UUID replay against `../originals/six-runs.json`:
```bash
./run_omlx_32k_replay.py \
  --ctrl-bin ./work_builds/llama_ctrl/build/bin/llama-server \
  --cand-bin ./work_builds/llama_cand/build/bin/llama-server \
  --model ./models/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf \
  --mmproj ./models/mmproj-F16.gguf \
  --draft ./models/Qwen4-35B-A3B-DFlash2-Q8_0.gguf \
  --corpus ./models/omlx_code_mixed.txt \
  --telemetry-bin ./work_builds/telemetry \
  --uuids-from-json ../originals/six-runs.json \
  --port 19877 \
  --pairs 1 \
  --out-dir ./replay_out_hist
```

## Candidate Environment Flags (`cand_st2_ACDEFHIJK`)
All candidate optimizations are env-gated and verified bit-identical (`bit_diffs=0`, `max_err=0.00e+00`) in standalone Metal differential tests and across all tested greedy, seeded, multi-turn, slot-restore, and cancel-resume prompts against `installed_v2_ctrl`:
- `GGML_METAL_FA_SPARSE_TENSOR=2` — `<16 KiB` smem (`14,000 B`, 2 TGs/core on M5) + 1-pass full-block `Q4_0` dequant GQA-8 sparse TensorOps FA (`Win H`)
- `GGML_METAL_FA_DIRECT_IDX=1` — 20 KiB threadgroup-bitmap compact QSA index bypassing dense mask fill/scan (`Win C`)
- `GGML_METAL_DFLASH_SWA_SKIP=1` — skips dead all-SWA DFlash2 prefill injections far from prompt end, checkpoints, `message_spans`, and shared parent branches (`Win A`)
- `GGML_METAL_FUSE_CONCAT_SSM_CONV=1` & `GGML_METAL_FUSE_CONT_SSM_CONV=1` — coalesced channels-first shift-register `CONCAT+TRANSPOSE+CONT+SSM_CONV[+SILU]` fusion (`Win D + I`)
- `GGML_METAL_TILED_TRANSPOSE=1` & `GGML_METAL_CPY_F4=1` — 32×32 padded shared-memory tiled F32 transpose + vectorized `float4` contiguous-dst copy (`Win E + J`)
- `GGML_METAL_MMID_OPT=1` — `kernel_mul_mm_id_map0` reuse with exact byte-range write-hazard invalidation + proven-non-negative `ARGSORT` `zero` skip (`Win F`)
- `GGML_METAL_GDN_R4=1` — 4-rows-per-simdgroup `Gated Delta Net` (`S_v=128, G=1, F32`) with explicit left-to-right `fma()` order (`Win K`)
- Disabled (`0`): `GGML_METAL_FUSE_HC_POST=0` (flat `+0.7 pp/s`), `GGML_METAL_FUSE_SIGMOID_MUL=0` (regressed `-38 pp/s` by disrupting graph overlap).

## Original 3-Pair Milestone vs. Live Replay
- **Original 3-pair milestone (6 runs):** Archived in `../originals/six-runs.json` (`ctrl 600.77 pp/s / 56.875 s wall128 / 916.5 J` vs `cand 686.23 pp/s / 50.008 s wall128 / 803.6 J`, `3/3` identical 128-token IDs, text, and draft acceptance).
- **Live terminal replay:** Archived separately in `../capture/` using this portable `run_omlx_32k_replay.py` client with full terminal typescript, server logs, and retained raw per-sample telemetry logs (`telemetry_*.jsonl`).
