# Models, Multimodal Projector, Corpus, and Binary Provenance

## 1. Required Model Weights, Projector & Corpus (Pinned Revisions)

All URLs below are pinned to immutable Git/Hugging Face revisions matching `../reference/model-downloads.json`. Verify every downloaded artifact with `shasum -a 256 -c ../MODEL_SHA256SUMS.txt`.

### Target Model — `Qwen4-35B-A3B` (`UD-IQ2_S`, Unsloth Dynamic 2-bit GGUF)
- Repository: `unsloth/Qwen4-35B-A3B-GGUF` (revision `85a51187d937d87d799be9a10fa30732ee31432c`)
- Shard 1 (`13.06 GiB`, `14,020,075,616` bytes, GPU-resident Metal weights):
  - URL: `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf`
  - SHA-256: `532ceb5d5b32f90d3a75abc52d574440c1eef7bc4b8c32449e26bd33865157fc`
- Shard 2 (`10.73 GiB`, `11,520,258,240` bytes, `per_layer_token_embd` CPU mmap via `-ot per_layer_token_embd=CPU`):
  - URL: `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/UD-IQ2_S/Qwen4-35B-A3B-UD-IQ2_S-00002-of-00002.gguf`
  - SHA-256: `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4`

### Vision Projector — `mmproj-F16.gguf` (Loaded on CPU via `--no-mmproj-offload --image-max-tokens 1024`)
- Repository: `unsloth/Qwen4-35B-A3B-GGUF` (revision `85a51187d937d87d799be9a10fa30732ee31432c`)
- File (`857.62 MiB`, `899,283,200` bytes):
  - URL: `https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-F16.gguf`
  - SHA-256: `3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6`

### Draft Model — `Qwen4-35B-A3B-DFlash2` (`Q8_0`, `tokenizer.ggml.pre = qwen4`)
- Repository: `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF` (revision `cfeef2476d79442f79b58afd85beabdc940724e8`, converted from `RadixArk/Qwen4-35B-A3B-Dflash2`)
- File (`411.15 MiB`, `431,124,128` bytes):
  - URL: `https://huggingface.co/dzannotti/Qwen4-35B-A3B-DFlash2-GGUF/resolve/cfeef2476d79442f79b58afd85beabdc940724e8/Qwen4-35B-A3B-DFlash2-Q8_0.gguf`
  - SHA-256: `7a6e254e55add62e4b346d1ba40b6c87f0fdeafe2183fe22cfa4b929e36f81a9`

### Benchmark Corpus — Exact oMLX `v0.8.5` `code_mixed.txt`
- Upstream source: `jundot/omlx` tag `v0.8.5` (commit `318f6c65e1ba`), path `omlx/admin/bench_corpora/code_mixed.txt` (published reference: `https://omlx.ai/benchmarks/performance/zlqu9xaj`)
- File (`1,602,480` bytes):
  - URL: `https://raw.githubusercontent.com/jundot/omlx/v0.8.5/omlx/admin/bench_corpora/code_mixed.txt`
  - SHA-256: `ac3fbc6b16bf18cbc76fd022c1d9ff1b1c4484587815ea6a882b9c7731b2277a`

### Runnable Download & Verification Commands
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
```

---

## 2. Source vs. Installed Control vs. Candidate Build Provenance

All builds share the exact same pinned upstream base commit:
- Base repo & commit: `ggml-org/llama.cpp` @ `c3e91d61a262592ee475a3f8fd4c48253a0e4432`
- Build flags: `-DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF`

| Build Role | Source Patch Stack | `llama-server` SHA-256 | `libggml-metal.1.2.0.dylib` SHA-256 | `libllama.1.1.1.dylib` SHA-256 | `libllama-server-impl.dylib` SHA-256 |
|---|---|---|---|---|---|
| **Installed `v2` Control (`ST=1`)** (identical to clean source build `llama_clean_v2`) | `c3e91d61a` + `patches/01_st1_control.patch` | `dc80b77240b5a3f893001301590842cc1f4d9c83970df4d45552c460ffb18341` | `35fde3e49bc85d30fd692e88f8f26cb070ee7721baf49f4cc826125035aa7dc9` | `a246ca7db341b4adec66502002172a612fa643c25866872f2bcef63c6d19ffd2` | `205a33e4cab61c05139a2006049c3ae09d8571fc7be22fa09b14c66b6c1cac38` |
| **Candidate (`cand_st2_ACDEFHIJK`)** (isolated `llama_proto_p1` — NOT installed in production) | `c3e91d61a` + `patches/02_cand_acdefhijk_full.patch` (equiv. `01` + `02_cand_acdefhijk_delta_over_st1.patch`) | `dc80b77240b5a3f893001301590842cc1f4d9c83970df4d45552c460ffb18341` | `a44b973e6fd043d1968a7c9cffc1e76528f9cef8c571a95343b564adff019fa2` | `8c93ead4d17d89df216e393440fe4d068df20955af61dfddd320f6f466c9d0ea` | `9762bcc4f9af04dff19c3ac2a18e7473d800dc940e3024713ace6e9270188d43` |

*(Note: `llama-server` itself is a thin executable stub linked against `libllama-server-impl.dylib`, `libllama.1.1.1.dylib`, and `libggml-metal.1.2.0.dylib`, so its executable SHA-256 is identical across control and candidate while all three shared libraries differ as listed above.)*

## 3. Cross-Quant / Cross-Engine Scope Note
- Our local `llama.cpp` configuration runs **`Qwen4-35B-A3B` `UD-IQ2_S` + `DFlash2 Q8_0` + `q4_0/q4_0` KV** all-GPU (with `per_layer_token_embd` CPU-mmap and `mmproj-F16.gguf` CPU-loaded) on a 24 GiB Apple M5 (10-core GPU, 18,186 MiB Metal working set).
- The published oMLX `v0.8.5` speed benchmark (`https://omlx.ai/benchmarks/performance/zlqu9xaj`, `654.4 pp/s`, `TTFT 50.076 s`, `tg128 14.5 tok/s`, `wall ~58.8 s`) uses **`oQ4e-mtp`** with resident expert offload fraction `0.3` and TurboQuant 4-bit KV.
- Comparison against oMLX is therefore a **same-corpus, same-token-count, same-prompt-protocol cross-quant/cross-engine throughput comparison**, not same-quantization parity. Bit-exact token-ID, text, and draft-acceptance identity is verified **within-quant** against the installed `v2` (`ST=1`) `llama.cpp` control.
