# Daily OpenCode build on the M5 MacBook Air

The installed build runs Qwen4-35B-A3B in OpenCode on a fanless M5 MacBook Air with a 10-core GPU and 24 GB of unified memory (Mac17,4). It uses the paper’s **ST=1 control**. That build averaged **600.77 input tokens/s** over three runs of the 32,768-token mixed-code benchmark. The **686.23 tokens/s** headline came from the experimental ST=2 candidate. [Paired benchmark data](evidence/originals/six-runs.json)

## Run the existing installation

From the project directory, run:

```sh
~/.local/bin/qwen4-chat
```

The helper starts the local server, waits for it to be ready and opens OpenCode with `local-qwen4/qwen4-35b-a3b` selected. The server is configured to sleep and release model memory after 180 seconds idle. To stop the service after exiting OpenCode, run `~/.local/bin/qwen4-stop`.

## Installed configuration

| Component | Setting |
| --- | --- |
| Runtime | llama.cpp b12994, upstream commit `c3e91d61a262592ee475a3f8fd4c48253a0e4432` with the DFlash2 model patch and ST=1 Metal sparse attention |
| Target weights | Unsloth `Qwen4-35B-A3B-UD-IQ2_S`, two GGUF shards |
| Draft model | `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`, fixed maximum of three draft tokens |
| Expert placement | All expert layers on the GPU. Per-layer token embeddings stay memory-mapped on the CPU. |
| Context | 163,840 total server tokens, one slot, `q4_0` keys and values |
| Prompt reuse | 2,048 MiB RAM cache and four checkpoints |
| Vision | F16 projector on the CPU, image token cap of 1,024 |
| OpenCode | 4,096-token output limit, automatic title generation disabled, 8,192-token compaction buffer, background compaction disabled |

The 163,840-token capacity includes the user prompt, instructions, tool definitions, conversation history and reply.

## Rebuild and run the server manually

Download the pinned GGUFs into `evidence/reproduction/models/` using the commands in the build kit. Keep both target shards together. The build kit lists the model checksums and the installed binary and shared-library checksums. [Download and verification instructions](evidence/reproduction/README.md) · [Binary provenance](evidence/reproduction/MODELS.md)

From the repository root, with CMake and the Xcode command-line tools installed:

```sh
build_root="$PWD/evidence/reproduction/work_builds"
bash evidence/reproduction/build.sh --variant ctrl --workdir "$build_root"
```

With port 19876 free, run the rebuilt server in the foreground:

```sh
model_dir="$PWD/evidence/reproduction/models"
GGML_METAL_FA_SPARSE_TENSOR=1 "$build_root/llama_ctrl/build/bin/llama-server" \
  --model "$model_dir/Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf" \
  --model-draft "$model_dir/Qwen4-35B-A3B-DFlash2-Q8_0.gguf" \
  --alias qwen4-35b-a3b --host localhost --port 19876 \
  --load-mode mmap --lazy-mode on -ot per_layer_token_embd=CPU \
  --gpu-layers all --n-cpu-moe 0 --fit off --flash-attn on \
  --ctx-size 163840 --parallel 1 --batch-size 1024 --ubatch-size 512 \
  --cache-type-k q4_0 --cache-type-v q4_0 --cache-ram 2048 --ctx-checkpoints 4 \
  --spec-type draft-dflash2 --spec-draft-n-max 3 \
  --temp 0.7 --top-p 0.8 --top-k 20 --min-p 0.0 \
  --mmproj "$model_dir/mmproj-F16.gguf" --no-mmproj-offload --image-max-tokens 1024 \
  --sleep-idle-seconds 180 --no-webui --cors-origins localhost
```

Point an OpenAI-compatible client at `http://localhost:19876/v1` and select `qwen4-35b-a3b`. Press Ctrl-C in the server terminal to stop this foreground instance.

## Verification and limits

The installed build passed post-install text, tool-call, image and OpenCode launcher checks. The launcher was also checked from a stopped state after cleanup. Memory use depends on the prompt and other running apps. Running Xcode and Simulator alongside OpenCode was outside the verified workload.
