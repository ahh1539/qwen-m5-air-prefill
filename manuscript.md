# Reading 32K tokens of code on a fanless M5 MacBook Air

**Aster Vale (pseudonym) · Systems measurement preprint · 4 December 2026 · updated 5 December 2026**

## Abstract

A patched llama.cpp build read 32,768 mixed-code tokens at **686.23 tokens/s** on a 24 GB MacBook Air, averaged over three uncached requests. Its paired control averaged **600.77 tokens/s** on the same Mac and weights. The candidate exceeded a published oMLX result of **654.4 tokens/s by 4.9%**, in a cross-engine comparison with different weight precision, expert residency and thermal conditions. On the same 100 HumanEval problems, our 2-bit-class model and the published 4-bit-class model each passed 93. In a real OpenCode session at 98,304 capacity, the candidate retrieved five of five codes across 69,844 user tokens with zero new swapouts. Subsequent 32K reading rates on that server fell below the public speed reference.

## Hardware and method

We tested a fanless 15-inch MacBook Air (Mac17,4), Apple M5, 10 GPU cores, 24 GB unified memory and macOS 27.0.1 (26A434). The public performance submission used a 10-core M5 with 24 GB on macOS 27.2.1. Its chassis was unspecified. Local thermal pressure stayed nominal throughout all six original requests. Idle sleep was inhibited and the personal model service was checked for inactivity. AC or battery power, Low Power Mode, lid and display state, and background CPU load were unrecorded. [1,2]

Both builds started from upstream llama.cpp commit `c3e91d61a` and incorporated the Qwen4 DFlash2 integration from the then-open PR #33695 plus the same grouped sparse-attention patch for eight query heads per key/value head. The control ran that attention kernel. The candidate revised it and added direct sparse-index construction, state-space convolution fusion, tiled transpose and vector copy, expert-routing reuse and a four-row gated delta update. It also skipped unused sliding-window drafter work while reading prompts. Both used fixed draft depth three, q4_0 keys and values, one slot, all model experts on the GPU and SSD-mapped embeddings. [3]

We used the oMLX v0.8.5 mixed-code corpus, added its benchmark UUID prefix and sent 32,768 token IDs without a chat template. Each pair used identical IDs, fresh servers, disabled prompt reuse, greedy decoding and 128 output tokens. Order was control/candidate, candidate/control, control/candidate. Request timing began after startup and tokenization. The public speed submission used the same corpus and input length. Its UUID and exact input IDs are unavailable. [2,4]

An earlier two-pair experiment enabled only the drafter skip, raising input rate from 594.31 to 609.68 tokens/s (+2.6%). The final experiment enabled the skip and the Metal changes together. Different sessions and interacting kernels prevent an exact division of the 14.2% gain.

## Speed and energy

| 32,768 input tokens | Control UD-IQ2_S, mean of 3 | Candidate UD-IQ2_S, mean of 3 | Published oQ4e, single run |
|---|---:|---:|---:|
| Input rate, tokens/s | 600.77 | **686.23** | 654.4 |
| Time to first token, s | 54.550 | **47.761** | 50.076 |
| Output rate, tokens/s | 55.29 | 57.09 | — |
| Client time through 128 output tokens, s | 56.875 | 50.008 | Unreported |
| GPU energy through first token, J | 881.5 | 768.9 | Unreported |
| GPU energy over request, J | 916.5 | 803.6 | Unreported |

All three candidate input rates (686.80, 686.50, 685.39) exceeded their paired controls (603.57, 598.00, 600.73). The candidate gained **14.2%** in input rate and used **12.3% less GPU energy** per complete request. GPU energy came from Apple IOReport and excludes the rest of the computer. The public output rate is omitted because weight precision, expert residency and speculative decoding differ. The public run reached heavy thermal pressure. [2]

The original harness recorded aggregate power. A separately instrumented historical-prompt replay measured 676.89 vs 594.73 tokens/s and reproduced the original output hash. Its candidate rate was 1.4% below the original mean and thermal pressure reached the next level. The replay does not isolate the cause.

## Weight precision and working context

| Candidate at 65,536 total capacity | UD-IQ2_S | UD-IQ3_XXS |
|---|---:|---:|
| Input rates across two 32K runs, tokens/s | 695.15, 691.38 | 681.66, 680.21 |
| Mean output rate, tokens/s | 60.75 | 45.22 |
| Mean client time, s | 49.36 | 50.95 |
| Peak sampled process memory across 32K runs, GiB | 16.78 | 17.99 |
| Input rate at 61,440 raw tokens, tokens/s | 623.42 | 603.93 |

At the public run’s capacity, UD-IQ2_S averaged 693.26 tokens/s across two trials. Our headline uses the three paired trials at 163,840, the working configuration selected for long prompts. UD-IQ3_XXS averaged 680.93 tokens/s (n=2), 4.1% above the public result with 30% expert residency and 4-bit-class weights. Sampled system swap stayed flat on all four 32K runs and both 61,440-token runs, with some swap already allocated. One separate 3-bit engineering run added **981.7 MiB**.

At 131,072 raw input tokens, UD-IQ2_S read **635.94 vs 558.29 tokens/s** (+13.9%, one pair) and produced matching 64-token reply text. A separate OpenCode trial at 98,304 capacity accepted **69,844 user tokens** and **6,113 tokens** of real instructions, tool definitions and formatting. It recovered all five embedded codes in 125.57 seconds with no truncation, tool calls or recorded compaction. The 75,957-token backend prompt left **22,347 tokens** available for a reply under the server limit. OpenCode allowed 4,096 output tokens. From model load through the reply, the system recorded **zero new swapouts**, 574 pageouts and 3,843 swapins. Peak RSS was 15.75 GiB. Swap peaked at its starting value and ended 48 MiB lower.

Two uncached 32K requests on that same server then read **630.78 and 624.51 tokens/s**, both below 654.4. Those tests followed the long request and used more verbose logging. Their design cannot attribute the difference to context size.

## Coding accuracy and verification

On the public 100-item HumanEval sample, UD-IQ2_S and oQ4e both scored **93/100**. They passed 91 together, each passed two the other missed, and both missed five. UD-IQ3_XXS scored **91/100**, passing two items oQ4e missed and missing four that oQ4e passed. Both local quants passed **149/164** on the full set at a 65,536-token capacity. We used the versioned prompts, completion extraction and executable tests, one greedy attempt, thinking disabled and a 2,048-token output limit. The initial local grader used a 15-second timeout and truncated failure diagnostics. The public oQ4e quality result came from a separate 32 GB M1 Pro. Equal scores on these problems leave uncertainty about new engineering tasks. [5]

On a held-out application task, both quants wrote passing patches in two of two trials. An offline grader verified the patches present at cutoff. All four agent sessions reached the 420-second limit. Both quants passed two of three strict cache-implementation trials. Within each original 32K pair, hashes of the 128 output IDs, text hashes and draft acceptance counts matched. Separate checks found identical sampled IDs (64/64), post-restore IDs (32/32), post-interruption IDs (32/32) and tool names and arguments.

## Reproduction and limits

The public proof bundle accompanies this preprint ([github.com/ahh1539/qwen-m5-air-prefill](https://github.com/ahh1539/qwen-m5-air-prefill)). The accompanying evidence includes the build patches, replay client and commands, model and corpus checksums, six original run records, system report and separate live replay. From the evidence directory, run `python3 verify-results.py`. The target is `unsloth/Qwen4-35B-A3B-GGUF`, first shard `Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf`, SHA-256 `532ceb5d5b32f90d3a75abc52d574440c1eef7bc4b8c32449e26bd33865157fc`. The drafter is `dzannotti/Qwen4-35B-A3B-DFlash2-GGUF`, file `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`. Checksums for the second shard, drafter and projector are in `reproduction/MODEL_SHA256SUMS.txt`.

The public run used oQ4e weights, 30% expert residency, MTP speculation, TurboQuant 4-bit KV and a 65,536-token capacity. Our main comparison used UD-IQ2_S, GPU-resident experts, DFlash2, q4_0 KV and 163,840 tokens. Differences in OS, machine, cooling, thermal state and prompt IDs also remain. The fastest local runs, the matched coding score and the application context test used different capacity settings. A single local configuration has yet to demonstrate all three outcomes together. Isolating an engine effect would require repeated, same-machine trials with frozen input IDs and comparable precision and placement.

## Sources

1. Apple. [MacBook Air model identification](https://support.apple.com/en-us/102869) and [M5 MacBook Air design](https://www.apple.com/newsroom/2026/03/apple-introduces-the-new-macbook-air-with-m5/).
2. oMLX. [M5 performance submission zlqu9xaj](https://omlx.ai/benchmarks/performance/zlqu9xaj).
3. llama.cpp. [Upstream base](https://github.com/ggml-org/llama.cpp/commit/c3e91d61a262592ee475a3f8fd4c48253a0e4432) and [DFlash2 integration, PR #33695](https://github.com/ggml-org/llama.cpp/pull/33695).
4. oMLX v0.8.5. [Mixed-code corpus](https://github.com/jundot/omlx/blob/v0.8.5/omlx/admin/bench_corpora/code_mixed.txt) and [benchmark client](https://github.com/jundot/omlx/blob/v0.8.5/omlx/admin/benchmark.py).
5. oMLX. [HumanEval submission w4eah5d8 and item results](https://omlx.ai/benchmarks/intelligence/w4eah5d8).
