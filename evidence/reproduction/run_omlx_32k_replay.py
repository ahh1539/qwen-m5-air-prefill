#!/usr/bin/env python3
"""
Portable exact oMLX v0.8.5 code_mixed.txt pp32768 / tg128 benchmark & live replay client.

Matches the exact server flags, tokenizer prompt construction, SSE streaming request payload,
and IOReport telemetry integration of the archived original 6-run benchmark (originals/six-runs.json).
Supports both:
  - Historical UUID replay (--uuids-from-json ../originals/six-runs.json or --uuids u1,u2,...)
  - Fresh UUID generation (default)
Retains full raw per-sample telemetry logs (dt, gpu_w, therm, rss_mib, swap_mb) and server logs.
"""
import argparse, hashlib, json, os, re, statistics, subprocess, sys, time, urllib.request, uuid

EXPECTED_CORPUS_SHA256 = "ac3fbc6b16bf18cbc76fd022c1d9ff1b1c4484587815ea6a882b9c7731b2277a"
EXPECTED_CORPUS_BYTES  = 1602480

CAND_ENV = {
    "GGML_METAL_FA_SPARSE_TENSOR": "2",
    "GGML_METAL_FA_COUNT": "1",
    "GGML_METAL_DFLASH_SWA_SKIP": "1",
    "GGML_METAL_FA_DIRECT_IDX": "1",
    "GGML_METAL_FUSE_HC_POST": "0",
    "GGML_METAL_FUSE_CONT_SSM_CONV": "1",
    "GGML_METAL_FUSE_CONCAT_SSM_CONV": "1",
    "GGML_METAL_TILED_TRANSPOSE": "1",
    "GGML_METAL_CPY_F4": "1",
    "GGML_METAL_MMID_OPT": "1",
    "GGML_METAL_GDN_R4": "1",
    "GGML_METAL_FUSE_SIGMOID_MUL": "0",
}

CTRL_ENV = {
    "GGML_METAL_FA_SPARSE_TENSOR": "1",
    "GGML_METAL_FA_COUNT": "1",
}

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def check_guard_port_idle(guard_port, max_rss_mib=600.0):
    if not guard_port:
        return
    p = subprocess.run(["lsof", "-nP", "-t", f"-iTCP:{guard_port}", "-sTCP:LISTEN"],
                       capture_output=True, text=True)
    for pid in [x.strip() for x in p.stdout.splitlines() if x.strip()]:
        r = subprocess.run(["ps", "-o", "rss=", "-p", pid], capture_output=True, text=True)
        rss_mib = int(r.stdout.strip()) / 1024.0 if r.stdout.strip() else 0.0
        if rss_mib > max_rss_mib:
            raise RuntimeError(
                f"Guard port :{guard_port} PID {pid} is actively resident ({rss_mib:.1f} MiB > {max_rss_mib} MiB); "
                "aborting to avoid GPU contention."
            )

def start_telem(telem_bin, srv_pid, raw_jsonl_path, interval_s="0.25"):
    if not telem_bin:
        return None
    if not os.path.exists(telem_bin):
        raise FileNotFoundError(f"Telemetry binary not found: {telem_bin}")
    f = open(raw_jsonl_path, "w")
    # Compiled telemetry.m expects argv: <interval_s> <count> <pid>
    proc = subprocess.Popen([telem_bin, str(interval_s), "999999", str(srv_pid)],
                            stdout=f, stderr=subprocess.DEVNULL)
    return {"proc": proc, "file": f, "path": raw_jsonl_path}

def stop_telem(h, wall_s, ttft_s=None):
    if not h:
        return None
    h["proc"].terminate()
    try:
        h["proc"].wait(timeout=5)
    except Exception:
        h["proc"].kill()
        h["proc"].wait()
    h["file"].close()

    rows = []
    with open(h["path"]) as f:
        for line in f:
            s = line.strip()
            if not s.startswith("{"):
                continue
            obj = json.loads(s)
            for req_k in ("dt", "gpu_w", "therm", "rss_mib", "swap_mb"):
                if req_k not in obj or obj[req_k] is None:
                    raise RuntimeError(f"Telemetry sample missing required field {req_k!r}: {obj}")
            rows.append(obj)

    if not rows:
        raise RuntimeError(f"Telemetry log {h['path']} has 0 valid samples!")

    tot_j, pre_j, cum = 0.0, 0.0, 0.0
    for r in rows:
        dt = float(r["dt"])
        j = float(r["gpu_w"]) * dt
        tot_j += j
        if ttft_s is not None and (cum + 0.5 * dt) <= ttft_s:
            pre_j += j
        cum += dt

    if cum <= 0.0 or (wall_s > 2.0 and cum < 0.70 * wall_s):
        raise RuntimeError(
            f"Telemetry coverage too low in {h['path']}: cum_dt={cum:.2f}s vs wall={wall_s:.2f}s ({len(rows)} samples)"
        )

    return {
        "samples": len(rows),
        "raw_log": os.path.basename(h["path"]),
        "telem_dt_s": round(cum, 2),
        "coverage_ratio": round(cum / max(wall_s, 1e-6), 3),
        "gpu_only_j": round(tot_j, 2),
        "prefill_gpu_j": round(pre_j, 2) if ttft_s is not None else None,
        "gpu_avg_w": round(tot_j / cum, 2),
        "max_therm": max(int(r["therm"]) for r in rows),
        "swap_start_mb": round(float(rows[0]["swap_mb"]), 1),
        "swap_end_mb": round(float(rows[-1]["swap_mb"]), 1),
        "swap_delta_mb": round(max(float(r["swap_mb"]) for r in rows) - float(rows[0]["swap_mb"]), 1),
        "peak_rss_gib": round(max(float(r["rss_mib"]) for r in rows) / 1024.0, 2),
    }

def launch_server(bin_path, model_path, mmproj_path, draft_path, port, ctx_size, extra_env, log_path):
    cmd = [
        "caffeinate", "-i", bin_path,
        "--model", model_path,
        "--mmproj", mmproj_path, "--no-mmproj-offload", "--image-max-tokens", "1024",
        "--model-draft", draft_path, "--spec-type", "draft-dflash2", "--spec-draft-n-max", "3",
        "--alias", "qwen4-35b-a3b", "--host", "localhost", "--port", str(port),
        "--load-mode", "mmap", "--lazy-mode", "on", "-ot", "per_layer_token_embd=CPU",
        "--gpu-layers", "all", "--no-webui", "--fit", "off", "--flash-attn", "on",
        "--ctx-size", str(ctx_size), "--parallel", "1", "--cache-ram", "2048", "--ctx-checkpoints", "4",
        "--batch-size", "1024", "--ubatch-size", "512", "--n-cpu-moe", "0",
        "--cache-type-k", "q4_0", "--cache-type-v", "q4_0",
    ]
    env = os.environ.copy()
    env.update(extra_env)
    lf = open(log_path, "w")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env)
    base_url = f"http://localhost:{port}"
    for _ in range(240):
        if proc.poll() is not None:
            lf.close()
            raise RuntimeError(f"llama-server exited early rc={proc.returncode} (see {log_path})")
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=2) as r:
                if b'"ok"' in r.read():
                    return proc, lf
        except Exception:
            time.sleep(0.25)
    proc.kill(); lf.close()
    raise RuntimeError(f"llama-server health timeout (see {log_path})")

def build_32k_token_ids(base_url, corpus_txt, run_uuid):
    prefix = f"BENCH-{run_uuid} "
    text = prefix + (corpus_txt + "\n") * 4
    req = urllib.request.Request(
        f"{base_url}/tokenize",
        data=json.dumps({"content": text, "add_special": False}).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        toks = json.loads(resp.read().decode())["tokens"]
    while len(toks) < 32768:
        text += "\n" + corpus_txt
        req = urllib.request.Request(
            f"{base_url}/tokenize",
            data=json.dumps({"content": text, "add_special": False}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            toks = json.loads(resp.read().decode())["tokens"]
    toks = toks[:32768]
    prompt_toks_sha = hashlib.sha256(json.dumps(toks).encode()).hexdigest()
    prompt_text_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return toks, prompt_toks_sha, prompt_text_sha

def run_128_toks(base_url, toks, srv_pid, telem_bin, raw_telem_path):
    payload = {
        "prompt": toks,
        "n_predict": 128,
        "temperature": 0.0,
        "top_p": 1.0,
        "ignore_eos": True,
        "seed": 42,
        "cache_prompt": False,
        "stream": True,
    }
    req = urllib.request.Request(
        f"{base_url}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    th = start_telem(telem_bin, srv_pid, raw_telem_path)
    t0 = time.monotonic()
    ttft = None
    chunks, out_tokens = [], []
    timings = {}
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data: "):
                continue
            obj = json.loads(line[6:])
            if obj.get("tokens"):
                out_tokens.extend(obj["tokens"])
            c = obj.get("content")
            if c:
                if ttft is None:
                    ttft = time.monotonic() - t0
                chunks.append(c)
            if obj.get("timings"):
                timings = obj["timings"]
            if obj.get("stop"):
                break
    wall = time.monotonic() - t0
    if ttft is None:
        ttft = wall
    tel = stop_telem(th, wall_s=wall, ttft_s=ttft)
    assert len(out_tokens) == 128, f"Expected 128 streamed token IDs, got {len(out_tokens)}"
    return "".join(chunks), out_tokens, wall, ttft, timings, tel

def resolve_uuids(args):
    if args.uuids_from_json:
        d = json.load(open(args.uuids_from_json))
        seen = []
        for r in d.get("rows", []):
            u = r.get("uuid")
            if u and u not in seen:
                seen.append(u)
        if len(seen) < args.pairs:
            raise RuntimeError(f"Only {len(seen)} unique UUIDs in {args.uuids_from_json}, need {args.pairs}")
        return seen[:args.pairs], f"historical:{os.path.basename(args.uuids_from_json)}"
    if args.uuids:
        us = [u.strip() for u in args.uuids.split(",") if u.strip()]
        if len(us) < args.pairs:
            raise RuntimeError(f"Only {len(us)} UUIDs in --uuids, need {args.pairs}")
        return us[:args.pairs], "explicit_cli"
    return [uuid.uuid4().hex for _ in range(args.pairs)], "fresh_uuid4"

def main():
    ap = argparse.ArgumentParser(description="Portable exact oMLX v0.8.5 pp32768/tg128 paired replay client")
    ap.add_argument("--ctrl-bin", required=True, help="Path to control llama-server (ST=1)")
    ap.add_argument("--cand-bin", required=True, help="Path to candidate llama-server (ST=2 ACDEFHIJK)")
    ap.add_argument("--model", required=True, help="Path to Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf")
    ap.add_argument("--mmproj", required=True, help="Path to mmproj-F16.gguf")
    ap.add_argument("--draft", required=True, help="Path to Qwen4-35B-A3B-DFlash2-Q8_0.gguf")
    ap.add_argument("--corpus", required=True, help="Path to oMLX v0.8.5 code_mixed.txt")
    ap.add_argument("--telemetry-bin", default="", help="Path to compiled telemetry binary (required for energy capture)")
    ap.add_argument("--port", type=int, default=19877)
    ap.add_argument("--guard-port", type=int, default=19876, help="Abort if this port is actively resident (>600 MiB); 0 to disable")
    ap.add_argument("--ctx-size", type=int, default=163840)
    ap.add_argument("--pairs", type=int, default=1, help="Number of counterbalanced pairs (1 = 2 runs, 3 = 6 runs)")
    ap.add_argument("--uuids-from-json", default="", help="Optional path to originals/six-runs.json to replay exact historical UUIDs")
    ap.add_argument("--uuids", default="", help="Optional comma-separated UUID hex strings")
    ap.add_argument("--cooldown-s", type=int, default=8)
    ap.add_argument("--out-dir", required=True, help="Directory to store JSON summary, server logs, and raw telemetry logs")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    corpus_bytes = open(args.corpus, "rb").read()
    if len(corpus_bytes) != EXPECTED_CORPUS_BYTES:
        raise RuntimeError(f"Corpus size mismatch: got {len(corpus_bytes)}, expected {EXPECTED_CORPUS_BYTES}")
    corpus_sha = hashlib.sha256(corpus_bytes).hexdigest()
    if corpus_sha != EXPECTED_CORPUS_SHA256:
        raise RuntimeError(f"Corpus SHA-256 mismatch: got {corpus_sha}, expected {EXPECTED_CORPUS_SHA256}")
    corpus_txt = corpus_bytes.decode("utf-8")

    uuids, uuid_source = resolve_uuids(args)
    assert len(set(uuids)) == len(uuids), "Duplicate UUIDs across pairs!"

    print(f"==> Verified oMLX v0.8.5 code_mixed.txt ({len(corpus_bytes)} bytes, SHA256={corpus_sha})", flush=True)
    print(f"==> Port={args.port}, ctx={args.ctx_size}, pairs={args.pairs}, uuid_source={uuid_source}, out_dir={args.out_dir}", flush=True)

    base_url = f"http://localhost:{args.port}"
    cfgs = {
        "ctrl_st1":           {"bin": args.ctrl_bin, "env": CTRL_ENV},
        "cand_st2_ACDEFHIJK": {"bin": args.cand_bin, "env": CAND_ENV},
    }

    rows = []
    cached_prompts = {}
    prompt_fps_seen = set()

    for p_idx, uid in enumerate(uuids, start=1):
        rep = f"r{p_idx}"
        order = ["ctrl_st1", "cand_st2_ACDEFHIJK"] if (p_idx % 2 == 1) else ["cand_st2_ACDEFHIJK", "ctrl_st1"]
        for cname in order:
            check_guard_port_idle(args.guard_port)
            log_p = os.path.join(args.out_dir, f"server_{rep}_{cname}.log")
            tel_p = os.path.join(args.out_dir, f"telemetry_{rep}_{cname}.jsonl")
            print(f"\n[{rep}] Launching {cname} (uuid=BENCH-{uid[:12]}...) ...", flush=True)
            proc, lf = launch_server(cfgs[cname]["bin"], args.model, args.mmproj, args.draft,
                                     args.port, args.ctx_size, cfgs[cname]["env"], log_p)
            try:
                if uid not in cached_prompts:
                    toks, p_toks_sha, p_txt_sha = build_32k_token_ids(base_url, corpus_txt, uid)
                    assert p_toks_sha not in prompt_fps_seen, f"Duplicate prompt token fingerprint for {uid}!"
                    prompt_fps_seen.add(p_toks_sha)
                    cached_prompts[uid] = (toks, p_toks_sha, p_txt_sha)
                toks, p_toks_sha, p_txt_sha = cached_prompts[uid]
                assert len(toks) == 32768
                txt, out_toks, wall, ttft, tm, tel = run_128_toks(
                    base_url, toks, proc.pid, args.telemetry_bin, tel_p
                )
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except Exception:
                    proc.kill()
                    proc.wait()
                lf.close()

            ltxt = open(log_p).read()
            m_dc = re.search(r"\[FA_DISPATCH_COUNT\].*", ltxt)
            m_sw = re.search(r"\[SWA_SKIP_COUNT\].*", ltxt)
            m_acc = re.search(r"draft acceptance\s*=\s*([\d.]+)\s*\(\s*(\d+)\s*accepted\s*/\s*(\d+)\s*generated\),\s*mean len\s*=\s*([\d.]+)", ltxt)
            row = {
                "rep": rep, "uuid": uid, "config": cname,
                "prompt_n": tm.get("prompt_n"),
                "prompt_tokens_sha256": p_toks_sha,
                "prompt_text_sha256": p_txt_sha,
                "prompt_ms": round(tm.get("prompt_ms", 0.0), 1),
                "prompt_tps": round(tm.get("prompt_per_second", 0.0), 2),
                "ttft_s": round(ttft, 3),
                "wall_128_s": round(wall, 3),
                "pred_n": tm.get("predicted_n"),
                "pred_tps": round(tm.get("predicted_per_second", 0.0), 2),
                "draft_acc": m_acc.group(0) if m_acc else None,
                "dispatch_line": m_dc.group(0) if m_dc else None,
                "swa_line": m_sw.group(0) if m_sw else None,
                "telem": tel,
                "text_sha256": hashlib.sha256(txt.encode()).hexdigest(),
                "toks_sha256": hashlib.sha256(json.dumps(out_toks).encode()).hexdigest(),
                "n_out_toks": len(out_toks),
            }
            rows.append(row)
            t_str = (f"pre_J={tel['prefill_gpu_j']:6.1f}J tot_J={tel['gpu_only_j']:6.1f}J "
                     f"W={tel['gpu_avg_w']:4.1f} th={tel['max_therm']} cov={tel['coverage_ratio']:.2f}") if tel else "no_telem"
            print(f"[{rep}] {cname:18s} | pp32768={row['prompt_tps']:6.2f} (ttft={row['ttft_s']:5.2f}s) | "
                  f"tg128={row['pred_tps']:5.2f} | wall128={row['wall_128_s']:5.2f}s | {t_str} | "
                  f"ptoks={p_toks_sha[:12]} out={row['toks_sha256'][:16]} | {row['draft_acc']}", flush=True)
            if row["dispatch_line"]:
                print(f"     {row['dispatch_line']} | {row['swa_line']}", flush=True)
            time.sleep(args.cooldown_s)

    ctrl_rows = [r for r in rows if r["config"] == "ctrl_st1"]
    cand_rows = [r for r in rows if r["config"] == "cand_st2_ACDEFHIJK"]
    pair_matches = []
    for p_idx in range(1, args.pairs + 1):
        rep = f"r{p_idx}"
        rc = [r for r in ctrl_rows if r["rep"] == rep][0]
        rk = [r for r in cand_rows if r["rep"] == rep][0]
        pair_matches.append({
            "rep": rep,
            "uuid": rc["uuid"],
            "prompt_tokens_exact": rc["prompt_tokens_sha256"] == rk["prompt_tokens_sha256"],
            "toks_exact": rc["toks_sha256"] == rk["toks_sha256"],
            "text_exact": rc["text_sha256"] == rk["text_sha256"],
            "acc_exact":  rc["draft_acc"] == rk["draft_acc"],
            "pp_delta":   round(rk["prompt_tps"] - rc["prompt_tps"], 2),
            "wall_delta": round(rk["wall_128_s"] - rc["wall_128_s"], 3),
        })

    def metal_sha(bin_p):
        d = os.path.dirname(bin_p)
        for fn in sorted(os.listdir(d)):
            if fn.startswith("libggml-metal.") and fn.endswith(".dylib") and not os.path.islink(os.path.join(d, fn)):
                return sha256_file(os.path.join(d, fn))
        return None

    has_tel = all(r["telem"] is not None for r in rows)
    summary = {
        "corpus_bytes": len(corpus_bytes),
        "corpus_sha256": corpus_sha,
        "uuid_source": uuid_source,
        "ctx_size": args.ctx_size,
        "ctrl_bin_sha256": sha256_file(args.ctrl_bin),
        "cand_bin_sha256": sha256_file(args.cand_bin),
        "ctrl_metal_sha256": metal_sha(args.ctrl_bin),
        "cand_metal_sha256": metal_sha(args.cand_bin),
        "ctrl_mean_pp": round(statistics.mean(r["prompt_tps"] for r in ctrl_rows), 2),
        "cand_mean_pp": round(statistics.mean(r["prompt_tps"] for r in cand_rows), 2),
        "ctrl_mean_ttft_s": round(statistics.mean(r["ttft_s"] for r in ctrl_rows), 3),
        "cand_mean_ttft_s": round(statistics.mean(r["ttft_s"] for r in cand_rows), 3),
        "ctrl_mean_tg128": round(statistics.mean(r["pred_tps"] for r in ctrl_rows), 2),
        "cand_mean_tg128": round(statistics.mean(r["pred_tps"] for r in cand_rows), 2),
        "ctrl_mean_wall128_s": round(statistics.mean(r["wall_128_s"] for r in ctrl_rows), 3),
        "cand_mean_wall128_s": round(statistics.mean(r["wall_128_s"] for r in cand_rows), 3),
        "ctrl_mean_pre_j": round(statistics.mean(r["telem"]["prefill_gpu_j"] for r in ctrl_rows), 1) if has_tel else None,
        "cand_mean_pre_j": round(statistics.mean(r["telem"]["prefill_gpu_j"] for r in cand_rows), 1) if has_tel else None,
        "ctrl_mean_tot_j": round(statistics.mean(r["telem"]["gpu_only_j"] for r in ctrl_rows), 1) if has_tel else None,
        "cand_mean_tot_j": round(statistics.mean(r["telem"]["gpu_only_j"] for r in cand_rows), 1) if has_tel else None,
        "pair_matches": pair_matches,
        "rows": rows,
    }
    out_json = os.path.join(args.out_dir, "replay_results.json")
    open(out_json, "w").write(json.dumps(summary, indent=2))
    print("\n=== REPLAY SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2), flush=True)
    print(f"Saved {out_json}", flush=True)

if __name__ == "__main__":
    main()
