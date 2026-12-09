"""Exp 1.4 and 1.6: llama-bench speed per model, cache type and depth (PLAN.md section 5).

GPU (default): for each model, cache type (matched K/V) and depth, one call
    llama-bench -m MODEL -ngl 99 -fa on -ctk T -ctv T -p 512 -n 128 -d D -r 3 -o csv
(each depth separately, so a depth that does not fit in VRAM is recorded as a
failure without losing the others). Note: on b12977 llama-bench takes
'-fa on', not '-fa 1'.

CPU (--cpu): one model, -ngl 0 -dev none -t <physical cores>, f16 and q8_0,
depths 0 and 4096. '-dev none' hides the GPU from the CUDA build, so no layer
and no large-batch matmul runs on it (with -ngl 0 alone, llama.cpp still sends
big prompt batches to the GPU). Run on the study desktop (Ryzen 7 5800X, 8
cores), nothing else running; the paper labels it CPU-only.

Tokens per second become English-equivalent words per second by dividing by
t_ew (tokens.csv, passages), per script.

Raw: results/raw/bench/{gpu|cpu}_{model}_{kv}_d{depth}.csv (+ .log with stderr).
Tables: results/tables/bench_gpu.csv or bench_cpu.csv (one row per model,
cache type, depth, test and script). Run it alone on the machine.
"""
from __future__ import annotations

import argparse
import io
import os
import subprocess

import pandas as pd

import common as C


def physical_cores() -> int:
    try:
        out = subprocess.run(["powershell", "-NoProfile", "-Command",
                              "(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum"],
                             capture_output=True, text=True, timeout=30)
        return int(out.stdout.strip())
    except Exception:
        return max(1, (os.cpu_count() or 2) // 2)


def run_bench(cfg: dict, m: dict, kv: str, depth: int, cpu: bool, threads: int, out_csv, log) -> dict:
    b = cfg["bench"]
    args = [str(C.exe(cfg, "llama-bench")), "-m", str(C.model_path(m)),
            "-ngl", "0" if cpu else "99", "-fa", str(cfg["flash_attn"]),
            "-ctk", kv, "-ctv", kv, "-p", str(b["n_prompt"]), "-n", str(b["n_gen"]),
            "-d", str(depth), "-r", str(b["repetitions"]), "-o", "csv"]
    if cpu:
        args += ["-dev", "none", "-t", str(threads)]
    log.info("%s", " ".join(args))
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out_csv.with_suffix(".log").write_text("# " + " ".join(args) + "\n" + p.stderr, encoding="utf-8")
    ok = p.returncode == 0 and "avg_ts" in p.stdout
    if ok and cpu:
        C.check(int(pd.read_csv(io.StringIO(p.stdout)).n_gpu_layers.max()) == 0, f"{m['id']} {kv}: CPU run used GPU layers")
    if ok:
        out_csv.write_text(p.stdout, encoding="utf-8", newline="\n")
    C.write_sidecar(out_csv, C.run_meta(cfg, command_line=" ".join(args), returncode=p.returncode, ok=ok,
                                        model=C.model_meta(m), kv_type=kv, depth=depth, cpu=cpu,
                                        threads=threads if cpu else None,
                                        env_LLAMA_ATTN_ROT_DISABLE=os.environ.get("LLAMA_ATTN_ROT_DISABLE")))
    if not ok:
        tail = p.stderr.strip().splitlines()[-5:]
        log.warning("%s %s d=%d failed (code %d): %s", m["id"], kv, depth, p.returncode, " | ".join(tail))
    return {"ok": ok, "returncode": p.returncode, "stderr_tail": "\n".join(p.stderr.strip().splitlines()[-5:])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="default: GPU all models; CPU the first core model")
    ap.add_argument("--cpu", action="store_true", help="CPU-only run (GPU hidden with -dev none)")
    ap.add_argument("--threads", type=int, help="CPU threads (default: physical cores)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    cfg = C.load_config()
    log = C.get_logger("04_bench", cfg)
    mode = "cpu" if a.cpu else "gpu"
    rawd = C.raw_dir(cfg) / "bench"
    rawd.mkdir(parents=True, exist_ok=True)
    if a.models:
        models = [C.get_model(cfg, x) for x in a.models]
    else:
        models = C.all_models(cfg, include_cost_only=True) if not a.cpu else C.all_models(cfg)[:1]
    kvs = cfg["kv_types"] if not a.cpu else ["f16", "q8_0"]
    depths = cfg["bench"]["depths"] if not a.cpu else [0, 4096]
    threads = a.threads or physical_cores()

    status = []
    for m in models:
        for kv in kvs:
            for d in depths:
                out = rawd / f"{mode}_{m['id']}_{kv}_d{d}.csv"
                if out.exists() and not a.force:
                    log.info("exists, skipping: %s", out.name)
                    status.append({"model": m["id"], "kv": kv, "depth": d, "ok": True})
                    continue
                r = run_bench(cfg, m, kv, d, a.cpu, threads, out, log)
                status.append({"model": m["id"], "kv": kv, "depth": d, **r})

    # table from every raw file of this mode
    tok = pd.read_csv(C.tables_dir(cfg) / "tokens.csv")
    tok = tok[tok.unit == "passage"]
    rows = []
    for f in sorted(rawd.glob(f"{mode}_*.csv")):
        df = pd.read_csv(io.StringIO(f.read_text(encoding="utf-8")))
        mid = next((mm["id"] for mm in C.all_models(cfg, include_cost_only=True)
                    if f.name.startswith(f"{mode}_{mm['id']}_")), None)
        for _, r in df.iterrows():
            test = f"pp{int(r.n_prompt)}" if int(r.n_prompt) > 0 else f"tg{int(r.n_gen)}"
            base = {"model": mid, "kv": r.type_k, "kv_v": r.type_v, "depth": int(r.n_depth), "test": test,
                    "tokens_per_s": float(r.avg_ts), "tokens_per_s_sd": float(r.stddev_ts),
                    "n_gpu_layers": int(r.n_gpu_layers), "flash_attn": r.flash_attn, "threads": int(r.n_threads),
                    "devices": r.get("devices"), "build": r.get("build_number")}
            for _, t in tok[tok.model == mid].iterrows():
                rows.append({**base, "script": t.script, "t_ew": t.t_ew, "eew_per_s": base["tokens_per_s"] / t.t_ew})
    failed = [s for s in status if not s["ok"]]
    for s in failed:
        rows.append({"model": s["model"], "kv": s["kv"], "depth": s["depth"], "test": "failed",
                     "note": s.get("stderr_tail", "")[:300]})
    t = C.tables_dir(cfg) / f"bench_{mode}.csv"
    pd.DataFrame(rows).to_csv(t, index=False)
    C.write_sidecar(t, C.run_meta(cfg, mode=mode, failed=failed))
    log.info("wrote %s (%d rows, %d failed points)", t.relative_to(C.ROOT), len(rows), len(failed))
    if failed:
        log.warning("failed points (recorded in the table): %s",
                    [(s["model"], s["kv"], s["depth"]) for s in failed])


if __name__ == "__main__":
    main()
