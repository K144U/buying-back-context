"""Exp 1.2 and 1.3: KV bytes per token, context capacity, the 8 GB scenario (PLAN.md section 5).

1.2 KV bytes per token from GGUF metadata:
        B_tok(kv) = n_layer x n_head_kv x (key_length + value_length) x b(kv)
        b(f16) = 2, b(q8_0) = 34/32, b(q4_0) = 18/32 bytes per value
    checked against the KV size in the llama-server startup log at -c 8192
    for each cache type (must agree within 2%).

1.3 Capacity, per model, script and cache type:
        EEW per GiB of KV cache = 2^30 / (B_tok x t_ew)     (t_ew from tokens.csv, passages)
    8 GB scenario, per model: VRAM used by nothing (baseline) is read with
    nvidia-smi; the model is loaded with -c 1024 and VRAM read again.
        fixed = used_after_load - baseline - KV buffer at 1024   (weights, compute buffers, CUDA context)
    Two variants:
        dedicated:    free_for_kv = total - fixed - margin             (an 8 GB GPU with nothing else on it)
        this_machine: free_for_kv = total - baseline - fixed - margin (this desktop, display included)
        max tokens = free_for_kv / B_tok, capped at the trained context; max EEW = max tokens / t_ew
    The this_machine point is checked by starting the server at that context
    (rounded down to a multiple of 256) and confirming it loads and fits.

Writes results/tables/models.csv (Table I facts), kv_bytes.csv, vram.csv,
capacity.csv; raw measurements in results/raw/capacity/{model}.json.
Run it alone on the GPU: VRAM readings include every other process.
"""
from __future__ import annotations

import argparse
import json
import re
import time

import pandas as pd

import common as C

B_PER_VALUE = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}
GIB = 2**30
MIB = 2**20


def arch_dims(md: dict) -> dict:
    arch = md["general.architecture"]
    n_head = md[f"{arch}.attention.head_count"]
    k = md.get(f"{arch}.attention.key_length") or md[f"{arch}.embedding_length"] // n_head
    v = md.get(f"{arch}.attention.value_length") or k
    return {"arch": arch, "n_layer": md[f"{arch}.block_count"], "n_head": n_head,
            "n_head_kv": md[f"{arch}.attention.head_count_kv"], "key_length": k, "value_length": v,
            "n_ctx_train": md.get(f"{arch}.context_length"), "vocab_size": md.get("vocab_size"),
            "embedding_length": md.get(f"{arch}.embedding_length")}


def b_tok(d: dict, kv: str) -> float:
    return d["n_layer"] * d["n_head_kv"] * (d["key_length"] + d["value_length"]) * B_PER_VALUE[kv]


def gpu_used_settled(samples: int = 3) -> int:
    vals = []
    for _ in range(samples):
        time.sleep(1.0)
        vals.append(C.nvidia_smi_used_mib())
    return max(vals)


def measure_model(cfg: dict, m: dict, log) -> dict:
    md = C.gguf_metadata(C.model_path(m))
    d = arch_dims(md)
    res: dict = {"model_id": m["id"], "dims": d, "gguf_bytes": C.model_path(m).stat().st_size, "kv_logs": {}}

    # 1.2: KV size in the log at -c 8192, each cache type
    for kv in cfg["kv_types"]:
        with C.LlamaServer(cfg, m, kv=kv, ctx=8192, tag="kvbytes") as srv:
            info = srv.kv_info()
            txt = srv.log_text()
        mp = re.search(r"model params\s*=\s*([0-9.]+)\s*([BM])", txt)
        if mp:
            res["params_b"] = float(mp.group(1)) / (1000 if mp.group(2) == "M" else 1)
        res["kv_logs"][kv] = info
        log.info("%s %s: log KV %.2f MiB, formula %.2f MiB", m["id"], kv, info.get("kv_mib", -1),
                 b_tok(d, kv) * 8192 / MIB)

    # 1.3: VRAM after load at -c 1024 (q4_0 and f16 share the same fixed part; measure with f16)
    base = gpu_used_settled()
    with C.LlamaServer(cfg, m, kv="f16", ctx=1024, tag="vram") as srv:
        after = gpu_used_settled()
        kv1024 = srv.kv_info().get("kv_mib")
    total = C.machine_info().get("gpu_mem_mib")
    res["vram"] = {"baseline_mib": base, "after_load_mib": after, "kv_mib_at_1024": kv1024, "total_mib": total,
                   "fixed_mib": after - base - (kv1024 or 0)}
    log.info("%s: VRAM baseline %d MiB, after load %d MiB, fixed %.0f MiB", m["id"], base, after,
             res["vram"]["fixed_mib"])
    return res


def verify_point(cfg: dict, m: dict, kv: str, ctx: int, log) -> dict:
    """Start the server at ctx and confirm it loads with that context and fits in VRAM."""
    try:
        with C.LlamaServer(cfg, m, kv=kv, ctx=ctx, tag="capacity_check") as srv:
            info = srv.kv_info()
            # a real prefill at the end of the cache would need a long prompt; the allocation is the check
            used = gpu_used_settled()
        all_gpu = info.get("layers_on_gpu") is not None and info.get("layers_on_gpu") == info.get("layers_total")
        ok = info.get("n_ctx") == ctx and used <= C.machine_info().get("gpu_mem_mib") and all_gpu
        out = {"ctx": ctx, "kv": kv, "loaded": True, "n_ctx_log": info.get("n_ctx"), "used_mib": used,
               "layers_on_gpu": info.get("layers_on_gpu"), "layers_total": info.get("layers_total"), "ok": ok}
    except SystemExit as e:
        out = {"ctx": ctx, "kv": kv, "loaded": False, "error": str(e)[:500], "ok": False}
    log.info("%s check at ctx %d (%s): %s", m["id"], ctx, kv, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="default: core and cost-only models")
    ap.add_argument("--force", action="store_true", help="remeasure models whose raw file exists")
    ap.add_argument("--no-verify", action="store_true", help="skip the server check at the computed context")
    a = ap.parse_args()

    cfg = C.load_config()
    log = C.get_logger("03_kv_capacity", cfg)
    rawd = C.raw_dir(cfg) / "capacity"
    rawd.mkdir(parents=True, exist_ok=True)
    tok = pd.read_csv(C.tables_dir(cfg) / "tokens.csv")
    tok = tok[tok.unit == "passage"]
    margin = cfg["machine"]["vram_margin_gib"] * 1024
    every = C.all_models(cfg, include_cost_only=True)
    models = [C.get_model(cfg, x) for x in a.models] if a.models else every

    for m in models:
        out = rawd / f"{m['id']}.json"
        if C.should_skip(out, a.force, log):
            continue
        res = measure_model(cfg, m, log)
        if not a.no_verify:
            v = res["vram"]
            free = v["total_mib"] - v["baseline_mib"] - v["fixed_mib"] - margin
            kv = "q4_0"
            n = int(free * MIB / b_tok(res["dims"], kv)) // 256 * 256
            n = min(n, res["dims"]["n_ctx_train"] or n)
            res["verify"] = verify_point(cfg, m, kv, n, log)
        out.write_text(json.dumps(res, indent=1), encoding="utf-8", newline="\n")
        C.write_sidecar(out, C.run_meta(cfg, model=C.model_meta(m), margin_mib=margin))

    # tables from every raw file present
    mrows, krows, vrows, crows = [], [], [], []
    for m in every:
        f = rawd / f"{m['id']}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text(encoding="utf-8"))
        d = r["dims"]
        mrows.append({"model": m["id"], "name": m.get("name"), "params_b": r.get("params_b"),
                      "gguf_gib": r["gguf_bytes"] / GIB, "vocab_size": d["vocab_size"], "n_layer": d["n_layer"],
                      "n_head": d["n_head"], "n_head_kv": d["n_head_kv"], "head_dim_k": d["key_length"],
                      "head_dim_v": d["value_length"], "n_ctx_train": d["n_ctx_train"],
                      "kv_bytes_per_token_f16": b_tok(d, "f16"), "cost_only": bool(m.get("cost_only"))})
        for kv in cfg["kv_types"]:
            lg = r["kv_logs"][kv]
            want = b_tok(d, kv) * 8192 / MIB
            got = lg.get("kv_mib")
            rel = abs(got - want) / want if got is not None else None
            krows.append({"model": m["id"], "kv": kv, "bytes_per_token": b_tok(d, kv), "kv_mib_formula_8192": want,
                          "kv_mib_log_8192": got, "rel_err": rel, "within_2pct": rel is not None and rel <= 0.02,
                          "k_type_log": lg.get("k_type"), "v_type_log": lg.get("v_type"),
                          "kv_rotation": lg.get("kv_rotation")})
        v = r["vram"]
        vrows.append({"model": m["id"], **v, "margin_mib": margin,
                      **({f"verify_{k}": x for k, x in r.get("verify", {}).items()})})
        for s in cfg["scripts"]:
            t = tok[(tok.model == m["id"]) & (tok.script == s)]
            if t.empty:
                continue
            t_ew = float(t.t_ew.iloc[0])
            for kv in cfg["kv_types"]:
                bt = b_tok(d, kv)
                row = {"model": m["id"], "script": s, "kv": kv, "t_ew": t_ew, "bytes_per_token": bt,
                       "tokens_per_gib": GIB / bt, "eew_per_gib": GIB / (bt * t_ew)}
                for name, free in [("dedicated", v["total_mib"] - v["fixed_mib"] - margin),
                                   ("this_machine", v["total_mib"] - v["baseline_mib"] - v["fixed_mib"] - margin)]:
                    mt = int(free * MIB / bt)
                    capped = d["n_ctx_train"] is not None and mt > d["n_ctx_train"]
                    mt = min(mt, d["n_ctx_train"]) if d["n_ctx_train"] else mt
                    row.update({f"{name}_free_kv_mib": free, f"{name}_max_tokens": mt,
                                f"{name}_max_eew": mt / t_ew, f"{name}_capped_by_ctx_train": capped})
                crows.append(row)

    td = C.tables_dir(cfg)
    kdf = pd.DataFrame(krows)
    for name, rows in [("models.csv", mrows), ("kv_bytes.csv", krows), ("vram.csv", vrows), ("capacity.csv", crows)]:
        pd.DataFrame(rows).to_csv(td / name, index=False)
        C.write_sidecar(td / name, C.run_meta(cfg, margin_mib=margin))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        log.info("kv_bytes.csv:\n%s", kdf[["model", "kv", "bytes_per_token", "kv_mib_formula_8192",
                                           "kv_mib_log_8192", "within_2pct"]].to_string(index=False))
        cdf = pd.DataFrame(crows)
        if not cdf.empty:
            log.info("capacity.csv (EEW per GiB, dedicated max EEW):\n%s",
                     cdf[["model", "script", "kv", "eew_per_gib", "dedicated_max_eew", "dedicated_capped_by_ctx_train"]]
                     .round(0).to_string(index=False))
    bad = kdf[~kdf.within_2pct] if not kdf.empty else kdf
    C.check(bad.empty, f"KV size formula and log disagree by more than 2%:\n{bad}")
    failed_verify = [r["model"] for r in vrows if r.get("verify_ok") is False]
    C.check(not failed_verify, f"server did not load at the computed context for {failed_verify}; see vram.csv")


if __name__ == "__main__":
    main()
