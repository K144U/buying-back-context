"""Exp 2: fidelity of the next-token distribution with KL divergence (PLAN.md section 5).

Text: data/text/{script}.txt (all 488 passages, same order in every script).

Conditions:
    C1_512   matched tokens: context 512, 32 windows
    C1_4096  matched tokens: context 4096, 4 windows
    C2       matched content: English at context 1024; other scripts at
             1024 x premium(model, script) rounded up to a multiple of 256;
             8 windows in every script
For each (model, script, condition):
    1. base   llama-perplexity -m M -f TEXT -c CTX --chunks K -ngl 99 -fa on --kl-divergence-base BASE.kld
    2. q8_0   same + -ctk q8_0 -ctv q8_0 --kl-divergence (reads BASE.kld)
    3. q4_0   same with q4_0
    4. null   f16 again with --kl-divergence (noise floor; expect about 0)
    5. BASE.kld deleted (CLAUDE.md rule 6)
Before each base run the file size is estimated (2 bytes x vocabulary x
scored tokens, scored tokens = windows x (ctx/2 - 1)); above kl.max_base_file_gb
the windows are halved. Every run's full output is kept in results/raw/kl/.

Checks per cell (stop on failure, CLAUDE.md rule 7): mean KLD q4_0 > q8_0 > null.

Derived: KL per English-equivalent word = mean KLD per token x t_ew (tokens.csv).
Table: results/tables/kl.csv (rebuilt from every raw output present).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import subprocess
import time

import pandas as pd

import common as C

STAT_RE = re.compile(r"^\s*(?P<name>[^:]+?)\s*:\s*(?P<val>[-+0-9.eE]+|nan|inf)\s*(?:±\s*(?P<err>[-+0-9.eE]+))?\s*%?\s*$")


def conditions(cfg: dict, premium: float) -> list[dict]:
    k = cfg["kl"]
    out = [{"cond": f"C1_{c['ctx']}", "ctx": int(c["ctx"]), "chunks": int(c["chunks"])} for c in k["c1_matched_tokens"]]
    c2 = k["c2_matched_content"]
    ctx = math.ceil(c2["english_ctx"] * premium / c2["round_to"]) * c2["round_to"]
    out.append({"cond": "C2", "ctx": int(ctx), "chunks": int(c2["chunks"])})
    return out


def parse_output(text: str) -> dict:
    """Pull the statistics blocks of llama-perplexity --kl-divergence."""
    stats: dict = {}
    section = None
    for line in text.splitlines():
        s = line.split(" I ", 1)[-1] if re.match(r"^\d+\.\d+\.\d+\.\d+ [IWED] ", line) else line
        if "======" in s:
            section = s.strip("= \n").lower()
            continue
        if section is None:
            continue
        mt = STAT_RE.match(s)
        if mt:
            key = re.sub(r"\s+", " ", mt.group("name").strip())
            stats[key] = float(mt.group("val"))
            if mt.group("err"):
                stats[key + " err"] = float(mt.group("err"))
    m = re.search(r"calculating perplexity over (\d+) chunks, n_ctx=(\d+)", text)
    if m:
        stats["chunks_run"], stats["n_ctx_run"] = int(m.group(1)), int(m.group(2))
    m = re.search(r"tokenizing the input[^\n]*?(\d+) tokens", text)
    if m:
        stats["input_tokens"] = int(m.group(1))
    return stats


def pick(stats: dict, *names: str):
    for n in names:
        for k, v in stats.items():
            if k.lower() == n.lower():
                return v
    return None


def run_ppl(cfg: dict, m: dict, text_path, ctx: int, chunks: int, kv: str, base, mode: str, out_txt, log,
            cell: dict) -> dict:
    args = [str(C.exe(cfg, "llama-perplexity")), "-m", str(C.model_path(m)), "-f", str(text_path),
            "-c", str(ctx), "--chunks", str(chunks), "-ngl", "99", "-fa", str(cfg["flash_attn"]),
            "-ctk", kv, "-ctv", kv, "--seed", str(cfg["seed"]), "-lv", str(cfg["server"].get("log_verbosity", 4))]
    args += ["--kl-divergence-base", str(base)]
    if mode != "base":
        args += ["--kl-divergence"]
    t0 = time.time()
    p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace")
    el = time.time() - t0
    text = p.stdout + "\n" + p.stderr
    out_txt.write_text("# " + " ".join(args) + "\n" + text, encoding="utf-8", newline="\n")
    kvi = C.parse_kv_log(text)
    meta = {"command_line": " ".join(args), "returncode": p.returncode, "elapsed_s": round(el, 1), "mode": mode,
            "kv_type": kv, "ctx": ctx, "chunks": chunks, "kv_log": kvi, "model": C.model_meta(m), **cell}
    C.write_sidecar(out_txt, C.run_meta(cfg, **meta))
    C.check(p.returncode == 0, f"llama-perplexity failed ({mode}, {kv}): see {out_txt}")
    C.check(kvi.get("k_type", kv) == kv and kvi.get("v_type", kv) == kv, f"{out_txt.name}: log shows K/V {kvi}")
    log.info("  %s %s done in %.0f s", mode, kv, el)
    return {"text": text, **meta}


def run_cell(cfg: dict, m: dict, script: str, cnd: dict, vocab: int, force: bool, log) -> None:
    rawd = C.raw_dir(cfg) / "kl"
    rawd.mkdir(parents=True, exist_ok=True)
    stem = f"{m['id']}_{script}_{cnd['cond']}"
    outs = {mode: rawd / f"{stem}_{mode}.txt" for mode in ["q8_0", "q4_0", "null"]}
    if all(o.exists() for o in outs.values()) and not force:
        log.info("complete, skipping (use --force): %s", stem)
        return
    text_path = C.rpath(cfg["paths"]["data_dir"]) / "text" / f"{script}.txt"
    kld_dir = C.rpath(cfg["paths"]["kld_dir"])
    kld_dir.mkdir(parents=True, exist_ok=True)
    base = kld_dir / f"{stem}.kld"

    ctx, chunks = cnd["ctx"], cnd["chunks"]
    max_bytes = cfg["kl"]["max_base_file_gb"] * 1e9
    while chunks > 1 and chunks * (ctx // 2 - 1) * 2 * vocab > max_bytes:
        chunks //= 2
    if chunks != cnd["chunks"]:
        log.warning("%s: base file estimate too large, windows %d -> %d", stem, cnd["chunks"], chunks)
    est_gb = chunks * (ctx // 2 - 1) * 2 * vocab / 1e9
    log.info("%s: ctx %d, %d windows, base file about %.1f GB", stem, ctx, chunks, est_gb)

    cell = {"script_name": script, "cond": cnd["cond"], "chunks_planned": cnd["chunks"],
            "base_file_estimate_gb": round(est_gb, 2)}
    try:
        b = run_ppl(cfg, m, text_path, ctx, chunks, "f16", base, "base", rawd / f"{stem}_base.txt", log, cell)
        bs = parse_output(b["text"])
        C.check(bs.get("chunks_run", chunks) >= chunks,
                f"{stem}: text too short for {chunks} windows of {ctx} (ran {bs.get('chunks_run')})")
        if base.exists():
            cell["base_file_gb"] = round(base.stat().st_size / 1e9, 2)
        for mode, kv in [("q8_0", "q8_0"), ("q4_0", "q4_0"), ("null", "f16")]:
            run_ppl(cfg, m, text_path, ctx, chunks, kv, base, mode, outs[mode], log, cell)
    finally:
        if base.exists():
            base.unlink()
            log.info("  deleted %s", base.name)


def build_table(cfg: dict, log) -> pd.DataFrame:
    rawd = C.raw_dir(cfg) / "kl"
    tok = pd.read_csv(C.tables_dir(cfg) / "tokens.csv")
    tok = tok[tok.unit == "passage"]
    rows = []
    for f in sorted(rawd.glob("*.txt")):
        side = json.loads(f.with_name(f.name + ".meta.json").read_text(encoding="utf-8"))
        mode = side["mode"]
        if mode == "base":
            continue
        mid, script, cond = side["model"]["model_id"], side["script_name"], side["cond"]
        st = parse_output(f.read_text(encoding="utf-8"))
        t_ew = float(tok[(tok.model == mid) & (tok.script == script)].t_ew.iloc[0])
        kld = pick(st, "Mean KLD")
        kld_err = pick(st, "Mean KLD err")
        rows.append({
            "model": mid, "script": script, "cond": cond, "ctx": side["ctx"], "chunks": side["chunks"],
            "kv": "f16_null" if mode == "null" else mode,
            "mean_kld": kld, "mean_kld_err": kld_err,
            "kld_median": pick(st, "Median KLD"), "kld_p99": pick(st, "99.0% KLD"), "kld_p999": pick(st, "99.9% KLD"),
            "kld_max": pick(st, "Maximum KLD"),
            "same_top_p_pct": pick(st, "Same top p"), "same_top_p_err": pick(st, "Same top p err"),
            "rms_dp_pct": pick(st, "RMS Δp"), "rms_dp_err": pick(st, "RMS Δp err"),
            "ppl_q": pick(st, "Mean PPL(Q)"), "ppl_base": pick(st, "Mean PPL(base)"),
            "ppl_ratio": pick(st, "Mean PPL(Q)/PPL(base)"), "ppl_ratio_err": pick(st, "Mean PPL(Q)/PPL(base) err"),
            "chunks_run": st.get("chunks_run"), "scored_tokens_est": side["chunks"] * (side["ctx"] // 2 - 1),
            "t_ew": t_ew, "kl_per_eew": kld * t_ew if kld is not None else None,
            "kl_per_eew_err": kld_err * t_ew if kld_err is not None else None,
            "elapsed_s": side["elapsed_s"], "kv_rotation": side["kv_log"].get("kv_rotation"),
        })
    df = pd.DataFrame(rows).sort_values(["model", "script", "cond", "kv"]) if rows else pd.DataFrame()
    t = C.tables_dir(cfg) / "kl.csv"
    df.to_csv(t, index=False)
    C.write_sidecar(t, C.run_meta(cfg))
    return df


def check_cells(df: pd.DataFrame) -> list[str]:
    bad = []
    for (m, s, c), g in df.groupby(["model", "script", "cond"]):
        v = dict(zip(g.kv, g.mean_kld))
        if not {"q8_0", "q4_0", "f16_null"} <= set(v):
            continue
        if not (v["q4_0"] > v["q8_0"] > v["f16_null"]):
            bad.append(f"{m} {s} {c}: q4_0 {v['q4_0']:.6f}, q8_0 {v['q8_0']:.6f}, null {v['f16_null']:.6f}")
    return bad


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", help="default: final_models")
    ap.add_argument("--scripts", nargs="*")
    ap.add_argument("--conds", nargs="*", help="C1_512 C1_4096 C2 (default: all)")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()

    cfg = C.load_config()
    log = C.get_logger("05_kl", cfg)
    if not a.table_only:
        tok = pd.read_csv(C.tables_dir(cfg) / "tokens.csv")
        tok = tok[tok.unit == "passage"]
        for mid in a.models or cfg["final_models"]:
            m = C.get_model(cfg, mid)
            vocab = C.gguf_metadata(C.model_path(m))["vocab_size"]
            for s in a.scripts or cfg["scripts"]:
                t = tok[(tok.model == mid) & (tok.script == s)]
                prem, n_tok = float(t.premium.iloc[0]), int(t.tokens.iloc[0])
                for cnd in conditions(cfg, prem):
                    if a.conds and cnd["cond"] not in a.conds:
                        continue
                    C.check(n_tok >= cnd["ctx"] * cnd["chunks"],
                            f"{mid} {s} {cnd['cond']}: text has {n_tok} tokens, needs {cnd['ctx'] * cnd['chunks']}")
                    run_cell(cfg, m, s, cnd, vocab, a.force, log)
                    df = build_table(cfg, log)
                    bad = check_cells(df)
                    C.check(not bad, "KL ordering q4_0 > q8_0 > null fails (cache type not applied?):\n" + "\n".join(bad))
    df = build_table(cfg, log)
    if not df.empty:
        with pd.option_context("display.width", 250, "display.max_columns", 20):
            log.info("kl.csv:\n%s", df[["model", "script", "cond", "ctx", "kv", "mean_kld", "same_top_p_pct",
                                        "kl_per_eew"]].to_string(index=False))


if __name__ == "__main__":
    main()
