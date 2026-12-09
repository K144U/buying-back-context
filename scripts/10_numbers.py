"""Every number in the paper text, as LaTeX macros (hard rule 1 in CLAUDE.md).

Reads results/tables/*.csv, data/long_groups.json, data/belebele/passage_fixes.json,
results/raw/build.txt and results/raw/env.json. Writes
    paper/numbers.tex   \\R{key} prints the value; an unknown key prints a red ??key
    paper/numbers.csv   key, value, source file, selector (how it was computed)
The paper text uses only \\R{...} for numbers from results. Numbers that come
from the literature or from block formats are tracked in paper/claims.csv.

Keys: m = llama | qwen | phi | llamaeight; s = eng | deva | latn.
"""
from __future__ import annotations

import json
import re

import numpy as np
import pandas as pd

import common as C

M = {"llama32_3b": "llama", "qwen25_3b": "qwen", "phi4_mini": "phi", "llama31_8b": "llamaeight"}
S = {"eng_Latn": "eng", "hin_Deva": "deva", "hin_Latn": "latn"}
KV = {"f16": "f16", "q8_0": "qeight", "q4_0": "qfour"}
ROWS: list[dict] = []


def tex(x: float, nd: int) -> str:
    s = f"{x:,.{nd}f}".replace(",", "{,}")
    if float(f"{x:.{nd}f}") == 0:
        s = f"{0:.{nd}f}"
    return s.replace("-", "$-$")


def put(key: str, value, source: str, how: str, nd: int | None = None) -> None:
    v = tex(value, nd) if nd is not None else str(value)
    C.check(re.fullmatch(r"[a-zA-Z0-9.]+", key) is not None, f"bad key {key}")
    C.check(all(r["key"] != key for r in ROWS), f"duplicate key {key}")
    ROWS.append({"key": key, "value": v, "source": source, "how": how})


def one(df: pd.DataFrame, what: str, **kw) -> pd.Series:
    x = df
    for k, v in kw.items():
        x = x[x[k] == v]
    C.check(len(x) == 1, f"{what}: {kw} gives {len(x)} rows")
    return x.iloc[0]


def main() -> None:
    cfg = C.load_config()
    log = C.get_logger("10_numbers", cfg)
    T = C.tables_dir(cfg)
    core = cfg["final_models"]
    ref = cfg["reference_script"]
    hindi = [s for s in cfg["scripts"] if s != ref]

    # ---------------------------------------------------------------- setup
    build = (C.raw_dir(cfg) / "build.txt").read_text(encoding="utf-8")
    put("build", re.search(r"build (\d+)", build).group(1), "results/raw/build.txt", "build number")
    lg = json.loads((C.rpath(cfg["paths"]["data_dir"]) / "long_groups.json").read_text(encoding="utf-8"))
    na = [g["n_articles"] for g in lg["groups"]]
    put("groups", len(na), "data/long_groups.json", "number of groups")
    put("articlesmin", min(na), "data/long_groups.json", "min n_articles")
    put("articlesmax", max(na), "data/long_groups.json", "max n_articles")
    put("passages", sum(na), "data/long_groups.json", "sum n_articles")
    fixes = json.loads((C.rpath(cfg["paths"]["data_dir"]) / "belebele" / "passage_fixes.json").read_text(encoding="utf-8"))
    put("latnfixed", len(fixes), "data/belebele/passage_fixes.json", "number of fixed hin_Latn passages")
    put("latnfixedq", sum(len(f["replaced_questions"]) for f in fixes), "data/belebele/passage_fixes.json",
        "questions whose passage text was replaced")

    # ---------------------------------------------------------------- tokens
    tok = pd.read_csv(T / "tokens.csv")
    tok = tok[tok.unit == "passage"]
    for m in M:
        for s in cfg["scripts"]:
            r = one(tok, "tokens", model=m, script=s)
            put(f"tew.{M[m]}.{S[s]}", r.t_ew, "results/tables/tokens.csv", f"t_ew, unit passage, {m} {s}", 2)
            if s != ref:
                put(f"prem.{M[m]}.{S[s]}", r.premium, "results/tables/tokens.csv", f"premium, unit passage, {m} {s}", 2)
    for s in hindi:
        p = tok[tok.model.isin(core) & (tok.script == s)].premium
        put(f"prem.min.{S[s]}", p.min(), "results/tables/tokens.csv", f"min premium over core models, {s}", 2)
        put(f"prem.max.{S[s]}", p.max(), "results/tables/tokens.csv", f"max premium over core models, {s}", 2)

    # ---------------------------------------------------------------- KV bytes and capacity
    kvb = pd.read_csv(T / "kv_bytes.csv")
    for m in M:
        f16 = one(kvb, "kv_bytes", model=m, kv="f16").bytes_per_token
        put(f"kvkib.{M[m]}", f16 / 1024, "results/tables/kv_bytes.csv", f"f16 bytes_per_token / 1024, {m}", 0)
    r = kvb[kvb.model == core[0]].set_index("kv").bytes_per_token
    put("ratio.qeight", r["f16"] / r["q8_0"], "results/tables/kv_bytes.csv", "f16 / q8_0 bytes_per_token", 2)
    put("ratio.qfour", r["f16"] / r["q4_0"], "results/tables/kv_bytes.csv", "f16 / q4_0 bytes_per_token", 2)
    C.check(bool(kvb.within_2pct.all()), "kv_bytes: formula and log disagree")

    cap = pd.read_csv(T / "capacity.csv")
    for m in M:
        for s in cfg["scripts"]:
            for kv in cfg["kv_types"]:
                r = one(cap, "capacity", model=m, script=s, kv=kv)
                k = KV[kv]
                put(f"eewgib.{M[m]}.{S[s]}.{k}", r.eew_per_gib, "results/tables/capacity.csv",
                    f"eew_per_gib, {m} {s} {kv}", 0)
                put(f"cap.{M[m]}.{S[s]}.{k}", r.dedicated_max_eew, "results/tables/capacity.csv",
                    f"dedicated_max_eew, {m} {s} {kv}", 0)
                put(f"captok.{M[m]}.{S[s]}.{k}", r.dedicated_max_tokens, "results/tables/capacity.csv",
                    f"dedicated_max_tokens, {m} {s} {kv}", 0)
    r8 = one(cap, "capacity", model="llama31_8b", script="eng_Latn", kv="f16")
    put("freekv.llamaeight", r8.dedicated_free_kv_mib / 1024, "results/tables/capacity.csv",
        "dedicated_free_kv_mib / 1024, llama31_8b", 1)
    vr = pd.read_csv(T / "vram.csv")
    put("margin.mib", one(vr, "vram", model="llama31_8b").margin_mib, "results/tables/vram.csv", "margin_mib", 0)
    put("ctxtrain.llama", one(pd.read_csv(T / "models.csv"), "models", model="llama32_3b").n_ctx_train,
        "results/tables/models.csv", "n_ctx_train, llama32_3b (same for phi4_mini, checked)", 0)
    C.check(one(pd.read_csv(T / "models.csv"), "models", model="phi4_mini").n_ctx_train
            == one(pd.read_csv(T / "models.csv"), "models", model="llama32_3b").n_ctx_train, "trained windows differ")
    put("ctxtrain.qwen", one(pd.read_csv(T / "models.csv"), "models", model="qwen25_3b").n_ctx_train,
        "results/tables/models.csv", "n_ctx_train, qwen25_3b", 0)

    # ---------------------------------------------------------------- KL
    kl = pd.read_csv(T / "kl.csv")
    null = kl[kl.kv == "f16_null"]
    put("kl.nullmax", float(null.mean_kld.abs().max()), "results/tables/kl.csv", "max |mean_kld| of f16_null rows", 0)
    for m in core:
        for s in cfg["scripts"]:
            for kv in ("q8_0", "q4_0"):
                k = KV[kv]
                for cond, ck in (("C1_512", "cfive"), ("C2", "ctwo")):
                    r = one(kl, "kl", model=m, script=s, kv=kv, cond=cond)
                    put(f"kl.{ck}.{M[m]}.{S[s]}.{k}", r.mean_kld, "results/tables/kl.csv", f"mean_kld, {cond} {m} {s} {kv}", 4)
                r = one(kl, "kl", model=m, script=s, kv=kv, cond="C2")
                put(f"kleew.{M[m]}.{S[s]}.{k}", r.kl_per_eew, "results/tables/kl.csv", f"kl_per_eew, C2 {m} {s} {kv}", 4)
                put(f"same.{M[m]}.{S[s]}.{k}", r.same_top_p_pct, "results/tables/kl.csv", f"same_top_p_pct, C2 {m} {s} {kv}", 1)
        e = one(kl, "kl", model=m, script=ref, kv="q4_0", cond="C2").kl_per_eew
        for s in hindi:
            h = one(kl, "kl", model=m, script=s, kv="q4_0", cond="C2").kl_per_eew
            put(f"kleewratio.{M[m]}.{S[s]}", h / e, "results/tables/kl.csv", f"kl_per_eew {s} / eng, C2 q4_0 {m}", 1)
            ht = one(kl, "kl", model=m, script=s, kv="q4_0", cond="C2").mean_kld
            et = one(kl, "kl", model=m, script=ref, kv="q4_0", cond="C2").mean_kld
            put(f"kltokratio.{M[m]}.{S[s]}", ht / et, "results/tables/kl.csv", f"mean_kld {s} / eng, C2 q4_0 {m}", 1)
    q = kl[kl.model.isin(core) & (kl.kv != "f16_null")].pivot_table(index=["model", "script", "cond"], columns="kv",
                                                                       values="mean_kld")
    ratio = q["q4_0"] / q["q8_0"]
    ok = ratio[ratio.index.get_level_values(0) != "qwen25_3b"]
    put("klqratio.min", ok.min(), "results/tables/kl.csv", "min q4_0/q8_0 mean_kld, Llama and Phi, all cells", 0)
    put("klqratio.max", ok.max(), "results/tables/kl.csv", "max q4_0/q8_0 mean_kld, Llama and Phi, all cells", 0)

    # ---------------------------------------------------------------- task
    ts = pd.read_csv(T / "task_summary.csv")
    main_ = ts[ts.run == "main"]
    put("questions", int(main_.n.iloc[0]), "results/tables/task_summary.csv", "n per run", 0)
    C.check(bool((main_.n == main_.n.iloc[0]).all()), "runs differ in size")
    put("invalidmax", 100 * main_.invalid_rate.max(), "results/tables/task_summary.csv", "max invalid_rate, percent", 1)
    rr = ts[ts.run == "rerun"]
    C.check(float(rr.flip_rate.max()) == 0 and float(rr.answer_change_rate.max()) == 0, "f16 rerun not deterministic")
    q8 = main_[main_.kv == "q8_0"]
    put("qeight.dacc.min", 100 * q8.delta_accuracy.min(), "results/tables/task_summary.csv", "min q8_0 delta_accuracy, pp", 1)
    put("qeight.dacc.max", 100 * q8.delta_accuracy.max(), "results/tables/task_summary.csv", "max q8_0 delta_accuracy, pp", 1)
    put("qeight.flip.min", 100 * q8.flip_rate.min(), "results/tables/task_summary.csv", "min q8_0 flip_rate, percent", 1)
    put("qeight.flip.max", 100 * q8.flip_rate.max(), "results/tables/task_summary.csv", "max q8_0 flip_rate, percent", 1)
    for m in core:
        for s in cfg["scripts"]:
            for c in ("short", "long"):
                for kv in cfg["kv_types"]:
                    r = one(main_, "task", model=m, script=s, cond=c, kv=kv)
                    k = KV[kv]
                    put(f"acc.{M[m]}.{S[s]}.{c}.{k}", 100 * r.accuracy, "results/tables/task_summary.csv",
                        f"accuracy, percent, {m} {s} {c} {kv}", 1)
                    if kv != "f16":
                        put(f"flip.{M[m]}.{S[s]}.{c}.{k}", 100 * r.flip_rate, "results/tables/task_summary.csv",
                            f"flip_rate, percent, {m} {s} {c} {kv}", 1)
                        put(f"dacc.{M[m]}.{S[s]}.{c}.{k}", 100 * r.delta_accuracy, "results/tables/task_summary.csv",
                            f"delta_accuracy, pp, {m} {s} {c} {kv}", 1)
    lm = main_[main_.model.isin(["llama32_3b", "phi4_mini"]) & (main_.kv == "q4_0")]
    put("lpqfour.dacc.min", 100 * lm.delta_accuracy.min(), "results/tables/task_summary.csv",
        "min q4_0 delta_accuracy, Llama and Phi, pp", 1)
    put("lpqfour.dacc.max", 100 * lm.delta_accuracy.max(), "results/tables/task_summary.csv",
        "max q4_0 delta_accuracy, Llama and Phi, pp", 1)

    did = pd.read_csv(T / "did.csv")
    prim = did[did.primary]
    C.check(len(prim) == 6, "expected 6 primary tests")
    put("holm.max", prim.p_holm.max(), "results/tables/did.csv", "max p_holm over primary tests", 4)
    put("paired.max", prim.p_paired.max(), "results/tables/did.csv", "max p_paired over primary tests", 4)
    put("reps", cfg["analysis"]["bootstrap_reps"], "configs/experiment.yaml", "analysis.bootstrap_reps", 0)
    for _, r in did.iterrows():
        if r.comparison == "f16_rerun":
            continue
        k = f"{M[r.model]}.{S[r.hindi_script]}.{r.cond}.{KV[r.comparison]}"
        mk = {"flip_rate": "did", "accuracy": "didacc", "answer_change": "didchg"}[r.metric]
        put(f"{mk}.{k}", 100 * r.did, "results/tables/did.csv", f"did, pp, {r.metric} {k}", 1)
        put(f"{mk}lo.{k}", 100 * r.ci_low, "results/tables/did.csv", f"ci_low, pp, {r.metric} {k}", 1)
        put(f"{mk}hi.{k}", 100 * r.ci_high, "results/tables/did.csv", f"ci_high, pp, {r.metric} {k}", 1)
    lp = prim[prim.model.isin(["llama32_3b", "phi4_mini"])]
    put("lp.did.min", 100 * lp.did.min(), "results/tables/did.csv", "min primary DiD, Llama and Phi, pp", 1)
    put("lp.did.max", 100 * lp.did.max(), "results/tables/did.csv", "max primary DiD, Llama and Phi, pp", 1)
    lpa = did[(did.metric == "accuracy") & (did.comparison == "q4_0") & (did.cond == "long")
              & did.model.isin(["llama32_3b", "phi4_mini"])]
    C.check(bool(((lpa.ci_low <= 0) & (lpa.ci_high >= 0)).all()), "a Llama/Phi accuracy DiD interval excludes 0")
    put("lp.didacc.min", 100 * lpa.did.min(), "results/tables/did.csv", "min q4_0 long accuracy DiD, Llama and Phi, pp", 1)
    put("lp.didacc.max", 100 * lpa.did.max(), "results/tables/did.csv", "max q4_0 long accuracy DiD, Llama and Phi, pp", 1)

    cd = pd.read_csv(T / "conf_did.csv")
    cf = cd[(cd.metric == "flip_rate") & (cd.comparison == "q4_0")]
    for _, r in cf.iterrows():
        k = f"{M[r.model]}.{S[r.hindi_script]}.{r.cond}"
        put(f"adj.{k}", 100 * r.adjusted_did, "results/tables/conf_did.csv", f"adjusted_did, pp, q4_0 flips {k}", 1)
        put(f"adjlo.{k}", 100 * r.ci_low, "results/tables/conf_did.csv", f"ci_low, pp, q4_0 flips {k}", 1)
        put(f"adjhi.{k}", 100 * r.ci_high, "results/tables/conf_did.csv", f"ci_high, pp, q4_0 flips {k}", 1)
    lpc = cf[cf.model.isin(["llama32_3b", "phi4_mini"])]
    put("lp.adj.min", 100 * lpc.adjusted_did.min(), "results/tables/conf_did.csv", "min adjusted DiD, q4_0 flips, Llama and Phi", 1)
    put("lp.adj.max", 100 * lpc.adjusted_did.max(), "results/tables/conf_did.csv", "max adjusted DiD, q4_0 flips, Llama and Phi", 1)
    C.check(bool(((lpc.ci_low <= 0) & (lpc.ci_high >= 0)).all()), "an adjusted Llama/Phi interval excludes 0: rewrite the text")
    put("lp.lowshare.eng.min", 100 * lpc.english_share_low_bands.min(), "results/tables/conf_did.csv",
        "min English share in the two low bands, Llama and Phi, percent", 0)
    put("lp.lowshare.eng.max", 100 * lpc.english_share_low_bands.max(), "results/tables/conf_did.csv",
        "max English share in the two low bands, Llama and Phi, percent", 0)
    put("lp.lowshare.hin.min", 100 * lpc.hindi_share_low_bands.min(), "results/tables/conf_did.csv",
        "min Hindi share in the two low bands, Llama and Phi, percent", 0)
    put("lp.lowshare.hin.max", 100 * lpc.hindi_share_low_bands.max(), "results/tables/conf_did.csv",
        "max Hindi share in the two low bands, Llama and Phi, percent", 0)
    cb = pd.read_csv(T / "conf_bands.csv")
    b = cb[(cb.comparison == "q4_0") & cb.model.isin(["llama32_3b", "phi4_mini"])]
    top = b[b.band.str.startswith("B4")]
    put("lp.topband.flipmax", 100 * top.flip_rate.max(), "results/tables/conf_bands.csv",
        "max flip_rate in the most confident band, q4_0, Llama and Phi, percent", 1)
    low = b[b.band.str.startswith("B1")]
    put("lp.lowband.flipmin", 100 * low.flip_rate.min(), "results/tables/conf_bands.csv",
        "min flip_rate in the least confident band, q4_0, Llama and Phi, percent", 1)
    put("lp.lowband.flipmax", 100 * low.flip_rate.max(), "results/tables/conf_bands.csv",
        "max flip_rate in the least confident band, q4_0, Llama and Phi, percent", 1)
    qb = cb[(cb.comparison == "q4_0") & (cb.model == "qwen25_3b") & (cb.cond == "long")]
    put("qwen.band.flipmin", 100 * qb.flip_rate.min(), "results/tables/conf_bands.csv", "min flip_rate over bands, q4_0 long Qwen", 0)
    put("qwen.band.flipmax", 100 * qb.flip_rate.max(), "results/tables/conf_bands.csv", "max flip_rate over bands, q4_0 long Qwen", 0)

    # ---------------------------------------------------------------- speed
    bg = pd.read_csv(T / "bench_gpu.csv")
    bg = bg[(bg.test != "failed") & (bg.script == ref)]
    piv = bg.pivot_table(index=["model", "test", "depth"], columns="kv", values="tokens_per_s")
    for kv in ("q8_0", "q4_0"):
        piv[f"slow_{kv}"] = 100 * (1 - piv[kv] / piv["f16"])
    pp = piv.xs(f"pp{cfg['bench']['n_prompt']}", level="test")
    tg = piv.xs(f"tg{cfg['bench']['n_gen']}", level="test")
    sl = pp[["slow_q8_0", "slow_q4_0"]]
    put("gpu.pp.slow.min", sl.min().min(), "results/tables/bench_gpu.csv", "min prefill slowdown vs f16, percent", 0)
    put("gpu.pp.slow.max", sl.max().max(), "results/tables/bench_gpu.csv", "max prefill slowdown vs f16, percent", 0)
    dmax = max(cfg["bench"]["depths"])
    put("depthmax", dmax, "configs/experiment.yaml", "bench.depths max", 0)
    for m in M:
        for kv in ("q8_0", "q4_0"):
            put(f"gpu.tg.slow.{M[m]}.{KV[kv]}", tg.loc[(m, dmax), f"slow_{kv}"], "results/tables/bench_gpu.csv",
                f"decode slowdown vs f16 at depth {dmax}, {m} {kv}, percent", 0)
        put(f"gpu.tg.slow.{M[m]}.zero", tg.loc[(m, 0), ["slow_q8_0", "slow_q4_0"]].max(), "results/tables/bench_gpu.csv",
            f"max decode slowdown vs f16 at depth 0, {m}, percent", 0)

    nq = tg.loc[[(m, dmax) for m in M if m != "qwen25_3b"], ["slow_q8_0", "slow_q4_0"]]
    put("gpu.tg.slow.nq.min", nq.min().min(), "results/tables/bench_gpu.csv", f"min decode slowdown at depth {dmax}, not Qwen", 0)
    put("gpu.tg.slow.nq.max", nq.max().max(), "results/tables/bench_gpu.csv", f"max decode slowdown at depth {dmax}, not Qwen", 0)
    bc = pd.read_csv(T / "bench_cpu.csv")
    bc = bc[(bc.test != "failed") & (bc.script == ref)]
    C.check(bool((bc.n_gpu_layers == 0).all()) and bool((bc.devices == "none").all()), "CPU bench used a GPU")
    for _, r in bc.iterrows():
        put(f"cpu.{r.test[:2]}.{KV[r.kv]}.d{int(r.depth)}", r.tokens_per_s, "results/tables/bench_cpu.csv",
            f"tokens_per_s, {r.test} {r.kv} depth {int(r.depth)}", 1 if r.test.startswith("tg") else 0)
    put("cpu.threads", int(bc.threads.iloc[0]), "results/tables/bench_cpu.csv", "threads", 0)
    put("cpu.depth", int(bc.depth.max()), "results/tables/bench_cpu.csv", "max depth", 0)

    tt = pd.read_csv(T / "ttft.csv")
    med = tt.groupby(["model", "kv", "script"]).agg(s1000=("s_per_1000_eew", "median"), ms=("prompt_ms", "median"))
    for m in core:
        for s in cfg["scripts"]:
            put(f"ttft.{M[m]}.{S[s]}", med.loc[(m, "f16", s), "s1000"], "results/tables/ttft.csv",
                f"median s_per_1000_eew, f16, {m} {s}", 2)
            if s != ref:
                put(f"ttftratio.{M[m]}.{S[s]}", med.loc[(m, "f16", s), "s1000"] / med.loc[(m, "f16", ref), "s1000"],
                    "results/tables/ttft.csv", f"median s_per_1000_eew ratio {s}/eng, f16, {m}", 1)
    inc = [100 * (med.loc[(m, kv, s), "ms"] / med.loc[(m, "f16", s), "ms"] - 1)
           for m in core for s in cfg["scripts"] for kv in ("q8_0", "q4_0")]
    put("ttft.inc.min", min(inc), "results/tables/ttft.csv", "min TTFT increase vs f16 (median prompt_ms), percent", 0)
    put("ttft.inc.max", max(inc), "results/tables/ttft.csv", "max TTFT increase vs f16 (median prompt_ms), percent", 0)

    # ---------------------------------------------------------------- write
    out = C.ROOT / "paper"
    lines = ["% Generated by scripts/10_numbers.py from results/. Do not edit by hand.",
             r"\makeatletter",
             r"\newcommand{\R}[1]{\ifcsname R@#1\endcsname\csname R@#1\endcsname\else\textcolor{red}{??#1}\fi}"]
    for r in ROWS:
        lines.append(r"\expandafter\def\csname R@%s\endcsname{%s}" % (r["key"], r["value"]))
    lines.append(r"\makeatother")
    (out / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    pd.DataFrame(ROWS).to_csv(out / "numbers.csv", index=False, lineterminator="\n")
    C.write_sidecar(out / "numbers.tex", C.run_meta(cfg, n_numbers=len(ROWS)))
    log.info("wrote paper/numbers.tex and numbers.csv (%d numbers)", len(ROWS))


if __name__ == "__main__":
    main()
