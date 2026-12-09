"""Analysis (PLAN.md section 6): task summary, DiD, KL summary.

Inputs: results/raw/belebele/*.jsonl (06_belebele.py), results/tables/kl.csv (05_kl.py),
results/tables/tokens.csv (02_tokens.py).

task_summary.csv, one row per (model, kv, script, cond, run):
    accuracy with Wilson 95% interval, invalid rate, accuracy without the
    hin_Latn questions whose passage text was replaced (sensitivity), and
    against the f16 main run on the same questions: change in accuracy,
    flip rate (correctness changes), right-to-wrong and wrong-to-right flips,
    answer-change rate (any change of letter), McNemar exact p (binomial test
    on the discordant pairs). run = main, or rerun (the f16 null rerun).

did.csv, one row per (model, comparison, cond, Hindi script, metric):
    delta(script) = metric(comparison) - metric(f16) on the same questions
    (for flips: the flip rate against f16 itself), DiD = delta(Hindi) -
    delta(English). 95% interval by cluster bootstrap over passages:
    10,000 resamples (analysis.bootstrap_reps), fixed seed, all questions of
    a sampled passage kept; the same resamples for every DiD, and the same
    passages in both scripts (Belebele is parallel).
    p_boot: two-sided bootstrap p, 2 x min(share of DiD* <= 0, share >= 0),
    floored at 1/reps. ANALYSIS DECISION (not fixed in PLAN.md; confirmed by
    Sankalp Pathak on 2026-12-09, after Exp 3 had run): this p feeds
    the Holm correction over the 6 primary tests (3 models x hin_Deva,
    hin_Latn; q4_0; long; flips). p_paired is a check: exact binomial test on
    questions that flipped in exactly one of the two scripts (ignores the
    two-questions-per-passage clustering).
    comparison = q8_0, q4_0, or f16_rerun (the noise floor for the DiD).

kl_summary.csv: kl.csv with the null floor alongside each quantized row.
acc_by_distance.csv (secondary): long condition, accuracy and flip rate by
quartile of tokens between the gold article and the question, per model,
script and cache type.

EXPLORATORY (added 2026-12-09 after the Exp 3 results, not in PLAN.md; no
multiple-testing correction): does Hindi flip more only because the model is
less sure of its Hindi answers? Confidence = the f16 margin of a question
(log-probability of the top letter minus the runner-up, nats; no runner-up in
the top-n list counts as the most confident; f16-invalid answers are left out).
Bands = quartiles of the f16 margins pooled over the three scripts, per model
and condition, so a band holds questions of equal confidence in every script.
conf_bands.csv: per (model, comparison, cond, script, band): n, margin range,
    f16 accuracy, flip rate, answer-change rate.
conf_did.csv: per (model, comparison, cond, Hindi script, metric): the raw DiD
    on the questions kept, and the confidence-adjusted DiD
    sum_b w_b (rate_Hindi,b - rate_English,b), w_b = share of band b among the
    Hindi and English questions together (direct standardisation). 95% interval
    and p_boot from the same passage resamples as did.csv (resampled weights
    and rates in each replicate). If the adjusted DiD stays near the raw DiD,
    lower confidence does not explain the Hindi excess.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest

import common as C


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def holm(p: list[float]) -> list[float]:
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * p[idx])
        adj[idx] = min(1.0, run)
    return adj.tolist()


def load_runs(cfg: dict) -> pd.DataFrame:
    bd = C.raw_dir(cfg) / "belebele"
    rows = []
    for f in sorted(bd.glob("*.jsonl")):
        side_f = f.with_name(f.name + ".meta.json")
        if not side_f.exists() or "_pilot" in f.name:
            continue
        side = json.loads(side_f.read_text(encoding="utf-8"))
        if side.get("suffix") not in ("", "_rerun"):
            continue                       # check runs (--tag) are not results
        run = "rerun" if side.get("suffix") == "_rerun" else "main"
        for r in C.read_jsonl(f):
            rows.append({"model": side["model_id"], "kv": side["kv_type_k"], "script": side["script_name"],
                         "cond": side["cond"], "run": run, "qkey": r["qkey"], "correct": bool(r["correct"]),
                         "pred": r["pred"], "invalid": bool(r["invalid"]),
                         "margin": (np.inf if r.get("margin") is None and r.get("pred") else r.get("margin")),
                         "gap": r.get("gold_to_question_tokens"), "passage_replaced": bool(r.get("passage_replaced"))})
    df = pd.DataFrame(rows)
    df["passage_key"] = df.qkey.str.rsplit("#", n=1).str[0]
    return df


def task_summary(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (m, kv, s, c, run), g in df.groupby(["model", "kv", "script", "cond", "run"]):
        g = g.set_index("qkey")
        n, k = len(g), int(g.correct.sum())
        lo, hi = wilson(k, n)
        ex = g[~g.passage_replaced]
        row = {"model": m, "kv": kv, "script": s, "cond": c, "run": run, "n": n, "correct": k, "accuracy": k / n,
               "ci_low": lo, "ci_high": hi, "invalid_rate": g.invalid.mean(),
               "accuracy_excl_replaced": ex.correct.mean(), "n_excl_replaced": len(ex)}
        base = df[(df.model == m) & (df.kv == "f16") & (df.script == s) & (df.cond == c) & (df.run == "main")]
        if not (kv == "f16" and run == "main") and not base.empty:
            b = base.set_index("qkey").loc[g.index]
            r2w = int((b.correct & ~g.correct).sum())
            w2r = int((~b.correct & g.correct).sum())
            row.update({"delta_accuracy": g.correct.mean() - b.correct.mean(), "flip_rate": (r2w + w2r) / n,
                        "flips_right_to_wrong": r2w, "flips_wrong_to_right": w2r,
                        "answer_change_rate": float((g.pred != b.pred).mean()),
                        "mcnemar_p": binomtest(r2w, r2w + w2r, 0.5).pvalue if r2w + w2r > 0 else 1.0})
        out.append(row)
    return pd.DataFrame(out)


def boot_weights(cfg: dict, df: pd.DataFrame) -> tuple[np.ndarray, dict]:
    """Passage resample counts (reps x passages), identical for every analysis."""
    reps = int(cfg["analysis"]["bootstrap_reps"])
    rng = np.random.default_rng(cfg["seed"])
    passages = sorted(df.passage_key.unique())
    W = rng.multinomial(len(passages), np.full(len(passages), 1 / len(passages)), size=reps)   # reps x P
    return W, {p: i for i, p in enumerate(passages)}


def p_two_sided(boot: np.ndarray) -> float:
    boot = boot[np.isfinite(boot)]
    return min(1.0, max(2 * min((boot <= 0).mean(), (boot >= 0).mean()), 1 / len(boot)))   # all-zero boot: 1


def did_table(cfg: dict, df: pd.DataFrame) -> pd.DataFrame:
    ref = cfg["reference_script"]
    hindi = [s for s in cfg["scripts"] if s != ref]
    reps = int(cfg["analysis"]["bootstrap_reps"])
    W, pidx = boot_weights(cfg, df)
    passages = list(pidx)

    def key(m, kv, s, c, run):
        g = df[(df.model == m) & (df.kv == kv) & (df.script == s) & (df.cond == c) & (df.run == run)]
        return g.set_index("qkey").sort_index()

    rows = []
    for m in sorted(df.model.unique()):
        for c in sorted(df.cond.unique()):
            base = {s: key(m, "f16", s, c, "main") for s in cfg["scripts"]}
            if any(b.empty for b in base.values()):
                continue
            for comp, kv, run in [("q8_0", "q8_0", "main"), ("q4_0", "q4_0", "main"), ("f16_rerun", "f16", "rerun")]:
                cur = {s: key(m, kv, s, c, run) for s in cfg["scripts"]}
                if any(x.empty for x in cur.values()):
                    continue
                qk = base[ref].index
                for s in cfg["scripts"]:
                    C.check(cur[s].index.equals(qk) and base[s].index.equals(qk), f"{m} {comp} {s} {c}: question sets differ")
                P = np.array([pidx[q.rsplit("#", 1)[0]] for q in qk])
                N = np.bincount(P, minlength=len(passages)).astype(float)
                per = {}
                for s in cfg["scripts"]:
                    b, x = base[s], cur[s]
                    per[s] = {"flip_rate": (b.correct != x.correct).to_numpy(float),
                              "accuracy": x.correct.to_numpy(float) - b.correct.to_numpy(float),
                              "answer_change": (b.pred != x.pred).to_numpy(float)}
                for h in hindi:
                    for metric in ["flip_rate", "accuracy", "answer_change"]:
                        d = per[h][metric] - per[ref][metric]
                        S = np.bincount(P, weights=d, minlength=len(passages))
                        boot = (W @ S) / (W @ N)
                        est = d.mean()
                        lo, hi = np.quantile(boot, [0.025, 0.975])
                        p_boot = p_two_sided(boot)
                        p_paired = None
                        if metric == "flip_rate":
                            fh, fe = per[h][metric].astype(bool), per[ref][metric].astype(bool)
                            bb, cc = int((fh & ~fe).sum()), int((~fh & fe).sum())
                            p_paired = binomtest(bb, bb + cc, 0.5).pvalue if bb + cc else 1.0
                        rows.append({"model": m, "comparison": comp, "cond": c, "hindi_script": h, "metric": metric,
                                     "delta_hindi": per[h][metric].mean(), "delta_english": per[ref][metric].mean(),
                                     "did": est, "ci_low": lo, "ci_high": hi, "p_boot": p_boot, "p_paired": p_paired,
                                     "n_questions": len(qk), "n_passages": int((N > 0).sum()),
                                     "primary": comp == "q4_0" and c == "long" and metric == "flip_rate"})
    out = pd.DataFrame(rows)
    if not out.empty:
        prim = out.primary
        out["p_holm"] = np.nan
        if prim.any():
            out.loc[prim, "p_holm"] = holm(out.loc[prim, "p_boot"].tolist())
        out["n_primary_tests"] = int(prim.sum())
    return out


def kl_summary(cfg: dict) -> pd.DataFrame:
    f = C.tables_dir(cfg) / "kl.csv"
    if not f.exists() or f.stat().st_size < 5:
        return pd.DataFrame()
    kl = pd.read_csv(f)
    null = kl[kl.kv == "f16_null"].set_index(["model", "script", "cond"])
    q = kl[kl.kv != "f16_null"].copy()
    q["null_mean_kld"] = [null.mean_kld.get((r.model, r.script, r.cond)) for r in q.itertuples()]
    q["null_kl_per_eew"] = [null.kl_per_eew.get((r.model, r.script, r.cond)) for r in q.itertuples()]
    return q[["model", "script", "cond", "ctx", "chunks", "kv", "mean_kld", "mean_kld_err", "null_mean_kld",
              "kl_per_eew", "kl_per_eew_err", "null_kl_per_eew", "same_top_p_pct", "rms_dp_pct", "ppl_ratio", "t_ew"]]


def acc_by_distance(df: pd.DataFrame) -> pd.DataFrame:
    long = df[(df.cond == "long") & (df.run == "main")].copy()
    if long.empty:
        return pd.DataFrame()
    out = []
    for (m, s), g in long.groupby(["model", "script"]):
        base = g[g.kv == "f16"].set_index("qkey")
        edges = np.quantile(base.gap.astype(float), [0, .25, .5, .75, 1])
        for kv, gk in g.groupby("kv"):
            gk = gk.set_index("qkey")
            b = base.loc[gk.index]
            bins = pd.cut(gk.gap.astype(float), edges, include_lowest=True, labels=["Q1", "Q2", "Q3", "Q4"])
            for lab, idx in gk.groupby(bins, observed=True).groups.items():
                out.append({"model": m, "script": s, "kv": kv, "gap_quartile": lab,
                            "gap_min": float(gk.loc[idx].gap.min()), "gap_max": float(gk.loc[idx].gap.max()),
                            "n": len(idx), "accuracy": gk.loc[idx].correct.mean(),
                            "flip_rate_vs_f16": (gk.loc[idx].correct != b.loc[idx].correct).mean()})
    return pd.DataFrame(out)


BANDS = ["B1 (least sure)", "B2", "B3", "B4 (most sure)"]


def confidence_tables(cfg: dict, df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Exploratory: flips within bands of f16 confidence (see the module docstring)."""
    ref = cfg["reference_script"]
    hindi = [s for s in cfg["scripts"] if s != ref]
    W, pidx = boot_weights(cfg, df)
    P_all = len(pidx)
    band_rows, did_rows = [], []
    for m in sorted(df.model.unique()):
        for c in sorted(df.cond.unique()):
            base = {s: df[(df.model == m) & (df.kv == "f16") & (df.script == s) & (df.cond == c) & (df.run == "main")]
                    .set_index("qkey").sort_index() for s in cfg["scripts"]}
            if any(b.empty for b in base.values()):
                continue
            pooled = pd.concat([b.margin.astype(float) for b in base.values()]).dropna()
            edges = np.quantile(pooled[np.isfinite(pooled)], [.25, .5, .75])
            band = {s: pd.Series(np.searchsorted(edges, base[s].margin.astype(float), side="right"),
                                 index=base[s].index).where(base[s].margin.notna()) for s in cfg["scripts"]}
            for comp, kv in [("q8_0", "q8_0"), ("q4_0", "q4_0")]:
                cur = {s: df[(df.model == m) & (df.kv == kv) & (df.script == s) & (df.cond == c) & (df.run == "main")]
                       .set_index("qkey").sort_index() for s in cfg["scripts"]}
                if any(x.empty for x in cur.values()):
                    continue
                per = {}
                for s in cfg["scripts"]:
                    b, x = base[s], cur[s].loc[base[s].index]
                    keep = band[s].notna().to_numpy()
                    per[s] = {"band": band[s].to_numpy()[keep].astype(int),
                              "P": np.array([pidx[q.rsplit("#", 1)[0]] for q in b.index[keep]]),
                              "flip_rate": (b.correct != x.correct).to_numpy(float)[keep],
                              "answer_change": (b.pred != x.pred).to_numpy(float)[keep],
                              "f16_correct": b.correct.to_numpy(float)[keep],
                              "margin": b.margin.astype(float).to_numpy()[keep]}
                    for k in range(4):
                        sel = per[s]["band"] == k
                        mg = per[s]["margin"][sel]
                        band_rows.append({"model": m, "comparison": comp, "cond": c, "script": s, "band": BANDS[k],
                                          "n": int(sel.sum()),
                                          "margin_min": float(mg.min()) if sel.any() else np.nan,
                                          "margin_max": float(mg.max()) if sel.any() else np.nan,
                                          "f16_accuracy": per[s]["f16_correct"][sel].mean() if sel.any() else np.nan,
                                          "flip_rate": per[s]["flip_rate"][sel].mean() if sel.any() else np.nan,
                                          "answer_change_rate": per[s]["answer_change"][sel].mean() if sel.any() else np.nan})
                for h in hindi:
                    for metric in ["flip_rate", "answer_change"]:
                        # per (script, band): passage sums of events and counts, then resampled
                        n_sb, e_sb, bn_sb, be_sb = {}, {}, {}, {}
                        for s in (h, ref):
                            for k in range(4):
                                sel = per[s]["band"] == k
                                cn = np.bincount(per[s]["P"][sel], minlength=P_all).astype(float)
                                ce = np.bincount(per[s]["P"][sel], weights=per[s][metric][sel], minlength=P_all)
                                n_sb[s, k], e_sb[s, k] = cn.sum(), ce.sum()
                                bn_sb[s, k], be_sb[s, k] = W @ cn, W @ ce

                        def adjusted(n, e):
                            tot = sum(n[s, k] for s in (h, ref) for k in range(4))
                            out = 0.0
                            for k in range(4):
                                w = (n[h, k] + n[ref, k]) / tot
                                with np.errstate(invalid="ignore", divide="ignore"):
                                    out = out + w * (e[h, k] / n[h, k] - e[ref, k] / n[ref, k])
                            return out

                        def raw(n, e):
                            return (sum(e[h, k] for k in range(4)) / sum(n[h, k] for k in range(4))
                                    - sum(e[ref, k] for k in range(4)) / sum(n[ref, k] for k in range(4)))

                        est, boot = adjusted(n_sb, e_sb), adjusted(bn_sb, be_sb)
                        ok = np.isfinite(boot)
                        lo, hi = np.quantile(boot[ok], [0.025, 0.975])
                        did_rows.append({"model": m, "comparison": comp, "cond": c, "hindi_script": h, "metric": metric,
                                         "raw_did": raw(n_sb, e_sb), "adjusted_did": est, "ci_low": lo, "ci_high": hi,
                                         "p_boot": p_two_sided(boot), "reps_used": int(ok.sum()),
                                         "n_hindi": int(sum(n_sb[h, k] for k in range(4))),
                                         "n_english": int(sum(n_sb[ref, k] for k in range(4))),
                                         "band_edges": " ".join(f"{e:.4g}" for e in edges),
                                         "hindi_share_low_bands": (n_sb[h, 0] + n_sb[h, 1]) / sum(n_sb[h, k] for k in range(4)),
                                         "english_share_low_bands": (n_sb[ref, 0] + n_sb[ref, 1]) / sum(n_sb[ref, k] for k in range(4)),
                                         "exploratory": True})
    return pd.DataFrame(band_rows), pd.DataFrame(did_rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    cfg = C.load_config()
    log = C.get_logger("07_analysis", cfg)
    td = C.tables_dir(cfg)
    df = load_runs(cfg)
    C.check(not df.empty, "no Belebele results yet")
    cb, cd = confidence_tables(cfg, df)
    outs = {"task_summary.csv": task_summary(df), "did.csv": did_table(cfg, df),
            "kl_summary.csv": kl_summary(cfg), "acc_by_distance.csv": acc_by_distance(df),
            "conf_bands.csv": cb, "conf_did.csv": cd}
    present = sorted({(m, kv, run) for m, kv, run in df[["model", "kv", "run"]].itertuples(index=False)})
    for name, t in outs.items():
        t.to_csv(td / name, index=False)
        C.write_sidecar(td / name, C.run_meta(cfg, runs_present=[list(x) for x in present],
                                              bootstrap_reps=cfg["analysis"]["bootstrap_reps"]))
        log.info("wrote %s (%d rows)", name, len(t))
    d = outs["did.csv"]
    if not d.empty:
        with pd.option_context("display.width", 250, "display.max_columns", 20):
            log.info("primary tests:\n%s", d[d.primary][["model", "hindi_script", "delta_hindi", "delta_english", "did",
                                                         "ci_low", "ci_high", "p_boot", "p_holm", "p_paired"]]
                     .round(4).to_string(index=False))
    log.info("results present (model, kv, run): %s", present)


if __name__ == "__main__":
    main()
