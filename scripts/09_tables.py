"""Tables I to III for the paper (PLAN.md section 10), as LaTeX fragments.

Every number comes from results/tables/ (written by 02 to 07); nothing is
typed in. Output: paper/tables/table{1,2,3}.tex (+ .meta.json sidecars with the
input files and their SHA256). Each fragment is a full table environment;
include it with \\input{tables/table1}. Needs booktabs.

Table I (models): parameters, vocabulary, layers, KV heads, head size, KV
    bytes per token at f16 (KiB), weight file size, t_ew (passage tokens per
    English word) per script, premium (passage tokens over English tokens).
Table II (task): Belebele accuracy at f16 (short, long), then change in
    accuracy and flip rate under q8_0 and q4_0, per model and script. The f16
    null-rerun flip rate is checked and stated in the caption.
Table III (speed): llama-bench tokens per second on the GPU, prefill (pp512)
    and decode (tg128) at depth 0 and 16,384, per model and cache type, and the
    measured time to first token for one 40-article long prompt (median over the
    12 long groups, Hindi in Devanagari). Tokens per second divided by t_ew
    (Table I) give English-equivalent words per second.
"""
from __future__ import annotations

import argparse

import pandas as pd

import common as C

MODEL_LABEL = {"llama32_3b": "Llama-3.2-3B", "qwen25_3b": "Qwen2.5-3B", "phi4_mini": "Phi-4-mini",
               "llama31_8b": "Llama-3.1-8B"}
SCRIPT_LABEL = {"eng_Latn": "English", "hin_Deva": "Hindi (Deva.)", "hin_Latn": "Hindi (rom.)"}


def num(x: float, nd: int = 1, signed: bool = False) -> str:
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    if float(s) == 0:
        s = f"{0:.{nd}f}"              # no sign on a rounded zero
        signed = False
    return s.replace("-", "$-$").replace("+", "$+$") if signed else s.replace("-", "$-$")


def thousands(x: float) -> str:
    return f"{x:,.0f}".replace(",", "{,}")


def table1(cfg, td) -> str:
    mo = pd.read_csv(td / "models.csv")
    tok = pd.read_csv(td / "tokens.csv")
    tok = tok[tok.unit == "passage"]
    scripts = cfg["scripts"]
    hindi = [s for s in scripts if s != cfg["reference_script"]]
    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Models (all Q4\_K\_M weights). KV: bytes of K and V cache per token at f16. "
             r"$t_{ew}$: passage tokens per English word. Premium: passage tokens over English tokens.}",
             r"\label{tab:models}", r"\small",
             r"\begin{tabular}{l r r r r r r r " + "r " * len(scripts) + "r " * len(hindi) + "}",
             r"\toprule",
             r"& & & & & & & & \multicolumn{%d}{c}{$t_{ew}$} & \multicolumn{%d}{c}{Premium} \\" % (len(scripts), len(hindi)),
             r"\cmidrule(lr){9-%d} \cmidrule(lr){%d-%d}" % (8 + len(scripts), 9 + len(scripts), 8 + len(scripts) + len(hindi)),
             "Model & Params (B) & Vocab & Layers & KV heads & Head size & KV (KiB/tok) & File (GiB) & "
             + " & ".join(SCRIPT_LABEL[s] for s in scripts) + " & "
             + " & ".join(SCRIPT_LABEL[s] for s in hindi) + r" \\", r"\midrule"]
    for _, r in mo.iterrows():
        t = tok[tok.model == r.model].set_index("script")
        C.check(set(scripts) <= set(t.index), f"tokens.csv lacks scripts for {r.model}")
        cells = [MODEL_LABEL[r.model] + (r"$^\dagger$" if r.cost_only else ""), num(r.params_b, 2),
                 thousands(r.vocab_size), str(int(r.n_layer)), str(int(r.n_head_kv)), str(int(r.head_dim_k)),
                 num(r.kv_bytes_per_token_f16 / 1024, 0), num(r.gguf_gib, 2)]
        cells += [num(t.t_ew[s], 2) for s in scripts]
        cells += [num(t.premium[s], 2) for s in hindi]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\multicolumn{%d}{l}{\footnotesize $^\dagger$Used for the memory cost only.}"
              % (8 + len(scripts) + len(hindi)), r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def table2(cfg, td) -> str:
    ts = pd.read_csv(td / "task_summary.csv")
    models = cfg["final_models"]
    scripts = cfg["scripts"]
    rr = ts[ts.run == "rerun"]
    C.check(len(rr) > 0, "no f16 null reruns in task_summary.csv")
    null_max = float(rr.flip_rate.max())
    null_txt = ("the f16 rerun changed no answer (flip rate 0 in every cell)" if null_max == 0
                else f"the f16 rerun flip rate is at most {100 * null_max:.1f}\\%")

    def get(m, kv, s, c, col):
        x = ts[(ts.model == m) & (ts.kv == kv) & (ts.script == s) & (ts.cond == c) & (ts.run == "main")]
        C.check(len(x) == 1, f"task_summary: {m} {kv} {s} {c} has {len(x)} rows")
        return float(x[col].iloc[0])

    lines = [r"\begin{table*}[t]", r"\centering",
             r"\caption{Belebele accuracy at f16 and the effect of the quantized cache (900 questions per cell, "
             r"percent). $\Delta$: change in accuracy, in points. Flips: questions whose correctness changed. "
             r"S: one passage. L: 40 to 41 passages. As a null check, " + null_txt + r".}",
             r"\label{tab:task}", r"\small",
             r"\begin{tabular}{l l r r r r r r r r r r}", r"\toprule",
             r"& & \multicolumn{2}{c}{f16 accuracy} & \multicolumn{4}{c}{q8\_0} & \multicolumn{4}{c}{q4\_0} \\",
             r"\cmidrule(lr){3-4} \cmidrule(lr){5-8} \cmidrule(lr){9-12}",
             r"& & & & \multicolumn{2}{c}{$\Delta$} & \multicolumn{2}{c}{Flips} & \multicolumn{2}{c}{$\Delta$} "
             r"& \multicolumn{2}{c}{Flips} \\",
             r"\cmidrule(lr){5-6} \cmidrule(lr){7-8} \cmidrule(lr){9-10} \cmidrule(lr){11-12}",
             r"Model & Script & S & L & S & L & S & L & S & L & S & L \\", r"\midrule"]
    for i, m in enumerate(models):
        if i:
            lines.append(r"\addlinespace")
        for j, s in enumerate(scripts):
            cells = [MODEL_LABEL[m] if j == 0 else "", SCRIPT_LABEL[s]]
            cells += [num(100 * get(m, "f16", s, c, "accuracy")) for c in ("short", "long")]
            for kv in ("q8_0", "q4_0"):
                cells += [num(100 * get(m, kv, s, c, "delta_accuracy"), signed=True) for c in ("short", "long")]
                cells += [num(100 * get(m, kv, s, c, "flip_rate")) for c in ("short", "long")]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    return "\n".join(lines) + "\n"


def table3(cfg, td) -> str:
    b = pd.read_csv(td / "bench_gpu.csv")
    b = b[(b.test != "failed") & (b.script == cfg["reference_script"])]     # tokens/s is the same for every script
    tt = pd.read_csv(td / "ttft.csv")
    lo, hi = 0, max(cfg["bench"]["depths"])
    pp, tg = f"pp{cfg['bench']['n_prompt']}", f"tg{cfg['bench']['n_gen']}"
    models = list(cfg["final_models"]) + [m["id"] for m in C.all_models(cfg, include_cost_only=True)
                                          if m["id"] not in cfg["final_models"]]
    ttft_script = "hin_Deva"

    def ts(m, kv, test, d):
        x = b[(b.model == m) & (b.kv == kv) & (b.test == test) & (b.depth == d)]
        C.check(len(x) == 1, f"bench_gpu: {m} {kv} {test} d{d} has {len(x)} rows")
        return float(x.tokens_per_s.iloc[0])

    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Speed on the RTX 3060 Ti (llama-bench, tokens per second, mean of 3). "
             r"Prefill: %d-token prompt; decode: %d tokens; after %s or %s tokens already in the cache. "
             r"TTFT: measured seconds to the first token for one 40-article prompt in Devanagari Hindi "
             r"(median of 12 prompts). Divide tokens per second by $t_{ew}$ (Table~\ref{tab:models}) "
             r"for English-equivalent words per second.}"
             % (cfg["bench"]["n_prompt"], cfg["bench"]["n_gen"], thousands(lo), thousands(hi)),
             r"\label{tab:speed}", r"\small", r"\setlength{\tabcolsep}{4pt}",
             r"\begin{tabular}{l l r r r r r}", r"\toprule",
             r"& & \multicolumn{2}{c}{Prefill} & \multicolumn{2}{c}{Decode} & \\",
             r"\cmidrule(lr){3-4} \cmidrule(lr){5-6}",
             r"Model & KV & %s & %s & %s & %s & TTFT (s) \\" % (thousands(lo), thousands(hi), thousands(lo), thousands(hi)),
             r"\midrule"]
    for i, m in enumerate(models):
        if i:
            lines.append(r"\addlinespace")
        for j, kv in enumerate(cfg["kv_types"]):
            x = tt[(tt.model == m) & (tt.kv == kv) & (tt.script == ttft_script)]
            ttft = num(x.prompt_ms.median() / 1000, 2) if len(x) else "n/a"
            cells = [MODEL_LABEL[m] if j == 0 else "", kv.replace("_", r"\_"),
                     thousands(ts(m, kv, pp, lo)), thousands(ts(m, kv, pp, hi)),
                     num(ts(m, kv, tg, lo), 0), num(ts(m, kv, tg, hi), 0), ttft]
            lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.parse_args()
    cfg = C.load_config()
    log = C.get_logger("09_tables", cfg)
    td = C.tables_dir(cfg)
    outd = C.ROOT / "paper" / "tables"
    outd.mkdir(parents=True, exist_ok=True)
    inputs = {"table1.tex": ["models.csv", "tokens.csv"],
              "table2.tex": ["task_summary.csv"],
              "table3.tex": ["bench_gpu.csv", "ttft.csv"]}
    for name, fn in [("table1.tex", table1), ("table2.tex", table2), ("table3.tex", table3)]:
        f = outd / name
        f.write_text(fn(cfg, td), encoding="utf-8", newline="\n")
        C.write_sidecar(f, C.run_meta(cfg, inputs={i: C.sha256_file(td / i) for i in inputs[name]}))
        log.info("wrote %s", f.relative_to(C.ROOT))


if __name__ == "__main__":
    main()
