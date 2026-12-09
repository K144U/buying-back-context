"""Exp 3 (and the Exp 0 pilot): Belebele with each KV cache type (PLAN.md section 5).

One llama-server per (model, cache type) at the model's long-condition context
(results/tables/ctx_plan.csv), so short and long runs and all cache types use
the same context size. Runs go in a fixed order: scripts in config order, then
short, then long.

Scoring (PLAN.md Exp 3): the frozen chat wrapper (data/prompts/) around the
user message, then 'Answer: ('; /completion with n_predict 1, n_probs 50,
temperature 0, cache_prompt true, fixed seed; letters A to D from the
top_logprobs, variants combined by log-sum-exp; no letter = invalid (counts as
wrong).

Cache state: the first request of every run, and the first question of every
long group, is sent with cache_prompt false, so the server processes it from
scratch whatever the slot held before. Every other request reuses the cached
prefix. So a run's request pattern does not depend on what ran before it, and
the f16 null rerun (--rerun, fresh server) repeats the main run's pattern.

Long condition: 12 groups of 40 or 41 articles (data/long_groups.json), each
group's questions in order of article number then question_number.

Output per run: results/raw/belebele/{model}_{kv}_{script}_{cond}{suffix}.jsonl
with suffix '' (main), '_rerun' (f16 null rerun) or '_pilot{N}'. A run whose
file exists with every record is skipped unless --force; a partial run is
redone from the start. Also rebuilds results/tables/ttft.csv (full prefills
of the long groups) from every main long run present.

Examples:
    python scripts/06_belebele.py --model llama32_3b --kv f16 --scripts eng_Latn hin_Deva --conds short --pilot 100
    python scripts/06_belebele.py --model llama32_3b --kv q4_0
    python scripts/06_belebele.py --model llama32_3b --kv f16 --rerun
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import common as C


def pilot_keys(cfg: dict, keys: list[str], n: int) -> set[str]:
    """Fixed random sample of n question keys (same in every script and model)."""
    rng = np.random.default_rng(cfg["seed"])
    return set(np.array(sorted(keys), dtype=object)[rng.choice(len(keys), size=n, replace=False)])


def run_one(cfg: dict, srv: C.LlamaServer, wrap: dict, recs: list[dict], groups: list[dict], cond: str,
            only: set[str] | None, gap_tokens: dict, log) -> list[dict]:
    by_q = {r["qkey"]: r for r in recs}
    by_p = {r["passage_key"]: r["passage"] for r in recs}
    out = []

    n_predict = int(cfg["server"].get("n_predict", 1))

    def ask(prompt: str, fresh: bool) -> dict:
        return srv.completion(prompt, n_predict=n_predict, cache_prompt=not fresh)

    def record(r: dict, resp: dict, group, article, fresh: bool) -> dict:
        sc = C.letter_scores(resp)
        t = resp.get("timings", {})
        return {"qkey": r["qkey"], "cond": cond, "group": group, "article": article,
                "gold_to_question_tokens": gap_tokens.get(r["qkey"]),
                "gold": r["gold_letter"], "pred": sc["pred"], "correct": sc["pred"] == r["gold_letter"],
                "letter_logprobs": sc["letter_logprobs"], "margin": sc["margin"], "invalid": sc["invalid"],
                "no_probs": sc["no_probs"],
                "top_token": (C.top_logprobs(resp)[0]["token"] if not sc["no_probs"] else None),
                "content": resp.get("content"),
                "prompt_n": t.get("prompt_n"), "prompt_ms": t.get("prompt_ms"), "fresh_prefill": fresh,
                "passage_replaced": r.get("passage_replaced", False)}

    if cond == "short":
        qs = [r for r in recs if only is None or r["qkey"] in only]
        for i, r in enumerate(qs):
            resp = ask(C.full_prompt(wrap, C.short_user_message(r)), fresh=(i == 0))
            out.append(record(r, resp, None, None, i == 0))
    else:
        for g in groups:
            qks = [qk for qk in g["question_keys"] if only is None or qk in only]
            if not qks:
                continue
            prefix, _ = C.long_prefix([by_p[pk] for pk in g["passage_keys"]])
            for i, qk in enumerate(qks):
                r = by_q[qk]
                resp = ask(C.full_prompt(wrap, C.long_user_message(prefix, r, r["long_article"])), fresh=(i == 0))
                out.append(record(r, resp, g["group"], r["long_article"], i == 0))
            log.info("  group %d done (%d questions, first prefill %s tokens in %.0f ms)", g["group"], len(qks),
                     out[-len(qks)]["prompt_n"], out[-len(qks)]["prompt_ms"] or -1)
    return out


def build_ttft(cfg: dict, log) -> None:
    """Full prefills (first question of each long group) from every main long run present."""
    bd = C.raw_dir(cfg) / "belebele"
    data_dir = C.rpath(cfg["paths"]["data_dir"])
    groups = json.loads((data_dir / "long_groups.json").read_text(encoding="utf-8"))["groups"]
    eew = {g["group"]: g["eew_articles"] for g in groups}
    rows = []
    for f in sorted(bd.glob("*_long.jsonl")):
        model, kv, script = None, None, None
        for m in C.all_models(cfg, include_cost_only=True):
            if f.name.startswith(m["id"] + "_"):
                model = m["id"]
                rest = f.name[len(model) + 1:-len("_long.jsonl")]
                kv = next((k for k in cfg["kv_types"] if rest.startswith(k + "_")), None)   # kv names hold "_"
                script = rest[len(kv) + 1:] if kv else None
        if model is None or kv is None or script not in cfg["scripts"]:
            continue
        for r in C.read_jsonl(f):
            if r["fresh_prefill"]:
                rows.append({"model": model, "kv": kv, "script": script, "group": r["group"],
                             "prompt_n": r["prompt_n"], "prompt_ms": r["prompt_ms"], "eew_articles": eew[r["group"]],
                             "s_per_1000_eew": r["prompt_ms"] / 1000 / eew[r["group"]] * 1000,
                             "tokens_per_s": r["prompt_n"] / (r["prompt_ms"] / 1000)})
    if rows:
        t = C.tables_dir(cfg) / "ttft.csv"
        pd.DataFrame(rows).to_csv(t, index=False)
        C.write_sidecar(t, C.run_meta(cfg, note="first question of each long group, cache_prompt false"))
        log.info("wrote %s (%d rows)", t.relative_to(C.ROOT), len(rows))


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return c - h, c + h


def build_pilot_table(cfg: dict, log) -> None:
    """Exp 0 pilot summary and selection rule 5, from every *_pilotN.jsonl present."""
    bd = C.raw_dir(cfg) / "belebele"
    rows = []
    for f in sorted(bd.glob("*_pilot*.jsonl")):
        side = json.loads(f.with_name(f.name + ".meta.json").read_text(encoding="utf-8"))
        recs = C.read_jsonl(f)
        k = sum(r["correct"] for r in recs)
        lo, hi = wilson(k, len(recs))
        rows.append({"model": side["model_id"], "kv": side["kv_type_k"], "script": side["script_name"],
                     "cond": side["cond"], "n": len(recs), "correct": k, "accuracy": k / len(recs),
                     "ci_low": lo, "ci_high": hi, "invalid_rate": side["invalid_rate"],
                     "s_per_question": side["s_per_question"]})
    if not rows:
        return
    df = pd.DataFrame(rows)
    thr = cfg["pilot"]["min_hin_deva_accuracy"]
    sel = df[(df.script == "hin_Deva") & (df.cond == "short") & (df.kv == "f16")]
    df["rule5_pass"] = df.model.map(dict(zip(sel.model, sel.accuracy >= thr)))
    t = C.tables_dir(cfg) / "pilot.csv"
    df.to_csv(t, index=False)
    C.write_sidecar(t, C.run_meta(cfg, rule5=f"hin_Deva short f16 accuracy >= {thr}"))
    log.info("wrote %s; rule 5 (hin_Deva short >= %.2f): %s", t.relative_to(C.ROOT), thr,
             dict(zip(sel.model, (sel.accuracy >= thr))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--kv", required=True, choices=["f16", "q8_0", "q4_0"])
    ap.add_argument("--scripts", nargs="*", help="default: all scripts in config order")
    ap.add_argument("--conds", nargs="*", choices=["short", "long"], help="default: short long")
    ap.add_argument("--pilot", type=int, default=0, help="only N sampled questions (suffix _pilotN)")
    ap.add_argument("--rerun", action="store_true", help="f16 null rerun in a fresh server (suffix _rerun)")
    ap.add_argument("--ctx", type=int, help="override the server context (default: ctx_plan.csv long ctx)")
    ap.add_argument("--tag", help="extra file suffix for check runs (ignored by 07_analysis.py)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    cfg = C.load_config()
    log = C.get_logger("06_belebele", cfg)
    C.check(not a.rerun or a.kv == "f16", "--rerun is the f16 null rerun: use --kv f16")
    m = C.get_model(cfg, a.model)
    wrap = C.load_chat_wrap(cfg, m["id"])
    data_dir = C.rpath(cfg["paths"]["data_dir"])
    scripts = a.scripts or cfg["scripts"]
    conds = a.conds or ["short", "long"]
    recs = {s: C.read_jsonl(data_dir / "belebele" / f"{s}.jsonl") for s in scripts}
    groups = json.loads((data_dir / "long_groups.json").read_text(encoding="utf-8"))["groups"]
    plen = pd.read_csv(C.tables_dir(cfg) / "prompt_lengths.csv")
    plen = plen[plen.model == m["id"]]
    ctx_plan = pd.read_csv(C.tables_dir(cfg) / "ctx_plan.csv")
    ctx = a.ctx or int(ctx_plan[(ctx_plan.model == m["id"]) & (ctx_plan.cond == "long")].ctx.iloc[0])
    only = pilot_keys(cfg, [r["qkey"] for r in recs[scripts[0]]], a.pilot) if a.pilot else None
    n_expected = a.pilot or cfg["belebele"]["expected_questions"]
    suffix = "_rerun" if a.rerun else (f"_pilot{a.pilot}" if a.pilot else "")
    if a.tag:
        suffix += f"_{a.tag}"
    max_invalid = cfg.get("belebele_run", {}).get("max_invalid_rate", 0.05)

    bd = C.raw_dir(cfg) / "belebele"
    bd.mkdir(parents=True, exist_ok=True)
    todo = []
    for s in scripts:
        for cond in conds:
            out = bd / f"{m['id']}_{a.kv}_{s}_{cond}{suffix}.jsonl"
            if out.exists() and not a.force and len(C.read_jsonl(out)) == n_expected:
                log.info("complete, skipping (use --force): %s", out.name)
                continue
            longest = int(plen[(plen.script == s) & (plen.cond == cond)].prompt_tokens.max())
            C.check(longest + 1 <= ctx, f"{s} {cond}: longest prompt {longest} tokens does not fit ctx {ctx}")
            todo.append((s, cond, out))
    if not todo:
        build_ttft(cfg, log)
        build_pilot_table(cfg, log)
        return

    with C.LlamaServer(cfg, m, kv=a.kv, ctx=ctx, tag=f"belebele{suffix}") as srv:
        kvi = srv.kv_info()
        C.check(kvi.get("k_type") == a.kv and kvi.get("v_type") == a.kv, f"server log shows K/V {kvi}")
        C.check(kvi.get("flash_attn") == "enabled", f"flash attention not enabled: {kvi}")
        for s, cond, out in todo:
            gap = {}
            if cond == "long":
                sub = plen[(plen.script == s) & (plen.cond == "long")]
                gap = {k: (None if pd.isna(v) else int(v)) for k, v in zip(sub.qkey, sub.gold_to_question_tokens)}
            t0 = time.time()
            log.info("%s %s %s %s%s: %d questions", m["id"], a.kv, s, cond, suffix, n_expected)
            rows = run_one(cfg, srv, wrap, recs[s], groups, cond, only, gap, log)
            C.check(len(rows) == n_expected, f"{out.name}: {len(rows)} records, expected {n_expected}")
            tmp = out.with_name(out.name + ".partial")
            C.write_jsonl(tmp, rows)
            tmp.replace(out)
            acc = sum(r["correct"] for r in rows) / len(rows)
            inv = sum(r["invalid"] for r in rows) / len(rows)
            el = time.time() - t0
            C.write_sidecar(out, C.run_meta(cfg, **srv.meta(), script_name=s, cond=cond, suffix=suffix,
                                            n_records=len(rows), accuracy=acc, invalid_rate=inv,
                                            elapsed_s=round(el, 1), s_per_question=round(el / len(rows), 3),
                                            n_probs=cfg["server"]["n_probs"], temperature=cfg["server"]["temperature"],
                                            n_predict=int(cfg["server"].get("n_predict", 1)),
                                            no_probs_count=sum(r["no_probs"] for r in rows),
                                            prefill=wrap["prefill"], pilot_n=a.pilot or None))
            log.info("%s: accuracy %.3f, invalid %.3f, %.0f s (%.2f s/question)", out.name, acc, inv, el, el / len(rows))
            C.check(inv <= max_invalid, f"{out.name}: invalid rate {inv:.3f} above {max_invalid}: inspect before going on")
    build_ttft(cfg, log)
    build_pilot_table(cfg, log)


if __name__ == "__main__":
    main()
