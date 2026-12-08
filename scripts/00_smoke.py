"""Exp 0 steps 2 and 3: smoke tests and determinism check (PLAN.md section 5).

Per model:
1. q4_0 smoke test: llama-server with -c 8192 -ctk q4_0 -ctv q4_0. Checks from
   the startup log: K and V are q4_0, flash attention enabled, n_swa 0, and
   the KV size matches n_layer x n_head_kv x (key_length + value_length) x
   18/32 bytes x 8192 within 2%. Sends one short Belebele prompt and saves
   the raw JSON response.
2. Determinism at f16 (core models only), at the model's long-condition
   context from ctx_plan.csv:
   - short hin_Deva prompt: fresh request, the same request again (prompt
     cache hit), and once more with cache_prompt false;
   - long eng_Latn prompt for question B of group 0: fresh (cache_prompt
     false) versus after question A of the same group (prefix reuse, as in
     Exp 3).
   Reports whether the predicted letter matches and the largest difference
   in letter log-probabilities. Small differences are expected (batch sizes
   differ); the f16 null reruns in Exp 2 and Exp 3 measure this properly.

Writes results/raw/exp0/{model}_smoke.json and results/tables/exp0_smoke.csv.
"""
from __future__ import annotations

import argparse
import json

import pandas as pd

import common as C

B_PER_VALUE = {"f16": 2.0, "q8_0": 34 / 32, "q4_0": 18 / 32}


def kv_formula_mib(md: dict, kv: str, n_ctx: int) -> float:
    arch = md["general.architecture"]
    n_layer = md[f"{arch}.block_count"]
    n_kv = md[f"{arch}.attention.head_count_kv"]
    head = md.get(f"{arch}.attention.key_length") or md[f"{arch}.embedding_length"] // md[f"{arch}.attention.head_count"]
    vhead = md.get(f"{arch}.attention.value_length") or head
    return n_layer * n_kv * (head + vhead) * B_PER_VALUE[kv] * n_ctx / 2**20


def compare(a: dict, b: dict) -> dict:
    sa, sb = C.letter_scores(a), C.letter_scores(b)
    diffs = [abs(sa["letter_logprobs"][L] - sb["letter_logprobs"][L]) for L in C.LETTERS
             if sa["letter_logprobs"][L] is not None and sb["letter_logprobs"][L] is not None]
    ta, tb = C.top_logprobs(a)[0], C.top_logprobs(b)[0]
    return {"same_pred": sa["pred"] == sb["pred"], "pred_a": sa["pred"], "pred_b": sb["pred"],
            "same_top_token": ta["token"] == tb["token"],
            "max_letter_logprob_diff": max(diffs) if diffs else None,
            "prompt_n_a": a.get("timings", {}).get("prompt_n"), "prompt_n_b": b.get("timings", {}).get("prompt_n")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", help="model ids (default: core models plus cost-only)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    cfg = C.load_config()
    log = C.get_logger("00_smoke", cfg)
    data_dir = C.rpath(cfg["paths"]["data_dir"])
    recs = {s: C.read_jsonl(data_dir / "belebele" / f"{s}.jsonl") for s in cfg["scripts"]}
    groups = json.loads((data_dir / "long_groups.json").read_text(encoding="utf-8"))["groups"]
    ctx_plan = pd.read_csv(C.tables_dir(cfg) / "ctx_plan.csv")
    outd = C.raw_dir(cfg) / "exp0"
    outd.mkdir(parents=True, exist_ok=True)

    models = [C.get_model(cfg, m) for m in a.models] if a.models else C.all_models(cfg, include_cost_only=True)
    rows = []
    for m in models:
        out = outd / f"{m['id']}_smoke.json"
        if C.should_skip(out, a.force, log):
            rows.append(json.loads(out.read_text(encoding="utf-8"))["summary"])
            continue
        wrap = C.load_chat_wrap(cfg, m["id"])
        md = C.gguf_metadata(C.model_path(m))
        res: dict = {"model_id": m["id"]}

        # 1. q4_0 smoke test
        with C.LlamaServer(cfg, m, kv="q4_0", ctx=8192, tag="smoke") as srv:
            kvi = srv.kv_info()
            prompt = C.full_prompt(wrap, C.short_user_message(recs["eng_Latn"][0]))
            raw = srv.completion(prompt, n_predict=1)
            res["q4_0"] = {"server": srv.meta(), "kv_log": kvi, "raw_response": raw,
                           "letters": C.letter_scores(raw)}
        want = kv_formula_mib(md, "q4_0", 8192)
        got = kvi.get("kv_mib")
        checks = {
            "k_q4_0": kvi.get("k_type") == "q4_0", "v_q4_0": kvi.get("v_type") == "q4_0",
            "flash_attn_on": kvi.get("flash_attn") == "enabled", "n_swa_0": kvi.get("n_swa") == 0,
            "kv_size_within_2pct": got is not None and abs(got - want) / want <= 0.02,
            "answer_letter_found": not res["q4_0"]["letters"]["invalid"],
        }
        res["q4_0"]["checks"] = checks
        res["q4_0"]["kv_formula_mib"] = want
        log.info("%s q4_0: KV %.1f MiB (formula %.1f), rotation %s, checks %s, top tokens %s",
                 m["id"], got or -1, want, kvi.get("kv_rotation"), checks,
                 [(t["token"], round(t["logprob"], 2)) for t in C.top_logprobs(raw)[:5]])

        # 2. determinism at f16 (core models)
        det = {}
        if not m.get("cost_only"):
            ctx = int(ctx_plan[(ctx_plan.model == m["id"]) & (ctx_plan.cond == "long")].ctx.iloc[0])
            g = groups[0]
            by_q = {r["qkey"]: r for r in recs["eng_Latn"]}
            by_p = {r["passage_key"]: r["passage"] for r in recs["eng_Latn"]}
            prefix, _ = C.long_prefix([by_p[pk] for pk in g["passage_keys"]])
            qa, qb = by_q[g["question_keys"][0]], by_q[g["question_keys"][-1]]
            pa = C.full_prompt(wrap, C.long_user_message(prefix, qa, qa["long_article"]))
            pb = C.full_prompt(wrap, C.long_user_message(prefix, qb, qb["long_article"]))
            ps = C.full_prompt(wrap, C.short_user_message(recs["hin_Deva"][0]))
            with C.LlamaServer(cfg, m, kv="f16", ctx=ctx, tag="determinism") as srv:
                r1 = srv.completion(ps, n_predict=1, cache_prompt=True)
                r2 = srv.completion(ps, n_predict=1, cache_prompt=True)
                r3 = srv.completion(ps, n_predict=1, cache_prompt=False)
                r4 = srv.completion(pb, n_predict=1, cache_prompt=False)
                r5 = srv.completion(pa, n_predict=1, cache_prompt=True)
                r6 = srv.completion(pb, n_predict=1, cache_prompt=True)
                det = {"ctx": ctx, "server": srv.meta(),
                       "short_fresh_vs_cachehit": compare(r1, r2),
                       "short_fresh_vs_nocache": compare(r1, r3),
                       "long_fresh_vs_prefix_reuse": compare(r4, r6),
                       "long_prompt_tokens": r4.get("timings", {}).get("prompt_n"),
                       "long_prefill_ms": r4.get("timings", {}).get("prompt_ms"),
                       "long_reuse_prompt_n": r6.get("timings", {}).get("prompt_n"),
                       "long_a_letters": C.letter_scores(r5)}
            for k in ["short_fresh_vs_cachehit", "short_fresh_vs_nocache", "long_fresh_vs_prefix_reuse"]:
                log.info("%s f16 %s: %s", m["id"], k, det[k])
        res["determinism"] = det

        summary = {"model": m["id"], **{f"q4_0_{k}": v for k, v in checks.items()},
                   "kv_mib_log": got, "kv_mib_formula": round(want, 2), "kv_rotation_q4_0": kvi.get("kv_rotation"),
                   "n_rot_k": kvi.get("n_rot_k"), "n_rot_v": kvi.get("n_rot_v")}
        for k in ["short_fresh_vs_cachehit", "short_fresh_vs_nocache", "long_fresh_vs_prefix_reuse"]:
            if k in det:
                summary[f"{k}_same_pred"] = det[k]["same_pred"]
                summary[f"{k}_max_diff"] = det[k]["max_letter_logprob_diff"]
        if det:
            summary["long_prompt_tokens"] = det["long_prompt_tokens"]
            summary["long_reuse_prompt_n"] = det["long_reuse_prompt_n"]
            summary["long_prefill_ms"] = det["long_prefill_ms"]
        res["summary"] = summary
        out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
        C.write_sidecar(out, C.run_meta(cfg, model=C.model_meta(m)))
        rows.append(summary)
        failed = [k for k, v in checks.items() if not v]
        C.check(not failed, f"{m['id']}: smoke checks failed: {failed} (see {out.name})")

    # table from every raw smoke file present, in config order
    order = [mm["id"] for mm in C.all_models(cfg, include_cost_only=True)]
    rows = [json.loads((outd / f"{mid}_smoke.json").read_text(encoding="utf-8"))["summary"]
            for mid in order if (outd / f"{mid}_smoke.json").exists()]
    df = pd.DataFrame(rows)
    t = C.tables_dir(cfg) / "exp0_smoke.csv"
    df.to_csv(t, index=False)
    C.write_sidecar(t, C.run_meta(cfg))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        log.info("exp0_smoke.csv:\n%s", df.T.to_string())


if __name__ == "__main__":
    main()
