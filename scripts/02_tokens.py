"""Exp 1.1: token counts, premium, t_ew, and prompt lengths (PLAN.md section 5).

For each model (one llama-server at f16, small context):

1. Freezes the chat wrapper in data/prompts/{model}_chat.json. /apply-template
   is called once on a sentinel message; the text before and after it becomes
   'pre' and 'post'. Llama 3 templates insert today's date, so freezing keeps
   every later prompt byte-identical across cache types and days. Checks:
   the sentinel appears once, 'post' ends with an assistant header, and
   pre + message + post equals /apply-template on real messages. Also checks
   that the server sees the same number of prompt tokens as /tokenize (with
   add_special) and that the prompt does not start with a doubled BOS token.
2. /tokenize (add_special false) on every passage, question and option, in
   each script.
3. Builds every short and long Exp 3 prompt with the shared builders in
   common.py, counts its tokens as the server will (add_special true), and
   counts the tokens between the gold article and the question (long only;
   the gap text is tokenized alone, so it can differ by a token or two from
   the in-context count).

Per-model raw output: results/raw/tokens/{model}.json (skipped if present
unless --force). Tables (always rebuilt from all raw files present):
    results/tables/tokens_per_passage.csv
    results/tables/tokens.csv           tokens per own word, t_ew, premium
    results/tables/prompt_lengths.csv   one row per (model, script, cond, question)
    results/tables/ctx_plan.csv         server context per model and condition

Definitions (PLAN.md section 2), over the same 488 passages:
    t_ew    = tokens of the script's text / words of the English text
    premium = tokens of the script's text / tokens of the English text
"""
from __future__ import annotations

import argparse
import json
import math
import time

import pandas as pd

import common as C

SENTINEL = "QQZX_SENTINEL_CONTENT_QQZX"
ASSISTANT_MARKERS = ["assistant"]          # every candidate template names the assistant turn


def freeze_chat_wrap(cfg: dict, srv: C.LlamaServer, model: dict, recs: dict, log, force: bool) -> dict:
    p = C.chat_wrap_path(cfg, model["id"])
    if p.exists() and not force:
        wrap = json.loads(p.read_text(encoding="utf-8"))
        log.info("%s: using frozen chat wrapper from %s (built %s)", model["id"], p.name, wrap.get("built"))
        return wrap
    C.check(model.get("uses_chat_template", True), f"{model['id']}: base models without a chat template "
                                                   "need their own wrapper; not implemented")
    t = srv.apply_template([{"role": "user", "content": SENTINEL}])
    C.check(t.count(SENTINEL) == 1, f"{model['id']}: sentinel appears {t.count(SENTINEL)} times in the template output")
    pre, post = t.split(SENTINEL)
    C.check(any(m in post.lower() for m in ASSISTANT_MARKERS),
            f"{model['id']}: template output does not end with an assistant header: {post!r}")
    # pre + message + post must equal the template on real messages (no trimming or escaping).
    samples = [C.short_user_message(recs[s][i]) for s in recs for i in (0, 450, 899)]
    for msg in samples:
        C.check(srv.apply_template([{"role": "user", "content": msg}]) == pre + msg + post,
                f"{model['id']}: template changes the message text; frozen wrapper would differ")
    wrap = {"model_id": model["id"], "pre": pre, "post": post, "prefill": cfg["server"]["assistant_prefill"],
            "built": C.now_iso(), "llama_cpp_build": C.build_string(cfg), "gguf_sha256": C.sha256_file(C.model_path(model)),
            "bos_stripped": None}

    # Doubled BOS: the template text may already hold the BOS token, and the server adds one more.
    probe = C.full_prompt(wrap, samples[0])
    pieces = srv.tokenize(probe, add_special=True, with_pieces=True)
    first = [(tk["id"], tk["piece"]) if isinstance(tk, dict) else (tk, None) for tk in pieces[:2]]
    if len(first) == 2 and first[0][0] == first[1][0]:
        bos_text = first[0][1]
        C.check(bos_text and pre.startswith(bos_text),
                f"{model['id']}: doubled first token {first} but pre does not start with it")
        log.warning("%s: template text starts with BOS %r and the server adds another: stripping it from pre",
                    model["id"], bos_text)
        wrap["pre"] = pre[len(bos_text):]
        wrap["bos_stripped"] = bos_text
        probe = C.full_prompt(wrap, samples[0])
        ids = [tk["id"] if isinstance(tk, dict) else tk for tk in srv.tokenize(probe, add_special=True, with_pieces=True)[:2]]
        C.check(ids[0] != ids[1], f"{model['id']}: still a doubled first token after stripping")
    else:
        wrap["bos_stripped"] = ""

    # The server must count the prompt as /tokenize(add_special=true) does.
    n_tok = srv.n_tokens(probe, add_special=True)
    res = srv.completion(probe, n_predict=1, cache_prompt=False)
    n_srv = res.get("timings", {}).get("prompt_n")
    C.check(n_srv == n_tok, f"{model['id']}: server prompt_n {n_srv} != tokenize count {n_tok}")
    wrap["probe_prompt_tokens"] = n_tok
    log.info("%s: wrapper frozen (pre %d chars, post %d chars, prompt_n check %d == %d)",
             model["id"], len(wrap["pre"]), len(wrap["post"]), n_srv, n_tok)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(wrap, indent=1, ensure_ascii=False), encoding="utf-8", newline="\n")
    C.write_sidecar(p, C.run_meta(cfg, **srv.meta()))
    return wrap


def count_model(cfg: dict, model: dict, recs: dict, groups: list[dict], log, force: bool) -> dict:
    scripts = cfg["scripts"]
    with C.LlamaServer(cfg, model, kv="f16", ctx=4096, tag="tokens") as srv:
        wrap = freeze_chat_wrap(cfg, srv, model, recs, log, force)
        out: dict = {"model_id": model["id"], "server": srv.meta(), "passages": [], "questions": [], "prompts": []}

        for s in scripts:
            t0 = time.time()
            seen = set()
            for r in recs[s]:
                if r["passage_key"] not in seen:
                    seen.add(r["passage_key"])
                    out["passages"].append({"script": s, "passage_key": r["passage_key"],
                                            "tokens": srv.n_tokens(r["passage"]),
                                            "own_words": C.eng_words(r["passage"]),
                                            "chars": len(r["passage"]), "eew": r["eew_passage"]})
                out["questions"].append({"script": s, "qkey": r["qkey"],
                                         "q_tokens": srv.n_tokens(r["question"]),
                                         "opt_tokens": sum(srv.n_tokens(o) for o in r["options"]),
                                         "q_own_words": C.eng_words(r["question"]),
                                         "opt_own_words": sum(C.eng_words(o) for o in r["options"]),
                                         "eew_question": r["eew_question"], "eew_options": r["eew_options"]})
            # short prompts
            for r in recs[s]:
                prompt = C.full_prompt(wrap, C.short_user_message(r))
                out["prompts"].append({"script": s, "cond": "short", "qkey": r["qkey"], "group": None, "article": None,
                                       "prompt_tokens": srv.n_tokens(prompt, add_special=True),
                                       "eew_content": r["eew_passage"] + r["eew_question"] + r["eew_options"],
                                       "gold_to_question_tokens": None})
            # long prompts
            by_q = {r["qkey"]: r for r in recs[s]}
            by_p = {r["passage_key"]: r["passage"] for r in recs[s]}
            eew_p = {r["passage_key"]: r["eew_passage"] for r in recs[s]}
            for g in groups:
                prefix, spans = C.long_prefix([by_p[pk] for pk in g["passage_keys"]])
                eew_articles = sum(eew_p[pk] for pk in g["passage_keys"])
                for qk in g["question_keys"]:
                    r = by_q[qk]
                    k = r["long_article"]
                    C.check(g["passage_keys"][k - 1] == r["passage_key"], f"{qk}: article number mismatch")
                    prompt = C.full_prompt(wrap, C.long_user_message(prefix, r, k))
                    gap = prefix[spans[k - 1][1]:]
                    out["prompts"].append({"script": s, "cond": "long", "qkey": qk, "group": g["group"], "article": k,
                                           "prompt_tokens": srv.n_tokens(prompt, add_special=True),
                                           "eew_content": eew_articles + r["eew_question"] + r["eew_options"],
                                           "gold_to_question_tokens": srv.n_tokens(gap)})
            log.info("%s %s: counted in %.0f s", model["id"], s, time.time() - t0)
    return out


def build_tables(cfg: dict, raw_files: list, log) -> None:
    ref = cfg["reference_script"]
    td = C.tables_dir(cfg)
    pas, qs, pr, meta_rows = [], [], [], []
    for f in raw_files:
        d = json.loads(f.read_text(encoding="utf-8"))
        for x in d["passages"]:
            pas.append({"model": d["model_id"], **x})
        for x in d["questions"]:
            qs.append({"model": d["model_id"], **x})
        for x in d["prompts"]:
            pr.append({"model": d["model_id"], **x})
        meta_rows.append(d)
    pas, qs, pr = pd.DataFrame(pas), pd.DataFrame(qs), pd.DataFrame(pr)

    pas.to_csv(td / "tokens_per_passage.csv", index=False)

    rows = []
    for (m, s), g in pas.groupby(["model", "script"]):
        e = pas[(pas.model == m) & (pas.script == ref)]
        C.check(set(g.passage_key) == set(e.passage_key), f"{m} {s}: passage set differs from {ref}")
        q = qs[(qs.model == m) & (qs.script == s)]
        qe = qs[(qs.model == m) & (qs.script == ref)]
        rows.append({
            "model": m, "script": s, "unit": "passage", "n_items": len(g),
            "tokens": int(g.tokens.sum()), "own_words": int(g.own_words.sum()), "eng_words": int(g.eew.sum()),
            "chars": int(g.chars.sum()),
            "tok_per_own_word": g.tokens.sum() / g.own_words.sum(),
            "t_ew": g.tokens.sum() / g.eew.sum(),
            "premium": g.tokens.sum() / e.tokens.sum(),
        })
        qt, qet = (q.q_tokens + q.opt_tokens).sum(), (qe.q_tokens + qe.opt_tokens).sum()
        rows.append({
            "model": m, "script": s, "unit": "question_options", "n_items": len(q),
            "tokens": int(qt), "own_words": int((q.q_own_words + q.opt_own_words).sum()),
            "eng_words": int((q.eew_question + q.eew_options).sum()), "chars": None,
            "tok_per_own_word": qt / (q.q_own_words + q.opt_own_words).sum(),
            "t_ew": qt / (q.eew_question + q.eew_options).sum(),
            "premium": qt / qet,
        })
    tok = pd.DataFrame(rows)
    tok.to_csv(td / "tokens.csv", index=False)

    pr.to_csv(td / "prompt_lengths.csv", index=False)

    lc = cfg["long_context"]
    ctx_rows = []
    for d in meta_rows:
        m = d["model_id"]
        md = C.gguf_metadata(C.model_path(C.get_model(cfg, m)))
        arch = md.get("general.architecture")
        n_train = md.get(f"{arch}.context_length")
        for cond, g in pr[pr.model == m].groupby("cond"):
            mx = int(g.prompt_tokens.max())
            ctx = math.ceil((mx + lc["ctx_headroom_tokens"]) / lc["ctx_round_to"]) * lc["ctx_round_to"]
            row = {"model": m, "cond": cond, "max_prompt_tokens": mx,
                   "max_by_script": json.dumps(g.groupby("script").prompt_tokens.max().astype(int).to_dict()),
                   "ctx_needed": ctx, "n_ctx_train": n_train, "vocab_size": md.get("vocab_size")}
            row["ctx"] = min(ctx, n_train) if n_train else ctx
            row["fits"] = bool(n_train is None or mx + 1 <= n_train)
            ctx_rows.append(row)
            if not row["fits"]:
                log.warning("%s %s: longest prompt %d tokens exceeds the trained context %s", m, cond, mx, n_train)
    pd.DataFrame(ctx_rows).to_csv(td / "ctx_plan.csv", index=False)

    meta = C.run_meta(cfg, raw_files=[str(f.relative_to(C.ROOT)) for f in raw_files])
    for name in ["tokens_per_passage.csv", "tokens.csv", "prompt_lengths.csv", "ctx_plan.csv"]:
        C.write_sidecar(td / name, meta)

    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log.info("tokens.csv (passages):\n%s", tok[tok.unit == "passage"][
            ["model", "script", "tokens", "tok_per_own_word", "t_ew", "premium"]].round(3).to_string(index=False))
        log.info("ctx_plan.csv:\n%s", pd.DataFrame(ctx_rows)[
            ["model", "cond", "max_prompt_tokens", "ctx", "n_ctx_train", "fits"]].to_string(index=False))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--models", nargs="*", help="model ids (default: all core and cost-only models)")
    ap.add_argument("--force", action="store_true", help="recount models whose raw file exists")
    ap.add_argument("--force-template", action="store_true",
                    help="rebuild the frozen chat wrapper (changes prompts: only before Exp 3 starts)")
    ap.add_argument("--tables-only", action="store_true", help="only rebuild tables from raw files")
    a = ap.parse_args()

    cfg = C.load_config()
    log = C.get_logger("02_tokens", cfg)
    data_dir = C.rpath(cfg["paths"]["data_dir"])
    recs = {s: C.read_jsonl(data_dir / "belebele" / f"{s}.jsonl") for s in cfg["scripts"]}
    groups = json.loads((data_dir / "long_groups.json").read_text(encoding="utf-8"))["groups"]
    rawd = C.raw_dir(cfg) / "tokens"
    rawd.mkdir(parents=True, exist_ok=True)

    models = C.all_models(cfg, include_cost_only=True)
    if a.models:
        models = [C.get_model(cfg, m) for m in a.models]

    if not a.tables_only:
        for m in models:
            out = rawd / f"{m['id']}.json"
            if C.should_skip(out, a.force, log):
                continue
            d = count_model(cfg, m, recs, groups, log, a.force_template)
            out.write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8", newline="\n")
            C.write_sidecar(out, C.run_meta(cfg, **d["server"]))
            log.info("wrote %s", out.relative_to(C.ROOT))

    want = [m["id"] for m in C.all_models(cfg, include_cost_only=True)]
    raw_files = [rawd / f"{mid}.json" for mid in want if (rawd / f"{mid}.json").exists()]
    missing = [mid for mid in want if not (rawd / f"{mid}.json").exists()]
    C.check(raw_files, "no raw token files yet")
    build_tables(cfg, raw_files, log)
    if missing:
        log.warning("tables are INCOMPLETE: no token counts yet for %s", ", ".join(missing))
    else:
        log.info("every model and script covered")


if __name__ == "__main__":
    main()
