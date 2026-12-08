"""Phase 0: download and prepare Belebele (PLAN.md sections 4.5, 5 Exp 2 and Exp 3).

1. Downloads eng_Latn, hin_Deva, hin_Latn from facebook/belebele at the pinned
   revision into data/raw/belebele/, and records their SHA256.
2. Checks alignment: the same 900 question keys and the same correct answer in
   every script, 488 passages, and one passage text per passage key.
3. Writes normalized records, sorted by question key:
       data/belebele/{script}.jsonl
   Text is kept as published (only leading/trailing whitespace stripped), so
   token counts reflect the real data. Each passage gets one canonical text
   (see the rule in main()); questions whose published passage differed carry
   passage_replaced=true, and data/belebele/passage_fixes.json lists them.
4. Writes the KL texts: data/text/{script}.txt, all 488 passages sorted by
   passage key, joined by blank lines (same order in every script).
5. Writes the long-condition groups: data/long_groups.json. The 488 passage keys
   (sorted) are shuffled with long_context.shuffle_seed and split into
   n_groups groups (40 or 41). Article numbers follow the shuffled order.
   Question order inside a group: article number, then question_number.

English-equivalent words (EEW) are counted on the English text and stored on
every record, so every script carries the same content measure.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
from huggingface_hub import hf_hub_download

import common as C

LETTERS = "ABCD"


def passage_key(row: dict, key_fields: list[str]) -> str:
    return "|".join(str(row[k]) for k in key_fields)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="rewrite outputs that already exist")
    a = ap.parse_args()

    cfg = C.load_config()
    log = C.get_logger("01_prepare_belebele", cfg)
    bcfg = cfg["belebele"]
    scripts = cfg["scripts"]
    ref = cfg["reference_script"]
    data_dir = C.rpath(cfg["paths"]["data_dir"])
    out_bb = data_dir / "belebele"
    out_txt = data_dir / "text"
    out_groups = data_dir / "long_groups.json"
    out_bb.mkdir(parents=True, exist_ok=True)
    out_txt.mkdir(parents=True, exist_ok=True)

    targets = [out_bb / f"{s}.jsonl" for s in scripts] + [out_txt / f"{s}.txt" for s in scripts] + [out_groups]
    if all(t.exists() for t in targets) and not a.force:
        log.info("all outputs exist, skipping (use --force)")
        return

    # 1. download
    raw, files_meta = {}, {}
    for s in scripts:
        p = hf_hub_download(repo_id=bcfg["hf_repo"], repo_type=bcfg["repo_type"], filename=bcfg["files"][s],
                            revision=bcfg["revision"], local_dir=str(data_dir / "raw" / "belebele"))
        raw[s] = C.read_jsonl(p)
        files_meta[s] = {"file": bcfg["files"][s], "sha256": C.sha256_file(p), "rows": len(raw[s])}
        log.info("%s: %d rows, sha256 %s", s, len(raw[s]), files_meta[s]["sha256"][:12])

    # 2. alignment checks
    kf = bcfg.get("passage_key", ["link"])
    by_key: dict[str, dict[str, dict]] = {}
    for s in scripts:
        cols = set(raw[s][0].keys())
        need = {"flores_passage", "question", "question_number", "correct_answer_num",
                "mc_answer1", "mc_answer2", "mc_answer3", "mc_answer4", *kf}
        C.check(need <= cols, f"{s}: missing columns {need - cols}")
        d = {}
        for r in raw[s]:
            qk = passage_key(r, kf) + "#" + str(r["question_number"])
            C.check(qk not in d, f"{s}: duplicate question key {qk}")
            d[qk] = r
        by_key[s] = d
        C.check(len(d) == bcfg["expected_questions"], f"{s}: {len(d)} questions, expected {bcfg['expected_questions']}")

    keys = sorted(by_key[ref])
    for s in scripts:
        C.check(set(by_key[s]) == set(keys), f"{s}: question keys differ from {ref}")
        bad = [k for k in keys if str(by_key[s][k]["correct_answer_num"]) != str(by_key[ref][k]["correct_answer_num"])]
        C.check(not bad, f"{s}: correct_answer_num differs from {ref} on {len(bad)} keys, e.g. {bad[:3]}")

    # One canonical text per passage. In the published hin_Latn file some passages carry a
    # different romanization for each of their two questions, and one question carries another
    # passage's text. Rule: take the text of the lowest question_number, skipping any text that
    # also appears under a different passage key. Every replacement is recorded.
    passages: dict[str, dict[str, str]] = {s: {} for s in scripts}
    fixes: list[dict] = []
    replaced_q: set[tuple[str, str]] = set()          # (script, question key)
    for s in scripts:
        texts: dict[str, dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
        for k in keys:
            r = by_key[s][k]
            texts[passage_key(r, kf)][r["flores_passage"].strip()].append(int(r["question_number"]))
        owners: dict[str, set[str]] = defaultdict(set)
        for pk, tv in texts.items():
            for t in tv:
                owners[t].add(pk)
        for pk, tv in texts.items():
            if len(tv) == 1:
                passages[s][pk] = next(iter(tv))
                continue
            own = [t for t in tv if owners[t] == {pk}]
            C.check(len(own) >= 1, f"{s}: passage {pk} has no text of its own: {list(tv)}")
            chosen = min(own, key=lambda t: min(tv[t]))
            passages[s][pk] = chosen
            for t, qns in tv.items():
                if t == chosen:
                    continue
                for qn in qns:
                    replaced_q.add((s, f"{pk}#{qn}"))
                fixes.append({"script": s, "passage_key": pk, "kept_text_of_question": min(tv[chosen]),
                              "replaced_questions": qns,
                              "reason": "text also appears under another passage key" if owners[t] != {pk}
                              else "different transliteration of the same passage",
                              "other_passage_keys": sorted(owners[t] - {pk}),
                              "kept_chars": len(chosen), "replaced_chars": len(t)})
        C.check(len(passages[s]) == bcfg["expected_passages"],
                f"{s}: {len(passages[s])} passages, expected {bcfg['expected_passages']}")
    for fx in fixes:
        log.warning("passage fix: %s %s q%s: %s", fx["script"], fx["passage_key"].split("/wiki/")[-1],
                    fx["replaced_questions"], fx["reason"])
    C.check(all(fx["script"] != ref for fx in fixes), f"{ref} needed passage fixes: stop and inspect")
    fix_path = out_bb / "passage_fixes.json"
    fix_path.write_text(json.dumps(fixes, indent=1, ensure_ascii=False), encoding="utf-8")
    C.write_sidecar(fix_path, C.run_meta(cfg, rule="canonical text = lowest question_number, skipping texts "
                                                   "that appear under another passage key"))
    pkeys = sorted(passages[ref])
    for s in scripts:
        C.check(sorted(passages[s]) == pkeys, f"{s}: passage keys differ from {ref}")
    log.info("alignment OK: %d questions, %d passages, same keys and answers in %s",
             len(keys), len(pkeys), ", ".join(scripts))

    # EEW from the English text
    eew_passage = {pk: C.eng_words(passages[ref][pk]) for pk in pkeys}

    # 5. long-condition groups (computed before records so records carry group info)
    lc = cfg["long_context"]
    rng = np.random.default_rng(lc["shuffle_seed"])
    order = [pkeys[i] for i in rng.permutation(len(pkeys))]
    groups = [list(g) for g in np.array_split(np.array(order, dtype=object), lc["n_groups"])]
    article_of: dict[str, tuple[int, int]] = {}
    pk_of = {k: passage_key(by_key[ref][k], kf) for k in keys}
    group_json = []
    for gi, g in enumerate(groups):
        for ai, pk in enumerate(g, start=1):
            article_of[pk] = (gi, ai)
        members = set(g)
        qs = sorted((k for k in keys if pk_of[k] in members),
                    key=lambda k: (article_of[pk_of[k]][1], int(by_key[ref][k]["question_number"])))
        group_json.append({"group": gi, "n_articles": len(g), "passage_keys": list(g), "question_keys": qs,
                           "eew_articles": int(sum(eew_passage[pk] for pk in g))})
    C.check(sum(len(g["question_keys"]) for g in group_json) == len(keys), "groups do not cover every question once")
    sizes = sorted({g["n_articles"] for g in group_json})
    log.info("long groups: %d groups, sizes %s, EEW per group %d to %d", len(group_json), sizes,
             min(g["eew_articles"] for g in group_json), max(g["eew_articles"] for g in group_json))

    # 3. normalized records
    for s in scripts:
        rows = []
        for k in keys:
            r, e = by_key[s][k], by_key[ref][k]
            pk = passage_key(r, kf)
            gold = int(r["correct_answer_num"])
            gi, ai = article_of[pk]
            rows.append({
                "qkey": k, "passage_key": pk, "question_number": int(r["question_number"]), "script": s,
                "passage": passages[s][pk], "question": r["question"].strip(),
                "options": [r[f"mc_answer{i}"].strip() for i in range(1, 5)],
                "correct_answer_num": gold, "gold_letter": LETTERS[gold - 1],
                "eew_passage": eew_passage[pk],
                "eew_question": C.eng_words(e["question"]),
                "eew_options": sum(C.eng_words(e[f"mc_answer{i}"]) for i in range(1, 5)),
                "long_group": gi, "long_article": ai,
                "passage_replaced": (s, k) in replaced_q,
            })
        out = out_bb / f"{s}.jsonl"
        C.write_jsonl(out, rows)
        C.write_sidecar(out, C.run_meta(cfg, dataset=bcfg["hf_repo"], revision=bcfg["revision"],
                                        source=files_meta[s], n_records=len(rows)))
        log.info("wrote %s (%d records)", out.relative_to(C.ROOT), len(rows))

    # 4. KL texts
    for s in scripts:
        out = out_txt / f"{s}.txt"
        out.write_text("\n\n".join(passages[s][pk] for pk in pkeys) + "\n", encoding="utf-8", newline="\n")
        C.write_sidecar(out, C.run_meta(cfg, dataset=bcfg["hf_repo"], revision=bcfg["revision"],
                                        source=files_meta[s], n_passages=len(pkeys), order="sorted by passage key",
                                        eew_total=int(sum(eew_passage.values())), chars=out.stat().st_size))
        log.info("wrote %s (%d passages, %d bytes)", out.relative_to(C.ROOT), len(pkeys), out.stat().st_size)

    out_groups.write_text(json.dumps({"seed": lc["shuffle_seed"], "n_groups": lc["n_groups"], "groups": group_json},
                                     indent=1, ensure_ascii=False), encoding="utf-8")
    C.write_sidecar(out_groups, C.run_meta(cfg, shuffle_seed=lc["shuffle_seed"], n_groups=lc["n_groups"]))
    log.info("wrote %s", out_groups.relative_to(C.ROOT))
    log.info("EEW: %d words over %d passages (mean %.1f per passage)", sum(eew_passage.values()), len(pkeys),
             sum(eew_passage.values()) / len(pkeys))


if __name__ == "__main__":
    main()
