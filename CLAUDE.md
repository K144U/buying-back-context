# CLAUDE.md: Buying Back Context (MPCON 2027 paper)

Read PLAN.md before doing any work. It holds the study design, the run order and the paper outline. This file holds the working rules and the status list. At the start of each session, read the Status section below and continue from the first unchecked item.

## Goal and deadline

- **Paper:** "Buying Back Context: What a Quantized KV Cache Costs Hindi on 8 GB Consumer Hardware" (working title). Author: Sankalp Pathak.
- **Question:** quantizing the KV cache (llama.cpp / Ollama q8_0 and q4_0) buys back the context that the tokenizer takes from Hindi users. What does it cost them in quality, compared with English, on the same content?
- **Venue:** IEEE MPCON 2027, Indore. Paper deadline **Thursday 10 December 2026** on Microsoft CMT (check the exact cut-off time there). At most **5 pages** (Sankalp, 2026-12-09; earlier notes said 6), IEEE two-column. Affiliation: Jaypee University of Engineering and Technology, Guna, Madhya Pradesh. Build the PDF with TeX Live 2026 in `D:\texlive\2026\bin\windows` (`latexmk -pdf main.tex` in `paper/`).
- **Results freeze:** Wednesday 9 December, 22:00 IST. No new runs on Thursday.

## Machine

- NVIDIA RTX 3060 Ti, 8 GB VRAM, Windows. All speed numbers in the paper come from this GPU (plus an optional CPU-only laptop run, labelled as such).
- Write cross-platform Python: pathlib, no hardcoded path separators, `.exe` handled for Windows binaries.
- Google Colab may be used for extra KL or task runs only. Keep every run of one model on one machine. Never report Colab speed.
- Ask Sankalp for the llama.cpp binary folder and the models folder if `configs/experiment.yaml` still has placeholders.

## Hard rules

1. **Never invent, estimate or fill in a number for the paper.** Every number in `paper/` must trace to a file in `results/` written by a script in `scripts/`.
2. Every run writes a JSON sidecar: command line, llama.cpp build, model file and SHA256, cache types, flash attention setting, context size, windows, seed, time, machine (PLAN.md section 12).
3. Keep raw outputs (logs, raw JSON, per-question JSONL) in `results/raw/`. Never edit them by hand. Tables are always regenerated from raw outputs.
4. Between compared runs, **only the KV cache type changes.** Same GGUF, same weight quantization, same prompts, same request order, flash attention on, same context size, same build.
5. Matched K/V types only: f16/f16, q8_0/q8_0, q4_0/q4_0. No mixed types.
6. Do not delete or overwrite results without asking. The one exception: KL base logit files (`results/kld/*.kld`) are deleted right after their comparison runs, because they are huge.
7. If a check fails (alignment, KV size, null KL, invalid answers), stop and report. Do not silently skip configs.
8. Commit PLAN.md to git before running Exp 3, so the hypotheses are fixed in advance.

## Writing rules (for paper/ and any text drafted for Sankalp)

- Simple language. Short sentences. Define a term the first time it appears.
- **No em dashes or en dashes as punctuation.** Use commas, colons or periods. Hyphens inside compound words and paper titles are fine. In prose, write ranges as "17 to 19". Page ranges in `refs.bib` stay in normal BibTeX form (`pages = {749--775}`).
- Every claim needs backing: a results file, a figure, or a checked reference in `paper/refs.bib`. Track this in `paper/claims.csv`.
- Cite only entries in `paper/refs.bib`. Entries marked "not read in full" must be read before citing a specific finding from them.
- Mark 2026 arXiv papers as preprints in the text where it matters.
- Before submission, run the finishing checklist in PLAN.md section 13: simple language pass, reference check, claim-backing pass, AvoidAIWriting pass (`D:\AvoidAIWriting\SKILL.md`, or `SKILL.full.md`).

## Layout

See PLAN.md section 11. Scripts are numbered and run in order: `00_check_env.py` to `08_figures.py`, with shared code in `scripts/common.py`.

## Status

Note, 2026-12-09: git history was rewritten to drop the co-author trailers and force-pushed to github.com/K144U/buying-back-context (public). Commit hashes quoted below are from before the rewrite; `results-v1` now points to 936f3c3. Commits from now on: author K144U, no co-author trailer.

Update this list as work finishes. Add the date and time and one line on the outcome.

- [x] Phase 0: llama.cpp CUDA build downloaded, `--version` recorded. 2026-12-08 20:02: b12977 (= v1.1.1, commit 1579b0254), win-cuda-12.4, in `bin/llama-b12977`; CUDA0 = RTX 3060 Ti seen. Note: llama-bench takes `-fa on` (not `-fa 1`); server runs with `--cache-ram 0 -np 1`.
- [x] Phase 0: Python environment ready (requests, numpy, pandas, scipy, matplotlib, pyyaml, huggingface_hub, gguf). 2026-12-08 20:02: `.venv` (Python 3.12.10), pinned in `requirements.txt`; `00_check_env.py --skip-models` passes.
- [x] Phase 0: GGUFs downloaded, SHA256 recorded in `configs/experiment.yaml`. 2026-12-08 21:56: all four (bartowski Q4_K_M) match; `00_check_env.py` passes.
- [x] Phase 0: Belebele eng_Latn, hin_Deva, hin_Latn downloaded and aligned (900 keys). 2026-12-08 20:04: revision c8e56b6, 900 keys and answers match, 488 passages. hin_Latn has 13 passages whose two questions carry different text (12 transliteration variants, 1 question carrying the Golf passage); one canonical text per passage, flagged `passage_replaced`, listed in `data/belebele/passage_fixes.json`. Mention in the paper's data section.
- [x] Phase 0: git initialised, PLAN.md committed. 2026-12-08 19:59: commit 9a81474.
- [x] Exp 0: smoke tests pass for every model (q4_0 K and V in the log, flash attention on, n_swa 0). 2026-12-08 23:34: `00_smoke.py`, all 4 models; KV size = formula exactly. Server runs at `-lv 4`. **b12977 rotates K/V before quantizing (q8_0/q4_0 only, not f16); kept on (default behaviour), recorded in sidecars; say so in the paper's method.** f16 determinism: full reprocess bit-identical; cache hit / prefix reuse moves letter logprobs up to 0.09 to 0.13 (Qwen long 1.28 on one letter), predicted letter unchanged.
- [x] Exp 0: pilot done, final model list written to `configs/experiment.yaml`. 2026-12-08 23:42: `06_belebele.py --pilot 100`; hin_Deva short f16: Llama 0.62, Qwen 0.57, Phi 0.57, all pass rule 5; 0 invalid answers. `results/tables/pilot.csv`. Exp 3 is fast: 0.04 to 0.6 s/question.
- [x] Exp 1: tokens, premium, t_ew. 2026-12-08 21:56: `02_tokens.py`, all 4 models; hin_Deva premium Qwen 4.45, Llama 2.53, Phi 1.56; chat wrappers frozen in `data/prompts/`; `ctx_plan.csv` written.
- [x] Exp 1: KV bytes per token (formula agrees with logs within 2%). 2026-12-09 01:11: exact for all 12 (model, kv).
- [x] Exp 1: capacity table (including llama31_8b). 2026-12-09 01:11: server check at the computed context passed for all 4 (all layers on GPU). Use the `dedicated` columns in the paper: the desktop's VRAM use changed between models (baseline 1871 to 211 MiB), so `this_machine` depends on the moment. Qwen2.5 is capped by its 32,768-token trained window at every cache type.
- [x] Exp 1: llama-bench GPU speed. 2026-12-09 01:16: 216 rows, no failed points (`bench_gpu.csv`).
- [x] Exp 1: optional CPU-only speed. 2026-12-09 06:09: no laptop, so run on the study desktop (Ryzen 7 5800X, 8 threads) with the GPU hidden (`-dev none`, llama-bench reports devices none, 0 GPU layers); Llama-3.2-3B, f16 and q8_0, depths 0 and 4096 (`bench_cpu.csv`). Label it CPU-only on the same desktop. q8_0 cuts prefill at depth 4096 from 112.7 to 38.1 tokens/s; decode about equal (6.5 vs 6.8).
- [x] Exp 2: KL runs (C1 512, C1 4096, C2) with null floor checks. 2026-12-09 01:35: 27 cells, 81 rows; null KL exactly 0 everywhere (Fig. 2 caption must say so); q4_0 > q8_0 > null in every cell; base files deleted.
- [x] Exp 3: pilot timing confirmed. 2026-12-08 23:42: 0.03 to 0.6 s/question; full queue about 1 h (`scripts/run_exp3.ps1`).
- Exp 3 note, 2026-12-09 00:23: Qwen2.5 q4_0 hin_Deva long crashed the scorer: the top token was an incomplete UTF-8 byte and the server drops probabilities then. Fix: `server.n_predict: 4` (only position 0 is scored); a missing-probabilities answer now counts as invalid (`no_probs`). Verified on two completed runs (`*_np4check.jsonl`): letter logprobs bit-identical 900/900, so runs done with n_predict 1 stand. Qwen2.5 q4_0 degrades strongly even in English (long eng acc f16 0.779, q8_0 0.777, q4_0 0.398, from the run sidecars): real result (Qwen2.5 key outliers), discuss in the paper.
- [x] Exp 3: 54 runs plus 18 null reruns. 2026-12-09 01:08: all 72 present; max invalid 0.026 (Qwen q4_0 hin_Deva long). f16 reruns: 0 flips (deterministic). Primary DiD (q4_0, long, flips): Llama and Phi positive (+5.0 to +9.6 pp, Holm p 0.0006); Qwen negative (-8.0, -7.4 pp) because q4_0 collapses Qwen in every script (hin_Latn long 0.23, chance 0.25): floor effect, say so. q8_0 flips 1 to 3%, small positive DiD for Phi and Qwen: H3 (within f16 noise floor) fails as written. Commit 5557048.
- [x] Analysis: task summary, DiD, KL summary. 2026-12-09 01:35: `07_analysis.py`. Holm uses the cluster-bootstrap p (Sankalp confirmed 2026-12-09). The choice was made after Exp 3 had run, and the Holm values had already been computed with it: say so in the paper. p_paired gives the same conclusion as a check. EXPLORATORY (Sankalp asked, 2026-12-09 06:09): flips by f16 confidence band (`conf_bands.csv`, `conf_did.csv`). For Llama and Phi, adjusting for f16 confidence removes the Hindi excess (q4_0 long: raw +5.0 to +9.6 pp, adjusted -2.6 to +1.0 pp, all intervals cover 0): Hindi flips more because more Hindi answers are low-confidence, and at equal confidence the flip rates match. Qwen q4_0 flips do not depend on confidence (broken in every band); Qwen short still +7.7 to +8.9 pp after adjustment. Report as exploratory, no correction.
- [x] Figures 1 to 3, Tables I to III. 2026-12-09 01:36: Figures 1 to 3 done (`figures/*.pdf`, checked by eye). 2026-12-09 06:10: Tables I to III built by `09_tables.py` into `paper/tables/` (no LaTeX on this PC, so not compiled yet). Fixed a labelling bug in `06_belebele.py` build_ttft (q8_0/q4_0 rows were labelled kv 'q4'/'q8'); ttft.csv rebuilt, raw data untouched.
- [x] Results frozen (git tag `results-v1`). 2026-12-09 06:12, on commit b020647. After the tag, analysis-only fixes (no new runs): bootstrap p capped at 1 (only rows with DiD exactly 0 changed: f16 reruns and 3 accuracy rows); Fig. 3 drops the f16 rerun rows (checked exactly 0, stated in the caption); shorter table captions.
- [x] Paper drafted. 2026-12-09 06:20: first full draft in `paper/main.tex` (about 2,850 words). Every result number is a macro `\R{key}` from `paper/numbers.tex` (`scripts/10_numbers.py`; source of each key in `paper/numbers.csv`). Other claims in `paper/claims.csv`. 2026-12-09 06:35: compiles to exactly 5 pages with TeX Live (D:\texlive\2026); text trimmed to fit, Table I narrowed. Open: author email; repository URL for the "we release code" sentence (claims C09); recheck the Ollama FAQ wording (C13, C19) and the novelty search (C29) on Thursday; Exp 4 not run (said in Limitations).
- [ ] Finishing checklist done. 2026-12-09: paper-done pass run (style check clean, references checked, claims audited, AI scan; `paper/reference-audit.md`, `paper/claims-audit.md`); 5 pages, no overfull boxes, no Type 3 fonts. Authors (order decided by Sankalp 2026-12-09): 1. Piyush Kumar Singh, 2. Sankalp Pathak (pathaksankalp04@gmail.com), 3. Sanjay Garg (gargsv@gmail.com, added 2026-12-09); all JUET Guna, one shared affiliation block (three separate blocks pushed the paper to 6 pages), where the work was done (Sankalp is now at Azad Institute but chose JUET for this paper). Piyush's email (piyishsingh5629@gmail.com, as Sankalp typed it; confirm the spelling) and Sankalp's pain-point sentence filled in; no TODOs left. Full AvoidAIWriting pass (SKILL.full.md plus its detect.js: score 0, Clean) with 6 judgment edits. 2026-12-09 rechecks: novelty search re-run (arXiv abstract search for KV cache quantization with multilingual, Hindi, Indic, cross-lingual and llama.cpp, plus web search) found no study of KV cache quantization across languages or for an Indic language; the closest is still KV-CoRE (low-rank, not quantization). Ollama FAQ (docs.ollama.com/faq) still lists f16, q8_0 and q4_0 with the wording the paper paraphrases.
- [ ] Submitted on CMT, submitted PDF saved
