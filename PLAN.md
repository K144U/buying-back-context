# Research plan: Buying Back Context

**Working title:** Buying Back Context: What a Quantized KV Cache Costs Hindi on 8 GB Consumer Hardware

**Author:** Sankalp Pathak
**Target:** IEEE MPCON 2027 (paper deadline Thursday 10 December 2026)
**Plan written:** Tuesday 8 December 2026, 19:30 IST

This file is the source of truth for the study. CLAUDE.md holds the working rules and the status list.

## Contents

0. At a glance
1. The question
2. Research questions, hypotheses, definitions
3. What is already known
4. Setup: hardware, software, models, cache settings, data
5. Experiments (Exp 0 to Exp 4)
6. Analysis plan
7. Figures and tables
8. Paper outline (6 pages)
9. Timeline to the deadline
10. Risks and cut rules
11. Repo layout and script specs
12. Reproducibility record
13. Submission and finishing checklist
14. After MPCON
15. References

---

## 0. At a glance

### Venue facts

Source: https://mpcon.in, checked 7 and 8 December 2026. Re-check everything on CMT before submitting.

- IEEE Madhya Pradesh Section Conference (MPCON 2027), 17 to 19 April 2027, Acropolis Institute of Technology and Research, Indore (Department of CSE, AI and ML).
- Paper deadline: 10 December 2026. It was already extended once, from 15 November 2026. Do not plan on another extension.
- Notification: 15 January 2027. Camera-ready: 15 February 2027.
- At most 6 pages in IEEE two-column format. Extra pages cost extra (the site says US$10 per page). At most 6 authors. Mandatory plagiarism check.
- Accepted and presented papers go to IEEE for inclusion in IEEE Xplore, subject to IEEE's checks.
- Submission: Microsoft CMT, https://cmt3.research.microsoft.com/MPCON2027
- Tracks: ML and AI are listed under "Intelligent Systems & AI". NLP is not named. Frame the paper as efficient on-device AI.
- Registration for Indian authors (including 18% GST): IEEE student member ₹6,000, non-IEEE student ₹6,500, IEEE professional ₹8,000, non-IEEE professional ₹8,500. One registration covers one paper and one presenter.
- The site gives no cut-off time. Check CMT. Plan to submit by Thursday 18:00 IST.

### The claim we test, in one sentence

Quantizing the KV cache buys back the context that the tokenizer takes from Hindi users. We measure what that costs them in quality, compared with English, on the same content.

### What we will produce

1. **Cost:** words of context per GiB of KV cache, words per second, and time to first token, for English, Hindi in Devanagari, and romanized Hindi.
2. **Fidelity:** how far a q8_0 or q4_0 KV cache moves the model's next-token predictions, per token and per word, for each script.
3. **Task:** Belebele accuracy and answer flips, with short and long contexts, for each script and cache type.
4. **A 6-page IEEE paper** built only from numbers in `results/tables/`.

---

## 1. The question

**Memory sets context on a laptop.** On a laptop or an 8 GB GPU, the model weights take a fixed amount of memory. The rest holds the KV cache, which grows with every token the model reads. So memory sets how much text fits.

**Hindi needs more tokens for the same content.** On FLORES-200, Hindi needs 1.57 times as many tokens as English on GPT-4o's tokenizer, 1.79 times on Mistral-Nemo's and 4.43 times on Qwen2.5's [Arimbur 2026]. Earlier work found gaps of up to 15 times across languages [Petrov 2023]. With TinyLlama's 2,048-token window, an English user gets 1,528 words of context and a Devanagari user gets 307 [Pramod 2026].

**The fix people use is a quantized KV cache.** llama.cpp and Ollama can store the KV cache in 8-bit (q8_0) or 4-bit (q4_0) blocks. Ollama's FAQ says q8_0 uses about half the memory of f16 with a very small loss in precision, and q4_0 about a quarter with a small-medium loss that may be more noticeable at higher context sizes [Ollama FAQ].

**The arithmetic.** A q8_0 block stores 32 values in 34 bytes (8.5 bits per value). A q4_0 block stores 32 values in 18 bytes (4.5 bits per value). Per byte, q8_0 holds 16 / 8.5 = 1.88 times as many tokens as f16, and q4_0 holds 16 / 4.5 = 3.56 times. So q8_0 roughly cancels a Hindi premium of 1.6 to 1.9 times, and q4_0 cancels a premium up to about 3.6 times, but not Qwen2.5's 4.4 times.

**Nobody has measured what this costs Hindi.** KV quantization methods were tested on English-heavy benchmarks [KVQuant 2024; KIVI 2024]. Studies of quantization across languages quantize weights and activations, not the KV cache [Marchisio 2024; Soualhi 2026]. Work on KV compression across languages uses low-rank projection, not the block quantization people actually run, and covers no Indic language [KV-CoRE 2026; Disentangle-Lab repo]. Pramod 2026 leaves the accuracy cost and the measured KV cost to future work.

**The answer is not obvious.** Two predictions point opposite ways.
- *More damage for Hindi:* quantization error enters at every cached token. The same Hindi content fills more cached tokens, so attention reads through more noisy keys and values. Ollama's own warning ties q4_0's loss to longer contexts.
- *Less damage for Hindi:* KV-CoRE found that non-English datasets were less sensitive to low-rank KV compression than English ones.

Either result is useful to people running models locally in India.

---

## 2. Research questions, hypotheses, definitions

Commit this file to git before running Exp 3, so the hypotheses are fixed in advance.

### Research questions

- **RQ1 (cost).** For each model, how many English-equivalent words of context fit in 1 GiB of KV cache, for each script and cache type? How long does a Hindi user wait for the first token compared with an English user, on the same content?
- **RQ2 (fidelity).** Does a q8_0 or q4_0 KV cache move next-token predictions more for Hindi (Devanagari) and romanized Hindi than for English? Per token, per English-equivalent word, at matched context length in tokens, and at matched content?
- **RQ3 (task).** Does a q8_0 or q4_0 KV cache change Belebele answers more for Hindi than for English? Accuracy and flips, with one passage (short) and with about 40 passages (long).
- **RQ4 (stretch, trade-off).** At a fixed memory budget, is a Hindi user better off with a quantized cache and full context, or an f16 cache and less context?

### Hypotheses

- **H1 (main).** With q4_0 in the long condition, the flip rate rises more for hin_Deva than for eng_Latn. The difference in differences (DiD) is above zero.
- **H2.** Under q4_0, KL per English-equivalent word is larger for hin_Deva than for eng_Latn, and the gap grows with the model's Hindi token premium.
- **H3.** q8_0 stays within the f16 noise floor in every script.
- **H4 (exploratory).** Romanized Hindi sits between English and Devanagari on cost. No prediction on fidelity.

Every result gets reported, including a precise null for H1.

**Primary metric:** DiD of flip rate, q4_0 versus f16, Hindi minus English, long condition, per model.
**Secondary metrics:** the same DiD for accuracy and for q8_0; KL per English-equivalent word.

### Definitions

- **English-equivalent word (EEW).** One whitespace-separated word of the parallel English text. Belebele is parallel, so a passage carries the same content in all three scripts. We measure content in EEW.
- **t_ew(model, script)** = tokens of the script's text / words of the English text, over the same passages. For English this is ordinary tokens per word.
- **premium(model, script)** = tokens of the script's text / tokens of the English text, over the same passages. Petrov et al. call this the premium; Arimbur et al. call it the parity ratio.
- **Flip.** A question whose correctness changes between f16 and the quantized cache (right to wrong, or wrong to right), as in Dutta et al. 2024.

---

## 3. What is already known

Use this section for the related work. "Read" means the main text was read on 8 December 2026. Entries marked **not read in full** must be read before citing a specific finding from them.

### Token tax

- **Petrov et al. 2023, NeurIPS** (read). The same text can need up to 15 times as many tokens in one language as in another. This raises cost, latency, and shrinks the content that fits in a fixed context.
- **Ahia et al. 2023, EMNLP** (**not read in full**). Tokenization and the cost of commercial language model APIs across languages.
- **Arimbur, Ghosh and Sam 2026, arXiv preprint** (read). Nine tokenizers, 25 languages of India on FLORES-200. Hindi premium: 1.57 (GPT-4o), 1.79 (Mistral-Nemo), 4.43 (Qwen2.5), 1.31 (Sarvam-30B/105B), 1.14 (Sarvam-1). Romanizing Hindi cuts tokens to 0.43 of native script on Qwen2.5, but raises them on Indic-focused tokenizers (1.23 on Sarvam-30B/105B, 1.76 on Sarvam-1). The paper prices the tax as API cost, not local inference.
- **Pramod 2026, arXiv preprint (workshop paper)** (read). TinyLlama reads Devanagari at 6.67 tokens per word and Latin script at 1.34. Its 2,048-token window holds 1,528 English words and 307 Devanagari words. Leaves the task-accuracy cost and measured KV cost to future work.

### Quantization across languages (weights, not the KV cache)

- **Marchisio et al. 2024, Findings of EMNLP** (read). Weight and activation quantization of Command R, Command R+ and Aya 23. Non-Latin-script languages degrade more. Automatic metrics understate the damage: Japanese dropped 1.7% on automatic tasks but 16.0% with human raters.
- **Soualhi 2026, arXiv preprint** (read). 4-bit nf4 weights on Gemma 4 (E2B, E4B) and Qwen 3.5 (2B, 4B), eight languages including Hindi. Qwen 3.5 4B scored 3.6% on Hindi MMLU-ProX Lite even at bf16, below the 10% chance level.

### KV cache quantization methods (English-heavy evaluation)

- **KVQuant, Hooper et al. 2024, NeurIPS** (read). Per-channel keys quantized before RoPE, non-uniform data types, outlier handling. Evaluated on Wikitext-2 and C4 perplexity, passkey retrieval and LongBench, with LLaMA, Llama-2, Llama-3 and Mistral.
- **KIVI, Liu et al. 2024, ICML** (read). 2-bit KV cache, keys per channel and values per token, recent tokens kept in full precision. Evaluated on CoQA, TruthfulQA, GSM8K, LongBench and needle-in-a-haystack. Their needle test counts haystack length in words, not tokens, to account for tokenizer differences: the same idea as our EEW. They also say that single-step tasks such as MMLU, which read the output logits once, are not suitable for studying the impact of their compressed cache. We expect llama.cpp to store the cache quantized as it is written, so prompt processing also reads the quantized cache. Exp 0 and Exp 2 check this: q4_0 KL must sit clearly above the f16 rerun.

### KV compression across languages

- **KV-CoRE, Chen et al. 2026, arXiv preprint** (read). Low-rank (SVD) compressibility of the KV cache. About 15 languages (European languages, Arabic, Japanese, Vietnamese), none Indic. Variation across languages was larger than across English domains. On Qwen3-4B, the non-English sets were less sensitive to compression than the English ones.
- **Disentangle-Lab, kv-cache-low-resources, GitHub** (README only). Low-rank KV compression with English-calibration bias, on English, Spanish, Finnish and Quechua with Qwen3-1.7B and Llama-3.2-3B. https://github.com/Disentangle-Lab/kv-cache-low-resources

### Measuring compression damage

- **Dutta et al. 2024, arXiv** (read). Compressed models can keep accuracy within 1 to 2 points while many answers flip (up to 13.6% on MMLU). They propose flips and KL divergence as metrics and show the two correlate (Spearman 0.981 on MMLU).

### Data

- **Belebele, Bandarkar et al. 2024, ACL** (relevant sections read). 900 multiple-choice questions on 488 FLORES-200 passages, fully parallel across 122 language variants. The romanized Hindi (hin_Latn) was made by annotators transliterating the native script with help from IndicXlit. License CC-BY-SA 4.0.

### Positioning sentence for the paper

"To our knowledge, this is the first measurement of deployed KV cache quantization (llama.cpp q8_0 and q4_0) across languages, and the first for an Indic language." A search of alphaXiv, Lacuna and the web on 8 December 2026 found no such study. Re-run on 9 December 2026 (arXiv abstract search and web search): still no such study.

---

## 4. Setup

### 4.1 Hardware

- **Main machine:** desktop with an NVIDIA RTX 3060 Ti, 8 GB VRAM. That is the same VRAM as common laptop GPUs, for example the RTX 4060 Laptop. All GPU speed numbers come from this card.
- **Optional laptop:** CPU-only runs for the cost table. Record CPU model, RAM, OS power mode, and that it was plugged in.
- **Optional Google Colab:** extra KL or task runs only. Keep all runs of one model on one machine. Never report Colab speed.
- **Disk:** about 20 to 25 GB free. Models take about 12 GB. Each temporary KL base file can take up to about 6 GB.

### 4.2 Software

- **llama.cpp:** the latest Windows CUDA release build, plus the matching cudart zip, from https://github.com/ggml-org/llama.cpp/releases. Unzip both into one folder. Use one build for everything and record `llama-server --version`.
- If Claude Code runs inside WSL, either build llama.cpp with CUDA inside WSL, or call the Windows .exe files. Pick one and stay with it.
- **Tools used:** llama-server, llama-bench, llama-perplexity.
- **Python 3.10 or newer:** requests, numpy, pandas, scipy, matplotlib, pyyaml, huggingface_hub, gguf.
- **nvidia-smi** for VRAM readings.

Flags and endpoints we rely on. Check `--help` on your build, because names drift between versions.

- Cache types: `-ctk` / `--cache-type-k` and `-ctv` / `--cache-type-v`. Allowed values include f16, q8_0, q4_0.
- Flash attention: `-fa on` for llama-server and llama-perplexity. llama-bench takes `-fa 1` on some builds and `-fa on` on newer ones.
- llama-bench `-d` / `--n-depth`: runs each test after prefilling the KV cache with that many tokens. `-o csv` for machine-readable output.
- llama-perplexity: `--kl-divergence-base FILE` records base logits. Adding `--kl-divergence` compares a new run against that file. `--chunks N` limits the number of windows.
- llama-server endpoints:
  - `GET /health` returns 200 and `{"status": "ok"}` once the model is loaded.
  - `POST /tokenize` with `content`, `add_special` (default false) and `with_pieces`.
  - `POST /apply-template` with `messages` returns `{"prompt": ...}`: the chat-formatted prompt, without running the model.
  - `POST /completion` with `prompt`, `n_predict`, `n_probs`, `temperature`, `cache_prompt` (default true). The response has `completion_probabilities` (token, logprob, and a `top_logprobs` list) and a `timings` object. Print one raw response in Exp 0 and write the parser against it.
  - `-np 1` gives one slot, so the whole context belongs to one request and prefix reuse stays simple.

### 4.3 Models

Selection rules:
1. Instruct models of 3B to 4B parameters, Q4_K_M GGUF. Same weight quantization for all.
2. Plain transformer attention with grouped-query attention. No sliding-window layers, no linear or recurrent layers. Then every layer keeps a full KV cache and memory grows linearly with context. Check the startup log: n_swa should be 0.
3. Loads in llama.cpp with `-fa on -ctk q4_0 -ctv q4_0` on CUDA.
4. Different tokenizers, so the Hindi premium differs between models.
5. At f16, the pilot accuracy on 100 hin_Deva Belebele questions is at least 40% (chance is 25%).

Candidates. Confirm each in Exp 0 and swap freely if a rule fails.

| id | Model | Why it is here |
|---|---|---|
| llama32_3b | Llama-3.2-3B-Instruct | Llama 3 tokenizer, plain GQA |
| qwen25_3b | Qwen2.5-3B-Instruct | Qwen2.5 tokenizer has a large Hindi premium (4.43 on FLORES, Arimbur 2026) |
| phi4_mini | Phi-4-mini-instruct (3.8B) | very large vocabulary (check the size in the GGUF metadata); expect a small premium |
| backup: gemma3_4b | Gemma-3-4B-it | good Hindi, but sliding-window layers: only with memory measured from logs, not the formula |
| backup: sarvam1 | Sarvam-1 (2B, base model) | Indic tokenizer, Hindi premium 1.14 (Arimbur 2026); base model, so no chat template |
| cost-only: llama31_8b | Llama-3.1-8B-Instruct | about 5 GB of weights at Q4_K_M: the case where the KV cache, not the weights, limits context on 8 GB |

Download the Q4_K_M GGUF from the official organization or a well-known mirror (bartowski or unsloth). Record repo, file name and SHA256 in `configs/experiment.yaml`.

Notes:
- Llama 3 chat templates insert today's date. Run all cache types of a model in one sitting, or pin the date, so prompts are byte-identical across configs.
- Qwen2.5-3B has a 32,768-token window. The longest Hindi prompt must fit; Exp 1 tells you.
- With 3B to 4B models, the 8 GB card is rarely full at these context lengths. The memory story is clearest for the 8B model (cost only) and in "words per GiB", which carries over to any laptop.

### 4.4 Cache settings

- **f16/f16** (baseline), **q8_0/q8_0**, **q4_0/q4_0**. These are the three types Ollama offers.
- Flash attention on in every run, including f16, so the cache type is the only change.
- No mixed types (for example q8_0 keys with q4_0 values). They have failed with a flash-attention error on some models and may need a special CUDA build.

### 4.5 Data: Belebele

- Source: Hugging Face dataset `facebook/belebele`, files `data/eng_Latn.jsonl`, `data/hin_Deva.jsonl`, `data/hin_Latn.jsonl`. Download with `hf_hub_download(repo_id="facebook/belebele", repo_type="dataset", filename=...)`. License CC-BY-SA 4.0. Record the file SHA256s.
- Fields: `link`, `question_number`, `flores_passage`, `question`, `mc_answer1` to `mc_answer4`, `correct_answer_num` (1-indexed), `dialect`, plus a FLORES split field. Inspect the columns on load.
- Passage key: `link` plus the FLORES split field if present. Question key: passage key plus `question_number`.
- Check: the three files have the same 900 question keys and the same `correct_answer_num` for every key. Stop if not.
- Size: 488 unique passages, about 79 English words each.

---

## 5. Experiments

### Exp 0: Smoke tests and pilot (Tuesday night)

1. Save `llama-server --version` to `results/raw/build.txt`.
2. For each candidate model, start llama-server with `-ngl 99 -fa on -c 8192 -ctk q4_0 -ctv q4_0 -np 1`. Check `/health`. Check the log shows q4_0 for K and V, flash attention on, and n_swa 0. Send one request and save the raw JSON response. Stop the server.
3. Determinism check at f16: send the same prompt twice in a fresh server, then once more after a cache hit. Compare `top_logprobs`. Small differences are possible, because logits are not guaranteed to be bit-identical across batch sizes when the prompt cache is reused. Write down what you see; the null reruns in Exp 2 and Exp 3 measure this properly.
4. Pilot: 100 eng_Latn and 100 hin_Deva short Belebele questions per model at f16, using the Exp 3 code. Apply selection rule 5. Record seconds per question to size Exp 3.
5. Write the final model list into `configs/experiment.yaml` and tick the status in CLAUDE.md.

### Exp 1: Cost (RQ1)

**1.1 Tokens.** For each model, call `/tokenize` on every passage, question and option in each script, with `add_special` false. Save per-passage counts. Compute, per model and script: tokens per own word, premium versus English, and t_ew. Also build every long-condition prompt (Exp 3) and count its tokens, to set the server context size.

**1.2 KV bytes per token.** Read the GGUF metadata with the `gguf` package: `block_count`, `attention.head_count_kv`, `attention.key_length`, `attention.value_length` (fall back to `embedding_length / head_count`). Then

    B_tok(kv) = n_layer × n_head_kv × (key_length + value_length) × b(kv)
    b(f16) = 2 bytes, b(q8_0) = 34/32 bytes, b(q4_0) = 18/32 bytes per value

Check it against the KV buffer size printed at server startup for `-c 8192` under each cache type. They should agree within 2%.

**1.3 Capacity.**

    EEW per GiB of KV cache = 2^30 / (B_tok × t_ew)

For the 8 GB scenario: load the model with a small context, read VRAM used with nvidia-smi, then free = total VRAM minus used minus a 0.3 GiB margin. Max tokens = free / B_tok. Max EEW = max tokens / t_ew. Check one point by starting the server at that context size. Include llama31_8b here (cost only; no accuracy runs needed).

**1.4 Speed.** llama-bench per model and cache type, with matched types only. Use three separate calls, because llama-bench runs every combination of the `-ctk` and `-ctv` lists:

    llama-bench -m MODEL -ngl 99 -fa 1 -ctk T -ctv T -p 512 -n 128 -d 0,4096,16384 -r 3 -o csv

Convert tokens per second to EEW per second by dividing by t_ew.

**1.5 Real time to first token.** In the Exp 3 long runs, record `timings.prompt_n` and `timings.prompt_ms` for the first question of each group (the full prefill of about 40 articles). Report seconds per 1,000 EEW for each script.

**1.6 Optional CPU-only laptop.** llama-bench with `-ngl 0 -t <physical cores>`, one model, f16 and q8_0, depths 0 and 4096. Plugged in, performance power mode.

Outputs: `results/tables/tokens.csv`, `prompt_lengths.csv`, `kv_bytes.csv`, `capacity.csv`, `bench_gpu.csv`, `bench_cpu.csv`, `ttft.csv`.

### Exp 2: Fidelity with KL divergence (RQ2)

**Text.** `data/text/{script}.txt` holds all 488 passages in one fixed order (sorted by passage key), joined by blank lines. Same order in every script.

**Conditions.**
- **C1, matched tokens:** context 512 with 32 windows, and context 4096 with 4 windows. Same token budget in every script.
- **C2, matched content:** English at context 1024. Other scripts at context 1024 × premium(model, script), rounded up to a multiple of 256. 8 windows for every script. Each window then covers about the same English content.

Make sure each text has at least windows × context tokens (Exp 1 gives the counts).

**Runs for each (model, script, condition).**
1. Base (f16 cache):
   `llama-perplexity -m MODEL -f TEXT -c CTX --chunks K -ngl 99 -fa on --kl-divergence-base BASE.kld`
2. q8_0: the same plus `-ctk q8_0 -ctv q8_0 --kl-divergence`, reading the same BASE.kld.
3. q4_0: the same with q4_0.
4. Null: f16 again with `--kl-divergence`. This is the noise floor; expect about 0.
5. Delete BASE.kld.

Keep the full stdout of every run. Parse: mean KLD and its uncertainty, KLD percentiles, "Same top p", RMS Δp, PPL ratio, and the number of tokens scored.

**Derived.** KL per EEW = mean KLD per token × t_ew.

**Disk.** The base file holds about 2 bytes × vocabulary size per scored token (the llama.cpp README reports 37 GiB for Llama 3 on Wikitext-2). Estimate the size before each base run. If it is over 6 GB, halve the number of windows.

**Checks.** The null KL is near zero. q4_0 > q8_0 > null. If q4_0 is near zero, the cache type is not being applied: stop and fix that first.

### Exp 3: Task with Belebele (RQ3)

**Server.** One llama-server per (model, cache type):

    llama-server -m MODEL -ngl 99 -fa on -ctk T -ctv T -c CTX -np 1 --port 8089

CTX = the longest long-condition prompt for that model (from Exp 1) + 512, rounded up to a multiple of 1,024, and no more than the model's maximum. Wait for `/health` to return 200.

**Prompts.** Instructions in English, content in the target script (Belebele's own zero-shot setting also used English instructions).

Short condition:

```
Read the passage and answer the question. Choose one option.

Passage:
{flores_passage}

Question: {question}
(A) {mc_answer1}
(B) {mc_answer2}
(C) {mc_answer3}
(D) {mc_answer4}

Reply with only the letter of the correct option.
```

Long condition:

```
Below are {n} short articles. Read them and answer a question about one of them. Choose one option.

[Article 1]
{passage}

[Article 2]
{passage}

...

[Article {n}]
{passage}

Question about Article {k}: {question}
(A) {mc_answer1}
(B) {mc_answer2}
(C) {mc_answer3}
(D) {mc_answer4}

Reply with only the letter of the correct option.
```

**Scoring.**
1. `POST /apply-template` with the user message gives the prompt. Check that it ends with the assistant header; add it if missing.
2. Append `Answer: (`.
3. `POST /completion` with `n_predict` 1, `n_probs` 50, `temperature` 0, `cache_prompt` true, fixed seed.
4. From `completion_probabilities[0].top_logprobs`, map each token to a letter by stripping spaces and brackets and upper-casing. Keep A, B, C, D. Combine variants of the same letter with log-sum-exp. The prediction is the best letter. If no letter appears, mark the question invalid: it counts as wrong, and we report the invalid rate.

**Long-condition groups.** Shuffle the 488 passages with the fixed seed. Split them into 12 groups of 40 or 41. Number the articles 1 to n in shuffled order. Use the same groups and order for every script, model and cache type. Ask each group's questions in a fixed order (by article number, then `question_number`), so the cached prefix is reused and the batch pattern is the same in every config.

**Per-question record** in `results/raw/belebele/{model}_{kv}_{script}_{cond}.jsonl`: question key, condition, group, article position k, tokens between the gold article and the question (from `/tokenize`), gold letter, predicted letter, the four letter logprobs, margin between the top two letters, invalid flag, `prompt_n`, `prompt_ms`.

**Runs.** 3 models × 3 cache types × 3 scripts × 2 conditions = 54 runs. Plus one f16 rerun in a fresh server for every (model, script, condition) = 18 null runs, which give the flip noise floor.

**Size.** Use the pilot timings. As a rough guess, a short run is 900 prompts of a few hundred tokens, and a long run is 12 long prefills plus 900 short suffixes thanks to prefix reuse. Check this guess against the pilot before Wednesday's schedule.

### Exp 4 (stretch): fixed-budget trade-off (RQ4)

Only if Exp 1 to 3 are done by Wednesday 18:00. With llama31_8b on the 8 GB card, build a long Hindi prompt that fits only with a quantized cache. Compare (a) q4_0 with all articles against (b) f16 with as many articles as fit, always keeping the gold article. Score only the questions whose article is present in both.

---

## 6. Analysis plan

**Metrics.**
- Accuracy with Wilson 95% intervals.
- Flips versus f16: share of questions whose correctness changes. Also the answer-change rate (any change of letter).
- Noise floor: the same metrics for the f16 rerun.
- Paired test: McNemar exact test on right/wrong pairs versus f16 (`scipy.stats.binomtest` on the discordant pairs).
- DiD: Δ(script) = metric(kv) − metric(f16) on the same questions; DiD = Δ(Hindi script) − Δ(English). 95% interval by cluster bootstrap over passages: 10,000 resamples, fixed seed, keeping all questions of each sampled passage.
- Multiple testing: Holm correction over the 6 primary tests (3 models × 2 Hindi scripts, q4_0, long condition, flips).
- KL: per-token mean with the tool's uncertainty; per EEW by multiplying by t_ew.
- Secondary: accuracy and flips against the token distance between the gold article and the question, per script (binned plot, and a logistic regression if time allows).

**Rules.** Report every planned number, including nulls. Anything added after seeing the results is labelled exploratory.

---

## 7. Figures and tables

Six pages fit about three figures and three small tables. Keep figures vector (PDF), readable in grayscale, with the same color for each script throughout.

- **Table I. Models.** Parameters, vocabulary size, layers, KV heads, head size, KV bytes per token at f16, weight file size, t_ew and premium for each script.
- **Fig. 1 (the hook).** EEW of context per GiB of KV cache for each model, script and cache type, with a dashed line at English with f16. Add the 8 GB scenario numbers for llama31_8b in the caption or a small panel.
- **Fig. 2. Fidelity.** KL per EEW under condition C2 (matched content) for q8_0 and q4_0, by script and model, with the null floor shown.
- **Table II. Task.** Belebele accuracy at f16 (short and long), then the change in accuracy and the flip rate under q8_0 and q4_0, by script and model. Include the null flip floor.
- **Fig. 3. DiD.** Hindi minus English, with 95% intervals, per model and cache type (forest plot).
- **Table III (small). Speed.** Prefill and decode EEW per second at depths 0 and 16,384, and the measured seconds to first token for one 40-article prompt.

---

## 8. Paper outline (6 pages, IEEE two-column)

Fill every number from `results/tables/`. Never type a number from memory.

- **Title, abstract, index terms.** Check MPCON's abstract limit; aim for 150 to 200 words.
- **I. Introduction (0.7 page).** Local models on laptops and 8 GB GPUs. Memory sets context. The Hindi token premium. KV cache quantization as the one-line fix in llama.cpp and Ollama. The question. Three contributions. Headline numbers.
- **II. Background and related work (0.6 page).** A. The KV cache and llama.cpp's q8_0 and q4_0 blocks. B. The token tax (Petrov 2023, Ahia 2023, Arimbur 2026, Pramod 2026). C. Quantization across languages (Marchisio 2024, Soualhi 2026). D. KV compression methods and across languages (KVQuant, KIVI, KV-CoRE). E. Measuring damage with flips and KL (Dutta 2024).
- **III. Method (1.2 pages).** A. Hardware and software. B. Models (Table I). C. Data: Belebele in three scripts. D. Cache settings. E. Metrics: cost, fidelity, task. F. Long-context construction. G. Statistics.
- **IV. Results (2 pages).** A. Context cost (Fig. 1, Table III). B. Fidelity (Fig. 2). C. Task accuracy and flips (Table II, Fig. 3). D. Trade-off, only if Exp 4 ran.
- **V. Discussion and practical guidance (0.5 page).** What a Hindi user on an 8 GB machine should set. Tokenizer choice versus cache type. Devanagari versus romanized input.
- **VI. Limitations (0.25 page).** Three small models and one 8B model for cost. One GPU. Belebele is translated, formal text. Romanized Hindi here is annotators' transliteration, not natural Hinglish. Multiple-choice scoring, not free generation (Marchisio found automatic metrics understate damage). English instructions. llama.cpp-specific block formats.
- **VII. Conclusion (0.15 page).**
- **References (0.5 page, about 14 entries).**

**Abstract skeleton.** Replace every [bracket] with a number from `results/tables/`.

> Many people in India now run language models on their own laptops, where memory sets how much text a model can read. For the same content, Hindi needs [X] to [Y] times as many tokens as English on the open models we test, so a Hindi user gets less context from the same hardware. Quantizing the KV cache to 8 or 4 bits, a one-line setting in llama.cpp and Ollama, stores about 1.9 or 3.6 times as many tokens in the same memory. We measure what this costs. On an 8 GB consumer GPU, with [three] open models and the parallel Belebele benchmark in English, Hindi in Devanagari and romanized Hindi, we find [cost result], [fidelity result] and [task result]. [One-sentence takeaway for Hindi users.] We release code and per-question outputs.

**Key messages** (keep every section pointed at these):
1. Same content, more tokens: the Hindi premium on each model.
2. A quantized cache buys back [X] of that context.
3. What it costs in fidelity and answers: [result].
4. Practical advice for Hindi users on 8 GB machines.

---

## 9. Timeline to the deadline (IST)

### Tuesday 8 December

| Time | Work |
|---|---|
| 20:00 to 21:00 | Phase 0: download the llama.cpp CUDA build, set up Python, download the GGUFs and Belebele. `git init` and commit this plan. |
| 21:00 to 22:00 | Write `common.py`, `00_check_env.py`, `01_prepare_belebele.py`, `02_tokens.py`. |
| 22:00 to 23:00 | Exp 0 smoke tests and pilots. Fix the model list. |
| 23:00 to 00:30 | Exp 1 tokens, KV bytes, capacity. Start llama-bench. Write `05_kl.py` and start KL runs for the first model if all checks pass. |

### Wednesday 9 December

| Time | Work |
|---|---|
| 08:00 to 12:00 | Finish Exp 2 for all models. Write `06_belebele.py`. |
| 12:00 to 18:00 | Exp 3: all 54 runs plus 18 null reruns. Write `07_analysis.py` while they run. |
| 18:00 to 22:00 | Analysis, tables, figures. Freeze results: git commit and tag `results-v1`. |
| 22:00 to 24:00 | Draft section III (Method). It is the most mechanical part. |

### Thursday 10 December

| Time | Work |
|---|---|
| 08:00 to 13:00 | Write Results, Introduction, Related work, Discussion, Limitations, Abstract. |
| 13:00 to 16:00 | Finishing checklist (section 13). Compile. Check 6 pages, fonts, figures in grayscale. |
| 16:00 to 18:00 | Submit on CMT. Download the submitted PDF and check it. |
| After 18:00 | Buffer. |

---

## 10. Risks and cut rules

### Cut rules (decide by the clock, not by hope)

- **Pilot fails selection rule 5 for a model:** swap in Gemma-3-4B-it (with memory measured from logs) or drop to two models.
- **Wednesday 12:00, Exp 2 not finished:** keep C2 (matched content) and drop C1 at context 4096.
- **Wednesday 18:00, Exp 3 not finished:** first drop hin_Latn from the long condition, then drop the model whose premium sits in the middle.
- **Wednesday 22:00:** results are frozen. No new runs on Thursday.

### Risks

- **Everything is null.** Then the paper reports a measured null with tight intervals. The guidance becomes: q8_0 (and perhaps q4_0) is safe for Hindi too, so turn it on and get about 1.9 (or 3.6) times the context. That is still useful.
- **q4_0 KL near the null floor.** The cache type is not being applied. Check flash attention and the startup log before anything else.
- **Nondeterminism from prompt-cache reuse.** The null reruns measure it. Keep the request order and batch pattern identical across configs.
- **Hindi or romanized Hindi near chance for a model.** Keep that model and script in Exp 1 and Exp 2, drop it from Exp 3.
- **Disk fills up.** Halve the KL windows and delete base files right after use.
- **Server fails at long context.** Lower CTX to what the prompts need; check VRAM with nvidia-smi.
- **Reviewer asks why only small models.** The cost table includes an 8B model; say so in Limitations.
- **Reviewer raises KIVI's point about multiple-choice tasks.** Exp 2 shows directly whether cache errors reach the next-token distribution.

---

## 11. Repo layout and script specs

```
mpcon2027-kv-hindi/
  CLAUDE.md                 working rules and status for Claude Code
  PLAN.md                   this file
  configs/experiment.yaml   models, cache types, paths, seeds
  data/                     Belebele files, built prompts, KL texts
  models/                   GGUF files (gitignored)
  scripts/                  numbered scripts, run in order
  results/raw/              logs, raw JSON, per-question JSONL
  results/tables/           CSV files the paper uses
  results/kld/              temporary KL base files (gitignored, deleted after use)
  figures/                  PDF figures for the paper
  paper/main.tex            IEEE conference skeleton
  paper/refs.bib            checked references
```

Every script: reads `configs/experiment.yaml`; skips outputs that already exist unless `--force`; writes a JSON sidecar next to each output (section 12); logs to `results/raw/logs/`; stops with a clear message on any failed check.

| Script | Does | Writes | Done when |
|---|---|---|---|
| `common.py` | Config loading, SHA256, run metadata, start and stop llama-server, wait for `/health`, `/tokenize`, `/apply-template`, `/completion`, parse the KV lines of the server log | (library) | Unit-tested on one model |
| `00_check_env.py` | Finds the three llama.cpp binaries, prints versions, runs nvidia-smi, checks Python packages | `results/raw/env.json`, `build.txt` | All found |
| `01_prepare_belebele.py` | Downloads the three JSONL files, checks alignment, builds normalized records, KL texts and long-condition groups | `data/belebele/{script}.jsonl`, `data/text/{script}.txt`, `data/long_groups.json` | 900 keys match in all three scripts |
| `02_tokens.py` | Token counts for passages, questions, options and full prompts, per model and script | `tokens_per_passage.csv`, `tokens.csv`, `prompt_lengths.csv` | Every model and script covered |
| `03_kv_capacity.py` | KV bytes per token from GGUF metadata, checked against server logs; VRAM after load; capacity | `kv_bytes.csv`, `capacity.csv` | Formula and log agree within 2% |
| `04_bench.py` | llama-bench per model and cache type; converts to EEW per second | `bench_gpu.csv`, `bench_cpu.csv` | All rows present |
| `05_kl.py` | Exp 2 base, q8_0, q4_0 and null runs; deletes base files | `kl.csv` plus raw stdout | Null near zero, q4_0 > q8_0 |
| `06_belebele.py` | Exp 3 short and long runs; options `--model --kv --scripts --conds --pilot N --rerun` | per-question JSONL, `ttft.csv` | 900 records per run, invalid rate reported |
| `07_analysis.py` | Accuracy, flips, McNemar, DiD with cluster bootstrap, Holm, KL per EEW | `task_summary.csv`, `did.csv`, `kl_summary.csv` | Every planned number present |
| `08_figures.py` | Figures 1 to 3 | `figures/*.pdf` | Readable in grayscale |

---

## 12. Reproducibility record

Each run writes a JSON sidecar with:
- date and time, machine (CPU, GPU, driver, OS);
- llama.cpp build string;
- the full command line;
- model repo, file name and SHA256;
- cache types, flash attention setting, context size, windows, seed;
- dataset file SHA256s;
- git commit of the scripts.

Keep `results/raw/` untouched. Tables are always regenerated from it.

---

## 13. Submission and finishing checklist

### MPCON format

- [ ] IEEE conference template (IEEEtran, conference mode). Check the required paper size on CMT.
- [ ] At most 6 pages, references included unless the call says otherwise.
- [ ] Check whether review is single-blind or double-blind; set the author block to match.
- [ ] Author block: name, AKTU Lucknow, email. At most 6 authors.
- [ ] Fonts embedded, no Type 3 fonts, figures readable when printed.
- [ ] All text in your own words; quotes marked (plagiarism check).
- [ ] Track: Intelligent Systems & AI.
- [ ] Submitted on CMT; confirmation email received; submitted PDF saved.

### Finishing checklist

- [ ] **Simple language pass.** Short sentences. Define every term the first time.
- [ ] **Reference check.** Every `\cite` key exists in `paper/refs.bib`. Every DOI resolves to the right paper (title, first author, year). Entries marked "not read in full" are read, or the claim goes.
- [ ] **Claim-backing pass.** Keep `paper/claims.csv` with one row per number or claim: sentence, source file, cell or reference. Every claim about prior work matches that paper.
- [ ] **AvoidAIWriting pass.** Load `D:\AvoidAIWriting\SKILL.md` (or `SKILL.full.md`), apply it to the whole paper, and note what changed.
- [ ] **No em dashes or en dashes as punctuation** anywhere in the paper.
- [ ] **Novelty check.** A quick search for "KV cache quantization" with Hindi, Indic or multilingual on alphaXiv and Google Scholar, so the "to our knowledge" sentence stays true.

---

## 14. After MPCON

- More Indic languages from Belebele, including the other romanized variants (Bengali, Urdu, Nepali).
- Indic-tokenizer models (Sarvam) as a low-premium contrast.
- Energy per word on laptops, plugged in and on battery.
- Refusal behaviour under quantized caches in Hindi and Hinglish (ties to the safety work).
- Free-form generation with human ratings, since Marchisio et al. found automatic metrics understate damage.
- A longer journal version.

---

## 15. References

DOIs checked on 8 December 2026. All DOIs resolved. Full BibTeX in `paper/refs.bib`.

| Key | Reference | DOI | Status |
|---|---|---|---|
| petrov2023tokenizers | Petrov, La Malfa, Torr, Bibi. Language Model Tokenizers Introduce Unfairness Between Languages. NeurIPS 2023. | [10.48550/arXiv.2305.15425](https://doi.org/10.48550/arXiv.2305.15425) | read |
| ahia2023languages | Ahia et al. Do All Languages Cost the Same? Tokenization in the Era of Commercial Language Models. EMNLP 2023, pp. 9904 to 9923. | [10.18653/v1/2023.emnlp-main.614](https://doi.org/10.18653/v1/2023.emnlp-main.614) | **not read in full** |
| arimbur2026indic | Arimbur, Ghosh, Sam. The Indic Token Tax in 2026. arXiv preprint 2611.13058. | [10.48550/arXiv.2611.13058](https://doi.org/10.48550/arXiv.2611.13058) | read |
| pramod2026efficiency | Pramod. Efficiency Measured in English: Tokeniser Coverage Bounds Small Language Models on Indic Scripts. arXiv preprint 2610.24818. | [10.48550/arXiv.2610.24818](https://doi.org/10.48550/arXiv.2610.24818) | read |
| marchisio2024quantization | Marchisio et al. How Does Quantization Affect Multilingual LLMs? Findings of EMNLP 2024, pp. 15928 to 15947. | [10.18653/v1/2024.findings-emnlp.935](https://doi.org/10.18653/v1/2024.findings-emnlp.935) | read |
| soualhi2026quantization | Soualhi. The Multilingual Quantization Tax: Structural Collapse and Typological Fragility in Edge SLMs. arXiv preprint 2608.09941. | [10.48550/arXiv.2608.09941](https://doi.org/10.48550/arXiv.2608.09941) | read |
| hooper2024kvquant | Hooper et al. KVQuant: Towards 10 Million Context Length LLM Inference with KV Cache Quantization. NeurIPS 2024. | [10.48550/arXiv.2401.18079](https://doi.org/10.48550/arXiv.2401.18079) | read |
| liu2024kivi | Liu et al. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. ICML 2024 (PMLR 235). | [10.48550/arXiv.2402.02750](https://doi.org/10.48550/arXiv.2402.02750) | read |
| chen2026kvcore | Chen et al. KV-CoRE: Benchmarking Data-Dependent Low-Rank Compressibility of KV-Caches in LLMs. arXiv preprint 2602.05929. | [10.48550/arXiv.2602.05929](https://doi.org/10.48550/arXiv.2602.05929) | read |
| dutta2024accuracy | Dutta, Krishnan, Kwatra, Ramjee. Accuracy is Not All You Need. arXiv 2407.09141. Check for a NeurIPS 2024 version. | [10.48550/arXiv.2407.09141](https://doi.org/10.48550/arXiv.2407.09141) | read |
| bandarkar2024belebele | Bandarkar et al. The Belebele Benchmark: a Parallel Reading Comprehension Dataset in 122 Language Variants. ACL 2024, pp. 749 to 775. | [10.18653/v1/2024.acl-long.44](https://doi.org/10.18653/v1/2024.acl-long.44) | relevant sections read |
| nllb2022 | NLLB Team. No Language Left Behind: Scaling Human-Centered Machine Translation. arXiv 2207.04672. Cite only as the source of FLORES-200. | [10.48550/arXiv.2207.04672](https://doi.org/10.48550/arXiv.2207.04672) | **not read in full** |
| llamacpp | llama.cpp, https://github.com/ggml-org/llama.cpp (cite the build used) | none | software |
| ollamafaq | Ollama FAQ, K/V cache quantization, https://github.com/ollama/ollama/blob/main/docs/faq.md | none | documentation |
| disentangle2026kvlowres | Disentangle-Lab, kv-cache-low-resources, https://github.com/Disentangle-Lab/kv-cache-low-resources | none | README only |

The 2026 arXiv papers are preprints, not peer reviewed. Say so in the text where it matters.
