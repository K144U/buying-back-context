# Reference audit (9 Dec 2026)

Checked with the paper-done `refcheck.py` (Crossref by DOI), the arXiv API (for arXiv DOIs, which Crossref does not hold) and the publishers' pages. Content claims rest on the reading notes in PLAN.md section 3 (read 8 Dec 2026) unless noted.

| Key | Checked against | Result | Fixed | How the paper uses it |
|---|---|---|---|---|
| petrov2023tokenizers | arXiv 2305.15425 | title, 4 authors match | none | up to 15x token gap; unequal tokenization raises cost and latency |
| ahia2023languages | Crossref 10.18653/v1/2023.emnlp-main.614 | title, authors, pages 9904 to 9923 match | none | general mention only (NOT READ IN FULL: no specific finding cited) |
| arimbur2026indic | arXiv 2611.13058 | title, 3 authors match | none | Hindi 1.57x (GPT-4o), 4.43x (Qwen2.5); 9 tokenizers, 25 languages; preprint |
| pramod2026efficiency | arXiv 2610.24818 | title, author match | none | TinyLlama 2,048 window: 1,528 vs 307 words; preprint |
| marchisio2024quantization | Crossref 10.18653/v1/2024.findings-emnlp.935 | title, authors, pages match | none | non-Latin scripts lose more; automatic metrics understate |
| soualhi2026quantization | arXiv 2608.09941 | title, author match | none | 4-bit weights, 8 languages incl. Hindi; preprint |
| hooper2024kvquant | arXiv 2401.18079 | title, 7 authors match | none | per-channel keys before RoPE, outliers; English-heavy evaluation |
| liu2024kivi | arXiv 2402.02750 | title, 8 authors match | none | 2-bit cache, keys per channel, values per token |
| chen2026kvcore | arXiv 2602.05929 | title, 9 authors match | none | low-rank KV compression across languages, none Indic; non-English less sensitive |
| disentangle2026kvlowres | GitHub URL | answers 200 | none | low-rank KV compression for low-resource languages (README only) |
| dutta2024accuracy | arXiv 2407.09141 (journal_ref: NeurIPS 2024 proceedings) | matches | changed from arXiv misc to NeurIPS 2024 inproceedings | flips and KL as metrics |
| bandarkar2024belebele | Crossref 10.18653/v1/2024.acl-long.44 | title, authors, pages 749 to 775 match | none | 900 questions, 122 variants, romanized Hindi by transliteration |
| nllb2022 | arXiv 2207.04672 | title, NLLB Team match | none | source of FLORES-200 only (NOT READ IN FULL) |
| llamacpp | GitHub URL | answers 200 | added build b12977 to the note | software; q8_0 and q4_0 block formats |
| ollamafaq | https://docs.ollama.com/faq | old URL (github .../docs/faq.md) returned 404; new page has the section "How can I set the quantization type for the K/V cache?" with f16, q8_0 (about 1/2 memory, very small precision loss) and q4_0 (about 1/4 memory, small-medium loss, more noticeable at higher context sizes) | URL updated | paraphrase of the FAQ; Ollama offers f16, q8_0, q4_0 |

Cited keys missing from the bib: none. Bib entries never cited: none.

Not done in this pass: re-reading the abstracts of the 2026 preprints (the claims rest on the 8 Dec reading notes). The novelty sentence ("to our knowledge ... first") rests on the 8 Dec search in PLAN.md section 3; re-run on 9 Dec 2026 (arXiv abstract search and web search), nothing new found. Ollama FAQ rechecked on 9 Dec 2026: unchanged.
