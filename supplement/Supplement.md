# BRACE-RAG · Supplement S1

## Table S1. Paired comparison with ranking

Each pair uses identical unit scores. The ranking control chooses the prefix of 1–16 units nearest to the rendered BRACE-RAG length for that question. It requires that reference length. Differences are BRACE-RAG minus ranking, computed before rounding. The 95% intervals are pointwise percentile intervals from 10,000 question-level paired bootstrap draws (seed 20261202). All subgroup estimates are exploratory. The combined rows reuse the questions above.

| Dataset | Pairs | BRACE-RAG F1 (%) | Ranking F1 (%) | Difference (points) | 95% CI |
|---|---:|---:|---:|---:|---:|
| HotpotQA | 400 | 63.95 | 62.09 | 1.86 | [−0.18, 3.96] |
| 2WikiMultiHopQA | 400 | 48.69 | 49.93 | −1.24 | [−4.13, 1.83] |
| MuSiQue | 400 | 34.98 | 34.33 | 0.65 | [−2.19, 3.57] |
| TriviaQA | 400 | 72.49 | 69.94 | 2.55 | [−0.22, 5.29] |
| Three multi-hop datasets | 1200 | 49.21 | 48.78 | 0.42 | [−1.16, 1.94] |
| All datasets | 1600 | 55.03 | 54.07 | 0.95 | [−0.40, 2.31] |

## Table S2. Context budgets for 1600 questions

| Policy | Selector target | 18% gain rule | Final cap enforced | Overruns |
|---|---|---|---|---:|
| Main | 220–540, dynamic | Yes | No | 423 |
| A5 | 340 | No | No | 680 |
| Fixed 340 | 340 | Yes | No | 467 |
| Hard dynamic | 220–540, dynamic | Yes | Yes | 0 |
| Hard 256 | 256 | Yes | Yes | 0 |
| Hard 384 | 384 | Yes | Yes | 0 |
| Hard 512 | 512 | Yes | Yes | 0 |

After three selections, all policies stop if the next marginal gain is nonpositive. A5 alone disables the additional threshold of 18% of the first gain. A5 is an archived ablation reported in the manuscript. Its individual scores are outside this supplement. The separate budget sweep uses 400 questions and varies both bounds. Its nominal 340 condition has bounds of 221 and 459. All lengths count only the rendered context, excluding the question, chat template and generated answer.

## Table S3. Main configuration

| Component | Setting | Selection basis |
|---|---|---|
| Dense encoder | BGE-small-en-v1.5, 128 query and 160 unit tokens | Fixed encoder settings |
| Reranker | BGE-reranker-base, 192 tokens per pair | Fixed encoder settings |
| Shortlist | Up to 36 units, 27 initial places and up to 9 bridge additions | Fixed heuristic |
| Cross, dense, lexical weights | 0.74, 0.182, 0.078 | Development search |
| Bridge coefficient | 0.46 | Development search |
| Redundancy coefficient | 0.35 | Development search |
| Coverage weight and pool size | 0.22, 24 | Fixed selector settings |
| Similarity threshold | 0.62 | Fixed selector setting |
| Cost offset and exponent | 16, 0.30 | Fixed selector settings |
| Entropy temperature, top scores and entropy weight | 0.16, 24, 0.55 | Fixed budget settings |
| Unit limit and early stopping | 16 units, 18% of first gain after 3 selections | Fixed selector settings |
| Main generator | 4-bit Qwen2.5-3B-Instruct, greedy, up to 16 new tokens | Evaluation configuration |

Fixed means held constant across the 24 development candidates. The four development finalists used up to 20 output tokens.

## Table S4. Passage and sentence coverage on the same 800 questions

| Question-level criterion | BRACE-RAG | Ranking | BRACE-RAG only | Ranking only | Difference (points) | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| At least one unit selected from each supporting passage | 746 | 715 | 35 | 4 | 3.88 | [2.50, 5.38] |
| All fragments selected from every supporting sentence | 656 | 658 | 42 | 44 | −0.25 | [−2.50, 2.00] |

This post hoc comparison includes the same 400 HotpotQA and 400 2WikiMultiHopQA questions in each row. The two middle “only” columns count discordant pairs. Each difference equals 100 times the difference in counts divided by 800, before rounding. We used the same paired bootstrap as in Table S1. These pointwise intervals do not test equivalence or the difference between the two effects. The 1200-question passage analysis in the manuscript also includes MuSiQue.

## Table S5. Ablation settings

| ID | Changes relative to Table S3 |
|---|---|
| A1 | Disable entity propagation and set its coefficient to zero. For pools exceeding 36 units, retain the top 36 by 0.62 times min–max scaled dense similarity plus 0.38 times min–max scaled lexical score. The grounding gate uses only the document prior. |
| A2 | Keep the original shortlist. Replace final dense and lexical calibration with clipping at zero from below. Disable the grounding gate and neighbor bonuses. Retain entity propagation. |
| A3 | Pass zero lexical scores to shortlisting. Set the final lexical weight to zero and divide the two remaining base weights by their sum (0.922). |
| A4 | Replace concave document utility with linear relevance. Set coverage and redundancy coefficients to zero. Disable cost normalization and title deduplication in token accounting and rendering. |
| A5 | Fix the target at 340 tokens and disable the 18% early stopping rule. Retain the nonpositive-gain check after three units and the 16-unit ceiling. |
| A6 | Sort units individually by descending relevance. Disable grouped ordering and title deduplication in token accounting and rendering. |
| A7 | Use raw units for shortlisting, cross-encoding and rendering. Set the document prior weight and neighbor bonus to zero. Retain the archived dense and lexical features and entity links. |

The code defining these variants is in experiments/step4_run_main_and_ablations.py under 02_BRACE_RAG_Source_Code. For 36 or fewer units, no shortlist mask is needed. The separate Fixed 340 control retains early stopping. The Descending control reorders entire groups of the original selection and retains title deduplication. These controls are distinct from A5 and A6.

## Table S6. Model snapshots

| Hugging Face repository | Revision | Evidence for version |
|---|---|---|
| mlx-community/Qwen2.5-3B-Instruct-4bit | 4f83f8f146fdf28b512a06562b671d7af4fab457 | Verification replay, including tokenizer |
| BAAI/bge-small-en-v1.5 | 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a | Verification cache |
| BAAI/bge-reranker-base | 2cfc18c9415c912f9d8155881c133215df768a70 | Verification cache |
| microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank | 5f0c82792b7ea14c6484e015b6a072009496b7f2 | External compression comparison |
| mlx-community/Qwen2.5-1.5B-Instruct-4bit | 8b403126fc14f14cfc99bb4cfa72ecbc129ea677 | Local cache only |
| mlx-community/Qwen2.5-7B-Instruct-4bit | c26a38f6a37d0a51b4e9a1eb3026530fa35d9fed | Local cache only |
| mlx-community/Llama-3.2-3B-Instruct-4bit | 7f0dc925e0d0afb0322d96f9255cfddf2ba5636e | Local cache only |

The verification replay reused stored encoder features. The expanded retrieval run used the listed primary generator and BGE snapshots. The BGE snapshots identify the verification environment and do not establish which revisions created the archived features. For the three additional generators, the model names are recorded in the historical repository in experiments/step5_run_cross_slm_and_prof.py. The cached revisions provide starting points for replication. The original cross-generator logs do not establish their exact revisions.

## Table S7. Shared supporting passages

| Dataset | Shared with development | Shared within evaluation | Components | Remaining n | Remaining Δ | Full Δ | Grouped 95% CI for full Δ |
|---|---:|---:|---:|---:|---:|---:|---:|
| HotpotQA | 2 | 4 | 398 | 398 | 7.77 | 7.73 | [3.65, 11.83] |
| 2WikiMultiHopQA | 5 | 16 | 392 | 395 | 9.45 | 9.33 | [4.62, 14.06] |
| MuSiQue | 121 | 254 | 221 | 279 | 8.75 | 7.98 | [2.87, 13.02] |

Each dataset contributes 400 evaluation questions. Both sharing columns count questions and can overlap. We matched the title and body of each annotated supporting passage after lowercasing and collapsing whitespace. The first column counts evaluation questions with a match among the 100 development questions in that dataset. The next counts those with a match to another evaluation question. TriviaQA uses alias-derived labels and is excluded.

Δ is BRACE-RAG minus full concatenation (B2) in F1 percentage points on prepared pools. Remaining Δ excludes questions with a development match. Full Δ includes all 400. In a separate check, we connected evaluation questions sharing a supporting passage and took the transitive closure, including singletons. The largest components contained 2, 2 and 8 questions, respectively. In each dataset we drew the original number of components with replacement, keeping every question in each draw. We divided the sum of paired differences by the number of sampled questions, including repeats. The interval uses the 2.5th and 97.5th percentiles of 10,000 draws with seed 20261202 reset per dataset. These post hoc checks do not address paraphrases or shared distractors.

For the 1600 ranking pairs in Table S1, the absolute context length difference averaged 10.29 tokens. The median was 6, the 95th percentile was 32 and the maximum was 290. In 29 cases it exceeded 50 tokens.

## Table S8. BM25 retrieval on all multi-hop questions

| Sample | Pairs | Hits | B2 tokens | BRACE tokens | B2 F1 (%) | BRACE F1 (%) | Δ | 95% CI |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HotpotQA | 400 | 302 | 1363.67 | 344.22 | 50.74 | 53.00 | 2.26 | [−1.71, 6.20] |
| 2WikiMultiHopQA | 400 | 181 | 1363.69 | 338.07 | 36.41 | 36.51 | 0.09 | [−3.92, 4.11] |
| MuSiQue | 400 | 72 | 1370.66 | 350.85 | 19.02 | 15.13 | −3.89 | [−6.66, −1.17] |
| Pilot | 150 | 75 | 1414.73 | 340.69 | 33.62 | 33.87 | 0.25 | [−4.50, 4.81] |
| Additional | 1050 | 480 | 1359.04 | 344.90 | 35.64 | 35.02 | −0.62 | [−2.87, 1.71] |
| All questions | 1200 | 555 | 1366.00 | 344.38 | 35.39 | 34.88 | −0.51 | [−2.58, 1.62] |
| All sources | 555 | 555 | 1316.88 | 346.22 | 54.19 | 55.73 | 1.54 | [−2.18, 5.16] |
| Missing sources | 645 | 0 | 1408.27 | 342.79 | 19.21 | 16.94 | −2.27 | [−4.51, −0.09] |

Both methods received the same ten passages retrieved for each question. B2 concatenated them in rank order. BRACE-RAG compressed them before generation. Hits count questions for which all annotated support strings appeared among the ten retrieved passages. Lengths are mean context tokens. Δ is BRACE-RAG minus B2 in F1 percentage points. Intervals are pointwise paired percentile intervals from 10,000 question-level bootstrap samples (seed 20261202).

The first three rows partition the sample by dataset. The pilot used the first 50 questions per dataset. The additional run used the remaining 350 per dataset after we had examined the pilot. The last two rows partition these same 1200 questions by retrieval outcome. No questions were dropped for retrieval failure. The groups may differ in difficulty.

On the same 1200 questions with prepared pools, the paired F1 difference was 8.35 points (95% CI [5.77, 10.88]). Subtracting this contrast from the retrieved contrast within each question gave −8.86 points (95% CI [−11.65, −6.04]). This exploratory comparison changes the pool and the feature computation path. It does not isolate the causal effect of retrieval.

As a sensitivity check, we resampled the components in Table S7 separately within each dataset, then averaged the three question-weighted means with equal weights. We used 10,000 draws from one random number stream seeded with 20261202. The grouped 95% intervals were [−2.64, 1.62] for the retrieved contrast and [−11.91, −5.85] for the change in contrast. These groups capture shared annotated supports but cannot account for every shared retrieved passage.

## Table S9. Question-level changes in F1

We compared BRACE-RAG with each control on the same questions. Higher and lower refer to the F1 score for BRACE-RAG. Equal scores do not require identical answers. The mean difference uses unrounded paired scores and is in percentage points.

| Pool and comparator | Pairs | Higher | Equal | Lower | Mean difference |
|---|---:|---:|---:|---:|---:|
| Prepared, B2 | 1600 | 298 | 1127 | 175 | +6.67 |
| Prepared, length-matched ranking | 1600 | 105 | 1418 | 77 | +0.95 |
| BM25, B2 | 1200 | 129 | 928 | 143 | −0.51 |
| All supports retrieved | 555 | 90 | 385 | 80 | +1.54 |
| Incomplete retrieval | 645 | 39 | 543 | 63 | −2.27 |

The last two rows partition the BM25 comparison according to whether the top ten passages included all annotated supporting passages. The strata may differ in difficulty. These exploratory counts do not identify a causal effect of retrieval success.

## Table S10. Paired post-retrieval latency

Each run measured the same ten questions per dataset on one laptop. All times are in milliseconds. For each question we subtracted BRACE-RAG time from B2 time before taking the median. The two path medians are shown separately.

| Run | Pairs | BRACE-RAG faster | B2 median | BRACE-RAG median | Median saving | 95% interval |
|---|---:|---:|---:|---:|---:|---:|
| Original | 40 | 40 | 745.96 | 362.29 | 392.14 | 297.96 to 487.26 |
| Repeat | 40 | 40 | 745.65 | 374.59 | 411.20 | 303.69 to 479.80 |

We sampled 40 question pairs with replacement 10,000 times per run (seed 20261202) and took the 2.5th and 97.5th percentiles of the resulting medians. The exploratory intervals describe variation across questions on this workload. The two runs reuse the same questions and are reported separately.

Run paired.py with scores.csv, retrieval.csv and timing.csv in the same directory to reproduce Tables S9 and S10.

## Table S11. Comparators at similar mean context lengths

The shared-score MMR control uses the BRACE-RAG unit scores, embeddings and renderer. At each step its criterion is 0.65 times relevance minus 0.35 times the maximum cosine similarity to a selected unit (zero for an empty set). We retained the prefix closest to 350 rendered tokens among prefixes of one to 16 units, preferring fewer units for ties. The target was chosen after observing mean BRACE-RAG length. B10 is the original entity-based ranker. The rank-only control appears in Table S1.

| Sample | Comparator | F1 (%) | Tokens | Difference | 95% CI | Higher / tied / lower |
|---|---|---|---|---|---|---|
| All | B10 | 52.38 | 355.46 | +2.64 | [0.65, 4.67] | 240 / 1165 / 195 |
| All | MMR | 53.16 | 349.60 | +1.87 | [0.22, 3.47] | 150 / 1336 / 114 |
| All | Rank | 54.07 | 348.71 | +0.95 | [−0.40, 2.31] | 105 / 1418 / 77 |
| hotpotqa | B10 | 60.64 | 354.56 | +3.31 | [−0.87, 7.35] | 64 / 287 / 49 |
| hotpotqa | MMR | 60.51 | 351.37 | +3.45 | [0.55, 6.34] | 35 / 344 / 21 |
| hotpotqa | Rank | 62.09 | 339.44 | +1.86 | [−0.18, 3.96] | 17 / 374 / 9 |
| 2wikimultihopqa | B10 | 46.26 | 354.09 | +2.43 | [−2.00, 6.92] | 63 / 283 / 54 |
| 2wikimultihopqa | MMR | 49.58 | 348.32 | −0.89 | [−4.73, 2.97] | 43 / 309 / 48 |
| 2wikimultihopqa | Rank | 49.93 | 331.79 | −1.24 | [−4.13, 1.83] | 27 / 344 / 29 |
| musique | B10 | 33.22 | 355.46 | +1.75 | [−2.31, 5.75] | 66 / 275 / 59 |
| musique | MMR | 32.03 | 349.86 | +2.95 | [−0.30, 6.22] | 41 / 334 / 25 |
| musique | Rank | 34.33 | 346.53 | +0.65 | [−2.19, 3.57] | 31 / 346 / 23 |
| triviaqa | B10 | 69.41 | 357.72 | +3.08 | [−0.59, 6.75] | 47 / 320 / 33 |
| triviaqa | MMR | 70.53 | 348.86 | +1.96 | [−0.74, 4.65] | 31 / 349 / 20 |
| triviaqa | Rank | 69.94 | 377.07 | +2.55 | [−0.22, 5.29] | 30 / 354 / 16 |

Differences are BRACE-RAG minus comparator in F1 percentage points. Counts indicate higher, tied or lower BRACE-RAG F1. Each dataset supplies 400 paired questions. The pooled row reuses all 1600. Pointwise intervals use 10,000 paired draws with seed 20261202. The exploratory MMR comparison is outside the original Holm families. Run python compare.py with scores.csv and comparators.csv to reproduce these values.

## Prompt templates

These strings correspond to SYSTEM_QA_PROMPT and build_chat_prompt in brace_rag/slm_engine.py. Strip leading and trailing whitespace from both substituted fields. Pass system and user messages in that order to the generator tokenizer with tokenize=False and add_generation_prompt=True.

### System

    You are a precise factual question-answering assistant. Answer the question concisely using ONLY the exact entity, name, number, date, or 'yes'/'no' supported by the provided context. Output ONLY the short final answer phrase with no explanation.

### User with context

    Context:
    {context}

    Question: {question}
    Short Answer:

### User without context

    Answer the following question with ONLY the concise short answer phrase (entity, date, number, or yes/no) and no explanation.

    Question: {question}
    Short Answer:
