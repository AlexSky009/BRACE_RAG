# Data sources and local use

Use the fixed snapshots below. The reconstruction commands are in the repository README, the standalone package and Supplement S1. Each benchmark is credited in the manuscript. Both this repository and its numerical supplement distribute the original code, numerical feature arrays and derived scores without benchmark questions, passage text, per-question answer strings or model weights. Model names and revisions appear in Table S6.

| Dataset | Project and citation | Scope of published terms |
|---|---|---|
| HotpotQA | [Yang et al., 2018](https://hotpotqa.github.io/) | The project identifies CC BY-SA 4.0 for the data and processed Wikipedia. |
| 2WikiMultiHopQA | [Ho et al., 2020](https://github.com/Alab-NII/2wikimultihop) | The project repository displays Apache 2.0. Check separate terms for source texts and mirrors. |
| MuSiQue | [Trivedi et al., 2022](https://github.com/StonyBrookNLP/musique) | The project displays CC BY 4.0. |
| TriviaQA | [Joshi et al., 2017](https://nlp.cs.washington.edu/triviaqa/) | The University of Washington states that it does not own copyright in the underlying questions or documents. The [mirror](https://huggingface.co/datasets/mandarjoshi/trivia_qa) lists the license as unknown. |

Section 3.1 details filtering, passage selection, segmentation and shuffling. The source providers retain their applicable terms. This release grants no additional redistribution rights. Consult the provider before sharing locally reconstructed texts. To run split-level text audits or fresh model decoding locally, obtain the datasets directly from the pinned sources below using `python 02_BRACE_RAG_Source_Code/experiments/step1_prepare_datasets.py`.

The primary generator uses the [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE). Obtain model weights from the corresponding providers. Keep locally reconstructed splits, `*_meta.jsonl` unit text files, generated answers and provenance logs in your local working directory and outside public redistribution.

## Pinned inputs for local reconstruction

| Dataset | Source snapshot | Original project |
|---|---|---|
| HotpotQA | [hotpotqa/hotpot_qa](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab) | [HotpotQA](https://hotpotqa.github.io/) |
| 2WikiMultiHopQA | [framolfese/2WikiMultihopQA](https://huggingface.co/datasets/framolfese/2WikiMultihopQA/tree/fe713bfbd1afbca1a65246741a75890405d56a3a) | [2WikiMultiHopQA](https://github.com/Alab-NII/2wikimultihop) |
| MuSiQue | [dgslibisey/MuSiQue](https://huggingface.co/datasets/dgslibisey/MuSiQue/tree/c8f4f8c9465fb69d31a8eae894c3fd509c4ca321) | [MuSiQue](https://github.com/StonyBrookNLP/musique) |
| TriviaQA | [mandarjoshi/trivia_qa](https://huggingface.co/datasets/mandarjoshi/trivia_qa/tree/0f7faf33a3908546c6fd5b73a660e0f8ff173c2f) | [TriviaQA](https://nlp.cs.washington.edu/triviaqa/) |

Use the source providers' terms for each snapshot. Public access to a file does not establish permission to republish third-party text. Keep reconstructed benchmark text, per-question predictions and model caches outside any redistributed release.
