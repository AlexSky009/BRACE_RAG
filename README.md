# BRACE-RAG

[Download the standalone reproduction package](supplement/BRACE-RAG-reproduction.zip) for the numerical checks, all seven figure sources and local split reconstruction. No repository checkout is needed. Neither this repository nor the standalone archive redistributes third-party benchmark text, per-question answer strings or model weights. Read the [source terms](supplement/DATA_SOURCES.md) before obtaining or redistributing benchmark data, and see [LICENSE](LICENSE) for code licensing terms.

BRACE-RAG selects sentence units from a supplied pool of passages before answer generation. It combines lexical and pretrained encoder scores, links entities across passages, and selects a set under a soft token target.

[Figure sources and verification](figure_sources/README.md) · [Numerical supplement](supplement/README.md) · [Acknowledgments](ACKNOWLEDGMENTS.md) · [License](LICENSE)

Run `python figure_sources/render.py` to redraw all seven figures with Matplotlib. Run `python figure_sources/check_inputs.py` to verify the numerical inputs.

## Results

At similar mean lengths on 1600 prepared pools, BRACE-RAG achieved 55.03% F1 (349.22 tokens), compared with 52.38% for entity ranking B10 (355.46 tokens) and 53.16% for shared-score MMR (349.60 tokens). The exploratory paired difference from MMR was +1.87 points [0.22, 3.47]. The difference from simple ranking was +0.95 points [−0.40, 2.31]. See [Table S11](supplement/Supplement.md) for the dataset breakdown and [reproduction instructions](supplement/README.md) for the numerical files.

The primary comparison uses 400 held-out questions each from HotpotQA, 2WikiMultiHopQA, MuSiQue and TriviaQA. With the saved encoder features, both sets of 1,600 answers were regenerated using 4-bit Qwen2.5-3B-Instruct. All 3,200 strings matched the archived predictions.

| Input | Exact match (%) | F1 (%) | Mean context tokens |
|---|---:|---:|---:|
| Full passages (B2) | 40.00 | 48.35 | 1,467.33 |
| BRACE-RAG | 46.38 | 55.03 | 349.22 |

The paired F1 difference was 6.67 points (95% bootstrap interval 4.55 to 8.83). The pools were constructed in advance. These scores do not include initial retrieval failures. The original ranking comparison covered 400 questions. Adding 300 questions per dataset brought the ranking comparison to 1600 pairs and yielded a difference of +0.95 F1 points (95% interval −0.40 to 2.31). Ranking used each realized BRACE-RAG context length as its target.

On the 1200 multi-hop questions in the evaluation (400 each from HotpotQA, 2WikiMultiHopQA and MuSiQue), the F1 difference versus full concatenation was +8.35 points with prepared pools and −0.51 points with BM25 retrieval (95% interval −2.58 to 1.62). Compression reduced retrieved context length by 74.8% on average. The indexes were built from the evaluation pools. The results do not establish performance on an independent corpus.

See the [numerical supplement](supplement/README.md) for Tables S1–S11, the extended controls, LLMLingua-2 comparison, retrieval analysis and two paired timing runs.

On 40 paired requests, median time from supplied passages to the final answer was 745.96 ms for B2 and 362.29 ms for BRACE-RAG. BRACE-RAG preprocessing alone took a median of 119.64 ms. The test laptop was an Apple M6 MacBook Pro with 32 GB of unified memory.

## Verify the results (Linux & macOS)

Clone this repository and run from its root. Use Python 3.12 and a C++17 compiler. The pinned NumPy and SciPy require at least Python 3.12. MLX is installed only on Apple Silicon macOS. On Linux use Bash and g++ for numerical checks. Native Windows and other Python versions have not been tested.

### 1. Instant text-free verification (no dataset or model downloads needed)

```bash
git clone <repository-url>
cd <repository-dir>
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
shasum -a 256 -c verification/SHA256SUMS   # or: sha256sum -c verification/SHA256SUMS
bash run_revision.sh
python figure_sources/render.py
```

This compiles `exact.cpp` (`.dylib` on macOS, `.so` on Linux), runs the unit test suite, verifies all checksums and paired bootstrap statistics in `supplement/`, validates all figure inputs against `verification/`, and redraws all seven figures locally.

### 2. Full split-level proxy sweep & C++ exhaustive search audit (Linux & macOS)

To reconstruct the deterministic benchmark splits locally from the pinned upstream Hugging Face snapshots (verified against SHA-256 checksums in `01_Recombined_Datasets/dataset_split_manifest.json`) and run the 24-setting Dev-400 proxy sweep (`development.py`) plus the 104,898,785-subset C++ exhaustive restricted optimization and passage-ID source coverage audit (`audit.py`) against the archived numerical encoder arrays (`*_arrays.npz`):

```bash
python 02_BRACE_RAG_Source_Code/experiments/step1_prepare_datasets.py
python supplement/check_splits.py 01_Recombined_Datasets
bash run_revision.sh
```

The reference manifest is never regenerated. A separate generated_manifest.json records the rebuild. With splits present, run_revision.sh also reconstructs metadata using the Qwen tokenizer. Its cached-feature mode follows the historical anaphora rules, excluding the later race and district prefixes. This mode does not create B7 inputs.

Locally reconstructed `.jsonl` files contain third-party benchmark text and are ignored by `.gitignore` so they remain strictly local.

### 3. Fresh MLX decoding (Apple Silicon macOS)

After step 2 above, run `bash run_revision.sh --decode` with the cached generator and BGE models listed below. It creates a new private directory under `.runs/`, prints its absolute path, and forces fresh BRACE-RAG, B2, B10, control and stress predictions. It checks their IDs and scores after timing and decoding. Use the resulting directory for [supplementary predictions](supplement/README.md). Keep these directories private.

Both shell entry points use the active Python environment. With no arguments they use the numerical verification path, regardless of old prediction caches. Replay match counts in stats.json compare F1 and context lengths. Comparing answer strings requires the original private logs. Stress context hashes are recomputed when splits are present. Answer-change flags and extensions.json are archived inputs.

For a separate historical multi-model experiment on Apple Silicon, use `bash reproduce_pipeline.sh --rerun-slm` with the four generators and the MeetingBank token classifier available. This regenerates B7 inputs with `--meta-only --with-b7` and forces new predictions. Use `--full-recompute` to re-encode too. Steps 4 and 5 use historical numbering. Their tables 2–6 correspond to the ablation, cross-model, stress, profiling and optimization experiments. Component estimates from step 5 must not be cited as the paired timings in manuscript Table 9. Use timing_probe.py and supplement/timing.csv for those measurements.


- `01_Recombined_Datasets` stores [`dataset_split_manifest.json`](01_Recombined_Datasets/dataset_split_manifest.json) with split counts and reference SHA-256 digests; run `step1_prepare_datasets.py` to reconstruct the three split `.jsonl` files locally under upstream benchmark terms.
- `02_BRACE_RAG_Source_Code` contains the BRACE-RAG implementation, baseline comparators, experiment entry points and unit tests.
- `03_Experimental_Outputs` contains numerical encoder feature arrays (`feature_shards/*_arrays.npz`) and the calibrated hyperparameter manifest (`logs/dev_400_calibrated_config.json`).
- `supplement` contains the text-free numerical supplement (`scores.csv`, `comparators.csv`, `retrieval.csv`, `groups.csv`, `timing.csv`), supplementary reproduction scripts (extended controls, official LLMLingua-2 check, BM25 retrieval, sentence support mapping), `Supplement.md`/`Supplement.pdf` (Tables S1–S11), and the standalone `BRACE-RAG-reproduction.zip`.
- [per_question_metrics.csv](verification/per_question_metrics.csv) stores text-free per-question EM, F1 and context token counts across all main baselines (B1–B10 + BRACE-RAG), ablations (A1–A7), budget curves, sensitivity grid settings, cross-SLM runs, stress tests and paired controls, enabling [analysis.py](analysis.py) and [diagnostics.py](diagnostics.py) to recompute [stats.json](verification/stats.json) and [diagnostics.json](verification/diagnostics.json) directly from scratch without third-party text.
- [profile.jsonl](verification/profile.jsonl) records text-free single-request milliseconds, token counts, F1 scores and MLX peak allocations (excluding separate PyTorch encoders).
- [stress_check.jsonl](verification/stress_check.jsonl) compares reconstructed context SHA-256 hashes across stress caps.
- [audit.py](audit.py) and [exact.cpp](exact.cpp) check 200 restricted problems with up to 20 units against exhaustive C++ enumeration.

## Additional checks against the original annotations

In the private directory printed after a successful `bash run_revision.sh --decode`, run `python extend.py` with access to the provider snapshots. It computes sentence-fragment retention, full-alias TriviaQA rescoring, the strict 20-passage stress subset and restricted search ratios from the new run. Differences from the archived results are possible.

The decoding environment used the following model snapshots:

| Model | Snapshot |
|---|---|
| mlx-community/Qwen2.5-3B-Instruct-4bit | 4f83f8f146fdf28b512a06562b671d7af4fab457 |
| BAAI/bge-small-en-v1.5 | 5c38ec7c405ec4b44b94cc5a9bb96e735b38267a |
| BAAI/bge-reranker-base | 2cfc18c9415c912f9d8155881c133215df768a70 |
