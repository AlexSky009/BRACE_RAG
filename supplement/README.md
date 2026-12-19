# BRACE-RAG numerical supplement

[Tables S1–S11 and prompts (Markdown)](Supplement.md) · [Tables S1–S11 (PDF)](Supplement.pdf) · [Data sources](DATA_SOURCES.md)

## Results and source files

| Analysis | Source | Scope |
|---|---|---|
| Archived scores and replay | Repository, `verification/per_question_metrics.csv` | 1600 questions per path, original controls on 400 |
| Extended controls and budgets | `scores.csv`, `analyse.py`, `extend_controls.py` | 1600 questions including the original 400 |
| Official LLMLingua-2 comparison | `scores.csv`, `official.py`, `official_decode.py`, `requirements-extra.txt` | 400 questions (100 per dataset) |
| Passage overlap & sentence mapping | `groups.csv`, `sensitivity.py`, `support_overlap.py`, `evidence.py` | Within-dataset components, shared dev passages, sentence coords |
| BM25 retrieval | `retrieval.csv`, `analyse_retrieval.py`, `retrieval.py`, `retrieval_extension.py`, `verify_retrieval.py` | 150 pilot plus 1050 additional pairs, 1200 total |
| Matched MMR & rank comparisons | `comparators.csv`, `compare.py`, `matched_mmr.py`, `collect_comparators.py` | Figure 2 and Table S11 (1600 questions) |
| Question-level changes and latency | `paired.py`, `scores.csv`, `retrieval.csv`, `timing.csv` | Tables S9 and S10 |

Run `python paired.py` from this directory with NumPy installed. The script prints the comparator, pair count, gains, ties, losses and mean F1 difference, followed by the run number, faster count, B2 and BRACE-RAG medians, median paired saving and interval endpoints in milliseconds. F1 differences within 1e-9 percentage points count as ties. Timing rows identify the dataset, one-based position, method and run. Prompt and output lengths count tokens. Times cover preparation and the full post-retrieval request. Preserve row order for seeded resampling. Run 2 repeats run 1 on the same 40 questions.

The 150 retrieval pairs in `scores.csv` are already included in `retrieval.csv`. Do not add them again. The archived feature files do not establish the exact encoder revisions used to create them.

## Verify the numerical release

Run in this directory using Python 3.12 and NumPy (verified with NumPy 2.5.5 and 2.3.5):

```bash
shasum -a 256 -c SHA256SUMS
python analyse.py scores.csv > recomputed.json
cmp summary.json recomputed.json
python sensitivity.py scores.csv groups.csv > sensitivity-check.json
cmp sensitivity.json sensitivity-check.json
python analyse_retrieval.py retrieval.csv scores.csv groups.csv > retrieval-check.json
cmp retrieval.json retrieval-check.json
python compare.py > comparisons-check.json
cmp comparisons.json comparisons-check.json
python paired.py
rm -f recomputed.json sensitivity-check.json retrieval-check.json comparisons-check.json
```

[Standalone download](BRACE-RAG-reproduction.zip) includes the numerical checks, plotting code and scripts to rebuild the splits from the providers. The ZIP SHA-256 is `cb9f6e4f0da060b297003ff76cc51c3186feeba2f1459b5f4c55fff2b83f019a`. Extract it into a separate directory before checking its internal manifest (`shasum -a 256 -c SHA256SUMS`). All supplementary experiment scripts (`retrieval.py`, `retrieval_extension.py`, `official.py`, `official_decode.py`, `extend_controls.py`, `evidence.py`, `support_overlap.py`, `collect.py`, `collect_retrieval.py`, `check_score.py`, `check_splits.py`, `verify_retrieval.py`, `requirements-extra.txt`) are also unpacked directly in this directory for inspection. The numerical checks require no model weights, benchmark text or individual predictions.

## Regenerate supplementary predictions from a local checkout

From the repository root, use Python 3.12 on Apple Silicon with Metal. Install the Qwen, BGE and MeetingBank model snapshots in Table S6 and cache the provider datasets. The official classifier also needs the `cl100k_base` tiktoken encoding. Follow the upstream terms in [DATA_SOURCES.md](DATA_SOURCES.md). Keep all generated outputs private.

```bash
python -m pip install -r requirements.txt -r supplement/requirements-extra.txt
python 02_BRACE_RAG_Source_Code/experiments/step1_prepare_datasets.py
python supplement/check_splits.py 01_Recombined_Datasets
bash run_revision.sh --decode
```

Change into the private run directory printed on success. The following commands use its own `verification/` files, including B10, B2, BRACE-RAG and the three controls. Use a fresh output directory for every run.

```bash
set -e
S="$PWD/supplement"
O="$(mktemp -d)"
test -s verification/provenance.jsonl
python "$S/evidence.py" "$O/annotations.json"
python "$S/extend_controls.py" "$O"
python "$S/retrieval.py" "$O"
python "$S/official.py" "$O"
python "$S/official_decode.py" "$O"
python "$S/collect.py" "$O" "$O/annotations.json" "$O/scores.csv"
python "$S/analyse.py" "$O/scores.csv" > "$O/summary.json"
python "$S/matched_mmr.py" "$O"
python "$S/collect_comparators.py" "$O" > "$O/comparators.csv"
cmp "$S/comparators.csv" "$O/comparators.csv"
```

For the additional 1050 retrieval cases run `python "$S/retrieval_extension.py" "$O"` followed by `python "$S/collect_retrieval.py" "$O" > "$O/retrieval.csv"`. To check top-10 support recall without decoding, run `python supplement/verify_retrieval.py 01_Recombined_Datasets supplement/retrieval.csv` from the repository root after reconstructing the splits. Hardware, batch composition and model revisions can affect regenerated predictions. Inspect any differences before interpreting comparisons.
