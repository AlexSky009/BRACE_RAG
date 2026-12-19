# Called from the release root. Keep all new model outputs outside the archive.
new_run() {
  mkdir -p .runs
  local dest
  dest=$(mktemp -d "$PWD/.runs/$1.XXXXXXXX")
  echo "Private run directory: $dest"
  mkdir -p "$dest/03_Experimental_Outputs/feature_shards" "$dest/verification"
  cp -R 01_Recombined_Datasets 02_BRACE_RAG_Source_Code figure_sources supplement "$dest/"
  cp -R 03_Experimental_Outputs/logs "$dest/03_Experimental_Outputs/"
  cp 03_Experimental_Outputs/feature_shards/*.npz "$dest/03_Experimental_Outputs/feature_shards/"
  cp ./*.py exact.cpp "$dest/"
  cp verification/{per_question_metrics.csv,stats.json,stress_check.jsonl} "$dest/verification/"
  cd "$dest"
  export PYTHONPATH="$PWD/02_BRACE_RAG_Source_Code"
}
