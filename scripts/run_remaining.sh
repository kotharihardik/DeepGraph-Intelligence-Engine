#!/bin/zsh
# Resumable evaluation pipeline. Every stage skips work already saved, so this
# can be stopped (Ctrl-C / pkill) and re-run at any time.
#   nohup scripts/run_remaining.sh > results/pipeline_stages.log 2>&1 &
P="$(cd "$(dirname "$0")/.." && pwd)"
cd "$P"
unload() { curl -s localhost:11434/api/generate -d '{"model":"llama3","keep_alive":0}' >/dev/null; sleep 5; }

echo "=== STAGE hotpotqa main $(date)"
python3 -m evaluation.run_eval --dataset hotpotqa --num 200 \
  --systems graphfusion,gf_no_graph,dense_rag,bm25_rag,closed_book,full_context >> results/hotpotqa_eval.log 2>&1

echo "=== STAGE ablations $(date)"
if [ ! -f results/hotpotqa/retrieval_ablations.json ]; then
  unload
  python3 -m evaluation.retrieval_eval --dataset hotpotqa --part eval --num 200 \
    --configs graphfusion,no_kg,no_span,no_drg,no_graph,no_chain,no_graph_no_chain,dense_only,bm25_only \
    --out results/hotpotqa/retrieval_ablations.json > results/hotpotqa_retrieval_ablations.log 2>&1
fi

echo "=== STAGE musique $(date)"
python3 -m evaluation.run_eval --dataset musique --num 100 \
  --systems graphfusion,gf_no_graph,dense_rag,closed_book,full_context >> results/musique_eval.log 2>&1

echo "=== STAGE legacy v1 $(date)"
if [ ! -f results/hotpotqa/legacy_v1.jsonl ]; then
  unload
  (cd baselines/legacy_v1 && python3 hotpot_dataset.py --dataset "$P/data/hotpot_dev_distractor_v1.json" \
      --level hard --num 100) > results/legacy_v1_run.log 2>&1
  python3 -m evaluation.import_legacy >> results/legacy_v1_run.log 2>&1
fi

echo "=== STAGE judge + report $(date)"
for d in hotpotqa musique; do
  python3 -m evaluation.rescore --dataset $d >> results/judge.log 2>&1
  python3 -m evaluation.judge --dataset $d >> results/judge.log 2>&1
  python3 -m evaluation.report --dataset $d > /dev/null 2>&1
done
unload
echo "=== ALL DONE $(date)"
