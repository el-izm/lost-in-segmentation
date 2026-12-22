#!/usr/bin/env bash
# external blind test (Nivkh): 9S/3R/6G neural backbone + R2g + Stage 2 grounded LLM routing (tau=0.5)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1

DEVICE=${DEVICE:-cuda:0}
STAGES=${STAGES:-"infer llm"}
DATA_DIR=${DATA_DIR:-data_niv_final/Nivkh}
IN_CSV=${IN_CSV:-data_niv/test.csv}
M=${M:-hf_models/nivkh}
P=${P:-exp/nivkh}
DS_MODEL=${DS_MODEL:-deepseek/deepseek-v4-pro}
KM_MODEL=${KM_MODEL:-moonshotai/kimi-k3.1-pro}
SEEDS="42 1 2"

has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p "$P/cache"

if has infer; then
	segs=()
	for hname in conv-caps conv-caps-r5 conv-d4; do
		for s in $SEEDS; do segs+=("$M/seg_${hname}_s$s"); done
	done
	rtags=()
	for s in $SEEDS; do rtags+=("$M/tagger_bilstm_s$s"); done
	gtags=()
	for J in jk jk2; do
		for s in $SEEDS; do gtags+=("$M/tagger_bilstm-${J}_s$s"); done
	done
	python -m src.backbone --input "$IN_CSV" --data "$DATA_DIR" --device "$DEVICE" \
		--out "$P/backbone.csv" --kbest-dump "$P/backbone.jsonl" \
		--hybrid unamb --copy-tau 0.3 --copy-lang ru --digits --r2g \
		--rerank 0.5 --rerank-agg sum --word-lookup \
		--segmenter "${segs[@]}" --rerank-tagger "${rtags[@]}" --tagger "${gtags[@]}"
fi

if has llm; then
	for pair in "ds:$DS_MODEL" "kimi:$KM_MODEL"; do
		tag=${pair%%:*}; mdl=${pair#*:}
		python -m src.llm_regloss --mode regloss --lang Nivkh --metalang Russian --gloss-lang Russian \
			--rows "$P/backbone.csv" --dump "$P/backbone.jsonl" --pool "$DATA_DIR/train.txt" --tau 0.5 \
			--gold "$IN_CSV" --model "$mdl" --cache "$P/cache/${tag}.jsonl" --out "$P/${tag}.csv"
	done
	python -m src.llm_combine --mode strict --base "$P/backbone.csv" \
		--a "$P/ds.csv" --b "$P/kimi.csv" --gold "$IN_CSV" --out "$P/strict.csv"
	python -m src.llm_combine --mode pairwise --lang Nivkh --metalang Russian --gloss-lang Russian \
		--base "$P/backbone.csv" --a "$P/ds.csv" --b "$P/kimi.csv" --pool "$DATA_DIR/train.txt" \
		--gold "$IN_CSV" --model "$DS_MODEL" --cache "$P/cache/judge.jsonl" --out "$P/pairwise.csv"
fi
