#!/usr/bin/env bash
# track 2 (new_set): 9S/3R=G neural backbone + Grounded Pairwise (Japhug tau=0.5, 4 small langs tau=0.85; Table 3)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1
source "$ROOT/scripts/common.sh"

DEVICE=${DEVICE:-cuda:0}
STAGES=${STAGES:-"infer llm package"}
NS_LANGS=${NS_LANGS:-"Japhug Tsou Amis Even Mukri"}
REPO=${REPO:-data_st2027/st2027_repo/data}
IN_CSV=${IN_CSV:-$REPO/phase_3/new_set/new_set_test.csv}
NS5R=${NS5R:-data_ns5r}
M=${M:-hf_models/track2}
DICT_DIR=${DICT_DIR:-data_dict}
P=${P:-exp/track2}
DS_MODEL=${DS_MODEL:-deepseek/deepseek-v4-pro}
KM_MODEL=${KM_MODEL:-moonshotai/kimi-k3.1-pro}
JAPHUG_TAU=${JAPHUG_TAU:-0.5}
JAPHUG_RULE=${JAPHUG_RULE:-pairwise}
SEEDS="42 1 2"

has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p "$P/cache"

if has infer; then
	for lang in $NS_LANGS; do
		mkdir -p "$P/st_$lang"
		segs=()
		for hname in conv-caps conv-caps-r5 conv-d4; do
			for s in $SEEDS; do segs+=("$M/st_$lang/seg_${hname}_s$s"); done
		done
		tags=()
		for s in $SEEDS; do tags+=("$M/st_$lang/tagger_ft_s$s"); done
		wl="--word-lookup"; [[ "$lang" == "Even" || "$lang" == "Mukri" ]] && wl=""
		dct=()
		[ "$lang" = "Mukri" ] && [ -f "$DICT_DIR/dict_mukri.csv" ] && dct=(--dict "$DICT_DIR/dict_mukri.csv" --dict-key mukri)
		[ "$lang" = "Even" ] && [ -f "$DICT_DIR/dict_even.csv" ] && dct=(--dict "$DICT_DIR/dict_even.csv" --dict-key even)
		python -m src.backbone --input "$IN_CSV" --data "$NS5R/$lang" --device "$DEVICE" \
			--out "$P/st_$lang/backbone.csv" --kbest-dump "$P/st_$lang/backbone.jsonl" \
			--hybrid unamb --copy-tau 0.3 --rerank 0.5 --rerank-agg sum --clean-pause $wl "${dct[@]}" \
			--segmenter "${segs[@]}" --tagger "${tags[@]}"
	done
fi

if has llm; then
	for lang in $NS_LANGS; do
		notes=()
		low=$(echo "$lang" | tr '[:upper:]' '[:lower:]')
		[ "$lang" != "Japhug" ] && [ -f "notes/${low}.txt" ] && notes=(--notes "notes/${low}.txt")
		ev=()
		[ "$lang" != "Japhug" ] && [ -f "$DICT_DIR/ev_${low}.jsonl" ] && ev=(--evidence "$DICT_DIR/ev_${low}.jsonl")
		if [ "$lang" = "Japhug" ]; then
			tau="$JAPHUG_TAU"; rule="$JAPHUG_RULE"; extra_flags=()
		else
			tau=0.85; rule=pairwise; extra_flags=(--allow-gloss-only --min-inv-strict 80)
		fi
		python -m src.llm_regloss --mode regloss --lang "$lang" --rows "$P/st_$lang/backbone.csv" \
			--dump "$P/st_$lang/backbone.jsonl" --pool "$NS5R/$lang/train.txt" --tau "$tau" --clean-pause \
			"${notes[@]}" "${ev[@]}" "${extra_flags[@]}" --model "$DS_MODEL" --cache "$P/cache/ds.jsonl" --out "$P/st_$lang/ds.csv"
		python -m src.llm_regloss --mode regloss --lang "$lang" --rows "$P/st_$lang/backbone.csv" \
			--dump "$P/st_$lang/backbone.jsonl" --pool "$NS5R/$lang/train.txt" --tau "$tau" --clean-pause \
			"${notes[@]}" "${ev[@]}" "${extra_flags[@]}" --model "$KM_MODEL" --cache "$P/cache/kimi.jsonl" --out "$P/st_$lang/kimi.csv"
		if [ "$rule" = "strict" ]; then
			python -m src.llm_combine --mode strict --base "$P/st_$lang/backbone.csv" \
				--a "$P/st_$lang/ds.csv" --b "$P/st_$lang/kimi.csv" --update-seg --out "$P/st_$lang/final.csv"
		else
			python -m src.llm_combine --mode pairwise --lang "$lang" --base "$P/st_$lang/backbone.csv" \
				--a "$P/st_$lang/ds.csv" --b "$P/st_$lang/kimi.csv" --pool "$NS5R/$lang/train.txt" --clean-pause \
				"${notes[@]}" "${ev[@]}" --model "$DS_MODEL" --cache "$P/cache/judge.jsonl" --out "$P/st_$lang/final.csv"
		fi
	done
fi

if has package; then
	parts=()
	for lang in $NS_LANGS; do parts+=("$P/st_$lang/final.csv"); done
	python -m src.evaluate package --test "$IN_CSV" --parts "${parts[@]}" --out "$P/submission.csv" --zip "$P/predictions.zip"
fi
