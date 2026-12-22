#!/usr/bin/env bash
# track 3 (surprise): zero-backbone full-mode grounded LLM glossing + Grounded Pairwise A/B judge (Sakha + Shughni)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1

STAGES=${STAGES:-"prep llm package"}
REPO=${REPO:-data_st2027/st2027_repo/data}
SP=$REPO/surprise
S=${S:-data_surprise}
P=${P:-exp/track3}
DS_MODEL=${DS_MODEL:-deepseek/deepseek-v4-pro}
KM_MODEL=${KM_MODEL:-moonshotai/kimi-k3.1-pro}

has() { [[ " $STAGES " == *" $1 "* ]]; }
mkdir -p "$P/st_Sakha" "$P/st_Shughni" "$P/cache"

if has prep; then
	python -m src.prep_data track3 --repo "$REPO" --out "$S"
	python -m src.evidence sakha-fst --csv "$SP/sakha_test.csv" "$SP/dev_sakha.csv" --out "$S/ev_sakha.jsonl"
fi

if has llm; then
	# Sakha (English translation, yakutmorph FST evidence + PolyGloss pool)
	for pair in "ds:$DS_MODEL" "kimi:$KM_MODEL"; do
		tag=${pair%%:*}; mdl=${pair#*:}
		python -m src.llm_regloss --mode full --lang Sakha --metalang English \
			--rows "$SP/sakha_test.csv" --pool "$S/sakha_pool.csv" --ref "$SP/dev_sakha.csv" \
			--evidence "$S/ev_sakha.jsonl" --notes notes/sakha.txt \
			--model "$mdl" --cache "$P/cache/${tag}.jsonl" --out "$P/st_Sakha/${tag}.csv"
		python -m src.llm_regloss --mode full --lang Shughni --metalang Russian \
			--rows "$SP/shughni_test.csv" --pool "$SP/dev_shughni.csv" --ref "$SP/dev_shughni.csv" \
			--notes notes/shughni.txt \
			--model "$mdl" --cache "$P/cache/${tag}.jsonl" --out "$P/st_Shughni/${tag}.csv"
	done
	python -m src.llm_combine --mode pairwise --lang Sakha --metalang English \
		--a "$P/st_Sakha/ds.csv" --b "$P/st_Sakha/kimi.csv" \
		--pool "$S/sakha_pool.csv" --ref "$SP/dev_sakha.csv" --evidence "$S/ev_sakha.jsonl" --notes notes/sakha.txt \
		--model "$DS_MODEL" --cache "$P/cache/judge.jsonl" --out "$P/st_Sakha/final.csv"
	python -m src.llm_combine --mode pairwise --lang Shughni --metalang Russian \
		--a "$P/st_Shughni/ds.csv" --b "$P/st_Shughni/kimi.csv" \
		--pool "$SP/dev_shughni.csv" --ref "$SP/dev_shughni.csv" --notes notes/shughni.txt \
		--model "$DS_MODEL" --cache "$P/cache/judge.jsonl" --out "$P/st_Shughni/final.csv"
fi

if has package; then
	python -m src.evaluate package --test "$SP/sakha_test.csv" --parts "$P/st_Sakha/final.csv" \
		--out "$P/sakha_submission.csv" --zip "$P/predictions_sakha.zip"
	python -m src.evaluate package --test "$SP/shughni_test.csv" --parts "$P/st_Shughni/final.csv" \
		--out "$P/shughni_submission.csv" --zip "$P/predictions_shughni.zip"
fi
