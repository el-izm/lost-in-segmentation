#!/usr/bin/env bash
# track 1 (existing_set): MODE=rehearsal|final, SCALE=9|21, Stage 1 backbone + Stage 2 Strict Consensus (tau=0.3)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
cd "$ROOT" || exit 1
source "$ROOT/scripts/common.sh"

[ -f exp/STOP ] && exit 0
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=${GPU:-0}
DEVICE=${DEVICE:-cuda:0}
MODE=${MODE:-final}
SCALE=${SCALE:-21}
STAGES=${STAGES:-"train infer llm package"}
ST_LANGS=${ST_LANGS:-"Gitksan Lezgi Natugu Nyangbo Ainu"}
ST_DEV=${ST_DEV:-data_st2027/dev.csv}
ST_TEST=${ST_TEST:-data_st2027/existing_set_test.csv}
GIT_DICT=${GIT_DICT:-data_dict/dict_gitksan.csv}
DS_MODEL=${DS_MODEL:-deepseek/deepseek-v4-pro}
KM_MODEL=${KM_MODEL:-moonshotai/kimi-k3.1-pro}
FOLDS=${FOLDS:-5}
FT_LR=${FT_LR:-5e-4}

if [ "$SCALE" = "21" ]; then
	SEG_SEEDS="42 1 2 3 4 5 6"
	SC_SEEDS="42 1 2 3 4"
	JK_REPS="jk:0:42 jk2:1:1 jk3:2:2 jk4:3:3"
	R2G_FLAG=""
else
	SEG_SEEDS="42 1 2"
	SC_SEEDS="42 1 2"
	JK_REPS="jk:0:42 jk2:1:1"
	R2G_FLAG="--r2g"
fi
BASE_SEEDS="42 1 2"

if [ "$MODE" = "rehearsal" ]; then
	DF=${DF:-data_final_reh}; M=${M:-exp/models_final_reh}; L=${L:-exp/logs_final_reh}; P=${P:-exp/track1_reh_${SCALE}}; IN_CSV="$ST_DEV"
else
	DF=${DF:-data_final}; M=${M:-exp/models_final}; L=${L:-exp/logs_final}; P=${P:-exp/track1_${SCALE}}; IN_CSV="$ST_TEST"
fi

has() { [[ " $STAGES " == *" $1 "* ]]; }
seg_ep() {
	if [ "$MODE" = "final" ] && [ "$1" = "Gitksan" ]; then
		case "$2" in conv-d4) echo 13;; conv-caps) echo 52;; conv-caps-r5) echo 45;; esac; return
	fi
	case "$1:$2" in
		Gitksan:conv-d4) echo 17;; Gitksan:conv-caps) echo 70;; Gitksan:conv-caps-r5) echo 61;;
		Lezgi:conv-d4) echo 54;; Lezgi:conv-caps) echo 59;; Lezgi:conv-caps-r5) echo 58;;
		Natugu:conv-d4) echo 55;; Natugu:conv-caps) echo 79;; Natugu:conv-caps-r5) echo 82;;
		Nyangbo:conv-d4) echo 33;; Nyangbo:conv-caps) echo 48;; Nyangbo:conv-caps-r5) echo 53;;
		Ainu:conv-d4) echo 29;; Ainu:conv-caps) echo 26;; Ainu:conv-caps-r5) echo 38;;
	esac
}
fold_ep() {
	if [ "$MODE" = "final" ] && [ "$1" = "Gitksan" ]; then
		case "$2" in conv-d4) echo 13;; *) echo 1;; esac; return
	fi
	case "$1:$2" in
		Gitksan:conv-d4) echo 17;; Gitksan:*) echo 1;;
		Lezgi:conv-d4) echo 36;; Lezgi:conv-caps) echo 37;; Lezgi:conv-caps-r5) echo 39;;
		Natugu:conv-d4) echo 47;; Natugu:conv-caps) echo 62;; Natugu:conv-caps-r5) echo 59;;
		Nyangbo:conv-d4) echo 31;; Nyangbo:conv-caps) echo 43;; Nyangbo:conv-caps-r5) echo 45;;
		Ainu:conv-d4) echo 32;; Ainu:conv-caps) echo 38;; Ainu:conv-caps-r5) echo 39;;
	esac
}
sc_ep() {
	[ "$MODE" = "final" ] && [ "$1" = "Gitksan" ] && { echo 5; return; }
	case "$1" in Gitksan) echo 6;; Lezgi) echo 5;; Natugu) echo 6;; Nyangbo) echo 4;; Ainu) echo 12;; esac
}
jk_ep() {
	[ "$MODE" = "final" ] && [ "$1" = "Gitksan" ] && { echo 4; return; }
	case "$1" in Gitksan) echo 5;; Lezgi) echo 4;; Natugu) echo 4;; Nyangbo) echo 5;; Ainu) echo 5;; esac
}

HEADS="conv-d4:linear:3 conv-caps:caps:3 conv-caps-r5:caps:5"
mkdir -p "$M/st_multi" "$L/st_multi" "$P"

if has train; then
	job "$L/prep.log" "prepared: $MODE" python -m src.prep_data track1 --mode "$MODE" --out "$DF" --langs $ST_LANGS
	wait_done "$L/prep.log" "prepared: $MODE" || exit 1
	for lang in $ST_LANGS; do
		mkdir -p "$M/st_$lang" "$L/st_$lang"
		for hspec in $HEADS; do
			IFS=: read -r hname hkind r_it <<< "$hspec"
			ep=$(seg_ep "$lang" "$hname")
			for s in $SEG_SEEDS; do
				job "$L/st_$lang/seg_${hname}_s$s.log" "saved ->" python -m src.train segmenter \
					--input "$DF/$lang" --head "$hkind" --routing-iters "$r_it" --fixed-epochs --lr-schedule wsd \
					--epochs "$ep" --device "$DEVICE" --train-seed "$s" --out "$M/st_$lang/seg_${hname}_s$s.safetensors"
			done
		done
	done

	ins=$(for l in $ST_LANGS; do echo "$DF/$l"; done)
	for s in $SC_SEEDS; do
		job "$L/st_multi/tagger_multi_s$s.log" "saved ->" python -m src.train tagger \
			--input $ins --lang-mode emb --fixed-epochs --lr-schedule wsd --epochs 12 \
			--device "$DEVICE" --train-seed "$s" --out "$M/st_multi/tagger_multi_s$s.safetensors"
	done
	for s in $SC_SEEDS; do
		wait_done "$L/st_multi/tagger_multi_s$s.log" "saved ->" || exit 1
		for lang in $ST_LANGS; do
			job "$L/st_$lang/tagger_multi-ft_s$s.log" "saved ->" python -m src.train tagger \
				--input "$DF/$lang" --init "$M/st_multi/tagger_multi_s$s.safetensors" --extend-vocab \
				--lr "$FT_LR" --fixed-epochs --lr-schedule wsd50 --epochs "$(sc_ep "$lang")" \
				--device "$DEVICE" --train-seed "$s" --out "$M/st_$lang/tagger_multi-ft_s$s.safetensors"
		done
	done

	for rep in $JK_REPS; do
		IFS=: read -r J JS SS <<< "$rep"
		JK="${DF}_${J}" NJ="${DF}_n${J}" MJ="${M}_${J}" LJ="${L}_${J}"
		for lang in $ST_LANGS; do
			mkdir -p "$MJ/st_$lang" "$LJ/st_$lang"
			job "$LJ/st_$lang/split.log" "heldout" python -m src.jackknife split --data "$DF/$lang" --out "$JK" --folds "$FOLDS" --seed "$JS"
			wait_done "$LJ/st_$lang/split.log" "heldout" || exit 1
			for f in $(seq 0 $((FOLDS - 1))); do
				for hspec in $HEADS; do
					IFS=: read -r hname hkind r_it <<< "$hspec"
					job "$LJ/st_$lang/f${f}_seg_$hname.log" "saved ->" python -m src.train segmenter \
						--input "$JK/fold$f/$lang" --head "$hkind" --routing-iters "$r_it" --fixed-epochs --lr-schedule wsd \
						--epochs "$(fold_ep "$lang" "$hname")" --device "$DEVICE" --train-seed "$SS" \
						--out "$MJ/st_$lang/f${f}_seg_$hname.safetensors"
				done
			done
		done
	done

	for rep in $JK_REPS; do
		IFS=: read -r J JS SS <<< "$rep"
		JK="${DF}_${J}" NJ="${DF}_n${J}" MJ="${M}_${J}" LJ="${L}_${J}"
		for lang in $ST_LANGS; do
			wait_done "$L/st_$lang/tagger_multi-ft_s42.log" "saved ->" || exit 1
			for f in $(seq 0 $((FOLDS - 1))); do
				for hname in conv-d4 conv-caps conv-caps-r5; do wait_done "$LJ/st_$lang/f${f}_seg_$hname.log" "saved ->" || exit 1; done
				job "$LJ/st_$lang/f${f}_heldout.log" "DEV MER" python -m src.backbone \
					--input "$JK/fold$f/$lang/heldout.csv" --data "$JK/fold$f/$lang" --device "$DEVICE" \
					--out "$JK/fold$f/$lang/seg.csv" --hybrid none --copy-tau 0 \
					--tagger "$M/st_$lang/tagger_multi-ft_s42.safetensors" \
					--segmenter "$MJ/st_$lang/f${f}_seg_conv-caps.safetensors" "$MJ/st_$lang/f${f}_seg_conv-caps-r5.safetensors" "$MJ/st_$lang/f${f}_seg_conv-d4.safetensors"
			done
			for f in $(seq 0 $((FOLDS - 1))); do wait_done "$LJ/st_$lang/f${f}_heldout.log" "DEV MER" || exit 1; done
			job "$LJ/st_$lang/build.log" "train_noisy.txt" python -m src.jackknife build --data "$DF/$lang" --out "$JK" --noisy "$NJ"
		done
		for lang in $ST_LANGS; do wait_done "$LJ/st_$lang/build.log" "train_noisy.txt" || exit 1; done
		ins_j=$(for l in $ST_LANGS; do echo "$NJ/$l"; done)
		for s in $BASE_SEEDS; do
			job "$L/st_multi/tagger_multi-${J}_s$s.log" "saved ->" python -m src.train tagger \
				--input $ins_j --lang-mode emb --fixed-epochs --lr-schedule wsd --epochs 9 \
				--device "$DEVICE" --train-seed "$s" --out "$M/st_multi/tagger_multi-${J}_s$s.safetensors"
			wait_done "$L/st_multi/tagger_multi-${J}_s$s.log" "saved ->" || exit 1
			for lang in $ST_LANGS; do
				job "$L/st_$lang/tagger_multi-${J}-ft_s$s.log" "saved ->" python -m src.train tagger \
					--input "$NJ/$lang" --init "$M/st_multi/tagger_multi-${J}_s$s.safetensors" --extend-vocab \
					--lr "$FT_LR" --fixed-epochs --lr-schedule wsd50 --epochs "$(jk_ep "$lang")" \
					--device "$DEVICE" --train-seed "$s" --out "$M/st_$lang/tagger_multi-${J}-ft_s$s.safetensors"
			done
		done
	done
fi

if has infer; then
	for lang in $ST_LANGS; do
		mkdir -p "$P/st_$lang"
		segs=()
		for hname in conv-caps conv-caps-r5 conv-d4; do
			for s in $SEG_SEEDS; do segs+=("$M/st_$lang/seg_${hname}_s$s"); done
		done
		rtags=()
		for s in $SC_SEEDS; do rtags+=("$M/st_$lang/tagger_multi-ft_s$s"); done
		gtags=()
		for rep in $JK_REPS; do
			J=${rep%%:*}
			for s in $BASE_SEEDS; do gtags+=("$M/st_$lang/tagger_multi-${J}-ft_s$s"); done
		done
		wl="--word-lookup"; [ "$lang" = "Lezgi" ] && wl=""
		dct=(); [ "$lang" = "Gitksan" ] && [ -f "$GIT_DICT" ] && dct=(--dict "$GIT_DICT")
		python -m src.backbone --input "$IN_CSV" --data "$DF/$lang" --device "$DEVICE" \
			--out "$P/st_$lang/backbone.csv" --kbest-dump "$P/st_$lang/backbone.jsonl" \
			--hybrid unamb --copy-tau 0.3 --digits "${dct[@]}" $R2G_FLAG \
			--rerank 0.5 --rerank-agg sum --keep-clitics $wl \
			--segmenter "${segs[@]}" --rerank-tagger "${rtags[@]}" --tagger "${gtags[@]}"
	done
fi

if has llm; then
	mkdir -p "$P/cache"
	for lang in $ST_LANGS; do
		if [ "$lang" = "Nyangbo" ]; then
			cp "$P/st_$lang/backbone.csv" "$P/st_$lang/strict.csv"
			continue
		fi
		python -m src.llm_regloss --mode regloss --lang "$lang" --rows "$P/st_$lang/backbone.csv" \
			--dump "$P/st_$lang/backbone.jsonl" --pool "$DF/$lang/train.txt" --tau 0.3 \
			--model "$DS_MODEL" --cache "$P/cache/ds.jsonl" --out "$P/st_$lang/ds.csv"
		python -m src.llm_regloss --mode regloss --lang "$lang" --rows "$P/st_$lang/backbone.csv" \
			--dump "$P/st_$lang/backbone.jsonl" --pool "$DF/$lang/train.txt" --tau 0.3 \
			--model "$KM_MODEL" --cache "$P/cache/kimi.jsonl" --out "$P/st_$lang/kimi.csv"
		python -m src.llm_combine --mode strict --base "$P/st_$lang/backbone.csv" \
			--a "$P/st_$lang/ds.csv" --b "$P/st_$lang/kimi.csv" --out "$P/st_$lang/strict.csv"
	done
fi

if has package; then
	parts=()
	for lang in $ST_LANGS; do
		[ -f "$P/st_$lang/strict.csv" ] && parts+=("$P/st_$lang/strict.csv") || parts+=("$P/st_$lang/backbone.csv")
	done
	python -m src.evaluate package --test "$IN_CSV" --parts "${parts[@]}" --out "$P/submission.csv" --zip "$P/predictions.zip"
fi
