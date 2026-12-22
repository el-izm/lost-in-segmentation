# Lost in Segmentation

Code for the `Lost in Segmentation` system from the [Field Matters 2027 shared task on automatic interlinear glossing](https://github.com/field-matters/ST2027) (Tracks 1–3) and an external held-out Nivkh split.

## Results

Mean morpheme error rate (MER, lower is better) across languages and word-level macro segmentation F1 on the shared-task test sets and Nivkh:

| Split | Languages | Stage 1 (neural) | Stage 2 (LLM) | Glossing MER | Seg. F1 |
|---|---|---|---|---|---|
| Track 1 (`existing_set`) | Gitxsan, Lezgian, Natügu, Nyangbo, Hokkaido Ainu | `21S / 5R / 12G` (base: `9S / 3R / 6G`) | Strict consensus ($\tau=0.3$; Nyangbo skipped) | `22.70%` (4/9) | `85.39%` (1/9) |
| Track 2 (`new_set`) | Japhug, Tsou, Amis, Even, Mukri Kurdish | `9S / 3R=G` (+3 PolyGloss relatives) | Strict on Japhug ($\tau=0.75$); pairwise judge on 4 small languages ($\tau=0.85$) | `26.52%` (3/9) | `86.25%` (1/9) |
| Track 3 (`surprise`) | Sakha, Shughni | None ($2$ dev rows) | Full-sentence prompting + pairwise judge | `29.40%` (1/9) | `79.64%` |
| Nivkh (held-out test) | Nivkh ($123$ sentences) | `9S / 3R / 6G` + `R2g` (`37.30%` MER) | Kimi-K3.1-Pro ($\tau=0.5$): `34.10%` (`33.67%` pairwise) | `-3.20` pp vs. Stage 1 | -- |

## Pipeline

1. **Stage 1 (`src/encoders.py`, `src/models.py`, `src/jackknife.py`, `src/backbone.py`, `src/rules.py`):**
   - Character-level segmenters (`S`): sentence character convolutions + BiLSTM + self-attention with three boundary heads (`conv-d4` linear, `conv-caps` 3-iteration capsules, `conv-caps-r5` 5-iteration capsules).
   - Glossers (`R`, `G`): sentence character BiLSTM + morpheme mean pooling + 2-layer intra-word Transformer. Clean glossers (`R`) rerank up to $2^4=16$ candidate segmentations where segmenters disagree; 5-fold jackknife glossers (`G`) trained on predicted boundaries produce the final gloss probabilities.
   - Four lexical rules: unambiguous training morphemes (`unamb`), translation lemma copy (`C1` at $c(m) < 0.3$, plus optional batch shared-lemma vote `R2g`), numeric digits (`digits`), and translation-filtered dictionary lookup (`R5`).
2. **Stage 2 (`src/llm_regloss.py`, `src/llm_combine.py`, `src/evidence.py`):**
   - Words with $\min_{m\in w} c(m) < \tau$ are marked with `??` in a JSON prompt containing $k=8$ retrieved examples, corpus grammatical tags, dictionary or FST hints, and short grammar notes (`notes/`).
   - Validated outputs from `DeepSeek-V4-Pro` and `Kimi-K3.1-Pro` are combined either by exact word agreement (`--mode strict`, used when Stage 1 MER $\le 30\%$) or by an A/B judge prompt with alternating option order (`--mode pairwise`, used when Stage 1 MER $> 35\%$).

## Files

```text
lost-in-segmentation/
├── src/
│   ├── text.py          # graphemes, N>/N</N= parser, surface projection, pause cleaning, lemmatizer
│   ├── encoders.py      # ConvTaggerEncoder and SentenceCharBiLSTM
│   ├── models.py        # Segmenter, CapsSegmenter, SegmentTagger, safetensors save/load
│   ├── dataset.py       # PyTorch Lightning DataModule and multilingual sampling
│   ├── train.py         # CLI for segmenter and glosser training
│   ├── jackknife.py     # 5-fold split and character-overlap target alignment
│   ├── rules.py         # post-glossing lexical rules and LOO >= 95% lookup check
│   ├── backbone.py      # Stage 1 inference, k=4 reranking, and kbest JSONL dump
│   ├── evidence.py      # dictionary / yakutmorph FST hints and batched zh/ru->en translation
│   ├── llm_client.py    # OpenAI-compatible client with flock JSONL cache
│   ├── llm_regloss.py   # Stage 2 re-glossing, Track 3 full mode, and zero/few-shot probe
│   ├── llm_combine.py   # strict agreement and A/B pairwise judge
│   ├── prep_data.py     # data preparation and leak filtering for Tracks 1-3 and Nivkh
│   ├── evaluate.py      # MER scoring, paired bootstrap CIs, submission zip check
│   └── hf_hub_tools.py  # .ckpt -> safetensors export, parity check, HF upload/download
├── notes/               # grammar notes (Amis, Even, Mukri, Sakha, Shughni, Tsou)
├── scripts/             # bash runners (common.sh, run_track1.sh, run_track2.sh, run_track3.sh, run_nivkh.sh)
└── tests/
    └── test_pipeline.py # unit and safetensors parity tests
```

## Setup and tests

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

## Inference from pretrained weights

Download `safetensors` weights from Hugging Face:

```bash
python -m src.hf_hub_tools download --repo-id el-izm/lost-in-segmentation-models --out hf_models
```

Run Stage 1 and Stage 2 (set `OPENAI_API_KEY` and `OPENAI_BASE_URL` if running Stage 2 API calls):

```bash
# Track 1 (SCALE=21 or SCALE=9):
M=hf_models/track1 STAGES="infer llm package" bash scripts/run_track1.sh

# Track 2:
M=hf_models/track2 STAGES="infer llm package" bash scripts/run_track2.sh

# Track 3:
STAGES="prep llm package" bash scripts/run_track3.sh

# Nivkh:
M=hf_models/nivkh STAGES="infer llm" bash scripts/run_nivkh.sh
```

## Training and exporting checkpoints

```bash
# Train Track 1 across multiple GPUs:
MODE=final SCALE=21 STAGES="train" GPUS="0 1" PER_GPU=3 bash scripts/common.sh start scripts/run_track1.sh

# Convert .ckpt directories to safetensors, check output parity, and upload:
python3 -m src.hf_hub_tools export --root . --out hf_models --repo-id el-izm/lost-in-segmentation-models
hf auth login
python3 -m src.hf_hub_tools upload --dir hf_models --repo-id el-izm/lost-in-segmentation-models
```

## License

Code is under the [MIT License](LICENSE). External corpora and dictionaries keep their upstream licenses (GlossLM: Apache 2.0 / CC BY 4.0; PolyGloss: CC BY 4.0; NINJAL Ainu: CC BY-SA 4.0; Nivkh corpus, Apertium `ckb-eng`, and `yakutmorph`: GPL-3.0; `git_fst`, ILRDF Tsou, and EvenVLM: CC BY-NC 4.0; Fey Amis: CC BY-NC 3.0).
