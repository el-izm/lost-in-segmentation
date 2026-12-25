# Lost in Segmentation

Code for the `Lost in Segmentation` system from the [Field Matters 2027 shared task on automatic interlinear glossing](https://github.com/field-matters/ST2027) (Tracks 1–3) and an external held-out Nivkh split.

Authors: Eleonora Izmailova ([@el-izm](https://github.com/el-izm)) and Daria Savina ([@lunadunkel](https://github.com/lunadunkel)).

## Results

Unweighted language-mean morpheme error rate (MER, lower is better) and morpheme-level segmentation F1 on the shared-task test sets and Nivkh (team ranks exclude organizer `baseline` and `dummy` entries):

| Split | Languages | Stage 1 (neural) | Stage 2 (LLM) | Glossing MER | Seg. F1 |
|---|---|---|---|---|---|
| Track 1 (`existing_set`) | Gitxsan, Lezgian, Natügu, Nyangbo, Hokkaido Ainu | `21S / 5R / 12G` (`21.85%`; base `9S / 3R / 6G`: `22.11%`) | Strict consensus (τ = 0.3; Nyangbo skipped) | `20.48%` (4/12) | `85.39%` (2/5; baseline `85.66%`) |
| Track 2 (`new_set`) | Japhug, Tsou, Amis, Even, Mukri Kurdish | `9S / 3R=G` (+3 PolyGloss relatives; `57.74%`) | Pairwise judge (Japhug τ = 0.5; 4 small languages τ = 0.85) | `37.22%` (3/13) | `86.86%` (1/5) |
| Track 3 (`surprise`) | Sakha, Shughni | None (2 dev rows) | Full-sentence prompting + notes + pairwise judge | `38.6%` (1/9) | `78.75%` (1/3) |
| Nivkh (held-out test) | Nivkh (123 sentences) | `9S / 3R / 6G` + `R2g` (`37.3%` MER) | Kimi-K3.1-Pro (τ = 0.5): `34.1%` (strict `33.92%`, pairwise `33.67%`) | `-3.2` pp vs. Stage 1 | -- |

Organizer `baseline` (pretrained [PolyGloss](https://aclanthology.org/2026.acl-long.1657/), Ginn et al., 2026; `fieldmatters` reference entries `1081679` and `1081685` in [`results.md`](https://github.com/field-matters/ST2027/blob/main/results.md)): Track 1 `28.75%` MER / `85.66%` Seg. F1; Track 2 `68.33%` MER / `71.52%` Seg. F1 (no organizer baseline on Track 3).

## Pipeline

1. **Stage 1 (`src/encoders.py`, `src/models.py`, `src/jackknife.py`, `src/backbone.py`, `src/rules.py`):**
   - Character-level segmenters (`S`): sentence character convolutions + BiLSTM + self-attention with three boundary heads (`conv-d4` linear, `conv-caps` 3-iteration capsules, `conv-caps-r5` 5-iteration capsules).
   - Glossers (`R`, `G`): sentence character BiLSTM + morpheme mean pooling + 2-layer intra-word Transformer. Clean glossers (`R`) rerank up to 16 ($2^4$) candidate segmentations where segmenters disagree; 5-fold jackknife glossers (`G`) trained on predicted boundaries produce the final gloss probabilities.
   - Four lexical rules: unambiguous training morphemes (`unamb`), translation lemma copy (`C1` at confidence < 0.3, plus optional batch shared-lemma vote `R2g`), numeric digits (`digits`), and translation-filtered dictionary lookup (`R5`).
2. **Stage 2 (`src/llm_regloss.py`, `src/llm_combine.py`, `src/evidence.py`):**
   - Words with minimum morpheme confidence < τ are marked with `??` in a JSON prompt containing k = 8 retrieved examples, corpus grammatical tags, dictionary or FST hints, and short grammar notes (`notes/`).
   - Validated outputs from `DeepSeek-V4-Pro` and `Kimi-K3.1-Pro` are combined either by exact word agreement (`--mode strict`, favored on validation splits with strong backbones) or by an A/B judge prompt with alternating option order (`--mode pairwise`, used across Track 2 to keep one unified track rule and on Track 3).

## Grounding Sources and Prompt Formats

All external resources are non-glossed lexicons, published grammars, standalone rule-based transducers, or leak-filtered `GlossLM` / `PolyGloss` splits (`0` exact or Jaccard ≥ 0.8 dev/test overlaps). Corpus-derived tools with potential test overlap (NTU Formosan glossed stories, Even phrasebook sentences, Gitxsan text-derived inflection tables, and corpus-backed Shughni analyzers) were excluded.

1. **Retrieved IGT examples and tag inventory (`src/llm_regloss.py`):**
   - *Sources:* deduplicated [GlossLM](https://huggingface.co/datasets/lecslab/glosslm-corpus) and [PolyGloss](https://huggingface.co/datasets/lecslab/polygloss-corpus) pools, target-corpus dev rows (`--ref`, `2–18` rows on small Track 2–3 splits), and the held-out Nivkh `Train+Dev` pool (`1,123` rows).
   - *Prompt format:* up to `90` uppercase grammatical tags with their `3` most frequent surface forms (`TAG: form1, form2, form3`), followed by `--ref` rows and `k = 8` retrieved sentences (`[i] text: ... / segmented: ... / glosses: ... / translation: ...`, ranked by asked-word match + word overlap + `2 ×` character-3-gram Jaccard).
2. **Closed-class grammar notes (`notes/*.txt`, `5–22` lines per language):**
   - *Sources:* compiled offline from published grammatical descriptions — Tsou (Zeitoun, 2005), Amis (Wu, 2006), Even (Malchukov, 1995), Mukri Kurdish (Öpengin, 2016), Sakha (Stachowski & Menz, 1998), and Shughni (Edelman & Dodykhudoeva, 2009) — and aligned to official dev tag conventions (unused on Track 1, Japhug, and Nivkh).
   - *Prompt format:* plain-text paradigm summaries under `Grammar notes:` covering closed-class affixes, clitic placement, and homophonous markers (e.g., Shughni ezafe `-i` `EZ` vs. past enclitic `=i` `3SG`).
3. **Unglossed dictionaries (`src/rules.py`, `src/evidence.py dict-extract`):**
   - *Sources:*
     - **Gitxsan (Track 1, Stage 1 `R5` rule only):** flat `fst/dict.csv` stem list from [`caforbes/git_fst`](https://github.com/caforbes/git_fst) (Forbes et al., 2021; `1,422` stem–definition entries, CC BY-NC 4.0; the FST transducer itself is not run). Applied only to unseen segmented stems whose definition matches an English translation lemma.
     - **Amis (Track 2):** Fey (1986) dictionary via [`miaoski/amis-data`](https://github.com/miaoski/amis-data) (`9,793` English / `9,885` Chinese lines, CC BY-NC 3.0).
     - **Tsou (Track 2):** [ABVD](https://github.com/lexibank/abvd) lists `138` and `824` (Greenhill et al., 2008; `437` forms, CC BY 4.0) and [FormosanBank ILRDF](https://github.com/FormosanBank/FormosanBank) dictionary (`5,768` headwords translated `zh -> en`, CC BY-NC 4.0).
     - **Even (Track 2):** [EvenVLM](https://huggingface.co/datasets/DaniilMako/even-russian-corpus) lexicon (Makovetskii & Bondarenko, 2026; `368` matched headwords translated `ru -> en`, CC BY-NC 4.0; Stage 1 `R5` and Stage 2 prompts).
     - **Mukri Kurdish (Track 2):** [Apertium `ckb-eng`](https://github.com/apertium/apertium-ckb-eng) lexicon (Forcada et al., 2011; `1,480` Arabic-to-Latin transliterated keys, GPL-3.0; Stage 1 `R5` and Stage 2 prompts).
   - *JSONL & prompt format:* `ev_<lang>.jsonl` stores per-row word arrays `{"id": "...", "words": [[...], ...]}` with up to `3` exact hits (`headword = gloss`) or `2` longest-prefix (`≥ 3` chars, `(prefix stem-) headword = gloss`) / root hits; Chinese and Russian definitions are translated offline into `1–3` lowercase English base words (`src.evidence translate`, `4` invented shots, zero shared-task text). Up to `4` entries per word appear under `Dictionary / analyser evidence for words of the sentence (may be incomplete or wrong):` as `- <word>: <hint1> | <hint2>`.
4. **Standalone morphological FST (`yakutmorph`, Track 3 Sakha only; `src/evidence.py sakha-fst`):**
   - *Source:* [`nicolascortegoso/yakutmorph`](https://github.com/nicolascortegoso/yakutmorph) (GPL-3.0), a rule-based Cyrillic Sakha transducer + disambiguator shipping no IGT glosses (bundled grammar-book sentences have max word Jaccard `0.4` against Sakha dev/test, `0` near-duplicates; bridges the script mismatch with PolyGloss's Latin-script Sakha pool, while Shughni uses no external analyzer or lexicon).
   - *JSONL & prompt format:* up to `3` raw transducer analyses per word written to `ev_sakha.jsonl` and rendered in the same `- <word>: ...` block as `<morph1> + <morph2> + ... (<fst>)`, where the lemma stays in **untranslated Cyrillic Sakha** and tags follow `yakutmorph`'s internal inventory (`CONV#1`, `PART_PRES`, `POSS.3SG.ACC`) rather than target Leipzig labels (`CVB.SEQ`, `PRS[3SG]`, `POSS.3SG-ACC`).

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
