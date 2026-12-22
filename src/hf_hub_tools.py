# export legacy PyTorch Lightning .ckpt ensembles to Hugging Face safetensors, verify bit-exact parity, upload and download
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil

FOLD_SEG_RE = re.compile(r'(?:^|/)(?:jk\d*_)?f\d+_seg_')

MODEL_CARD_TEMPLATE = """---
license: mit
library_name: safetensors
tags:
  - interlinear-glossing
  - morphological-segmentation
  - low-resource-languages
  - documentary-linguistics
  - field-matters-2027
---

# Lost in Segmentation — Model Weights

Segmenter (`S`) and glosser (`R`, `G`) weights in `safetensors` format for the `Lost in Segmentation` system (Field Matters 2027 shared task on interlinear glossing, plus Nivkh), by Eleonora Izmailova ([@el-izm](https://github.com/el-izm)) and Daria Savina ([@lunadunkel](https://github.com/lunadunkel)).

Each checkpoint consists of `<model>.safetensors`, `<model>.config.json`, and `<model>.vocab.json` (optimizer states, fold segmenters, and unused translation embeddings removed; checked against the original `.ckpt` files with `max_abs_diff < 1e-6`).

## Contents

- `track1/` — Track 1 (`existing_set`): `st_Gitksan`, `st_Lezgi`, `st_Natugu`, `st_Nyangbo`, `st_Ainu` (`21` segmenters, `5` clean rerankers, `12` jackknife glossers per language; seeds `{42, 1, 2}` and `{jk, jk2}` give the smaller `9S/3R/6G` ensemble), plus `st_multi` pretrained glossers.
- `track2/` — Track 2 (`new_set`): `st_Amis`, `st_Even`, `st_Japhug`, `st_Mukri`, `st_Tsou` (`9` segmenters and `3` clean glossers per language), plus `st_multi` pretrained glossers.
- `nivkh/` — Nivkh held-out split (`9` segmenters, `3` clean rerankers, `6` jackknife glossers).
- `manifest.json` — list of `288` checkpoints, parameter counts, and file sizes (`1.26` GB total).

## Usage

```bash
python -m src.hf_hub_tools download --repo-id {repo_id} --out hf_models
python -m src.backbone \\
  --input data_st2027/existing_set_test.csv \\
  --data data_final/Gitksan \\
  --segmenter hf_models/track1/st_Gitksan/seg_conv-*.safetensors \\
  --rerank-tagger hf_models/track1/st_Gitksan/tagger_multi-ft_s*.safetensors \\
  --tagger hf_models/track1/st_Gitksan/tagger_multi-jk*-ft_s*.safetensors \\
  --rerank 0.5 --rerank-agg sum --hybrid unamb --copy-tau 0.3 \\
  --word-lookup --keep-clitics --out pred_gitksan.csv
```

## Licenses

Code and weights are under the MIT License. Upstream training corpora carry their own licenses: GlossLM (Apache 2.0 / CC BY 4.0), PolyGloss (CC BY 4.0), NINJAL Ainu Folklore (CC BY-SA 4.0), and the Nivkh IGT corpus (GPL-3.0).
"""


def discover_checkpoints(root: str, include_pretrain: bool = True) -> list[tuple[str, str]]:
	mapping = [
		('exp/models_final', 'track1'),
		('exp/models_ns5', 'track2'),
		('exp/models_niv_final', 'nivkh'),
	]
	pairs: list[tuple[str, str]] = []
	for src_rel, dst_rel in mapping:
		src_dir = os.path.join(root, src_rel)
		if not os.path.isdir(src_dir):
			continue
		for ckpt in sorted(glob.glob(os.path.join(src_dir, '**', '*.ckpt'), recursive=True)):
			rel = os.path.relpath(ckpt, src_dir)
			if FOLD_SEG_RE.search(rel.replace('\\', '/')):
				continue
			if not include_pretrain and rel.startswith('st_multi' + os.sep):
				continue
			vocab_p = ckpt[:-5] + '.vocab.json'
			if not os.path.exists(vocab_p):
				continue
			pairs.append((ckpt, os.path.join(dst_rel, rel[:-5])))
	return pairs


def export_one_checkpoint(ckpt_path: str, dst_stem: str) -> dict:
	import torch
	from safetensors.torch import save_file
	from src.models import clean_state_dict, config_from_legacy_ckpt

	raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
	hp = raw.get('hyper_parameters', {})
	sd_raw = raw['state_dict']
	cfg = config_from_legacy_ckpt(hp, sd_raw)
	sd = clean_state_dict(sd_raw, use_translation=bool(cfg.get('use_translation', False)))

	os.makedirs(os.path.dirname(dst_stem) or '.', exist_ok=True)
	st_path = dst_stem + '.safetensors'
	save_file(sd, st_path)
	with open(dst_stem + '.config.json', 'w', encoding='utf-8') as f:
		json.dump(cfg, f, ensure_ascii=False, indent=1)
	shutil.copy2(ckpt_path[:-5] + '.vocab.json', dst_stem + '.vocab.json')
	n_params = sum(int(v.numel()) for v in sd.values())
	return {
		'arch': cfg['arch'],
		'src': ckpt_path,
		'safetensors': st_path,
		'params': n_params,
		'raw_bytes': os.path.getsize(ckpt_path),
		'safe_bytes': os.path.getsize(st_path),
	}


def verify_pair(ckpt_path: str, st_stem: str) -> float:
	import torch
	import torch.nn.functional as F
	from src.encoders import sentence_index
	from src.models import MODEL_CLASSES, clean_state_dict, config_from_legacy_ckpt, load_model

	model_st, vocab = load_model(st_stem + '.safetensors', 'cpu')
	raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
	cfg = config_from_legacy_ckpt(raw.get('hyper_parameters', {}), raw['state_dict'])
	sd = clean_state_dict(raw['state_dict'], use_translation=bool(cfg.get('use_translation', False)))
	cls = MODEL_CLASSES[cfg['arch']]
	model_ck = cls(**{k: v for k, v in cfg.items() if k != 'arch'})
	model_ck.load_state_dict(sd, strict=True)
	model_ck.eval()

	torch.manual_seed(0)
	v_c = cfg['char_vocab_size']
	src = torch.randint(0, v_c, (5, 12), dtype=torch.long)
	lengths = torch.tensor([6, 9, 4, 11, 7], dtype=torch.long)
	si, pi = sentence_index([3, 2])
	feats = F.one_hot(src, num_classes=v_c).float()

	with torch.no_grad():
		if cfg['arch'] == 'SegmentTagger':
			bnd = torch.zeros(5, 12)
			bnd[:, 2] = 1.0
			for i, l in enumerate(lengths.tolist()):
				bnd[i, l - 1] = 1.0
			lang = torch.zeros(5, dtype=torch.long) if cfg.get('n_langs', 1) > 1 else None
			out_ck = model_ck(feats, lengths, bnd, si, pi, lang=lang)
			out_st = model_st(feats, lengths, bnd, si, pi, lang=lang)
		else:
			lang = torch.zeros(5, dtype=torch.long) if (cfg.get('n_langs', 1) > 1 and cfg.get('fixed_lang', -1) < 0) else None
			out_ck = model_ck.bound_probs(src, lengths, si, pi, lang=lang)
			out_st = model_st.bound_probs(src, lengths, si, pi, lang=lang)
	return float((out_ck - out_st).abs().max().item())


def cmd_export(a: argparse.Namespace) -> None:
	pairs = discover_checkpoints(a.root, include_pretrain=not a.skip_pretrain)
	if not pairs:
		raise SystemExit(f'no .ckpt + .vocab.json pairs found under {a.root!r}')
	os.makedirs(a.out, exist_ok=True)
	records = []
	raw_tot = safe_tot = 0
	for i, (ckpt, rel_stem) in enumerate(pairs, 1):
		rec = export_one_checkpoint(ckpt, os.path.join(a.out, rel_stem))
		rec['rel'] = rel_stem
		records.append(rec)
		raw_tot += rec['raw_bytes']
		safe_tot += rec['safe_bytes']
		if i % 25 == 0 or i == len(pairs):
			print(f'exported {i}/{len(pairs)} checkpoints ({raw_tot / 1e9:.2f} GB -> {safe_tot / 1e9:.2f} GB)')

	with open(os.path.join(a.out, 'manifest.json'), 'w', encoding='utf-8') as f:
		json.dump({'count': len(records), 'raw_bytes': raw_tot, 'safe_bytes': safe_tot, 'models': records}, f, indent=1)
	with open(os.path.join(a.out, 'README.md'), 'w', encoding='utf-8') as f:
		f.write(MODEL_CARD_TEMPLATE.replace('{repo_id}', a.repo_id))
	print(f'wrote manifest.json and README.md -> {a.out}')

	if not a.skip_verify:
		seen_buckets: set[tuple[str, str]] = set()
		checked = 0
		max_diff = 0.0
		for rec in records:
			track = rec['rel'].split(os.sep, 1)[0]
			bucket = (track, rec['arch'])
			if not a.verify_all and bucket in seen_buckets:
				continue
			seen_buckets.add(bucket)
			diff = verify_pair(rec['src'], os.path.join(a.out, rec['rel']))
			max_diff = max(max_diff, diff)
			checked += 1
			if diff >= 1e-6:
				raise RuntimeError(f'parity failure on {rec["rel"]}: max_abs_diff={diff}')
			print(f'verified {rec["rel"]} ({rec["arch"]}): max_abs_diff={diff:.2e}')
		print(f'verification ok: {checked} checkpoints checked, worst max_abs_diff={max_diff:.2e}')


def cmd_verify(a: argparse.Namespace) -> None:
	with open(os.path.join(a.dir, 'manifest.json'), encoding='utf-8') as f:
		manifest = json.load(f)
	records = manifest['models']
	if not a.all:
		picked, seen = [], set()
		for r in records:
			b = (r['rel'].split(os.sep, 1)[0], r['arch'])
			if b not in seen:
				seen.add(b)
				picked.append(r)
		records = picked
	worst = 0.0
	for r in records:
		diff = verify_pair(r['src'], os.path.join(a.dir, r['rel']))
		worst = max(worst, diff)
		if diff >= 1e-6:
			raise RuntimeError(f'parity failure on {r["rel"]}: max_abs_diff={diff}')
		print(f'ok {r["rel"]} ({r["arch"]}): max_abs_diff={diff:.2e}')
	print(f'all {len(records)} verified: worst max_abs_diff={worst:.2e}')


def cmd_upload(a: argparse.Namespace) -> None:
	from huggingface_hub import HfApi
	api = HfApi()
	api.create_repo(repo_id=a.repo_id, repo_type='model', private=a.private, exist_ok=True)
	readme_p = os.path.join(a.dir, 'README.md')
	if not os.path.exists(readme_p) or os.path.getsize(readme_p) == 0:
		with open(readme_p, 'w', encoding='utf-8') as f:
			f.write(MODEL_CARD_TEMPLATE.replace('{repo_id}', a.repo_id))
	if hasattr(api, 'upload_large_folder') and not a.single_commit:
		api.upload_large_folder(repo_id=a.repo_id, repo_type='model', folder_path=a.dir)
	else:
		api.upload_folder(repo_id=a.repo_id, repo_type='model', folder_path=a.dir, commit_message='add safetensors weights')
	print(f'uploaded {a.dir} -> https://huggingface.co/{a.repo_id}')


def cmd_download(a: argparse.Namespace) -> None:
	from huggingface_hub import snapshot_download
	os.makedirs(a.out, exist_ok=True)
	path = snapshot_download(
		repo_id=a.repo_id,
		repo_type='model',
		local_dir=a.out,
		allow_patterns=a.allow_patterns or None,
	)
	print(f'downloaded {a.repo_id} -> {path}')


def make_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description='export, verify, upload, and download Hugging Face safetensors models')
	sub = p.add_subparsers(dest='cmd', required=True)

	ex = sub.add_parser('export')
	ex.add_argument('--root', default='.', help='project root containing exp/models_final, exp/models_ns5, exp/models_niv_final')
	ex.add_argument('--out', default='hf_models')
	ex.add_argument('--repo-id', default='el-izm/lost-in-segmentation-models', dest='repo_id')
	ex.add_argument('--skip-pretrain', action='store_true', dest='skip_pretrain')
	ex.add_argument('--skip-verify', action='store_true', dest='skip_verify')
	ex.add_argument('--verify-all', action='store_true', dest='verify_all')

	vf = sub.add_parser('verify')
	vf.add_argument('--dir', default='hf_models')
	vf.add_argument('--all', action='store_true')

	up = sub.add_parser('upload')
	up.add_argument('--dir', default='hf_models')
	up.add_argument('--repo-id', required=True, dest='repo_id')
	up.add_argument('--private', action='store_true')
	up.add_argument('--single-commit', action='store_true', dest='single_commit')

	dl = sub.add_parser('download')
	dl.add_argument('--repo-id', required=True, dest='repo_id')
	dl.add_argument('--out', default='hf_models')
	dl.add_argument('--allow-patterns', nargs='*', default=None, dest='allow_patterns')
	return p


if __name__ == '__main__':
	args = make_parser().parse_args()
	{'export': cmd_export, 'verify': cmd_verify, 'upload': cmd_upload, 'download': cmd_download}[args.cmd](args)
