# 5-fold out-of-fold jackknife segmentation and character-overlap target alignment
from __future__ import annotations

import argparse
import csv
import os
import random
import shutil
from collections import Counter

MASK = '<mask>'


def read_train(path: str) -> list[tuple[str, list[list[str]], list[list[str]], str]]:
	out = []
	cur: dict = {}
	with open(path, encoding='utf-8') as f:
		for line in f:
			k, _, v = line.rstrip('\n').partition('\t')
			if k.endswith('>'):
				cur = {'id': k[:-1], 'm': [w.split('-') for w in v.split('\t')] if v else []}
			elif k.endswith('<'):
				cur['g'] = [w.split('-') for w in v.split('\t')] if v else []
			elif k.endswith('='):
				if cur.get('m') and len(cur['m']) == len(cur.get('g', [])):
					out.append((cur['id'], cur['m'], cur['g'], v))
				cur = {}
	return out


def write_train(path: str, sents: list[tuple[str, list[list[str]], list[list[str]], str]]) -> None:
	lines: list[str] = []
	for k, (_, ms, gs, tr) in enumerate(sents, 1):
		lines += [
			f'{k}>\t' + '\t'.join('-'.join(m) for m in ms),
			f'{k}<\t' + '\t'.join('-'.join(g) for g in gs),
			f'{k}=\t{tr}',
			'',
		]
	os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
	with open(path, 'w', encoding='utf-8') as f:
		f.write('\n'.join(lines))


def folds_of(n: int, k: int, seed: int) -> list[list[int]]:
	ix = list(range(n))
	random.Random(seed).shuffle(ix)
	return [sorted(ix[f::k]) for f in range(k)]


def align_morphemes(pred: list[str], gold: list[str], glosses: list[str]) -> list[str]:
	def spans(ms: list[str]) -> list[tuple[int, int]]:
		out, pos = [], 0
		for m in ms:
			out.append((pos, pos + len(m)))
			pos += len(m)
		return out

	ps, gs = spans(pred), spans(gold)
	ov = [[max(0, min(b, e) - max(a, s)) for s, e in gs] for a, b in ps]
	mine: dict[int, list[int]] = {}
	for j in range(len(gs)):
		i = max(range(len(ps)), key=lambda idx: ov[idx][j])
		if ov[i][j] > 0:
			mine.setdefault(i, []).append(j)
	out = []
	for i in range(len(ps)):
		if i in mine:
			best_j = max(mine[i], key=lambda j: ov[i][j])
			out.append(glosses[best_j] if best_j < len(glosses) else MASK)
		else:
			out.append(MASK)
	return out


def split(data: str, out: str, folds: int = 5, seed: int = 0, **_) -> None:
	lang = os.path.basename(os.path.normpath(data))
	sents = read_train(os.path.join(data, 'train.txt'))
	gc_path = os.path.join(data, 'glottocode.info')
	if os.path.exists(gc_path):
		with open(gc_path, encoding='utf-8') as f:
			gc = f.read().strip()
	else:
		gc = lang
	for f, held in enumerate(folds_of(len(sents), folds, seed)):
		d = os.path.join(out, f'fold{f}', lang)
		os.makedirs(d, exist_ok=True)
		hs = set(held)
		write_train(os.path.join(d, 'train.txt'), [x for i, x in enumerate(sents) if i not in hs])
		for name in ('dev.txt', 'test.txt', 'glottocode.info'):
			sp = os.path.join(data, name)
			if os.path.exists(sp):
				shutil.copy2(sp, d)
		with open(os.path.join(d, 'heldout.csv'), 'w', encoding='utf-8', newline='') as fh:
			w = csv.writer(fh)
			w.writerow(['id', 'glottocode', 'transcription', 'segmentation', 'glosses', 'translation'])
			for i in held:
				_, ms, gs, tr = sents[i]
				w.writerow([
					f'jk{i}',
					gc,
					' '.join(''.join(m) for m in ms),
					' '.join('-'.join(m) for m in ms),
					' '.join('-'.join(g) for g in gs),
					tr,
				])
		print(f'{lang} fold{f}: train {len(sents) - len(held)}, heldout {len(held)}')


def build(data: str, out: str, pred_name: str = 'seg', noisy: str = 'data_jk_noisy', **_) -> None:
	lang = os.path.basename(os.path.normpath(data))
	sents = read_train(os.path.join(data, 'train.txt'))
	st: Counter = Counter()
	noisy_sents = []
	f = 0
	while os.path.isdir(d := os.path.join(out, f'fold{f}', lang)):
		path = os.path.join(d, f'{pred_name}.csv')
		if not os.path.exists(path):
			raise FileNotFoundError(f'missing fold prediction {path!r}')
		with open(path, encoding='utf-8-sig') as fh:
			for r in csv.DictReader(fh):
				i = int(r['id'][2:])
				_, ms, gs, tr = sents[i]
				pw = [w.split('-') for w in r['segmentation'].split()]
				if len(pw) != len(ms) or any(''.join(p) != ''.join(m) for p, m in zip(pw, ms, strict=True)):
					st['skipped'] += 1
					continue
				tg = []
				for p, m, g in zip(pw, ms, gs, strict=True):
					st['words'] += 1
					st['wrong_seg'] += int(p != m)
					tg.append(align_morphemes(p, m, g))
				noisy_sents.append((r['id'], pw, tg, tr))
		f += 1
	dst = os.path.join(noisy, lang)
	shutil.copytree(data, dst, dirs_exist_ok=True)
	write_train(os.path.join(dst, 'train_noisy.txt'), noisy_sents)
	print(f'{lang}: {f} folds, {len(noisy_sents)} sentences in train_noisy.txt, words {st["words"]}, wrong_seg {st["wrong_seg"]}')


def make_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description='jackknife fold split and noisy alignment builder')
	p.add_argument('mode', choices=['split', 'build'])
	p.add_argument('--data', required=True)
	p.add_argument('--out', required=True)
	p.add_argument('--folds', type=int, default=5)
	p.add_argument('--seed', type=int, default=0)
	p.add_argument('--pred-name', default='seg', dest='pred_name')
	p.add_argument('--noisy', default='data_jk_noisy')
	return p


if __name__ == '__main__':
	args = make_parser().parse_args()
	(split if args.mode == 'split' else build)(**vars(args))
