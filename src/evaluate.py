# MER evaluation, paired sentence-level equal-language bootstrap CIs, and Codabench submission packaging
from __future__ import annotations

import argparse
import csv
import io
import os
import random
import re
import statistics
import zipfile
from collections import Counter, defaultdict

try:
	from glossing.igt import gloss_string_to_word_glosses as _split_words
except ImportError:
	def _split_words(g: str) -> list[str]:
		return [w for w in (g or '').strip().split() if w]


def norm_morphs(gloss: str) -> list[str]:
	return [m for w in _split_words(gloss or '') for m in re.split(r'-|=', w)]


def sent_error(pred: str, gold: str) -> float:
	p, g = norm_morphs(pred), norm_morphs(gold)
	if not p:
		return float(len(g))
	if not g:
		return float(len(p))
	d = list(range(len(g) + 1))
	for i in range(1, len(p) + 1):
		prev, d[0] = d[0], i
		for j in range(1, len(g) + 1):
			cur = min(d[j] + 1, d[j - 1] + 1, prev + int(p[i - 1] != g[j - 1]))
			prev, d[j] = d[j], cur
	return min(d[-1] / len(g), 1.0)


def read_csv_rows(path: str) -> list[dict[str, str]]:
	if path.endswith('.zip'):
		with zipfile.ZipFile(path) as z:
			name = 'predictions.csv' if 'predictions.csv' in z.namelist() else z.namelist()[0]
			return list(csv.DictReader(io.TextIOWrapper(z.open(name), encoding='utf-8-sig')))
	with open(path, encoding='utf-8-sig') as f:
		return list(csv.DictReader(f))


def paired_bootstrap(
	per_lang: dict[str, tuple[list[float], list[float]]],
	n_boot: int = 10000,
	seed: int = 42,
	level: float = 0.95,
) -> dict[str, tuple[float, float, float, float, float, float]]:
	lo_i = int(((1.0 - level) / 2.0) * n_boot)
	hi_i = min(n_boot - 1, int((1.0 - (1.0 - level) / 2.0) * n_boot))
	rnd = random.Random(seed)
	langs = sorted(per_lang)
	mean_ds = [0.0] * n_boot
	out: dict[str, tuple[float, float, float, float, float, float]] = {}
	for lang in langs:
		xa, xb = per_lang[lang]
		m = len(xa)
		ma, mb = 100.0 * statistics.mean(xa), 100.0 * statistics.mean(xb)
		ds = []
		for t in range(n_boot):
			idx = [rnd.randrange(m) for _ in range(m)]
			val = 100.0 * sum(xb[i] - xa[i] for i in idx) / m
			ds.append(val)
			mean_ds[t] += val / len(langs)
		ds.sort()
		out[lang] = (ma, mb, mb - ma, ds[lo_i], ds[hi_i], sum(x < 0.0 for x in ds) / n_boot)
	if len(langs) > 1:
		ma = statistics.mean(out[l][0] for l in langs)
		mb = statistics.mean(out[l][1] for l in langs)
		mean_ds.sort()
		out['MEAN'] = (ma, mb, mb - ma, mean_ds[lo_i], mean_ds[hi_i], sum(x < 0.0 for x in mean_ds) / n_boot)
	return out


def cmd_score(a: argparse.Namespace) -> None:
	from glossing import evaluate_glosses
	gold = {r['id']: r for r in read_csv_rows(a.gold) if r.get('glosses', '').strip()}
	pred = {r['id']: r for r in read_csv_rows(a.pred)}
	by_lang: dict[str, list[str]] = defaultdict(list)
	for rid, gr in gold.items():
		if rid in pred:
			by_lang[gr.get('language') or gr.get('glottocode') or 'all'].append(rid)
	mers = []
	for lang in sorted(by_lang):
		ids = by_lang[lang]
		ev = evaluate_glosses([pred[i]['glosses'] for i in ids], [gold[i]['glosses'] for i in ids])
		acc = lambda x: x['micro'] if isinstance(x, dict) else x
		mer = 100.0 * ev['morphemes']['error_rate']
		mers.append(mer)
		print(
			f'{lang:16s} n={len(ids):4d} MER={mer:6.2f} '
			f'morph_acc={100 * acc(ev["morphemes"]["accuracy"]):6.2f} '
			f'word_acc={100 * acc(ev["words"]["accuracy"]):6.2f}'
		)
	if len(mers) > 1:
		print(f'{"MEAN":16s} langs={len(mers):2d} MER={statistics.mean(mers):6.2f}')


def cmd_bootstrap(a: argparse.Namespace) -> None:
	gold = {r['id']: r for r in read_csv_rows(a.gold) if r.get('glosses', '').strip()}
	ra = {r['id']: r['glosses'] for r in read_csv_rows(a.a)}
	rb = {r['id']: r['glosses'] for r in read_csv_rows(a.b)}
	by_lang: dict[str, tuple[list[float], list[float]]] = {}
	grouped: dict[str, list[str]] = defaultdict(list)
	for rid in sorted(set(gold) & set(ra) & set(rb)):
		lang = gold[rid].get('language') or gold[rid].get('glottocode') or 'all'
		grouped[lang].append(rid)
	for lang, ids in grouped.items():
		by_lang[lang] = (
			[sent_error(ra[i], gold[i]['glosses']) for i in ids],
			[sent_error(rb[i], gold[i]['glosses']) for i in ids],
		)
	res = paired_bootstrap(by_lang, n_boot=a.n, seed=a.seed, level=a.level)
	for k in [l for l in sorted(res) if l != 'MEAN'] + (['MEAN'] if 'MEAN' in res else []):
		ma, mb, d, lo, hi, p = res[k]
		star = '*' if (lo > 0.0 or hi < 0.0) else ''
		print(f'{k:16s}: {ma:6.2f} -> {mb:6.2f} | d={d:+6.2f}{star} {100 * a.level:g}%=[{lo:+6.2f}, {hi:+6.2f}] P(b<a)={p:.3f}')


def package_submission(test_csv: str, part_csvs: list[str], out_csv: str, out_zip: str | None = None) -> list[dict[str, str]]:
	test = read_csv_rows(test_csv)
	ids = [r['id'] for r in test]
	pred, dup = {}, []
	for p in part_csvs:
		for r in read_csv_rows(p):
			if r['id'] in pred:
				dup.append(r['id'])
			pred[r['id']] = r
	lang_map = {r['id']: r.get('language', r.get('glottocode', '?')) for r in test}
	missing = [i for i in ids if i not in pred]
	unknown = [i for i in pred if i not in lang_map]
	if missing or dup or unknown:
		raise ValueError(f'submission ID mismatch: missing={len(missing)}, dup={len(dup)}, unknown={len(unknown)}')

	stats: dict[str, Counter] = defaultdict(Counter)
	out = []
	for r in test:
		x = pred[r['id']]
		g = x.get('glosses', '')
		sg = x.get('segmentation', '')
		s = stats[r.get('language', '?')]
		s['rows'] += 1
		s['empty'] += int(not g.strip() or g.strip().lower() in ('nan', 'none') or '<unk>' in g or '<mask>' in g)
		gw, sw = g.split(), sg.split()
		s['words'] += len(gw)
		s['word_mm'] += int(len(gw) != len(sw))
		s['morph_mm'] += sum(len(u.replace('=', '-').split('-')) != len(v.replace('=', '-').split('-')) for u, v in zip(gw, sw))
		out.append({**r, 'segmentation': sg, 'glosses': g})

	n_bad = sum(s['empty'] for s in stats.values())
	if n_bad:
		raise ValueError(f'submission contains {n_bad} empty/NaN/<unk>/<mask> glosses')

	os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
	with open(out_csv, 'w', encoding='utf-8', newline='') as f:
		w = csv.DictWriter(f, fieldnames=list(test[0].keys()))
		w.writeheader()
		w.writerows(out)
	print(f'packaged {len(out)} rows -> {out_csv}')

	if out_zip:
		os.makedirs(os.path.dirname(out_zip) or '.', exist_ok=True)
		with open(out_csv, 'rb') as f:
			raw = f.read()
		with zipfile.ZipFile(out_zip, 'w', zipfile.ZIP_DEFLATED) as z:
			z.writestr('predictions.csv', raw)
		with zipfile.ZipFile(out_zip) as z:
			if z.namelist() != ['predictions.csv']:
				raise ValueError(f'unexpected zip members: {z.namelist()!r}')
			sub = list(csv.DictReader(io.TextIOWrapper(z.open('predictions.csv'), encoding='utf-8-sig')))
		if [r['id'] for r in sub] != ids or any(x['transcription'] != y['transcription'] for x, y in zip(sub, test, strict=True)):
			raise ValueError('zipped predictions.csv failed ID or transcription integrity check')
		try:
			from glossing import evaluate_glosses
			er = evaluate_glosses([r['glosses'] for r in sub], [r['glosses'] for r in sub])['morphemes']['error_rate']
			if er != 0.0:
				raise ValueError(f'self-MER check failed: {er}')
		except ImportError:
			pass
		print(f'verified Codabench zip -> {out_zip}')
	return out


def cmd_package(a: argparse.Namespace) -> None:
	package_submission(a.test, a.parts, a.out, a.zip)


def make_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description='MER scoring, paired bootstrap CIs, and submission packaging')
	sub = p.add_subparsers(dest='cmd', required=True)

	sc = sub.add_parser('score')
	sc.add_argument('--pred', required=True)
	sc.add_argument('--gold', required=True)

	bt = sub.add_parser('bootstrap')
	bt.add_argument('--a', required=True)
	bt.add_argument('--b', required=True)
	bt.add_argument('--gold', required=True)
	bt.add_argument('--n', type=int, default=10000)
	bt.add_argument('--seed', type=int, default=42)
	bt.add_argument('--level', type=float, default=0.95)

	pk = sub.add_parser('package')
	pk.add_argument('--test', required=True)
	pk.add_argument('--parts', nargs='+', required=True)
	pk.add_argument('--out', required=True)
	pk.add_argument('--zip', default=None)
	return p


if __name__ == '__main__':
	args = make_parser().parse_args()
	{'score': cmd_score, 'bootstrap': cmd_bootstrap, 'package': cmd_package}[args.cmd](args)
