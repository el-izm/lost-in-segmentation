# data preparation across Track 1 (existing_set), Track 2 (new_set), Track 3 (surprise), and Nivkh
from __future__ import annotations

import argparse
import csv
import os
import random
import re
import shutil
import unicodedata
from collections import Counter, defaultdict

from src.rules import check_word_lookup_loo
from src.text import is_punct, nfc, parse_corpus, parse_file, parse_ids, seg_pairs, write_igt

TRACK1_CODES = {'git': 'Gitksan', 'lez': 'Lezgi', 'ntu': 'Natugu', 'nyb': 'Nyangbo', 'ain': 'Ainu'}
TRACK2_LANGS = {'Amis': 'amis1246', 'Even': 'even1260', 'Japhug': 'japh1234', 'Mukri': 'mukr1239', 'Tsou': 'tsou1248'}
TRACK2_DEV = {
	'Amis': 'amis/dev_amis.csv',
	'Even': 'even/dev_even.csv',
	'Japhug': 'japhug/dev_japhug.csv',
	'Mukri': 'mukri_kurdish/dev_mukri.csv',
	'Tsou': 'tsou/dev_tsou.csv',
}
TRACK2_PG = {'Amis': ['amis1246'], 'Even': ['even1260', 'lamu1253'], 'Mukri': ['cent1972'], 'Tsou': ['tsou1248']}
TRACK2_REL = {'Amis': 'kava1241', 'Even': 'even1259', 'Mukri': 'nort2641'}
SURPRISE_CODES = {'yaku1245': 'Sakha', 'shug1248': 'Shughni', 'dolg1241': 'Dolgan'}
SURPRISE_FIELDS = [
	'id', 'source', 'transcription', 'segmentation', 'glosses', 'translation',
	'glottocode', 'language', 'metalang_glottocode', 'metalanguage',
]
MASK = '<mask>'
PUNCT_ONLY = re.compile(r'^\W+$')
APOS_MAP = str.maketrans({'\u2018': "'", '\u2019': "'", '`': "'", '\u02bc': "'"})


def norm_leak_text(t: str | None) -> str:
	s = nfc(t).lower().replace('’', "'")
	return ' '.join(re.sub(r"[^\w' ]", ' ', s).split())


class HeldFilter:
	def __init__(self, csv_paths: list[str], near: float = 0.8) -> None:
		self.near = near
		self.sents: list[set[str]] = []
		self.exact: set[str] = set()
		self.index: dict[str, list[int]] = defaultdict(list)
		for p in csv_paths:
			if not os.path.exists(p):
				continue
			with open(p, encoding='utf-8-sig') as f:
				for r in csv.DictReader(f):
					t = norm_leak_text(r.get('transcription'))
					if not t:
						continue
					self.exact.add(t)
					w = set(t.split())
					for tok in w:
						self.index[tok].append(len(self.sents))
					self.sents.append(w)

	def hit(self, text: str) -> str:
		if text in self.exact:
			return 'exact'
		w = set(text.split())
		known = sorted((x for x in w if x in self.index), key=lambda x: len(self.index[x]))[:3]
		for idx in {i for x in known for i in self.index[x]}:
			h = self.sents[idx]
			if len(w & h) / max(len(w | h), 1) >= self.near:
				return 'near'
		return ''


def _letters(s: str) -> str:
	return re.sub(r'[\W\d_]+', '', unicodedata.normalize('NFD', s or '').lower())


def _gkey(g: str) -> str:
	return ' '.join(w for w in (g or '').split() if not PUNCT_ONLY.match(w))


def _tkey(s: str) -> str:
	return re.sub(r'\s+', ' ', nfc(s).strip().lower())


def clean_track1_csvs(
	train_dir: str,
	dev_csv: str,
	test_csv: str,
	out_dir: str,
	drop_sources: tuple[str, ...] = ('odin',),
	drop_ids: tuple[str, ...] = ('st_dev_', 'st_test_'),
	min_trans: int = 20,
) -> None:
	with open(dev_csv, encoding='utf-8-sig') as f:
		dv = list(csv.DictReader(f))
	with open(test_csv, encoding='utf-8-sig') as f:
		te = list(csv.DictReader(f))
	os.makedirs(out_dir, exist_ok=True)
	for name in sorted(os.listdir(train_dir)):
		if not name.endswith('.csv'):
			continue
		with open(os.path.join(train_dir, name), encoding='utf-8-sig') as f:
			tr = list(csv.DictReader(f))
		if not tr:
			continue
		lang = tr[0]['language']
		held = [r for r in dv + te if r['language'] == lang or _letters(r['language']) == _letters(lang)]
		text_set = {_letters(r['transcription']) for r in held} - {''}
		gl_set = {_gkey(r['glosses']) for r in held if r.get('glosses', '').strip()}
		tr_set = {_tkey(r['translation']) for r in held if len(r.get('translation', '').strip()) >= min_trans}
		why: Counter = Counter()
		keep: dict[tuple[str, str], dict[str, str]] = {}
		for r in tr:
			if r['id'].startswith(drop_ids):
				why['dev_test_id'] += 1
				continue
			if r.get('source') in drop_sources:
				why['source'] += 1
				continue
			if {_letters(r['transcription']), _letters(r['segmentation'])} & text_set:
				why['dev_test_text'] += 1
				continue
			if _gkey(r['glosses']) in gl_set:
				why['dev_gloss'] += 1
				continue
			if _tkey(r.get('translation', '')) in tr_set:
				why['dev_test_trans'] += 1
				continue
			k = (_letters(r['segmentation']), _gkey(r['glosses']))
			surface = r['transcription'].strip() != r['segmentation'].strip()
			if k in keep and not (surface and keep[k]['transcription'].strip() == keep[k]['segmentation'].strip()):
				why['duplicate'] += 1
				continue
			if k in keep:
				why['duplicate'] += 1
			keep[k] = r
		res = list(keep.values())
		with open(os.path.join(out_dir, name), 'w', encoding='utf-8', newline='') as f:
			w = csv.DictWriter(f, fieldnames=list(tr[0].keys()))
			w.writeheader()
			w.writerows(res)
		print(f'{name}: {len(tr)} -> {len(res)} rows (dropped {dict(why)})')


def align_track1_conventions(train_dir: str, dev_csv: str, out_dir: str, extra_map: list[str] | None = None) -> None:
	with open(dev_csv, encoding='utf-8-sig') as f:
		dv = list(csv.DictReader(f))
	extra = dict(x.split('=', 1) for x in (extra_map or ['FUT=PROSP']))
	clean_g = lambda g: re.sub(r'[\[\]()#]', '', g).strip('.')
	clean_f = lambda fm: re.sub(r'[\[\]()#.]', '', fm.translate(APOS_MAP))
	norm_lex = lambda g: re.sub(r'[._:]', '', g.lower())
	compatible = lambda g, ref_g: ref_g.startswith(g + '.') or extra.get(g) == ref_g
	host_of = lambda gs, j: ('LEX' if any(c.islower() for c in clean_g(gs[j - 1])) else extra.get(clean_g(gs[j - 1]), clean_g(gs[j - 1]))) if j else None

	def aligned(row: dict[str, str]):
		seg = [t for t in nfc(row['segmentation']).lower().replace('=', '-').split() if not is_punct(t)]
		gt = row['glosses'].split()
		gi = [i for i, t in enumerate(gt) if not is_punct(t.replace('=', '-'))]
		if not seg or len(seg) != len(gi):
			return []
		out = []
		for s, i in zip(seg, gi, strict=True):
			fs, gs = s.split('-'), re.split(r'[-=]', gt[i])
			if len(fs) == len(gs):
				out.append((i, fs, gs))
		return out

	os.makedirs(out_dir, exist_ok=True)
	for name in sorted(os.listdir(train_dir)):
		if not name.endswith('.csv'):
			continue
		with open(os.path.join(train_dir, name), encoding='utf-8-sig') as f:
			rows = list(csv.DictReader(f))
		if not rows:
			continue
		gc = rows[0]['glottocode']
		d_rows = [r for r in dv if r['glottocode'] == gc and r.get('glosses', '').strip()]
		ref_src = Counter(r.get('source', '?') for r in d_rows).most_common(1)[0][0] if d_rows else None
		ref_f2g: dict[str, Counter] = defaultdict(Counter)
		ref_host: dict[tuple[str, str | None], Counter] = defaultdict(Counter)
		ref_labels: set[str] = set()
		for r in rows:
			if r.get('source', '?') == ref_src:
				for _, fs, gs in aligned(r):
					for j, (fm, gl) in enumerate(zip(fs, gs, strict=True)):
						ref_f2g[clean_f(fm)][gl] += 1
						ref_host[(clean_f(fm), host_of(gs, j))][gl] += 1
						ref_labels.add(gl)
		changed_rows = 0
		for r in rows:
			if r.get('source', '?') == ref_src or ref_src is None:
				continue
			gt, changed = r['glosses'].split(), False
			for i, fs, gs in aligned(r):
				parts = re.split(r'([-=])', gt[i])
				for j, (f0, g0) in enumerate(zip(fs, gs, strict=True)):
					fm, gl = clean_f(f0), clean_g(g0)
					rg = ref_f2g[fm]
					if gl == '':
						new = MASK
					elif gl in ref_labels or gl == fm:
						new = gl
					elif not any(c.islower() for c in gl):
						if not rg:
							new = gl
						else:
							c = [x for x in rg if compatible(gl, x)]
							h = [x for x in c if ref_host[(fm, host_of(gs, j))][x]] if len(c) > 1 and j else []
							new = c[0] if len(c) == 1 else h[0] if len(h) == 1 else MASK
					else:
						c = [x for x in rg if x != gl and norm_lex(x) == norm_lex(gl)]
						new = max(c, key=lambda x: rg[x]) if c and gl not in rg else gl
					if new != g0:
						parts[2 * j] = new
						changed = True
				gt[i] = ''.join(parts)
			if changed:
				r['glosses'] = ' '.join(gt)
				changed_rows += 1
		with open(os.path.join(out_dir, name), 'w', encoding='utf-8', newline='') as f:
			w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
			w.writeheader()
			w.writerows(rows)
		print(f'{name}: convention-aligned {changed_rows} rows')


def recover_ainu_row(r: dict[str, str]) -> dict[str, str] | None:
	pieces = lambda tok: [x for x in tok.replace('=', '-').split('-') if x]
	m = [t for t in r['segmentation'].split() if not is_punct(t)]
	g = [x for t in r['glosses'].split() if not is_punct(t) for x in pieces(t)]
	if not m or sum(len(pieces(t)) for t in m) != len(g):
		return None
	out, i = [], 0
	for t in m:
		n = len(pieces(t))
		out.append('-'.join(g[i:i + n]))
		i += n
	return {**r, 'glosses': ' '.join(out)}


def _read_blocks(path: str) -> list[tuple[str, list[str]]]:
	blocks, cur = [], []
	with open(path, encoding='utf-8') as f:
		for line in f:
			s = line.rstrip('\n')
			if not s.strip():
				if cur:
					blocks.append((cur[0].split('\t', 1)[0][:-1], cur))
					cur = []
			else:
				cur.append(s)
	if cur:
		blocks.append((cur[0].split('\t', 1)[0][:-1], cur))
	return blocks


def _renumber_block(lines: list[str], num: int) -> list[str]:
	out = []
	for ln in lines:
		k, sep, v = ln.partition('\t')
		out.append(f'{num}{k[-1]}{sep}{v}')
	return out


def cmd_track1(a: argparse.Namespace) -> None:
	if a.raw_train_dir:
		clean_dir = os.path.join(a.work_dir, 'train_clean')
		norm_dir = os.path.join(a.work_dir, 'train_norm')
		base_dir = os.path.join(a.work_dir, 'data_stn')
		clean_track1_csvs(a.raw_train_dir, a.dev, a.test, clean_dir)
		align_track1_conventions(clean_dir, a.dev, norm_dir, a.map)
		with open(a.dev, encoding='utf-8-sig') as f:
			dev_rows = list(csv.DictReader(f))
		for code, lang in TRACK1_CODES.items():
			p = os.path.join(norm_dir, f'{code}.csv')
			if not os.path.exists(p):
				continue
			with open(p, encoding='utf-8-sig') as f:
				tr = list(csv.DictReader(f))
			if code == 'ain':
				bad = [r for r in tr if not seg_pairs(r['segmentation'], r['glosses'])]
				rec = [x for x in (recover_ainu_row(r) for r in bad) if x and seg_pairs(x['segmentation'], x['glosses'])]
				tr = [r for r in tr if seg_pairs(r['segmentation'], r['glosses'])] + rec
				print(f'Ainu recovered rows: {len(rec)}')
			gc = tr[0]['glottocode']
			d = os.path.join(base_dir, lang)
			os.makedirs(d, exist_ok=True)
			write_igt(tr, os.path.join(d, 'train.txt'), 'surface')
			write_igt([r for r in dev_rows if r['glottocode'] == gc], os.path.join(d, 'dev.txt'), 'surface')
			shutil.copy2(os.path.join(d, 'dev.txt'), os.path.join(d, 'test.txt'))
			with open(os.path.join(d, 'glottocode.info'), 'w', encoding='utf-8') as f:
				f.write(gc + '\n')
		src_base = base_dir
	else:
		src_base = a.base

	os.makedirs(a.out, exist_ok=True)
	for lang in a.langs:
		src = a.ainu_base if (lang == 'Ainu' and a.ainu_base and os.path.exists(a.ainu_base)) else os.path.join(src_base, lang)
		dst = os.path.join(a.out, lang)
		os.makedirs(dst, exist_ok=True)
		tr_blocks = _read_blocks(os.path.join(src, 'train.txt'))
		dv_blocks = _read_blocks(os.path.join(src, 'dev.txt'))
		if a.mode == 'final':
			max_id = max((max(parse_ids(i)) for i, _ in tr_blocks), default=0)
			merged = [b for _, b in tr_blocks] + [_renumber_block(b, max_id + idx) for idx, (_, b) in enumerate(dv_blocks, 1)]
		else:
			merged = [b for _, b in tr_blocks]
		out_tr = os.path.join(dst, 'train.txt')
		with open(out_tr, 'w', encoding='utf-8') as f:
			f.write('\n\n'.join('\n'.join(b) for b in merged) + '\n')
		parsed = parse_file(out_tr, warn=lambda _: None)
		if len(parsed) != len(merged):
			raise RuntimeError(f'{lang}: parsed {len(parsed)} != written {len(merged)}')
		shutil.copy2(os.path.join(src, 'dev.txt'), os.path.join(dst, 'dev.txt'))
		for fn in ('glottocode.info', 'test.txt'):
			sp = os.path.join(src, fn)
			if os.path.exists(sp):
				shutil.copy2(sp, os.path.join(dst, fn))
		print(f'{lang}: train={len(tr_blocks)} dev={len(dv_blocks)} -> {len(merged)} sentences')
	print(f'prepared: {a.mode} -> {a.out}')


def _read_igt_simple(path: str) -> list[dict]:
	out, cur = [], {}
	with open(path, encoding='utf-8') as f:
		for line in f:
			k, _, v = line.rstrip('\n').partition('\t')
			if k.endswith('>'):
				cur = {'m': [w.split('-') for w in v.split('\t')]}
			elif k.endswith('<'):
				cur['g'] = [w.split('-') for w in v.split('\t')]
			elif k.endswith('='):
				cur['t'] = v
				out.append(cur)
	return out


def _write_igt_simple(sents: list[dict], path: str) -> None:
	lines = []
	for i, s in enumerate(sents, 1):
		lines += [
			f'{i}>\t' + '\t'.join('-'.join(m) for m in s['m']),
			f'{i}<\t' + '\t'.join('-'.join(g) for g in s['g']),
			f'{i}=\t' + s.get('t', ''),
			'',
		]
	os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
	with open(path, 'w', encoding='utf-8') as f:
		f.write('\n'.join(lines))


def relabel_to_dev(
	train_sents: list[dict],
	ref_sents: list[dict],
	form_share: float = 0.8,
	form_min: int = 2,
	label_share: float = 0.6,
	label_min: int = 2,
	fixed_map: list[str] | None = None,
) -> list[dict]:
	def iter_tokens(sents: list[dict]):
		for s in sents:
			for mw, gw in zip(s['m'], s.get('g', [])):
				if len(mw) == len(gw):
					for j, (m, g) in enumerate(zip(mw, gw, strict=True)):
						yield gw, j, m.lower(), g

	rf: dict[str, Counter] = defaultdict(Counter)
	for _, _, m, g in iter_tokens(ref_sents):
		rf[m][g] += 1
	ref_labels = {g for c in rf.values() for g in c}
	upper = {g.upper(): g for g in ref_labels}
	ff: dict[str, Counter] = defaultdict(Counter)
	for _, _, m, g in iter_tokens(train_sents):
		ff[m][g] += 1
	votes: dict[str, Counter] = defaultdict(Counter)
	for m in set(ff) & set(rf):
		rg = rf[m].most_common(1)[0][0]
		for g in ff[m]:
			if g != rg:
				votes[g][rg] += 1
	lab: dict[str, str] = {}
	for g, c in votes.items():
		if g in ref_labels:
			continue
		t, cnt = c.most_common(1)[0]
		if cnt >= label_min and cnt / sum(c.values()) >= label_share:
			lab[g] = t
	for g in {g for c in ff.values() for g in c}:
		if g not in ref_labels and g not in lab and g.upper() in upper:
			lab[g] = upper[g.upper()]
	for entry in (fixed_map or []):
		a_, b_ = entry.split('=', 1)
		if a_ not in ref_labels and a_ not in lab:
			lab[a_] = b_
	for gw, j, m, g in list(iter_tokens(train_sents)):
		c = rf.get(m)
		if c and sum(c.values()) >= form_min and c.most_common(1)[0][1] / sum(c.values()) >= form_share:
			gw[j] = c.most_common(1)[0][0]
		elif g in lab:
			gw[j] = lab[g]
	return train_sents


def cmd_track2(a: argparse.Namespace) -> None:
	from datasets import load_dataset
	p2 = os.path.join(a.repo, 'phase_2')
	test_csv = os.path.join(a.repo, 'phase_3', 'new_set', 'new_set_test.csv')
	hs = HeldFilter([test_csv] + [os.path.join(p2, x) for x in TRACK2_DEV.values()], a.near)
	need = {g for gs in TRACK2_PG.values() for g in gs} | set(TRACK2_REL.values())
	ds = load_dataset('parquet', data_files=a.data_files) if a.data_files else load_dataset(a.dataset)
	rows_by_gc: dict[str, list[dict[str, str]]] = defaultdict(list)
	seen: dict[str, set[str]] = defaultdict(set)
	for split_ds in ds.values():
		for r in split_ds:
			gc = r.get('glottocode') or ''
			if gc not in need or not (r.get('segmentation') or '').strip() or not (r.get('glosses') or '').strip():
				continue
			t = norm_leak_text(r.get('transcription'))
			if hs.hit(t) or t in seen[gc]:
				continue
			seen[gc].add(t)
			rows_by_gc[gc].append({k: r.get(k) or '' for k in ('transcription', 'segmentation', 'glosses', 'translation')})

	raw_out = a.out + '_raw'
	for lang, gc in TRACK2_LANGS.items():
		with open(os.path.join(p2, TRACK2_DEV[lang]), encoding='utf-8-sig') as f:
			dev = list(csv.DictReader(f))
		if lang == 'Japhug':
			with open(os.path.join(p2, 'japhug', 'train_japhug.csv'), encoding='utf-8-sig') as f:
				tr = list(csv.DictReader(f))
		else:
			tr = [r for g in TRACK2_PG[lang] for r in rows_by_gc[g]]
		d = os.path.join(raw_out, lang)
		os.makedirs(d, exist_ok=True)
		write_igt(tr, os.path.join(d, 'train.txt'), 'surface', clean_pause=a.clean_pause)
		write_igt(dev, os.path.join(d, 'dev.txt'), 'surface', clean_pause=a.clean_pause)
		write_igt(dev, os.path.join(d, 'train_dev.txt'), 'surface', clean_pause=a.clean_pause)
		shutil.copy2(os.path.join(d, 'dev.txt'), os.path.join(d, 'test.txt'))
		with open(os.path.join(d, 'glottocode.info'), 'w', encoding='utf-8') as f:
			f.write(gc + '\n')

	for _, gc in TRACK2_REL.items():
		d = os.path.join(a.out, gc)
		os.makedirs(d, exist_ok=True)
		write_igt(rows_by_gc[gc], os.path.join(d, 'train.txt'), 'surface', clean_pause=a.clean_pause)
		with open(os.path.join(d, 'glottocode.info'), 'w', encoding='utf-8') as f:
			f.write(gc + '\n')

	for lang in TRACK2_LANGS:
		src, dst = os.path.join(raw_out, lang), os.path.join(a.out, lang)
		os.makedirs(dst, exist_ok=True)
		tr_s = _read_igt_simple(os.path.join(src, 'train.txt'))
		dv_s = _read_igt_simple(os.path.join(src, 'train_dev.txt'))
		if lang != 'Japhug':
			fixed = [m.split(':', 1)[1] for m in a.map if m.split(':', 1)[0] == lang]
			tr_s = relabel_to_dev(tr_s, dv_s, fixed_map=fixed)
		_write_igt_simple(tr_s + dv_s, os.path.join(dst, 'train.txt'))
		for fn in ('dev.txt', 'test.txt', 'glottocode.info'):
			shutil.copy2(os.path.join(src, fn), os.path.join(dst, fn))
		seg_d = os.path.join(a.out + '_seg', lang)
		shutil.copytree(dst, seg_d, dirs_exist_ok=True)
		if lang in TRACK2_REL:
			shutil.copy2(os.path.join(a.out, TRACK2_REL[lang], 'train.txt'), os.path.join(seg_d, 'train_rel.txt'))
		on, right, fired, acc = check_word_lookup_loo(os.path.join(dst, 'train.txt'))
		print(f'{lang} LOO {right}/{fired} = {100 * acc:.2f}% -> {"on" if on else "off"}')

	with open(os.path.join(a.out, 'LANGS.txt'), 'w', encoding='utf-8') as f:
		f.write('\n'.join(list(TRACK2_LANGS) + list(TRACK2_REL.values())) + '\n')
	print(f'prepared track 2 -> {a.out} and {a.out}_seg')


def cmd_track3(a: argparse.Namespace) -> None:
	from datasets import load_dataset
	sp = os.path.join(a.repo, 'surprise')
	held = [os.path.join(sp, fn) for fn in ('dev_sakha.csv', 'dev_shughni.csv', 'sakha_test.csv', 'shughni_test.csv')]
	hs = HeldFilter(held, a.near)
	os.makedirs(a.out, exist_ok=True)
	ds = load_dataset(a.dataset)
	seen: set[tuple[str, str]] = set()
	sakha_rows = []
	for split_ds in ds.values():
		for r in split_ds:
			gc = r.get('glottocode') or ''
			if gc != 'yaku1245' or not (r.get('segmentation') or '').strip() or not (r.get('glosses') or '').strip():
				continue
			t = norm_leak_text(r.get('transcription'))
			if hs.hit(t) or (gc, t) in seen:
				continue
			seen.add((gc, t))
			sakha_rows.append({
				'id': f'pg_sakha_{len(sakha_rows):04d}',
				'source': 'polygloss',
				'transcription': r.get('transcription') or '',
				'segmentation': r.get('segmentation') or '',
				'glosses': r.get('glosses') or '',
				'translation': r.get('translation') or '',
				'glottocode': 'yaku1245',
				'language': 'Sakha',
				'metalang_glottocode': '',
				'metalanguage': '',
			})
	ok = [r for r in sakha_rows if len(r['segmentation'].split()) == len(r['glosses'].split())]
	idx = list(range(len(ok)))
	random.Random(0).shuffle(idx)
	n_h = int(round(a.heldout * len(ok)))
	hold = [ok[i] for i in sorted(idx[:n_h])]
	train = [ok[i] for i in sorted(idx[n_h:])]
	for fn, rs in (('sakha_pool.csv', ok), ('sakha_proxy_train.csv', train), ('sakha_proxy_heldout.csv', hold)):
		with open(os.path.join(a.out, fn), 'w', encoding='utf-8', newline='') as f:
			w = csv.DictWriter(f, fieldnames=SURPRISE_FIELDS)
			w.writeheader()
			w.writerows(rs)
	print(f'sakha pool: {len(ok)} rows (proxy train {len(train)}, heldout {len(hold)}) -> {a.out}')


def cmd_nivkh(a: argparse.Namespace) -> None:
	def read_triplets(path: str) -> list[dict[str, str]]:
		triplets, cur = [], {}
		with open(path, encoding='utf-8') as f:
			for raw in f:
				k, sep, v = raw.rstrip('\n').partition('\t')
				if not sep:
					continue
				if k.endswith('>'):
					cur = {'>': v}
				elif k.endswith('<'):
					cur['<'] = v
				elif k.endswith('='):
					cur['='] = v
					if '>' in cur and '<' in cur:
						triplets.append(cur)
					cur = {}
		return triplets

	dst = os.path.join(a.out, 'Nivkh')
	os.makedirs(dst, exist_ok=True)
	tr = read_triplets(os.path.join(a.src, 'train.txt'))
	dv = read_triplets(os.path.join(a.src, 'dev.txt'))
	merged = tr if a.mode == 'rehearsal' else tr + dv
	out_tr = os.path.join(dst, 'train.txt')
	lines = []
	for i, t in enumerate(merged, 1):
		lines += [f'{i}>\t{t[">"]}', f'{i}<\t{t["<"]}', f'{i}=\t{t["="]}', '']
	with open(out_tr, 'w', encoding='utf-8') as f:
		f.write('\n'.join(lines))
	for fn in ('dev.txt', 'test.txt', 'glottocode.info'):
		sp = os.path.join(a.src, fn)
		if os.path.exists(sp):
			shutil.copy2(sp, os.path.join(dst, fn))
	parsed = parse_corpus([out_tr], warn=lambda _: None)
	if len(parsed) != len(merged):
		raise RuntimeError(f'nivkh parse mismatch: {len(parsed)} != {len(merged)}')
	print(f'prepared: {a.mode} -> {dst} ({len(merged)} sentences)')


def make_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description='data preparation for Tracks 1-3 and Nivkh')
	sub = p.add_subparsers(dest='cmd', required=True)

	t1 = sub.add_parser('track1')
	t1.add_argument('--mode', choices=['rehearsal', 'final'], required=True)
	t1.add_argument('--raw-train-dir', default=None, dest='raw_train_dir')
	t1.add_argument('--dev', default='data_st2027/dev.csv')
	t1.add_argument('--test', default='data_st2027/existing_set_test.csv')
	t1.add_argument('--work-dir', default='data_st2027', dest='work_dir')
	t1.add_argument('--base', default='data_stn')
	t1.add_argument('--ainu-base', default='data_stn_ainm/Ainu', dest='ainu_base')
	t1.add_argument('--map', nargs='*', default=['FUT=PROSP'])
	t1.add_argument('--langs', nargs='+', default=['Gitksan', 'Lezgi', 'Natugu', 'Nyangbo', 'Ainu'])
	t1.add_argument('--out', required=True)

	t2 = sub.add_parser('track2')
	t2.add_argument('--repo', required=True)
	t2.add_argument('--dataset', default='lecslab/polygloss-corpus')
	t2.add_argument('--data-files', nargs='*', default=None, dest='data_files')
	t2.add_argument('--near', type=float, default=0.8)
	t2.add_argument('--clean-pause', action='store_true', dest='clean_pause', default=True)
	t2.add_argument(
		'--map',
		nargs='*',
		default=['Tsou:AV=AUX.AF', 'Tsou:R.AF=AUX.AF', 'Tsou:R.AV=AUX.AF', 'Tsou:R.NAF=AUX.NAF', 'Tsou:Rea=AUX.NAF', 'Amis:AV=AF'],
	)
	t2.add_argument('--out', default='data_ns5r')

	t3 = sub.add_parser('track3')
	t3.add_argument('--repo', required=True)
	t3.add_argument('--dataset', default='lecslab/polygloss-corpus')
	t3.add_argument('--near', type=float, default=0.8)
	t3.add_argument('--heldout', type=float, default=0.2)
	t3.add_argument('--out', default='data_surprise')

	nv = sub.add_parser('nivkh')
	nv.add_argument('--src', default='data_niv/Nivkh')
	nv.add_argument('--mode', choices=['rehearsal', 'final'], required=True)
	nv.add_argument('--out', required=True)
	return p


if __name__ == '__main__':
	args = make_parser().parse_args()
	{'track1': cmd_track1, 'track2': cmd_track2, 'track3': cmd_track3, 'nivkh': cmd_nivkh}[args.cmd](args)
