# post-glossing lexical rules (unamb, C1 lemma copy, digits, R5 dictionary, R2g batch shared-lemma) and LOO lookup gate
from __future__ import annotations

import copy
import csv
import os
import re
from collections import Counter, defaultdict

from src.text import STOP_EN, lemmas, nfc

AR_MAP = {
	'ا': 'ā', 'آ': 'ā', 'ە': 'e', 'ه': 'h', 'ھ': 'h', 'ێ': 'ē', 'ی': 'y', 'ي': 'y', 'ى': 'y', 'و': 'w', 'ۆ': 'o',
	'ڕ': 'ř', 'ر': 'r', 'ڵ': 'ł', 'ل': 'l', 'ش': 'š', 'چ': 'č', 'ژ': 'ž', 'ح': 'ḥ', 'ع': '', 'غ': 'ẍ', 'ئ': '', 'ء': '',
	'ک': 'k', 'ك': 'k', 'گ': 'g', 'ق': 'q', 'خ': 'x', 'ج': 'j', 'ز': 'z', 'س': 's', 'ص': 's', 'ف': 'f', 'ڤ': 'v',
	'پ': 'p', 'ب': 'b', 'ت': 't', 'د': 'd', 'م': 'm', 'ن': 'n', 'ة': 'e', 'ط': 't', 'ض': 'z', 'ظ': 'z', 'ث': 's', 'ذ': 'z',
}
LAT_MUKRI = {'ī': 'y', 'ū': 'w', 'u': 'w', 'ö': 'o', 'ʿ': '', 'ğ': 'ẍ', 'i': ''}

EVEN_MULTI = [
	('t͡ɕ', 'c'), ('tɕ', 'c'), ('tʃ', 'c'), ('d͡ʑ', 'd'), ('dʒ', 'd'),
	('дь', 'd'), ('нь', 'n'), ('ль', 'l'), ('ть', 't'),
]
EVEN_ONE = {
	'ɕ': 's', 'ʃ': 's', 'š': 's', 'ɟ': 'd', 'ǯ': 'd', 'ɲ': 'n', 'ə': 'e', 'ɣ': 'g', 'ɵ': 'o', 'ö': 'o', 'ʲ': '',
	'ɨ': 'i', 'ː': '', ':': '', 'ʐ': 'z', 'ž': 'z', 'č': 'c', 'v': 'w', 'y': 'j', 'q': 'k', 'x': 'h',
	'а': 'a', 'б': 'b', 'в': 'w', 'г': 'g', 'д': 'd', 'е': 'e', 'ё': 'jo', 'ж': 'z', 'з': 'z', 'и': 'i', 'й': 'j',
	'к': 'k', 'л': 'l', 'м': 'm', 'н': 'n', 'ӈ': 'ŋ', 'ң': 'ŋ', 'о': 'o', 'ө': 'o', 'ӫ': 'o', 'п': 'p', 'р': 'r',
	'с': 's', 'т': 't', 'у': 'u', 'ф': 'f', 'х': 'h', 'һ': 'h', 'ц': 'c', 'ч': 'c', 'ш': 's', 'щ': 's', 'ъ': '',
	'ы': 'i', 'ь': '', 'э': 'e', 'ә': 'e', 'ю': 'ju', 'я': 'ja', '͡': '',
}


def mukri_arabic_key(w: str) -> str:
	return re.sub(r'(.)\1+', r'\1', ''.join(AR_MAP.get(c, '') for c in w if not c.isspace()))


def mukri_key(w: str) -> str:
	s = nfc(w).lower()
	return re.sub(r'(.)\1+', r'\1', ''.join(LAT_MUKRI.get(c, c) for c in s))


def even_key(w: str) -> str:
	import unicodedata
	s = nfc(w).lower()
	for src, tgt in EVEN_MULTI:
		s = s.replace(src, tgt)
	s = ''.join(EVEN_ONE.get(c, c) for c in s)
	s = ''.join(c for c in unicodedata.normalize('NFD', s) if not unicodedata.combining(c))
	return re.sub(r'(.)\1+', r'\1', re.sub(r"[-'’\s]", '', s))


def dnorm(w: str, apos: bool = True) -> str:
	s = nfc(w).lower().strip()
	return s if apos else s.replace("'", '').replace('\u2019', '')


def is_lex(g: str) -> bool:
	return any(c.islower() for c in g)


def train_index(train_txt_path: str) -> tuple[dict[str, Counter], dict[str, Counter]]:
	words: dict[str, Counter] = defaultdict(Counter)
	pieces: dict[str, Counter] = defaultdict(Counter)
	ms = None
	with open(train_txt_path, encoding='utf-8') as f:
		for line in f:
			k, _, v = line.rstrip('\n').partition('\t')
			if k.endswith('>'):
				ms = [w for w in v.split('\t') if w]
				for w in ms:
					words[w.replace('-', '')][w] += 1
			elif k.endswith('<') and ms is not None:
				for w, g in zip(ms, v.split('\t')):
					ws, gs = w.split('-'), g.split('-')
					if len(ws) == len(gs):
						for fm, gl in zip(ws, gs, strict=True):
							if gl != '<mask>':
								pieces[fm][gl] += 1
				ms = None
	return words, pieces


def check_word_lookup_loo(train_txt_path: str, gate: float = 0.95, min_fired: int = 30) -> tuple[bool, int, int, float]:
	ws: list[str] = []
	with open(train_txt_path, encoding='utf-8') as f:
		for line in f:
			k, _, v = line.rstrip('\n').partition('\t')
			if k.endswith('>') and v:
				ws += [w for w in v.split('\t') if w]
	by: dict[str, Counter] = defaultdict(Counter)
	for w in ws:
		by[w.replace('-', '').lower()][w.lower()] += 1
	fired = right = 0
	for w in ws:
		c = by[w.replace('-', '').lower()].copy()
		c[w.lower()] -= 1
		rest = [s for s, n in c.items() if n > 0]
		if len(rest) == 1:
			fired += 1
			right += int(rest[0] == w.lower())
	acc = right / fired if fired else 0.0
	return (fired >= min_fired and acc >= gate), right, fired, acc


def copy_roots(
	ms_all: list[list[str]],
	gs_all: list[list[str]],
	cf_all: list[list[float]],
	lem: list[str],
	lexicon: dict[str, str] | set[str],
	tau: float,
) -> int:
	taken = {x for gs in gs_all for g in gs if not g.isupper() for x in g.lower().split('.')}
	copied = 0
	for a, (ms, gs, cf) in enumerate(zip(ms_all, gs_all, cf_all, strict=True)):
		for j, m in enumerate(ms):
			if m in lexicon or gs[j].isupper() or gs[j].startswith('<') or cf[j] >= tau or gs[j].lower() in lem:
				continue
			free = [(k, l) for k, l in enumerate(lem) if l not in taken]
			if not free:
				return copied
			_, best_lem = min(free, key=lambda x: abs(x[0] / max(1, len(lem) - 1) - a / max(1, len(ms_all) - 1)))
			gs[j] = best_lem
			taken.add(best_lem)
			copied += 1
	return copied


def apply_digits_inplace(ms_all: list[list[str]], gs_all: list[list[str]]) -> int:
	n = 0
	for ms, gs in zip(ms_all, gs_all, strict=True):
		for j, m in enumerate(ms):
			if m.isdigit() and gs[j] != m:
				gs[j] = m
				n += 1
	return n


def load_dict(path: str) -> dict[str, list[str]]:
	d: dict[str, list[str]] = defaultdict(list)
	with open(path, encoding='utf-8-sig') as fh:
		for r in csv.DictReader(fh):
			forms = [r.get('word', ''), r.get('plural form', '')] + (r.get('variants') or '').split(';')
			for f in forms:
				for x in re.split(r'[;,]', f or ''):
					if x.strip() and r.get('definition'):
						for ap in (True, False):
							d[dnorm(x.replace('_', ' '), ap)].append(r['definition'])
	return d


def dict_choice(defs: list[str], lem_set: set[str], lang: str = 'en') -> tuple[str | None, set[str]]:
	senses = [
		[w for w in re.findall(r'[a-z]+', s.lower()) if w not in STOP_EN]
		for d in defs
		for s in re.split(r'[;,]', d)
	]
	senses = [s for s in senses if s]
	cands = {w for s in senses for w in s}
	hit = [w for s in senses for w in s if w in lem_set or set(lemmas(w, lang=lang)) & lem_set]
	if hit:
		return hit[0], cands
	if not senses:
		return None, cands
	s = senses[0]
	return ('.'.join(s) if len(s) <= 2 else s[0]), cands


def row_aligned_morphs(row: dict[str, str]) -> list[tuple[int, int, str, str]]:
	out = []
	ws = (row.get('segmentation') or '').split()
	gs = [re.split(r'[-=]', w) for w in (row.get('glosses') or '').split()]
	for k, w in enumerate(ws):
		fs = re.split(r'[-=]', w)
		if k < len(gs) and len(gs[k]) == len(fs):
			out += [(k, j, f.lower(), g) for j, (f, g) in enumerate(zip(fs, gs[k], strict=True))]
	return out


def rewrite_rows(rows: list[dict[str, str]], updates: dict[tuple[int, int, int], str]) -> list[dict[str, str]]:
	by_row: dict[int, list[tuple[int, int, str]]] = defaultdict(list)
	for (i, k, j), val in updates.items():
		by_row[i].append((k, j, val))
	out = []
	for i, r in enumerate(rows):
		if i not in by_row:
			out.append(r)
			continue
		ws = [re.split(r'[-=]', w) for w in (r.get('glosses') or '').split()]
		for k, j, val in by_row[i]:
			if k < len(ws) and j < len(ws[k]):
				ws[k][j] = val
		out.append({**r, 'glosses': ' '.join('-'.join(w) for w in ws)})
	return out


def key_fn_for(kind: str):
	if kind == 'mukri':
		return mukri_key
	if kind == 'even':
		return even_key
	return None


def find_r5_updates(
	rows: list[dict[str, str]],
	known_lower: set[str],
	dct: dict[str, list[str]],
	dict_key: str = 'plain',
	copy_lang: str = 'en',
) -> dict[tuple[int, int, int], str]:
	kfn = key_fn_for(dict_key)
	updates: dict[tuple[int, int, int], str] = {}
	for i, r in enumerate(rows):
		lem = set(lemmas(r.get('translation') or '', lang=copy_lang))
		for k, j, f, g in row_aligned_morphs(r):
			if f in known_lower or not is_lex(g):
				continue
			defs = dct.get(kfn(f)) if kfn else (dct.get(dnorm(f)) or dct.get(dnorm(f, False)))
			ch = dict_choice(defs, lem, lang=copy_lang)[0] if defs else None
			if ch and ch != g:
				updates[(i, k, j)] = ch
	return updates


def find_r2_updates(
	rows: list[dict[str, str]],
	known_lower: set[str],
	copy_lang: str = 'en',
	min_len: int = 2,
	cf_lookup=None,
	tau: float | None = None,
	locked: set[tuple[int, int, int]] | None = None,
) -> dict[tuple[int, int, int], str]:
	occ: dict[str, list[tuple[int, int, int, str, set[str]]]] = defaultdict(list)
	for i, r in enumerate(rows):
		ms = row_aligned_morphs(r)
		used = {g.lower() for _, _, f, g in ms if f in known_lower}
		free = set(lemmas(r.get('translation') or '', lang=copy_lang)) - used
		for k, j, f, g in ms:
			if f not in known_lower and len(f) >= min_len:
				occ[f].append((i, k, j, g, free))
	updates: dict[tuple[int, int, int], str] = {}
	for oc in occ.values():
		sents = {o[0]: o[4] for o in oc}
		if len(sents) < 2:
			continue
		top = Counter(l for s in sents.values() for l in s).most_common(2)
		if not top or top[0][1] < 2 or (len(top) > 1 and top[1][1] == top[0][1]):
			continue
		chosen = top[0][0]
		for i, k, j, g, _ in oc:
			if locked and (i, k, j) in locked:
				continue
			if cf_lookup is not None and tau is not None and cf_lookup(i, k, j) >= tau:
				continue
			if g != chosen:
				updates[(i, k, j)] = chosen
	return updates


def apply_offline_rules(
	rows: list[dict[str, str]],
	dump_records: list[dict] | None,
	train_txt_path: str,
	*,
	copy_tau: float = 0.3,
	copy_lang: str = 'en',
	digits: bool = True,
	dict_path: str | None = None,
	dict_key: str = 'plain',
	r2g: bool = False,
	lexicon_exact: dict[str, str] | set[str] | None = None,
) -> tuple[list[dict[str, str]], dict[str, int]]:
	_, pieces = train_index(train_txt_path)
	known_exact = set(lexicon_exact) if lexicon_exact is not None else set(pieces)
	known_lower = {f.lower() for f in pieces}
	stats = {'c1': 0, 'digits': 0, 'r5': 0, 'r2g': 0}
	cur_rows = list(rows)
	by_id = {r['id']: r for r in dump_records} if dump_records else {}

	if dump_records and (copy_tau > 0 or digits):
		updated_gloss: dict[str, str] = {}
		for r in cur_rows:
			rec = by_id.get(r['id'])
			if rec is None:
				continue
			ms = rec['ms']
			gs = copy.deepcopy(rec['gs'])
			cf = rec['cf']
			tr = r.get('translation') or ''
			if copy_tau > 0 and tr.strip():
				stats['c1'] += copy_roots(ms, gs, cf, lemmas(tr, lang=copy_lang), known_exact, copy_tau)
			if digits:
				stats['digits'] += apply_digits_inplace(ms, gs)
			updated_gloss[r['id']] = ' '.join('-'.join(g) for g in gs)
		cur_rows = [{**r, 'glosses': updated_gloss.get(r['id'], r['glosses'])} for r in cur_rows]

	r5_upd: dict[tuple[int, int, int], str] = {}
	if dict_path and os.path.exists(dict_path):
		r5_upd = find_r5_updates(cur_rows, known_lower, load_dict(dict_path), dict_key=dict_key, copy_lang=copy_lang)
		stats['r5'] = len(r5_upd)
		cur_rows = rewrite_rows(cur_rows, r5_upd)

	if r2g:
		cf_fn = (lambda i, k, j: by_id[cur_rows[i]['id']]['cf'][k][j]) if by_id else None
		r2_upd = find_r2_updates(
			cur_rows,
			known_lower,
			copy_lang=copy_lang,
			cf_lookup=cf_fn,
			tau=copy_tau if cf_fn else None,
			locked=set(r5_upd),
		)
		stats['r2g'] = len(r2_upd)
		cur_rows = rewrite_rows(cur_rows, r2_upd)

	return cur_rows, stats
