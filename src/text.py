# shared text processing, N>/N</N= parser, surface projection, pause cleaning, and translation lemmatization
from __future__ import annotations

import difflib
import glob
import os
import random
import re
import unicodedata
from collections import Counter, namedtuple
from functools import lru_cache
from itertools import accumulate

COMBINING_CARON = '\u030C'
CANON_APOS = '\u2019'
APOS_VARIANTS = "'\u02BB\u055A\u02BC\u0060\u2018"
CHAR_FIXES = {
	'\uFB1E': COMBINING_CARON,
	'\u02C7': COMBINING_CARON,
	'\u04A3': '\u04C8',
	'\u04F7': '\u0493',
	'c': '\u0441',
}
CYR_TO_LAT = {
	'А': 'A', 'В': 'B', 'С': 'C', 'Е': 'E', 'Н': 'H', 'К': 'K',
	'М': 'M', 'О': 'O', 'Р': 'P', 'Т': 'T', 'У': 'Y', 'Х': 'X',
}
TAG_RE = re.compile(r'^[A-Z][A-Z0-9.:]*$')
GLOSS_MERGE = {
	'CONV.CONC': 'CONV:CONC',
	'INSTR': 'INST',
	'замерзнуть': 'замерзать',
	'замёрзнуть': 'замерзать',
}

SRC_RE = re.compile(r'^([\d_,\-]+)>(.*)$')
GLOSS_RE = re.compile(r'^([\d_,\-]+)<(.*)$')
TRANS_RE = re.compile(r'^([\d_,\-]+)=(.*)$')
SPEAKER_RE = re.compile(r'[A-ZА-ЯЁ]{1,5}:')
CYRILLIC_UPPER = set('АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ')
IGT_STRIP = ' \t.,!;«»"'
CSV_STRIP = ' \t.,!?;:«»"()[]'

UNGLOSSED_RE = re.compile(r'^(XX|xx|X+)$')
TRAIL_PAUSE_RE = re.compile(r'(?:--|[,._])+$')

STOP_EN = frozenset('''a an the and or but if of to in on at by for with from into onto about as than then so not no nor is are
was were be been being am do does did done have has had having will would shall should can could may might must i me my
mine we us our you your he him his she her it its they them their this that these those there here who whom whose which
what when where why how all any some each every also just only very too up down out off over under again s t'''.split())

STOP_RU = frozenset('''и в во не что он она оно они я ты мы вы на с со как а то весь все так но да к у же за бы по только
мне меня мой твой наш ваш свой себя от еще нет о об из ему ей им их когда даже ну вдруг ли если уже или ни быть был
до вот там тут где есть надо для чем чтобы чтоб без будто раз тоже под тогда кто этот это тот такой какой который
при после над через про перед между ведь потом здесь сам'''.split())

Example = namedtuple('Example', 'ids src gloss trans')
WordExample = namedtuple('WordExample', 'src gloss n trans sent_ids bounds')


def nfc(text: str | None) -> str:
	return unicodedata.normalize('NFC', text or '')


def graphemes(word: str) -> list[str]:
	out: list[str] = []
	for ch in word:
		if unicodedata.combining(ch) and out:
			out[-1] += ch
		else:
			out.append(ch)
	return out


def char_seq(word: str) -> list[str]:
	return graphemes(word.lower())


def morph_bounds(word: str) -> list[int]:
	bounds, pos = [], 0
	for part in word.split('-'):
		pos += len(char_seq(part))
		bounds.append(pos - 1)
	return bounds


def bounds_to_morphs(chars: list[str], bmask: list[float]) -> list[str]:
	out, start = [], 0
	for i in range(len(chars)):
		if bmask[i] > 0.5:
			out.append(''.join(chars[start:i + 1]))
			start = i + 1
	if start < len(chars):
		out.append(''.join(chars[start:]))
	return out or [''.join(chars)]


def norm_source(word: str) -> str:
	w = nfc(word)
	w = ''.join(CANON_APOS if ch in APOS_VARIANTS else CHAR_FIXES.get(ch, ch) for ch in w)
	return nfc(w)


def fix_homoglyphs(g: str) -> str:
	if not re.search(r'[А-ЯЁ]', g):
		return g
	cand = ''.join(CYR_TO_LAT.get(ch, ch) for ch in g)
	return cand if TAG_RE.match(cand) else g


def collect_lower_glosses(all_glosses, fold_yo: bool = True) -> set[str]:
	out: set[str] = set()
	for g in all_glosses:
		g = nfc(g).strip().strip('"\u00AB\u00BB')
		if g.endswith('?') and len(g) > 1:
			g = g[:-1]
		if fold_yo:
			g = g.replace('ё', 'е')
		if g[:1].islower():
			out.add(g)
	return out


def norm_gloss(
	g: str,
	strip_uncertain: bool = True,
	fold_case: bool = True,
	fold_yo: bool = True,
	known_lower: set[str] | None = None,
	merge: bool = True,
) -> str:
	g = nfc(g).strip()
	g = ''.join(CANON_APOS if ch in APOS_VARIANTS else CHAR_FIXES.get(ch, ch) for ch in g)
	g = g.strip('"\u00AB\u00BB')
	if g.count('(') != g.count(')'):
		g = g.strip('()')
	g = g.strip('"\u00AB\u00BB')
	if strip_uncertain and g.endswith('?') and len(g) > 1:
		g = g[:-1]
	g = fix_homoglyphs(g)
	if fold_yo:
		g = g.replace('ё', 'е').replace('Ё', 'Е')
	if fold_case and g[:1].isupper():
		low = g[0].lower() + g[1:]
		if known_lower is not None and low in known_lower:
			g = low
	if merge:
		g = GLOSS_MERGE.get(g, g)
	return g


def is_junk_gloss(g: str) -> bool:
	s = g.strip()
	return not s or not re.search(r'[\w]', s) or s.isdigit()


def clean_token(tok: str) -> str:
	t = nfc(tok).replace('==', '').replace('^', '')
	t = re.sub(r'^\.{2,}', '', t)
	prev = None
	while prev != t:
		prev, t = t, TRAIL_PAUSE_RE.sub('', t)
	return t


def unglossed(tok: str) -> bool:
	return bool(UNGLOSSED_RE.match(clean_token(tok).strip(CSV_STRIP)))


def clean_text(text: str | None) -> str:
	out = []
	for tok in (text or '').split():
		if unglossed(tok):
			continue
		c = clean_token(tok)
		if c:
			out.append(c)
	return ' '.join(out)


def clean_row(row: dict[str, str]) -> tuple[dict[str, str], str]:
	r = dict(row)
	tr = (r.get('transcription') or '').split()
	sg = (r.get('segmentation') or '').split()
	gl = (r.get('glosses') or '').split()
	n_x = sum(unglossed(t) for t in sg)
	status = 'ok'
	if sg and gl and len(sg) - n_x == len(gl) and n_x:
		status = 'xx'
	keep_sg = [clean_token(t) for t in sg if not (status == 'xx' and unglossed(t))]
	r['segmentation'] = ' '.join(t for t in keep_sg if t)
	r['transcription'] = clean_text(' '.join(tr))
	if sg and gl and len([t for t in keep_sg if t]) != len(gl):
		status = 'mismatch'
	return r, status


def is_punct(tok: str) -> bool:
	return bool(tok) and all(unicodedata.category(ch)[0] in 'PS' for ch in tok)


def surface_words_raw(text: str | None, *, clean_pause: bool = False) -> list[str]:
	s = clean_text(text) if clean_pause else (text or '')
	toks = [t.strip(CSV_STRIP) for t in nfc(s).lower().split()]
	toks = [t for t in toks if t and not is_punct(t)]
	out: list[str] = []
	for t in toks:
		if out and (out[-1].endswith('=') or t.startswith('=')):
			out[-1] += t
		else:
			out.append(t)
	return [w for w in out if w.replace('=', '')]


def surface_words(text: str | None, *, clean_pause: bool = False) -> list[str]:
	return [w.replace('=', '') for w in surface_words_raw(text, clean_pause=clean_pause)]


def seg_pairs(seg: str | None, gloss: str | None) -> list[tuple[str, str]] | None:
	m = [t for t in nfc(seg).lower().replace('=', '-').split() if not is_punct(t)]
	g = [t for t in (gloss or '').replace('=', '-').split() if not is_punct(t)]
	if not m or len(m) != len(g):
		return None
	return list(zip(m, g, strict=True))


def project(surface: str, morphs: list[str]) -> list[str] | None:
	canon = ''.join(morphs)
	ends = list(accumulate(len(x) for x in morphs))[:-1]
	if canon == surface:
		cuts = ends
	else:
		pos = list(range(len(canon) + 1))
		for _, i1, i2, j1, j2 in difflib.SequenceMatcher(None, canon, surface, autojunk=False).get_opcodes():
			for k in range(i1, i2 + 1):
				pos[k] = j1 + (round((k - i1) * (j2 - j1) / (i2 - i1)) if i2 > i1 else 0)
		cuts = [pos[e] for e in ends]
	cuts = [
		c + next((i for i, ch in enumerate(surface[c:]) if not unicodedata.combining(ch)), len(surface) - c)
		for c in cuts
	]
	edges = [0] + cuts + [len(surface)]
	if any(b <= a for a, b in zip(edges[:-1], edges[1:], strict=True)):
		return None
	return [surface[a:b] for a, b in zip(edges[:-1], edges[1:], strict=True)]


def row_morphs(
	row: dict[str, str],
	source: str = 'surface',
	*,
	clean_pause: bool = False,
) -> tuple[list[list[str]], list[str], int] | None:
	r = clean_row(row)[0] if clean_pause else row
	pairs = seg_pairs(r.get('segmentation', ''), r.get('glosses', ''))
	if not pairs:
		return None
	canon = [a.split('-') for a, _ in pairs]
	glosses = [c for _, c in pairs]
	if source == 'segmentation':
		return canon, glosses, 0
	surf = surface_words(r.get('transcription', ''), clean_pause=clean_pause)
	if len(surf) != len(canon):
		return canon, glosses, 0
	out, n = [], 0
	for w, ms in zip(surf, canon, strict=True):
		ms = [x for x in ms if x] or [w]
		p = project(w, ms) if len(ms) > 1 else [w]
		n += p is not None
		out.append(p or ms)
	return out, glosses, n


def write_igt(rows: list[dict[str, str]], dst: str, source: str = 'surface', *, clean_pause: bool = False) -> dict[str, int]:
	st = {'rows': len(rows), 'kept': 0, 'words': 0, 'surface_words': 0}
	lines: list[str] = []
	k = 0
	for r in rows:
		res = row_morphs(r, source, clean_pause=clean_pause)
		if not res:
			continue
		morphs, glosses, n = res
		k += 1
		st['kept'] += 1
		st['words'] += len(morphs)
		st['surface_words'] += n
		tr = (r.get('translation') or '').replace('\n', ' ')
		lines += [
			f'{k}>\t' + '\t'.join('-'.join(m) for m in morphs),
			f'{k}<\t' + '\t'.join(glosses),
			f'{k}=\t{tr}',
			'',
		]
	os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
	with open(dst, 'w', encoding='utf-8') as f:
		f.write('\n'.join(lines))
	return st


def parse_ids(key: str) -> list[int]:
	ids: list[int] = []
	for part in key.split(','):
		nums = [int(x) for x in re.split(r'[_\-]', part) if x]
		ids += list(range(min(nums), max(nums) + 1)) if len(nums) >= 2 else nums
	return ids


def is_speaker_code(tok: str) -> bool:
	t = tok.strip()
	return bool(SPEAKER_RE.fullmatch(t)) and any(c in CYRILLIC_UPPER for c in t[:-1])


def is_annot(tok: str) -> bool:
	if is_speaker_code(tok):
		return True
	t = tok.strip(IGT_STRIP)
	return len(t) == 0 or (t[0] + t[-1]) in ('()', '[]')


def cells(line: str) -> list[str]:
	out: list[str] = []
	for c in line.split('\t'):
		c = c.strip()
		if not c:
			continue
		if (c[0] + c[-1]) in ('()', '[]'):
			out.append(c)
		else:
			out += c.split()
	return out


def parse_file(path: str, warn=print) -> list[Example]:
	src_by_id: dict[int, list[str]] = {}
	gloss_by_id: dict[int, list[str]] = {}
	src_alias: dict[int, int] = {}
	seen: set[int] = set()
	examples: list[Example] = []
	with open(path, encoding='utf-8') as f:
		for raw in f:
			line = raw.rstrip('\n')
			if not line.strip() or line.lstrip().startswith('#'):
				continue
			if m := SRC_RE.match(line):
				ks = parse_ids(m.group(1))
				src_by_id[ks[0]] = cells(m.group(2))
				for extra in ks[1:]:
					src_alias[extra] = ks[0]
				continue
			if m := GLOSS_RE.match(line):
				ks = parse_ids(m.group(1))
				gloss_by_id[ks[0]] = cells(m.group(2))
				continue
			if not (m := TRANS_RE.match(line)):
				continue
			ids = list(dict.fromkeys(src_alias.get(i, i) for i in parse_ids(m.group(1))))
			trans = m.group(2).strip()
			src_tot, gloss_tot, ok = [], [], True
			for i in ids:
				if i in seen:
					warn(f'{i}: id already used by another translation')
				seen.add(i)
				if i not in src_by_id or i not in gloss_by_id:
					warn(f'{i}: missing >/< pair')
					ok = False
					continue
				sc, gc = src_by_id[i], gloss_by_id[i]
				if len(sc) != len(gc):
					warn(f'{i}: cell count mismatch > ({len(sc)}) vs < ({len(gc)})')
					ok = False
					continue
				for s, g in zip(sc, gc, strict=True):
					if not (is_annot(s) or is_annot(g)):
						src_tot.append(s.strip(IGT_STRIP))
						gloss_tot.append(g.strip(IGT_STRIP))
			if ok and src_tot:
				examples.append(Example(ids, src_tot, gloss_tot, trans))
	for i in sorted((set(src_by_id) | set(gloss_by_id)) - seen):
		warn(f'{i}: >/< present without translation, skipped')
	return examples


def find_files(inputs: list[str]) -> list[str]:
	paths: list[str] = []
	for p in inputs:
		paths += sorted(glob.glob(os.path.join(p, '*.txt'))) if os.path.isdir(p) else [p]
	return paths


def parse_corpus(paths: list[str], warn=print) -> list[Example]:
	examples: list[Example] = []
	for p in paths:
		examples += parse_file(p, warn=lambda w, p=p: warn(f'{p}: {w}'))
	return examples


def flatten_words(examples: list[Example], strip_hyphens: bool = True) -> list[WordExample]:
	out: list[WordExample] = []
	for ex in examples:
		trans_toks = ex.trans.split()
		for s, g in zip(ex.src, ex.gloss, strict=True):
			gm = g.split('-')
			src = s.replace('-', '') if strip_hyphens else s
			out.append(WordExample(src, gm, len(gm), trans_toks, ex.ids, morph_bounds(s)))
	return out


def collect_known_lower(examples: list[Example], fold_yo: bool = True) -> set[str]:
	return collect_lower_glosses((g for ex in examples for gl in ex.gloss for g in gl.split('-')), fold_yo=fold_yo)


def normalize_corpus(examples: list[Example], warn=None, known_lower: set[str] | None = None) -> list[Example]:
	if known_lower is None:
		known_lower = collect_known_lower(examples)
	out, dropped = [], 0
	for ex in examples:
		src, gloss = [], []
		for s, g in zip(ex.src, ex.gloss, strict=True):
			ms = g.split('-')
			if any(is_junk_gloss(m) for m in ms):
				dropped += 1
				continue
			src.append('-'.join(norm_source(p) for p in s.split('-')))
			gloss.append('-'.join(norm_gloss(m, known_lower=known_lower) for m in ms))
		if src:
			out.append(Example(ex.ids, src, gloss, ex.trans))
	if dropped and warn:
		warn(f'dropped words with junk gloss: {dropped}')
	return out


def split_examples(examples: list[Example], train_ratio: float, dev_ratio: float, seed: int) -> tuple[list[Example], list[Example], list[Example]]:
	items = list(examples)
	random.Random(seed).shuffle(items)
	n = len(items)
	n_tr, n_dv = int(n * train_ratio), int(n * dev_ratio)
	return items[:n_tr], items[n_tr:n_tr + n_dv], items[n_tr + n_dv:]


def split_files(paths: list[str], train_ratio: float, dev_ratio: float, seed: int, warn=print) -> tuple[list[str], list[str], list[str]]:
	sizes = [(p, len(parse_file(p, warn=lambda _: None))) for p in paths]
	random.Random(seed).shuffle(sizes)
	sizes.sort(key=lambda x: -x[1])
	total = sum(n for _, n in sizes) or 1
	target = {'train': total * train_ratio, 'dev': total * dev_ratio, 'test': total * (1 - train_ratio - dev_ratio)}
	got = {k: 0 for k in target}
	buckets: dict[str, list[str]] = {k: [] for k in target}
	for p, n in sizes:
		b = max(target, key=lambda k: target[k] - got[k])
		buckets[b].append(p)
		got[b] += n
	for k in ('train', 'dev', 'test'):
		warn(f'{k}: {len(buckets[k])} files, {got[k]} sentences')
	return buckets['train'], buckets['dev'], buckets['test']


@lru_cache(maxsize=8192)
def _lemmas_cached(text: str, lang: str) -> tuple[str, ...]:
	import simplemma
	stop = STOP_RU if lang == 'ru' else STOP_EN
	toks = (simplemma.lemmatize(w, lang=lang).lower() for w in re.findall(r'[^\W\d_]+', text.lower()))
	return tuple(t for t in toks if t not in stop)


def lemmas(text: str | None, lang: str = 'en') -> list[str]:
	if not text or not text.strip():
		return []
	return list(_lemmas_cached(text, lang))


def clear_lemma_cache() -> None:
	_lemmas_cached.cache_clear()
