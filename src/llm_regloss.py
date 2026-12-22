# stage 2 confidence-gated grounded LLM re-glossing (regloss), track 3 full-mode glossing, and contamination probe
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter, defaultdict

from src.llm_client import LLMClient
from src.text import nfc, surface_words

SYS_PROMPT = (
	'You are an expert field linguist. You produce interlinear glossed text following the Leipzig Glossing Rules, '
	'in the exact conventions of the corpus you are shown. You answer with JSON only.'
)

LANG_DISPLAY = {
	'Gitksan': 'Gitksan',
	'Lezgi': 'Lezgian',
	'Natugu': 'Natügu',
	'Nyangbo': 'Nyangbo (Tutrugbu)',
	'Ainu': 'Ainu',
	'Tsou': 'Tsou',
	'Amis': 'Amis',
	'Even': 'Even',
	'Japhug': 'Japhug',
	'Mukri': 'Mukri Kurdish (Central Kurdish)',
	'Sakha': 'Sakha (Yakut)',
	'Shughni': 'Shughni',
	'Nivkh': 'Nivkh',
}


def is_gram(g: str) -> bool:
	return bool(g) and not any(c.islower() for c in g) and not g.isdigit()


def spell(s: str) -> str:
	return re.sub(r'[-=\s]', '', nfc(s).lower())


def read_pool(paths: list[str]) -> list[dict]:
	out = []
	for p in paths:
		if p.endswith('.csv'):
			with open(p, encoding='utf-8-sig') as f:
				for r in csv.DictReader(f):
					sg, gl = nfc(r.get('segmentation')).split(), nfc(r.get('glosses')).split()
					if not sg or len(sg) != len(gl):
						continue
					m = [re.split(r'[-=]', w) for w in sg]
					g = [re.split(r'[-=]', w) for w in gl]
					out.append({
						'w': [''.join(x) for x in m],
						'm': m,
						'g': g,
						't': r.get('translation') or '',
						'src': p,
						'seg_line': ' '.join(sg),
						'gl_line': ' '.join(gl),
					})
			continue
		cur: dict = {}
		with open(p, encoding='utf-8') as f:
			for line in f:
				k, _, v = line.rstrip('\n').partition('\t')
				if k.endswith('>'):
					cur = {'m': [w.split('-') for w in v.split('\t')] if v else []}
				elif k.endswith('<'):
					cur['g'] = [w.split('-') for w in v.split('\t')] if v else []
				elif k.endswith('='):
					if cur.get('m') and len(cur['m']) == len(cur.get('g', [])):
						cur.update({
							'w': [''.join(x) for x in cur['m']],
							't': v,
							'src': p,
							'seg_line': ' '.join('-'.join(x) for x in cur['m']),
							'gl_line': ' '.join('-'.join(x) for x in cur['g']),
						})
						out.append(cur)
					cur = {}
	return out


def inventory(pool: list[dict], top: int = 90) -> list[tuple[str, int, list[str]]]:
	lab: Counter = Counter()
	forms: dict[str, Counter] = defaultdict(Counter)
	for s in pool:
		for ms, gs in zip(s['m'], s['g']):
			if len(ms) != len(gs):
				continue
			for m, g in zip(ms, gs, strict=True):
				if is_gram(g):
					lab[g] += 1
					forms[g][m.lower()] += 1
	return [(g, c, [f for f, _ in forms[g].most_common(3)]) for g, c in lab.most_common(top)]


def word_lexicon(pool: list[dict]) -> dict[str, Counter]:
	lx: dict[str, Counter] = defaultdict(Counter)
	for s in pool:
		for w, ms, gs in zip(s['w'], s['m'], s['g']):
			lx[w.lower()]['-'.join(ms) + ' = ' + '-'.join(gs)] += 1
	return lx


def char_ngrams(w: str, n: int = 3) -> set[str]:
	s = f'#{w.lower()}#'
	return {s[i:i + n] for i in range(max(1, len(s) - n + 1))}


class Retriever:
	def __init__(self, pool: list[dict]) -> None:
		self.pool = pool
		self.ws = [set(x.lower() for x in s['w']) for s in pool]
		self.gs = [set().union(*(char_ngrams(x) for x in s['w'])) if s['w'] else set() for s in pool]
		self.by_word: dict[str, list[int]] = defaultdict(list)
		for i, ws in enumerate(self.ws):
			for w in ws:
				self.by_word[w].append(i)

	def top(self, words: list[str], asked: list[str], k: int, exclude_text: str | None = None) -> list[dict]:
		ws = {w.lower() for w in words}
		g = set().union(*(char_ngrams(w) for w in words)) if words else set()
		score = []
		for i, (pw, pg) in enumerate(zip(self.ws, self.gs, strict=True)):
			if exclude_text is not None and spell(' '.join(self.pool[i]['w'])) == exclude_text:
				continue
			j = len(g & pg) / max(1, len(g | pg))
			score.append((len(ws & pw) + 2.0 * j, i))
		score.sort(reverse=True)
		pick: list[int] = []
		for w in asked:
			for i in self.by_word.get(w.lower(), [])[:1]:
				if i not in pick and (exclude_text is None or spell(' '.join(self.pool[i]['w'])) != exclude_text):
					pick.append(i)
		for _, i in score:
			if len(pick) >= k:
				break
			if i not in pick:
				pick.append(i)
		return [self.pool[i] for i in pick[:k]]


def read_evidence(paths: list[str] | None) -> dict[str, list[list[str]]]:
	ev: dict[str, list[list[str]]] = {}
	for p in paths or []:
		with open(p, encoding='utf-8') as f:
			for line in f:
				if not line.strip():
					continue
				r = json.loads(line)
				cur = ev.setdefault(r['id'], [])
				for j, xs in enumerate(r['words']):
					while len(cur) <= j:
						cur.append([])
					cur[j] += [x for x in xs if x not in cur[j]]
	return ev


def example_block(i: int, s: dict) -> str:
	return (
		f'[{i}] text: {" ".join(s["w"])}\n'
		f'    segmented: {s["seg_line"]}\n'
		f'    glosses: {s["gl_line"]}\n'
		f'    translation: {s["t"]}'
	)


def grounding_blocks(
	lang: str,
	metalang: str,
	words: list[str],
	exs: list[dict],
	refs: list[dict],
	inv: list[tuple[str, int, list[str]]],
	ev: list[list[str]],
	notes: str,
	gloss_lang: str = 'English',
) -> list[str]:
	joiner = '_' if lang == 'Sakha' else '.'
	blocks = [
		f'Language: {LANG_DISPLAY.get(lang, lang)}. Translations are in {metalang}. Glosses are in {gloss_lang}: '
		f'lexical meanings as {gloss_lang} words (several words joined with "{joiner}"), grammatical morphemes as the '
		f'corpus labels below. Morphemes are separated by "-" in both the segmentation and the glosses, with exactly '
		f'one gloss per morpheme.'
	]
	if notes:
		blocks.append('Grammar notes:\n' + notes.strip())
	if inv:
		blocks.append(
			'Grammatical labels of this corpus (label: example forms):\n'
			+ '\n'.join(f'{g}: {", ".join(f) if f else "-"}' for g, _, f in inv)
		)
	if refs:
		blocks.append(
			'Glossed sentences from the SAME corpus as the sentence to gloss (follow their conventions first):\n'
			+ '\n'.join(example_block(i, s) for i, s in enumerate(refs, 1))
		)
	if exs:
		off = len(refs)
		blocks.append(
			'Other glossed sentences of the language (most similar first):\n'
			+ '\n'.join(example_block(i, s) for i, s in enumerate(exs, off + 1))
		)
	dl = [f'- {w}: ' + ' | '.join(ev[j][:4]) for j, w in enumerate(words) if j < len(ev) and ev[j]]
	if dl:
		blocks.append('Dictionary / analyser evidence for words of the sentence (may be incomplete or wrong):\n' + '\n'.join(dl))
	return blocks


def build_prompt(
	lang: str,
	metalang: str,
	row: dict[str, str],
	words: list[str],
	analysis: list[tuple[list[str], list[str], list[float]]] | None,
	asked: set[int],
	exs: list[dict],
	refs: list[dict],
	inv: list[tuple[str, int, list[str]]],
	ev: list[list[str]],
	notes: str,
	gloss_lang: str = 'English',
) -> str:
	blocks = grounding_blocks(lang, metalang, words, exs, refs, inv, ev, notes, gloss_lang=gloss_lang)
	blocks.append(f'Sentence to gloss:\ntext: {" ".join(words)}\ntranslation: {row.get("translation", "")}')
	lines = []
	for j, w in enumerate(words):
		mark = '?? ' if j in asked else ''
		if analysis is not None:
			ms, gs, cf = analysis[j]
			lines.append(f'{j + 1}. {mark}{w}: {"-".join(ms)} = {"-".join(gs)} [{min(cf) if cf else 1.0:.2f}]')
		else:
			lines.append(f'{j + 1}. {mark}{w}')
	head = (
		'Current automatic analysis (word: segmentation = glosses [lowest confidence]); words marked ?? need your decision:'
		if analysis is not None else 'Words (all marked ?? need your analysis):'
	)
	blocks.append(head + '\n' + '\n'.join(lines))
	sample = '{"words": [{"n": 2, "seg": "ab-cd", "gloss": "walk-PFV"}]}' if gloss_lang == 'English' else '{"words": [{"n": 2, "seg": "ви-дь", "gloss": "идти-IND"}]}'
	blocks.append(
		'For every word marked ??, give its segmentation (the pieces, joined with "-", must spell the word) and its '
		'glosses (one per piece, joined with "-"). Use the corpus labels above for grammatical morphemes; keep the '
		f'current analysis when it is right; never gloss punctuation.\nReply with JSON only, e.g. {sample}'
	)
	return '\n\n'.join(blocks)


def parse_reply(text: str | None) -> dict[int, tuple[list[str], list[str]]]:
	m = re.search(r'\{.*\}', text or '', re.S)
	if not m:
		return {}
	try:
		obj = json.loads(m.group())
	except json.JSONDecodeError:
		return {}
	out: dict[int, tuple[list[str], list[str]]] = {}
	for x in (obj.get('words', []) if isinstance(obj, dict) else []):
		if not isinstance(x, dict):
			continue
		try:
			n = int(x.get('n')) - 1
		except (TypeError, ValueError):
			continue
		seg = str(x.get('seg') or '').strip()
		gl = str(x.get('gloss') or '').strip()
		if gl and ' ' not in gl:
			out[n] = ([p for p in re.split(r'[-=]', seg) if p] if seg else [], re.split(r'[-=]', gl))
	return out


def validate_word_edit(
	word: str,
	cur_seg: list[str],
	cand: tuple[list[str], list[str]],
	inv_set: set[str],
	*,
	mode: str = 'regloss',
	allow_gloss_only: bool = False,
	min_inv_strict: int = 80,
) -> tuple[list[str] | None, list[str] | None, str]:
	ps, pg = cand
	if allow_gloss_only:
		sp_ok = re.sub(r"[-=\s'.]", '', nfc(''.join(ps)).lower()) == re.sub(r"[-=\s'.]", '', nfc(word).lower())
	else:
		sp_ok = spell(''.join(ps)) == spell(word)
	gloss_only = False
	if ps and len(ps) == len(pg) and sp_ok:
		new_s, new_g = ps, pg
	elif len(pg) == len(cur_seg) or mode == 'full' or allow_gloss_only:
		new_s, new_g = None, pg
		gloss_only = True
	else:
		return None, None, 'morpheme_count'

	bad = [x for x in new_g if is_gram(x) and x not in inv_set]
	if bad and mode == 'regloss':
		malformed = any(x == '?' or (len(x) == 1 and x not in {'Q', 'A', 'S', 'O', 'P', 'T'}) for x in bad)
		if len(inv_set) >= min_inv_strict or malformed:
			return None, None, 'outside_inventory'
	return new_s, new_g, ('gloss_only' if gloss_only else 'ok')


def run_probe(a: argparse.Namespace, rows: list[dict[str, str]], pool: list[dict], gold: dict[str, dict[str, str]], shots: int) -> None:
	from glossing import evaluate_glosses
	ids = [r['id'] for r in rows if r['id'] in gold and gold[r['id']].get('glosses', '').strip()][:a.probe_n]
	shot_block = ''
	if shots > 0 and pool:
		ex_lines = [
			f'[{i}] text: {" ".join(s["w"])}\n    segmented: {s["seg_line"]}\n    glosses: {s["gl_line"]}\n    translation: {s["t"]}'
			for i, s in enumerate(pool[:shots], 1)
		]
		shot_block = 'Examples:\n' + '\n'.join(ex_lines) + '\n\n'
	prompts = []
	for rid in ids:
		r = gold[rid]
		ws = surface_words(r.get('transcription', ''), clean_pause=a.clean_pause)
		tr_line = f'\ntranslation: {r.get("translation", "")}' if a.probe_with_tr else ''
		prompts.append(
			f'Language: {LANG_DISPLAY.get(a.lang, a.lang)}. Gloss every word in {a.gloss_lang} following the Leipzig Glossing Rules.\n\n'
			f'{shot_block}Sentence:\ntext: {" ".join(ws)}{tr_line}\n'
			'Reply with JSON only: {"words": [{"n": 1, "seg": "...", "gloss": "..."}, ...]}'
		)
	client = LLMClient(
		a.model,
		base_url=a.base_url,
		key_env=a.key_env,
		cache_path=a.cache,
		workers=a.workers,
		max_tokens=a.max_tokens,
		extra_body=json.loads(a.extra_body) if a.extra_body else None,
	)
	replies = client.run_batch(SYS_PROMPT, prompts)
	preds_all, golds_all, preds_parsed, golds_parsed = [], [], [], []
	for rid, rep in zip(ids, replies, strict=True):
		ws = surface_words(gold[rid].get('transcription', ''), clean_pause=a.clean_pause)
		ans = parse_reply(rep)
		g_str = gold[rid]['glosses']
		golds_all.append(g_str)
		if ans:
			line = ' '.join('-'.join(ans[j][1]) if j in ans else '?' for j in range(len(ws)))
			preds_all.append(line)
			preds_parsed.append(line)
			golds_parsed.append(g_str)
		else:
			preds_all.append(' '.join('?' for _ in ws))
	mer_all = 100.0 * evaluate_glosses(preds_all, golds_all)['morphemes']['error_rate']
	mer_p = 100.0 * evaluate_glosses(preds_parsed, golds_parsed)['morphemes']['error_rate'] if preds_parsed else 100.0
	print(f'probe {shots}-shot (tr={a.probe_with_tr}): parsed {len(preds_parsed)}/{len(ids)}, full MER {mer_all:.2f}, parsed MER {mer_p:.2f}')


def run(a: argparse.Namespace) -> None:
	with open(a.rows, encoding='utf-8-sig') as f:
		rows = list(csv.DictReader(f))
	if a.glottocode:
		rows = [r for r in rows if r.get('glottocode') == a.glottocode]
	gold = {}
	if a.gold and os.path.exists(a.gold):
		with open(a.gold, encoding='utf-8-sig') as f:
			gold = {r['id']: r for r in csv.DictReader(f)}
	pool = read_pool(a.pool)
	if a.mode == 'probe':
		run_probe(a, rows, pool, gold, a.probe_shots)
		return

	refs = read_pool(a.ref) if a.ref else []
	inv = inventory(pool + refs)
	inv_set = {g for g, _, _ in inventory(pool + refs, top=10 ** 6)}
	lex = word_lexicon(pool + refs)
	ret = Retriever(pool)
	ev = read_evidence(a.evidence)
	notes = ''
	if a.notes:
		with open(a.notes, encoding='utf-8') as f:
			notes = f.read()
	print(f'preflight: {len(rows)} rows, pool {len(pool)} sents ({len(inv_set)} tags), refs {len(refs)}, mode {a.mode}, tau {a.tau}')

	items = []
	if a.mode == 'regloss':
		with open(a.dump, encoding='utf-8') as f:
			dump = {r['id']: r for r in (json.loads(l) for l in f if l.strip())}
		for r in rows:
			d = dump.get(r['id'])
			if d is None:
				continue
			words = [''.join(ms) for ms in d['ms']]
			ana = [(ms, gs, cf) for ms, gs, cf in zip(d['ms'], d['gs'], d['cf'], strict=True)]
			asked = []
			for j, (_, _, cf, un) in enumerate(zip(d['ms'], d['gs'], d['cf'], d['unamb'], strict=True)):
				if a.pure_cf:
					if any(c < a.tau for c in cf):
						asked.append(j)
				else:
					known = lex.get(words[j].lower())
					if known and len(known) == 1:
						continue
					if any(c < a.tau and not u for c, u in zip(cf, un, strict=True)):
						asked.append(j)
			items.append((r, words, ana, asked))
	else:
		for r in rows:
			words = surface_words(r.get('transcription', ''), clean_pause=a.clean_pause)
			items.append((r, words, None, list(range(len(words)))))

	n_ask = sum(len(x[3]) for x in items)
	n_words = sum(len(x[1]) for x in items)
	print(f'asked: {n_ask}/{n_words} words in {sum(1 for x in items if x[3])} sentences')

	prompts: list[str | None] = []
	for r, words, ana, asked in items:
		if not asked:
			prompts.append(None)
			continue
		exclude = spell(' '.join(words))
		rf = [s for s in refs if spell(' '.join(s['w'])) != exclude]
		ref_txt = {spell(' '.join(s['w'])) for s in rf}
		exs = [
			s for s in ret.top(words, [words[j] for j in asked], a.k + len(rf), exclude_text=exclude)
			if spell(' '.join(s['w'])) not in ref_txt
		][:a.k]
		prompts.append(build_prompt(a.lang, a.metalang, r, words, ana, set(asked), exs, rf, inv, ev.get(r['id'], []), notes, a.gloss_lang))

	replies = [''] * len(prompts)
	if a.backend == 'api':
		client = LLMClient(
			a.model,
			base_url=a.base_url,
			key_env=a.key_env,
			cache_path=a.cache,
			workers=a.workers,
			max_tokens=a.max_tokens,
			extra_body=json.loads(a.extra_body) if a.extra_body else None,
		)
		idx = [i for i, u in enumerate(prompts) if u]
		outs = client.run_batch(SYS_PROMPT, [prompts[i] for i in idx])
		for i, o in zip(idx, outs, strict=True):
			replies[i] = o

	st: Counter = Counter()
	new_rows, logs = [], []
	for (r, words, ana, asked), reply in zip(items, replies, strict=True):
		if ana is not None:
			segs, gls = [list(x[0]) for x in ana], [list(x[1]) for x in ana]
		else:
			segs, gls = [], []
			for w in words:
				k_hit = lex.get(w.lower())
				s_, g_ = k_hit.most_common(1)[0][0].split(' = ') if k_hit else (w, '?')
				segs.append(s_.split('-'))
				gls.append(g_.split('-'))
		ans = parse_reply(reply) if a.backend == 'api' else {}
		if a.backend == 'api' and asked and not ans:
			st['unparsed'] += 1
		for j in asked:
			st['asked'] += 1
			if a.backend != 'api' or j not in ans:
				continue
			new_s, new_g, reason = validate_word_edit(
				words[j],
				segs[j],
				ans[j],
				inv_set,
				mode=a.mode,
				allow_gloss_only=a.allow_gloss_only,
				min_inv_strict=a.min_inv_strict,
			)
			if new_g is None:
				st[f'rejected_{reason}'] += 1
				continue
			if reason == 'gloss_only':
				st['gloss_only'] += 1
			if new_g != gls[j]:
				st['changed'] += 1
			gls[j] = new_g
			if new_s is not None:
				segs[j] = new_s
		new_rows.append({
			**r,
			'segmentation': ' '.join('-'.join(s) for s in segs),
			'glosses': ' '.join('-'.join(g) for g in gls),
		})
		logs.append({'id': r['id'], 'asked': asked, 'reply': reply})

	fields = list(rows[0].keys()) if rows else []
	os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
	with open(a.out, 'w', encoding='utf-8', newline='') as f:
		w = csv.DictWriter(f, fieldnames=fields)
		w.writeheader()
		w.writerows(new_rows)
	log_path = os.path.splitext(a.out)[0] + '.log.jsonl'
	with open(log_path, 'w', encoding='utf-8') as f:
		for x in logs:
			f.write(json.dumps(x, ensure_ascii=False) + '\n')
	print(f'stats: {dict(st)}')
	print(f'predictions -> {a.out}')
	ids = [x['id'] for x in new_rows if x['id'] in gold and gold[x['id']].get('glosses', '').strip()]
	if ids:
		from glossing import evaluate_glosses
		mer = 100.0 * evaluate_glosses([x['glosses'] for x in new_rows if x['id'] in ids], [gold[i]['glosses'] for i in ids])['morphemes']['error_rate']
		print(f'DEV MER {mer:.2f} ({len(ids)} sentences)')


def make_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description='confidence-gated grounded LLM re-glossing and full-mode glossing')
	p.add_argument('--mode', choices=['regloss', 'full', 'probe'], required=True)
	p.add_argument('--lang', required=True)
	p.add_argument('--metalang', default='English')
	p.add_argument('--gloss-lang', default='English', dest='gloss_lang')
	p.add_argument('--rows', required=True)
	p.add_argument('--dump', default=None)
	p.add_argument('--glottocode', default=None)
	p.add_argument('--pool', nargs='+', required=True)
	p.add_argument('--ref', nargs='*', default=[])
	p.add_argument('--evidence', nargs='*', default=[])
	p.add_argument('--notes', default=None)
	p.add_argument('--gold', default=None)
	p.add_argument('--tau', type=float, default=0.5)
	p.add_argument('--pure-cf', action='store_true', dest='pure_cf')
	p.add_argument('--min-inv-strict', type=int, default=80, dest='min_inv_strict')
	p.add_argument('--allow-gloss-only', action='store_true', dest='allow_gloss_only')
	p.add_argument('--clean-pause', action='store_true', dest='clean_pause')
	p.add_argument('--k', type=int, default=8)
	p.add_argument('--backend', choices=['keep', 'api'], default='api')
	p.add_argument('--model', default='deepseek/deepseek-v4-pro')
	p.add_argument('--base-url', default=None, dest='base_url')
	p.add_argument('--key-env', default=None, dest='key_env')
	p.add_argument('--cache', default=None)
	p.add_argument('--workers', type=int, default=6)
	p.add_argument('--max-tokens', type=int, default=1500, dest='max_tokens')
	p.add_argument('--extra-body', default=None, dest='extra_body')
	p.add_argument('--probe-n', type=int, default=30, dest='probe_n')
	p.add_argument('--probe-shots', type=int, default=0, dest='probe_shots')
	p.add_argument('--probe-with-tr', action='store_true', dest='probe_with_tr')
	p.add_argument('--out', default='out.csv')
	return p


if __name__ == '__main__':
	run(make_parser().parse_args())
