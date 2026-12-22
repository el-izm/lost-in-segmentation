# stage 2 cross-family LLM combination: Strict Consensus and anonymized Grounded Pairwise A/B judge
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter

from src.llm_client import LLMClient
from src.llm_regloss import Retriever, grounding_blocks, inventory, read_evidence, read_pool, spell
from src.text import surface_words

JUDGE_SYS = (
	'You are an expert field linguist adjudicating between two candidate interlinear glosses following the '
	'Leipzig Glossing Rules and the exact conventions of the corpus you are shown. You answer with JSON only.'
)


def canon_eq(tok: str) -> str:
	return tok.strip().replace('=', '-')


def strict_merge_sentence(
	base_seg: str,
	base_gl: str,
	a_seg: str,
	a_gl: str,
	b_seg: str,
	b_gl: str,
	*,
	update_seg: bool = False,
) -> tuple[str, str, int]:
	bs, bg = base_seg.split(), base_gl.split()
	as_, ag = a_seg.split(), a_gl.split()
	bs_, bg_ = b_seg.split(), b_gl.split()
	if not (len(bg) == len(ag) == len(bg_)):
		return base_seg, base_gl, 0
	out_g = list(bg)
	out_s = list(bs) if len(bs) == len(bg) else list(as_)
	adopted = 0
	for j in range(len(bg)):
		if canon_eq(ag[j]) == canon_eq(bg_[j]):
			out_g[j] = ag[j]
			if out_g[j] != bg[j]:
				adopted += 1
			if update_seg and j < len(as_) and j < len(bs_) and canon_eq(as_[j]) == canon_eq(bs_[j]):
				if len(canon_eq(as_[j]).split('-')) == len(canon_eq(ag[j]).split('-')):
					out_s[j] = as_[j]
	return ' '.join(out_s), ' '.join(out_g), adopted


def build_pairwise_prompt(
	lang: str,
	metalang: str,
	row: dict[str, str],
	words: list[str],
	cand_a: list[tuple[str, str]],
	cand_b: list[tuple[str, str]],
	dis_idx: list[int],
	swapped: dict[int, bool],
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
		sa, ga = cand_a[j]
		sb, gb = cand_b[j]
		if j not in swapped:
			lines.append(f'{j + 1}. {w}: {sa} = {ga}')
		else:
			opt_a = f'{sb} = {gb}' if swapped[j] else f'{sa} = {ga}'
			opt_b = f'{sa} = {ga}' if swapped[j] else f'{sb} = {gb}'
			lines.append(f'{j + 1}. ?? {w} -> Option A: {opt_a} | Option B: {opt_b}')
	blocks.append(
		'Agreed words and candidate pairs for disagreed words (marked ??):\n' + '\n'.join(lines)
	)
	sample_n = dis_idx[0] + 1
	blocks.append(
		'For every disagreed word marked ??, choose Option A or Option B according to the corpus conventions, '
		'grammatical label inventory, dictionary/analyser evidence, and sentence translation.\n'
		f'Reply with JSON only, e.g. {{"choices": [{{"n": {sample_n}, "pick": "A"}}]}}'
	)
	return '\n\n'.join(blocks)


def parse_judge_reply(text: str | None) -> dict[int, str]:
	m = re.search(r'\{.*\}', text or '', re.S)
	if not m:
		return {}
	try:
		obj = json.loads(m.group())
	except json.JSONDecodeError:
		return {}
	if not isinstance(obj, dict):
		return {}
	items = obj.get('choices') if isinstance(obj.get('choices'), list) else obj.get('words', [])
	out: dict[int, str] = {}
	for item in (items if isinstance(items, list) else []):
		if not isinstance(item, dict):
			continue
		try:
			n = int(item.get('n', item.get('i', -1))) - 1
		except (TypeError, ValueError):
			continue
		ch = str(item.get('pick', item.get('choice', item.get('answer', '')))).strip().upper()
		if n >= 0 and ch in ('A', 'B'):
			out[n] = ch
	return out


def has_valid_judge_json(text: str) -> bool:
	return bool(parse_judge_reply(text))


def run_strict(a: argparse.Namespace, rows_a: list[dict[str, str]], map_b: dict[str, dict[str, str]], map_base: dict[str, dict[str, str]]) -> list[dict[str, str]]:
	out = []
	adopted_tot = 0
	for r in rows_a:
		rid = r['id']
		rb = map_b[rid]
		r0 = map_base.get(rid, r)
		seg, gl, n_ad = strict_merge_sentence(
			r0.get('segmentation', ''),
			r0.get('glosses', ''),
			r.get('segmentation', ''),
			r.get('glosses', ''),
			rb.get('segmentation', ''),
			rb.get('glosses', ''),
			update_seg=a.update_seg,
		)
		adopted_tot += n_ad
		out.append({**r0, 'segmentation': seg, 'glosses': gl})
	print(f'strict consensus: {len(out)} rows, {adopted_tot} agreed edits adopted over base')
	return out


def run_pairwise(
	a: argparse.Namespace,
	rows_a: list[dict[str, str]],
	map_b: dict[str, dict[str, str]],
	map_base: dict[str, dict[str, str]],
) -> list[dict[str, str]]:
	pool = read_pool(a.pool)
	refs = read_pool(a.ref) if a.ref else []
	inv = inventory(pool + refs)
	ret = Retriever(pool)
	ev = read_evidence(a.evidence)
	notes = ''
	if a.notes:
		with open(a.notes, encoding='utf-8') as f:
			notes = f.read()

	tasks = []
	prompts: list[str | None] = []
	for sent_i, ra in enumerate(rows_a):
		rid = ra['id']
		rb = map_b[rid]
		r0 = map_base.get(rid, ra)
		sa, ga = ra.get('segmentation', '').split(), ra.get('glosses', '').split()
		sb, gb = rb.get('segmentation', '').split(), rb.get('glosses', '').split()
		s0 = r0.get('segmentation', '').split()
		if not (len(ga) == len(gb)):
			tasks.append((ra, rb, r0, [], {}, [], []))
			prompts.append(None)
			continue
		if len(sa) != len(ga):
			sa = list(s0) if len(s0) == len(ga) else list(ga)
		if len(sb) != len(gb):
			sb = list(s0) if len(s0) == len(gb) else list(gb)
		words = surface_words(ra.get('transcription', ''), clean_pause=a.clean_pause)
		if len(words) != len(ga):
			words = [w.replace('-', '').replace('=', '') for w in sa]
		cand_a = list(zip(sa, ga, strict=True))
		cand_b = list(zip(sb, gb, strict=True))
		dis_idx = [
			j for j in range(len(ga))
			if canon_eq(ga[j]) != canon_eq(gb[j]) or (not a.keep_seg and canon_eq(sa[j]) != canon_eq(sb[j]))
		]
		swapped = {j: bool((sent_i + rank) % 2 == 1) for rank, j in enumerate(dis_idx)}
		tasks.append((ra, rb, r0, words, swapped, cand_a, cand_b))
		if not dis_idx:
			prompts.append(None)
			continue
		exclude = spell(' '.join(words))
		rf = [s for s in refs if spell(' '.join(s['w'])) != exclude]
		ref_txt = {spell(' '.join(s['w'])) for s in rf}
		exs = [
			s for s in ret.top(words, [words[j] for j in dis_idx], a.k + len(rf), exclude_text=exclude)
			if spell(' '.join(s['w'])) not in ref_txt
		][:a.k]
		prompts.append(
			build_pairwise_prompt(
				a.lang, a.metalang, ra, words, cand_a, cand_b, dis_idx, swapped, exs, rf, inv, ev.get(rid, []), notes, a.gloss_lang
			)
		)

	replies = [''] * len(prompts)
	if a.backend == 'api':
		idx = [i for i, u in enumerate(prompts) if u]
		if idx:
			client = LLMClient(
				a.model,
				base_url=a.base_url,
				key_env=a.key_env,
				cache_path=a.cache,
				workers=a.workers,
				max_tokens=a.max_tokens,
				extra_body=json.loads(a.extra_body) if a.extra_body else None,
				validator=has_valid_judge_json,
			)
			outs = client.run_batch(JUDGE_SYS, [prompts[i] for i in idx])
			for i, o in zip(idx, outs, strict=True):
				replies[i] = o

	st: Counter = Counter()
	out = []
	for (ra, rb, r0, words, swapped, cand_a, cand_b), rep in zip(tasks, replies, strict=True):
		if not cand_a:
			out.append(ra)
			continue
		picks = parse_judge_reply(rep) if (a.backend == 'api' and swapped) else {}
		if a.backend == 'api' and swapped and not picks:
			st['unparsed_judge'] += 1
		s0 = r0.get('segmentation', '').split()
		final_s, final_g = [], []
		for j in range(len(cand_a)):
			if j not in swapped:
				use_b = False
			elif a.backend == 'keep_b':
				use_b = True
			elif a.backend == 'keep_a' or j not in picks:
				use_b = False
			else:
				ch = picks[j]
				use_b = (ch == 'A') if swapped[j] else (ch == 'B')
			st['disagreed_words'] += int(j in swapped)
			st['picked_b'] += int(j in swapped and use_b)
			st['picked_a'] += int(j in swapped and not use_b)
			chosen_s, chosen_g = cand_b[j] if use_b else cand_a[j]
			if a.keep_seg and len(s0) == len(cand_a):
				chosen_s = s0[j]
			final_s.append(chosen_s)
			final_g.append(chosen_g)
		out.append({**r0, 'segmentation': ' '.join(final_s), 'glosses': ' '.join(final_g)})
	print(f'grounded pairwise: {len(out)} rows, {dict(st)}')
	return out


def run(a: argparse.Namespace) -> None:
	with open(a.a, encoding='utf-8-sig') as f:
		rows_a = list(csv.DictReader(f))
	with open(a.b, encoding='utf-8-sig') as f:
		map_b = {r['id']: r for r in csv.DictReader(f)}
	map_base = {}
	if a.base:
		with open(a.base, encoding='utf-8-sig') as f:
			map_base = {r['id']: r for r in csv.DictReader(f)}

	if a.mode == 'strict':
		if not map_base:
			raise ValueError('--mode strict requires --base <backbone.csv>')
		out_rows = run_strict(a, rows_a, map_b, map_base)
	else:
		if not a.pool or not a.lang:
			raise ValueError('--mode pairwise requires --lang and --pool')
		out_rows = run_pairwise(a, rows_a, map_b, map_base)

	fields = list(rows_a[0].keys()) if rows_a else []
	os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
	with open(a.out, 'w', encoding='utf-8', newline='') as f:
		w = csv.DictWriter(f, fieldnames=fields)
		w.writeheader()
		w.writerows(out_rows)
	print(f'predictions -> {a.out}')

	if a.gold and os.path.exists(a.gold):
		from glossing import evaluate_glosses
		with open(a.gold, encoding='utf-8-sig') as f:
			gold = {r['id']: r['glosses'] for r in csv.DictReader(f) if r.get('glosses', '').strip()}
		scored = [(r['glosses'], gold[r['id']]) for r in out_rows if r['id'] in gold]
		if scored:
			mer = 100.0 * evaluate_glosses([p for p, _ in scored], [g for _, g in scored])['morphemes']['error_rate']
			print(f'DEV MER {mer:.2f} ({len(scored)} sentences)')


def make_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description='combine cross-family LLM predictions via Strict Consensus or Grounded Pairwise judge')
	p.add_argument('--mode', choices=['strict', 'pairwise'], required=True)
	p.add_argument('--a', required=True, help='first validated LLM csv (e.g. DeepSeek-V4-Pro)')
	p.add_argument('--b', required=True, help='second validated LLM csv (e.g. Kimi-K3.1-Pro)')
	p.add_argument('--base', default=None, help='stage 1 backbone csv (required for strict; optional for track 3 pairwise)')
	p.add_argument('--update-seg', action='store_true', dest='update_seg', help='strict mode: also adopt agreed segmentation edits')
	p.add_argument('--keep-seg', action='store_true', dest='keep_seg', help='pairwise mode: keep base segmentation unchanged')
	p.add_argument('--lang', default=None)
	p.add_argument('--metalang', default='English')
	p.add_argument('--gloss-lang', default='English', dest='gloss_lang')
	p.add_argument('--pool', nargs='*', default=[])
	p.add_argument('--ref', nargs='*', default=[])
	p.add_argument('--evidence', nargs='*', default=[])
	p.add_argument('--notes', default=None)
	p.add_argument('--clean-pause', action='store_true', dest='clean_pause')
	p.add_argument('--k', type=int, default=8)
	p.add_argument('--backend', choices=['api', 'keep_a', 'keep_b'], default='api')
	p.add_argument('--model', default='deepseek/deepseek-v4-pro')
	p.add_argument('--base-url', default=None, dest='base_url')
	p.add_argument('--key-env', default=None, dest='key_env')
	p.add_argument('--cache', default=None)
	p.add_argument('--workers', type=int, default=6)
	p.add_argument('--max-tokens', type=int, default=1500, dest='max_tokens')
	p.add_argument('--extra-body', default=None, dest='extra_body')
	p.add_argument('--gold', default=None)
	p.add_argument('--out', required=True)
	return p


if __name__ == '__main__':
	run(make_parser().parse_args())
