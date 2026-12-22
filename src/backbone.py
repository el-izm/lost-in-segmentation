# stage 1 neural backbone inference: segmenter ensemble, clean-glosser candidate reranking, jackknife glossers, and rules
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
from collections import Counter

import torch
import torch.nn.functional as F

from src.encoders import sentence_index
from src.models import load_model
from src.rules import (
	apply_digits_inplace,
	copy_roots,
	find_r2_updates,
	find_r5_updates,
	load_dict,
	rewrite_rows,
	train_index,
)
from src.text import bounds_to_morphs, char_seq, lemmas, row_morphs, surface_words, surface_words_raw


def encode_word(morphs: list[str], vocab: dict[str, int], max_src: int) -> tuple[list[int], int, list[float], list[str]]:
	chars = [ch for m in morphs for ch in char_seq(m)][:max_src]
	idx = [vocab.get(ch, vocab['<unk>']) for ch in chars]
	b, pos = [0.0] * max_src, 0
	for m in morphs:
		pos += len(char_seq(m))
		if pos - 1 < max_src:
			b[pos - 1] = 1.0
	return idx + [vocab['<pad>']] * (max_src - len(idx)), max(1, len(idx)), b, chars


def tagger_conf(
	taggers: list[tuple],
	words: list[list[str]],
	lens: list[int],
	trans_texts: list[str],
	lang: str | None,
	device: torch.device,
) -> torch.Tensor:
	si, pi = sentence_index(lens, device)
	probs = 0
	for tg, v in taggers:
		e = [encode_word(w, v['char_vocab'], v['max_src_len']) for w in words]
		src = torch.tensor([x[0] for x in e], dtype=torch.long, device=device)
		ln = torch.tensor([x[1] for x in e], dtype=torch.long, device=device)
		bnd = torch.tensor([x[2] for x in e], dtype=torch.float, device=device)
		trans = None
		if getattr(tg, 'use_translation', False):
			mt, tvoc = v['max_trans_len'], v['trans_vocab']
			trans = torch.tensor(
				[([tvoc.get(t, tvoc['<unk>']) for t in tr.split()][:mt] + [tvoc['<pad>']] * mt)[:mt]
				 for tr, n in zip(trans_texts, lens, strict=True) for _ in range(n)],
				dtype=torch.long,
				device=device,
			)
		x = F.one_hot(src, num_classes=len(v['char_vocab'])).float()
		lt = torch.full((len(words),), v['langs'].index(lang), dtype=torch.long, device=device) if 'langs' in v else None
		p = tg(x, ln, bnd, si, pi, lang=lt, trans=trans).softmax(-1)
		probs = probs + p
	return (probs / len(taggers)).max(-1).values


def rerank_candidates(
	chars: list[list[str]],
	frac: torch.Tensor,
	n_chars: list[int],
	sent_lens: list[int],
	trans_texts: list[str],
	taggers: list[tuple],
	lang: str | None,
	device: torch.device,
	alpha: float,
	k_max: int = 4,
	agg: str = 'sum',
	batch: int = 64,
) -> tuple[list[list[str]], int, int]:
	major = (frac > 0.5).float()
	base = [bounds_to_morphs(c, major[k].tolist()) for k, c in enumerate(chars)]
	cands = []
	for k in range(len(chars)):
		f = frac[k].tolist()
		u = sorted((p for p in range(n_chars[k] - 1) if 0.0 < f[p] < 1.0), key=lambda p: abs(f[p] - 0.5))[:k_max]
		cs = []
		for bits in itertools.product((0.0, 1.0), repeat=len(u)):
			m = major[k].tolist()
			lp = 0.0
			for p, b in zip(u, bits, strict=True):
				m[p] = b
				lp += math.log(max(f[p] if b else 1.0 - f[p], 1e-9))
			cs.append((bounds_to_morphs(chars[k], m), lp))
		cands.append(cs)

	starts = list(itertools.accumulate([0] + sent_lens[:-1]))
	sent_of = [s for s, n in enumerate(sent_lens) for _ in range(n)]
	var = [(k, c) for k, cs in enumerate(cands) if len(cs) > 1 for c in range(len(cs))]
	score: dict[tuple[int, int], float] = {}
	for b in range(0, len(var), batch):
		part = var[b:b + batch]
		ws, lens, tr, pos = [], [], [], []
		for k, c in part:
			s = sent_of[k]
			sw = base[starts[s]:starts[s] + sent_lens[s]]
			sw = sw[:k - starts[s]] + [cands[k][c][0]] + sw[k - starts[s] + 1:]
			pos.append(len(ws) + k - starts[s])
			ws += sw
			lens.append(len(sw))
			tr.append(trans_texts[s])
		conf = tagger_conf(taggers, ws, lens, tr, lang, device)
		for (k, c), q in zip(part, pos, strict=True):
			ms = cands[k][c][0][:conf.size(1)]
			lps = [math.log(max(float(conf[q, j]), 1e-9)) for j in range(len(ms))]
			t = sum(lps) if agg == 'sum' else sum(lps) / max(1, len(lps))
			score[(k, c)] = alpha * cands[k][c][1] + t

	out, changed = list(base), 0
	for k, cs in enumerate(cands):
		if len(cs) > 1:
			best_c = max(range(len(cs)), key=lambda c: score[(k, c)])
			out[k] = cs[best_c][0]
			changed += int(out[k] != base[k])
	return out, sum(len(cs) > 1 for cs in cands), changed


def predict_rows(
	rows: list[dict[str, str]],
	taggers: list[tuple],
	segs: list[tuple],
	*,
	lang: str | None = None,
	hybrid: str = 'unamb',
	copy_tau: float = 0.0,
	copy_lang: str = 'en',
	digits: bool = False,
	batch: int = 64,
	device: torch.device = torch.device('cpu'),
	vote_threshold: float = 0.5,
	rerank_alpha: float | None = None,
	rerank_k: int = 4,
	rerank_agg: str = 'sum',
	rerank_taggers: list[tuple] | None = None,
	lookup: dict[str, Counter] | None = None,
	keep_clitics: bool = False,
	clean_pause: bool = False,
	stats: Counter | None = None,
) -> tuple[list[tuple[list[list[str]], list[list[str]]]], list[dict]]:
	tv = taggers[0][1]
	inv = {i: t for t, i in tv['gloss_vocab'].items()}
	lexicon, unamb = tv.get('lexicon', {}), set(tv.get('unambiguous', []))
	if 'langs' in tv:
		if lang not in tv['langs']:
			raise ValueError(f'multilingual tagger missing language {lang!r} (available: {tv["langs"]})')
		lexicon = tv['by_lang'][lang]['lexicon']
		unamb = set(tv['by_lang'][lang]['unambiguous'])

	sents, sent_cuts = [], []
	for r in rows:
		tx = r.get('transcription', '')
		if not segs:
			res = row_morphs(r, 'surface', clean_pause=clean_pause)
			sents.append(res[0] if res else [[w] for w in surface_words(tx, clean_pause=clean_pause)])
		elif keep_clitics:
			raw_ws = surface_words_raw(tx, clean_pause=clean_pause)
			sents.append([[w.replace('=', '')] for w in raw_ws])
			cuts_row = []
			for rw in raw_ws:
				parts = [p for p in rw.split('=') if p]
				pos, cs = 0, set()
				for part in parts[:-1]:
					pos += len(char_seq(part))
					if pos > 0:
						cs.add(pos - 1)
				cuts_row.append(cs)
			sent_cuts.append(cuts_row)
		else:
			sents.append([[w] for w in surface_words(tx, clean_pause=clean_pause)])

	out: list[tuple[list[list[str]], list[list[str]]]] = [([], []) for _ in rows]
	dumps: list[dict] = [{} for _ in rows]
	chunks, cur = [], []
	for i, s in enumerate(sents):
		cur.append(i)
		if sum(len(sents[j]) for j in cur) >= batch:
			chunks.append(cur)
			cur = []
	if cur:
		chunks.append(cur)

	for ch in chunks:
		ids = [i for i in ch if sents[i]]
		for i in ch:
			if not sents[i]:
				out[i] = ([], [])
				dumps[i] = {'id': rows[i].get('id'), 'ms': [], 'gs': [], 'cf': [], 'top': [], 'unamb': []}
		words = [w for i in ids for w in sents[i]]
		if not words:
			continue
		si, pi = sentence_index([len(sents[i]) for i in ids], device)
		with torch.no_grad():
			if segs:
				votes = 0
				for sg, sv in segs:
					e = [encode_word(w, sv['char_vocab'], sv['max_src_len']) for w in words]
					src = torch.tensor([x[0] for x in e], dtype=torch.long, device=device)
					ln = torch.tensor([x[1] for x in e], dtype=torch.long, device=device)
					votes = votes + sg.predict_bounds(src, ln, sv.get('threshold', 0.5), si, pi)
				clitic_cuts = [c for i in ids for c in sent_cuts[i]] if (keep_clitics and sent_cuts) else None
				if clitic_cuts is not None:
					votes = votes.clone()
					for k, cs in enumerate(clitic_cuts):
						lim = min(votes.size(1), len(e[k][3]) - 1)
						for p_idx in cs:
							if 0 <= p_idx < lim:
								votes[k, p_idx] = float(len(segs))
				if rerank_alpha is not None:
					words, nu, nc = rerank_candidates(
						[x[3] for x in e],
						votes / len(segs),
						[len(x[3]) for x in e],
						[len(sents[i]) for i in ids],
						[rows[i].get('translation', '') for i in ids],
						rerank_taggers or taggers,
						lang,
						device,
						rerank_alpha,
						rerank_k,
						rerank_agg,
						batch=batch,
					)
					if stats is not None:
						stats['words'] += len(words)
						stats['uncertain'] += nu
						stats['changed'] += nc
				else:
					bnd = (votes > len(segs) * vote_threshold).float()
					words = [bounds_to_morphs(x[3], bnd[k].tolist()) for k, x in enumerate(e)]
				if lookup is not None:
					for k, w in enumerate(words):
						c = lookup.get(''.join(w))
						if c and len(c) == 1:
							new = next(iter(c)).split('-')
							if clitic_cuts is not None and clitic_cuts[k]:
								ends, pos = set(), 0
								for m in new[:-1]:
									pos += len(char_seq(m))
									ends.add(pos - 1)
								if not clitic_cuts[k].issubset(ends):
									continue
							if stats is not None:
								stats['lookup'] += 1
								stats['lookup_changed'] += int(new != w)
							words[k] = new

			probs = 0
			for tg, v in taggers:
				e = [encode_word(w, v['char_vocab'], v['max_src_len']) for w in words]
				src = torch.tensor([x[0] for x in e], dtype=torch.long, device=device)
				ln = torch.tensor([x[1] for x in e], dtype=torch.long, device=device)
				bnd = torch.tensor([x[2] for x in e], dtype=torch.float, device=device)
				trans = None
				if getattr(tg, 'use_translation', False):
					mt, tvoc = v['max_trans_len'], v['trans_vocab']
					trans = torch.tensor(
						[([tvoc.get(t, tvoc['<unk>']) for t in rows[i].get('translation', '').split()][:mt]
						  + [tvoc['<pad>']] * mt)[:mt]
						 for i in ids for _ in sents[i]],
						dtype=torch.long,
						device=device,
					)
				x = F.one_hot(src, num_classes=len(v['char_vocab'])).float()
				lt = torch.full((len(words),), v['langs'].index(lang), dtype=torch.long, device=device) if 'langs' in v else None
				probs = probs + tg(x, ln, bnd, si, pi, lang=lt, trans=trans).softmax(-1)
			probs = probs / len(taggers)
			pred = probs.argmax(dim=-1)
			conf = probs.gather(-1, pred.long().unsqueeze(-1)).squeeze(-1)

		k = 0
		for i in ids:
			ms_all, gs_all, cf_all, tp_all = [], [], [], []
			for _ in sents[i]:
				ms = [m for m in words[k] if m][:pred.size(1)]
				gs = [inv.get(int(pred[k, j]), '<unk>') for j in range(len(ms))]
				for j, m in enumerate(ms):
					if (
						(hybrid == 'all' and m in lexicon)
						or (hybrid == 'unamb' and m in unamb)
						or (hybrid == 'lex' and m in lexicon and not lexicon[m].isupper())
					):
						gs[j] = lexicon[m]
				ms_all.append(ms)
				gs_all.append(gs)
				cf_all.append([float(conf[k, j]) for j in range(len(ms))])
				tv_k, ti_k = probs[k, :len(ms)].topk(min(3, probs.size(-1)), -1)
				tp_all.append([
					[[inv.get(int(idx), '<unk>'), round(float(val), 4)] for val, idx in zip(tv_k[j], ti_k[j], strict=True)]
					for j in range(len(ms))
				])
				k += 1
			tr = rows[i].get('translation', '')
			if copy_tau > 0 and tr.strip():
				copy_roots(ms_all, gs_all, cf_all, lemmas(tr, lang=copy_lang), lexicon, copy_tau)
			if digits:
				apply_digits_inplace(ms_all, gs_all)
			out[i] = (ms_all, gs_all)
			dumps[i] = {
				'id': rows[i].get('id'),
				'ms': ms_all,
				'gs': gs_all,
				'cf': cf_all,
				'top': tp_all,
				'unamb': [[hybrid == 'unamb' and m in unamb for m in ms] for ms in ms_all],
			}
	return out, dumps


def run(a: argparse.Namespace) -> None:
	device = torch.device(a.device if a.device != 'auto' else ('cuda' if torch.cuda.is_available() else 'cpu'))
	glottocode = a.glottocode
	if not glottocode and a.data:
		with open(os.path.join(a.data, 'glottocode.info'), encoding='utf-8') as f:
			glottocode = f.read().strip()
	with open(a.input, encoding='utf-8-sig') as f:
		rows = list(csv.DictReader(f))
	fields = list(rows[0].keys())
	mine = [i for i, r in enumerate(rows) if not glottocode or r.get('glottocode') == glottocode]

	taggers = [load_model(t, device) for t in a.tagger]
	rtaggers = [load_model(t, device) for t in a.rerank_tagger] if a.rerank_tagger else None
	segs = [load_model(p, device) for p in a.segmenter]
	if any(v['gloss_vocab'] != taggers[0][1]['gloss_vocab'] for _, v in taggers):
		raise ValueError('tagger ensemble checkpoints must share the same gloss_vocab')
	if rtaggers and any(v['gloss_vocab'] != rtaggers[0][1]['gloss_vocab'] for _, v in rtaggers):
		raise ValueError('rerank tagger checkpoints must share the same gloss_vocab')

	train_txt = os.path.join(a.data, 'train.txt') if a.data else ''
	tw, pieces = train_index(train_txt) if (train_txt and os.path.exists(train_txt)) else (None, {})
	known_lower = {f.lower() for f in pieces}
	lang = os.path.basename(os.path.normpath(a.data)) if a.data else None
	stats: Counter = Counter()

	res, dumps = predict_rows(
		[rows[i] for i in mine],
		taggers,
		segs,
		lang=lang,
		hybrid=a.hybrid,
		copy_tau=a.copy_tau,
		copy_lang=a.copy_lang,
		digits=a.digits,
		batch=a.batch,
		device=device,
		vote_threshold=a.vote_threshold,
		rerank_alpha=a.rerank,
		rerank_k=a.rerank_k,
		rerank_agg=a.rerank_agg,
		rerank_taggers=rtaggers,
		lookup=tw if a.word_lookup else None,
		keep_clitics=a.keep_clitics,
		clean_pause=a.clean_pause,
		stats=stats,
	)

	mine_rows = [
		{
			**rows[idx],
			'segmentation': ' '.join('-'.join(m) for m in ms),
			'glosses': ' '.join('-'.join(g) for g in gs),
		}
		for idx, (ms, gs) in zip(mine, res, strict=True)
	]

	r5_upd = {}
	if a.dict:
		r5_upd = find_r5_updates(mine_rows, known_lower, load_dict(a.dict), dict_key=a.dict_key, copy_lang=a.copy_lang)
		mine_rows = rewrite_rows(mine_rows, r5_upd)
		for (ri, k, j), val in r5_upd.items():
			dumps[ri]['gs'][k][j] = val
			dumps[ri]['cf'][k][j] = 9.0
		print(f'R5 dictionary changes: {len(r5_upd)}')

	if a.r2g:
		cf_fn = lambda ri, k, j: dumps[ri]['cf'][k][j]
		r2_upd = find_r2_updates(
			mine_rows,
			known_lower,
			copy_lang=a.copy_lang,
			cf_lookup=cf_fn,
			tau=a.r2g_tau,
			locked=set(r5_upd),
		)
		mine_rows = rewrite_rows(mine_rows, r2_upd)
		for (ri, k, j), val in r2_upd.items():
			dumps[ri]['gs'][k][j] = val
		print(f'R2g shared-lemma changes: {len(r2_upd)}')

	if a.word_lookup:
		print(f'word lookup: {stats["lookup"]} known, {stats["lookup_changed"]} changed')
	if a.rerank is not None:
		print(f'rerank alpha {a.rerank} k {a.rerank_k} {a.rerank_agg}: {stats["uncertain"]}/{stats["words"]} uncertain, {stats["changed"]} changed')

	if a.kbest_dump:
		os.makedirs(os.path.dirname(a.kbest_dump) or '.', exist_ok=True)
		with open(a.kbest_dump, 'w', encoding='utf-8') as f:
			for d in dumps:
				f.write(json.dumps(d, ensure_ascii=False) + '\n')

	pred_by_idx = dict(zip(mine, mine_rows, strict=True))
	scored = [(pred_by_idx[i]['glosses'], rows[i]['glosses']) for i in mine if rows[i].get('glosses', '').strip()]
	base = rows
	if a.all_rows and os.path.exists(a.out):
		with open(a.out, encoding='utf-8-sig') as f:
			base = list(csv.DictReader(f))
	os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
	with open(a.out, 'w', encoding='utf-8', newline='') as f:
		w = csv.DictWriter(f, fieldnames=fields)
		w.writeheader()
		for i, r in enumerate(base):
			if i in pred_by_idx:
				w.writerow(pred_by_idx[i])
			elif a.all_rows:
				w.writerow(r)
	print(f'predictions -> {a.out}')
	if scored:
		from glossing import evaluate_glosses
		ev = evaluate_glosses([p for p, _ in scored], [g for _, g in scored])
		acc = lambda x: x['micro'] if isinstance(x, dict) else x
		print(
			f'DEV MER {100 * ev["morphemes"]["error_rate"]:.2f} '
			f'morpheme {100 * acc(ev["morphemes"]["accuracy"]):.2f} '
			f'word {100 * acc(ev["words"]["accuracy"]):.2f} ({len(scored)} sentences)'
		)


def make_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description='stage 1 neural backbone inference and lexical rules')
	p.add_argument('--tagger', nargs='+', required=True)
	p.add_argument('--segmenter', nargs='*', default=[])
	p.add_argument('--rerank-tagger', nargs='+', default=None, dest='rerank_tagger')
	p.add_argument('--input', required=True)
	p.add_argument('--data', default='')
	p.add_argument('--glottocode', default='')
	p.add_argument('--out', required=True)
	p.add_argument('--kbest-dump', default=None, dest='kbest_dump')
	p.add_argument('--all-rows', action='store_true', dest='all_rows')
	p.add_argument('--hybrid', choices=['none', 'all', 'lex', 'unamb'], default='unamb')
	p.add_argument('--copy-tau', type=float, default=0.3, dest='copy_tau')
	p.add_argument('--copy-lang', default='en', choices=['en', 'ru'], dest='copy_lang')
	p.add_argument('--digits', action='store_true')
	p.add_argument('--dict', default=None)
	p.add_argument('--dict-key', choices=['plain', 'mukri', 'even'], default='plain', dest='dict_key')
	p.add_argument('--r2g', action='store_true')
	p.add_argument('--r2g-tau', type=float, default=0.3, dest='r2g_tau')
	p.add_argument('--vote-threshold', type=float, default=0.5, dest='vote_threshold')
	p.add_argument('--rerank', type=float, default=None)
	p.add_argument('--rerank-k', type=int, default=4, dest='rerank_k')
	p.add_argument('--rerank-agg', choices=['mean', 'sum'], default='sum', dest='rerank_agg')
	p.add_argument('--word-lookup', action='store_true', dest='word_lookup')
	p.add_argument('--keep-clitics', action='store_true', dest='keep_clitics')
	p.add_argument('--clean-pause', action='store_true', dest='clean_pause')
	p.add_argument('--batch', type=int, default=64)
	p.add_argument('--device', default='auto')
	return p


if __name__ == '__main__':
	run(make_parser().parse_args())
