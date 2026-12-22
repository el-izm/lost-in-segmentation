# dictionary and morphological analyzer evidence extraction + offline batched dictionary translation
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import fcntl
import glob
import hashlib
import json
import os
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict

from src.llm_client import resolve_api_credentials
from src.rules import EVEN_ONE, even_key, mukri_arabic_key, mukri_key
from src.text import CSV_STRIP, nfc, surface_words

LANG_NAME = {'Mukri': 'Mukri Kurdish'}
SHOTS = {
	'zh': [('吃飯', '動詞', 'eat'), ('有時候', '', 'sometimes'), ('很大的房子', '名詞', 'big house'), ('離開；走開', '動詞', 'leave; go away')],
	'ru': [('есть; кушать', '', 'eat'), ('иногда', '', 'sometimes'), ('большой дом', '', 'big house'), ('уходить; уезжать', '', 'leave; go away')],
}
SRC_LANG = {'zh': 'Chinese', 'ru': 'Russian'}


def fey_skeleton(w: str, apos: bool = True) -> str:
	s = w.lower().replace('ng', '\x00').replace('g', 'ng').replace('\x00', 'ng').replace('o', 'u').replace('e', '')
	return s if apos else s.replace("'", '').replace('^', '')


def load_fey_dict(folder: str) -> dict[str, list[str]]:
	out: dict[str, list[str]] = defaultdict(list)
	for p in sorted(glob.glob(os.path.join(folder, '[a-z0].txt'))):
		with open(p, encoding='utf-8', errors='replace') as f:
			blocks = f.read().split('\n\n')
		for block in blocks:
			lines = [x for x in block.split('\n') if x.strip() and not x.startswith('#')]
			if not lines:
				continue
			heads = [h.strip() for h in re.split(r'[=/]', lines[0]) if h.strip()]
			eng = ' * '.join(x.strip() for x in lines[1:] if not x.startswith(' ') and not x.startswith('=>') and x.isascii())
			if not eng:
				continue
			for h in heads:
				for ap in (True, False):
					out[fey_skeleton(h, ap)].append(f'{h} = {eng[:120]}')
	return out


def load_csv_dict(path: str, key_fn) -> dict[str, list[str]]:
	d: dict[str, list[str]] = defaultdict(list)
	with open(path, encoding='utf-8-sig') as f:
		for r in csv.DictReader(f):
			heads = [r.get('word') or ''] + [v for v in (r.get('variants') or '').split(';') if v.strip()]
			for h in heads:
				for k in {key_fn(h.strip()), key_fn(h.strip().replace("'", ''))}:
					if k and r.get('definition'):
						d[k].append(f'{h.strip()} = {r["definition"].strip()}')
	return d


def cmd_dict_extract(a: argparse.Namespace) -> None:
	if a.fey:
		key_fn = fey_skeleton
		d = load_fey_dict(a.fey)
	else:
		key_fn = mukri_key if a.key == 'mukri' else even_key if a.key == 'even' else (lambda w: nfc(w).lower())
		d = load_csv_dict(a.dict, key_fn)
	name = LANG_NAME.get(a.lang, a.lang)
	n_w = n_exact = n_pref = 0
	os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
	with open(a.out, 'w', encoding='utf-8') as out_f:
		for path in a.csv:
			with open(path, encoding='utf-8-sig') as f:
				for r in csv.DictReader(f):
					if r.get('language') not in (name, a.lang):
						continue
					ev = []
					for w in surface_words(r.get('transcription', ''), clean_pause=a.clean_pause):
						k = key_fn(w)
						hits = list(dict.fromkeys(d.get(k, [])))[:3]
						if hits:
							n_exact += 1
						else:
							for j in range(len(k) - 1, a.min_prefix - 1, -1):
								if k[:j] in d:
									hits = [f'(prefix {k[:j]}-) ' + x for x in list(dict.fromkeys(d[k[:j]]))[:2]]
									n_pref += 1
									break
						if not hits and a.with_suffix:
							for i in range(1, max(1, len(k) - 3)):
								if k[i:] in d:
									hits = [f'(root -{k[i:]}) ' + x for x in list(dict.fromkeys(d[k[i:]]))[:2]]
									break
						ev.append(hits)
						n_w += 1
					out_f.write(json.dumps({'id': r['id'], 'words': ev}, ensure_ascii=False) + '\n')
	print(f'{a.lang}: {n_w} words, exact {n_exact}, prefix {n_pref}, keys {len(d)} -> {a.out}')


def cmd_sakha_fst(a: argparse.Namespace) -> None:
	from yakutmorph import YakutMorph
	ym = YakutMorph()
	n_w = n_hit = 0
	os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
	with open(a.out, 'w', encoding='utf-8') as out_f:
		for path in a.csv:
			with open(path, encoding='utf-8-sig') as f:
				for r in csv.DictReader(f):
					words = surface_words(r.get('transcription', ''))
					parse = ym.parse(r.get('transcription', ''))
					toks = [t for t in parse.tokens if t.surface.strip(CSV_STRIP)]
					ev, k = [], 0
					for w in words:
						hit = []
						for t2 in range(k, min(k + 4, len(toks))):
							if toks[t2].surface.lower().strip(CSV_STRIP) == w:
								ana = toks[t2].analyses
								if ana is not None:
									for x in list(ana.output)[:a.n]:
										ms = [str(m).replace('Morph(', '').rstrip(')') for m in x.morphemes]
										hit.append(' + '.join(ms) + f' ({ana.fst})')
								k = t2 + 1
								break
						ev.append(hit)
						n_w += 1
						n_hit += int(bool(hit))
					out_f.write(json.dumps({'id': r['id'], 'words': ev}, ensure_ascii=False) + '\n')
	print(f'sakha fst: {n_w} words, {n_hit} analyzed -> {a.out}')


def _clean_gloss(s: str) -> str:
	s = re.sub(r'<think>.*?</think>', '', s, flags=re.DOTALL).strip()
	for ln in s.splitlines():
		ln = re.sub(r'^[\-\*•]+\s*', '', ln.strip()).strip().strip('"\'`')
		if ln:
			return ln.lower()
	return ''


def _batch_prompt(items: list[tuple[str, str]], src: str) -> str:
	lang = SRC_LANG[src]
	ex = '\n'.join(f'{i}. {z}{f" ({p})" if p else ""} -> {e}' for i, (z, p, e) in enumerate(SHOTS[src], 1))
	lines = '\n'.join(f'{i}. {re.sub(r"\s+", " ", t).strip()}{f" ({p})" if p else ""}' for i, (t, p) in enumerate(items, 1))
	return (
		f'Examples ({lang} -> English gloss):\n{ex}\n\n'
		f'Translate each numbered {lang} definition below into a short English gloss (1 to 3 lowercase words, base form, '
		f'verbs without "to", several senses separated by "; ").\n'
		f'Reply with ONLY the numbered lines in the exact format "k. <gloss>" for every k from 1 to {len(items)}, '
		f'no commentary:\n{lines}'
	)


def _single_prompt(text: str, pos: str, src: str) -> str:
	lang = SRC_LANG[src]
	ex = '\n'.join(f'{lang}: {z}{f" ({p})" if p else ""} -> {e}' for z, p, e in SHOTS[src])
	return (
		f'{ex}\n{lang}: {text}{f" ({pos})" if pos else ""} -> ?\n'
		'Answer with the English gloss only: 1 to 3 lowercase words, base form (verbs without "to"), several senses separated by "; ".'
	)


def _parse_batch(text: str, n: int) -> dict[int, str]:
	text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
	out: dict[int, str] = {}
	for ln in text.splitlines():
		m = re.match(r'^\s*\[?(\d+)\]?\s*[.):\-\t]\s*(.+?)\s*$', ln)
		if not m:
			continue
		idx = int(m.group(1))
		if 1 <= idx <= n:
			val = m.group(2).strip()
			if ' -> ' in val:
				val = val.rsplit(' -> ', 1)[1].strip()
			if g := _clean_gloss(val):
				out[idx] = g
	return out


def cmd_translate(a: argparse.Namespace) -> None:
	from openai import OpenAI
	url, key = resolve_api_credentials(a.base_url, a.key_env)
	extra = json.loads(a.extra_body) if a.extra_body else {}
	with open(a.inp, encoding='utf-8') as f:
		rows = list(csv.DictReader(f))
	if a.limit:
		rows = rows[:a.limit]
	ckey = lambda r: hashlib.sha1(f'{a.model}\n{a.src}\n{r[a.src]}\n{r.get("pos", "")}'.encode('utf-8')).hexdigest()
	cache: dict[str, str] = {}
	if a.cache and os.path.exists(a.cache):
		with open(a.cache, encoding='utf-8') as f:
			for ln in f:
				if ln.strip():
					rec = json.loads(ln)
					if rec.get('key') and rec.get('gloss'):
						cache[rec['key']] = rec['gloss']
	todo, seen = [], set()
	for r in rows:
		ck = ckey(r)
		if ck not in cache and ck not in seen:
			seen.add(ck)
			todo.append((ck, r[a.src], r.get('pos', '')))
	chunks = [todo[i:i + a.batch_size] for i in range(0, len(todo), a.batch_size)]
	sys_msg = f'You translate {SRC_LANG[a.src]} dictionary definitions into short English glosses for interlinear glossing.'
	if a.cache:
		os.makedirs(os.path.dirname(a.cache) or '.', exist_ok=True)

	def save_items(items_kv: list[tuple[str, str, str, str]]) -> None:
		for ck, _, _, g in items_kv:
			cache[ck] = g
		if a.cache:
			with open(a.cache, 'a', encoding='utf-8') as cf:
				fcntl.flock(cf.fileno(), fcntl.LOCK_EX)
				try:
					for ck, t, p, g in items_kv:
						cf.write(json.dumps({'key': ck, 'model': a.model, 'src': a.src, 'text': t, 'pos': p, 'gloss': g}, ensure_ascii=False) + '\n')
					cf.flush()
				finally:
					fcntl.flock(cf.fileno(), fcntl.LOCK_UN)

	def run_chunk(chunk: list[tuple[str, str, str]]) -> None:
		client = OpenAI(base_url=url, api_key=key, timeout=120.0)
		kw = {'extra_body': extra} if extra else {}
		resp = client.chat.completions.create(
			model=a.model,
			temperature=0.0,
			max_tokens=a.max_tokens,
			messages=[{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': _batch_prompt([(t, p) for _, t, p in chunk], a.src)}],
			**kw,
		)
		parsed = _parse_batch(resp.choices[0].message.content or '', len(chunk))
		got, missed = [], []
		for i, (ck, t, p) in enumerate(chunk, 1):
			if i in parsed:
				got.append((ck, t, p, parsed[i]))
			else:
				missed.append((ck, t, p))
		for ck, t, p in missed:
			r1 = client.chat.completions.create(
				model=a.model,
				temperature=0.0,
				max_tokens=512,
				messages=[{'role': 'system', 'content': sys_msg}, {'role': 'user', 'content': _single_prompt(t, p, a.src)}],
				**kw,
			)
			if one := _clean_gloss(r1.choices[0].message.content or ''):
				got.append((ck, t, p, one))
		if got:
			save_items(got)

	if chunks:
		with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
			list(pool.map(run_chunk, chunks))
	os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
	with open(a.out, 'w', encoding='utf-8', newline='') as f:
		w = csv.DictWriter(f, fieldnames=['word', 'definition', 'variants'])
		w.writeheader()
		for r in rows:
			w.writerow({'word': r['word'], 'definition': cache.get(ckey(r), ''), 'variants': r.get('variants', '')})
	print(f'translated {len(rows)} entries -> {a.out}')


def cmd_build_dicts(a: argparse.Namespace) -> None:
	os.makedirs(a.out, exist_ok=True)
	if a.apertium:
		d: dict[str, list[str]] = defaultdict(list)
		for e in ET.parse(a.apertium).getroot().iter('e'):
			p = e.find('p')
			if p is None:
				continue
			l_el, r_el = p.find('l'), p.find('r')
			lt = ''.join(l_el.itertext()).strip() if l_el is not None else ''
			rt = ''.join(r_el.itertext()).strip() if r_el is not None else ''
			if lt and rt and mukri_arabic_key(lt):
				d[mukri_arabic_key(lt)].append(rt)
		rows = [{'word': k, 'definition': '; '.join(dict.fromkeys(v)), 'variants': ''} for k, v in d.items()]
		dst = os.path.join(a.out, 'dict_mukri.csv')
		with open(dst, 'w', encoding='utf-8', newline='') as f:
			w = csv.DictWriter(f, fieldnames=['word', 'definition', 'variants'])
			w.writeheader()
			w.writerows(rows)
		print(f'{dst}: {len(rows)} entries')
	if a.abvd:
		with open(os.path.join(a.abvd, 'parameters.csv'), encoding='utf-8') as f:
			par = {r['ID']: r['Name'] for r in csv.DictReader(f)}
		rows = []
		with open(os.path.join(a.abvd, 'forms.csv'), encoding='utf-8') as f:
			for r in csv.DictReader(f):
				if r['Language_ID'] in ('138', '824') and r['Value'].strip():
					for w in re.split(r'[,;/]', r['Value']):
						if w.strip():
							s = ''.join(c for c in unicodedata.normalize('NFD', w) if not unicodedata.combining(c))
							s = nfc(re.sub(r'[\[\]|\-\s]', '', s.replace('ə', 'e').replace('ŋ', 'ng').replace('ʔ', "'")))
							rows.append({'word': s, 'definition': par[r['Parameter_ID']].replace('/', ', '), 'variants': ''})
		dst = os.path.join(a.out, 'dict_tsou_abvd.csv')
		with open(dst, 'w', encoding='utf-8', newline='') as f:
			w = csv.DictWriter(f, fieldnames=['word', 'definition', 'variants'])
			w.writeheader()
			w.writerows(rows)
		print(f'{dst}: {len(rows)} entries')
	if a.ilrdf:
		rows = []
		for s in ET.parse(a.ilrdf).getroot().findall('S'):
			forms = {f.text.strip() for f in s.findall('FORM') if f.text}
			tr = [t for t in s.findall('TRANSL') if t.text and t.get('ver') != 'alt']
			if forms and tr:
				sf = sorted(forms)
				rows.append({'word': sf[0], 'zh': tr[0].text.strip(), 'pos': tr[0].get('notes', ''), 'variants': ';'.join(sf[1:])})
		dst = os.path.join(a.out, 'dict_tsou_ilrdf_zh.csv')
		with open(dst, 'w', encoding='utf-8', newline='') as f:
			w = csv.DictWriter(f, fieldnames=['word', 'zh', 'pos', 'variants'])
			w.writeheader()
			w.writerows(rows)
		print(f'{dst}: {len(rows)} entries')


def make_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description='dictionary and morphological analyzer evidence utilities')
	sub = p.add_subparsers(dest='cmd', required=True)

	de = sub.add_parser('dict-extract')
	de.add_argument('--csv', nargs='+', required=True)
	de.add_argument('--lang', required=True)
	de.add_argument('--dict', default=None)
	de.add_argument('--fey', default=None)
	de.add_argument('--key', choices=['plain', 'mukri', 'even'], default='plain')
	de.add_argument('--min-prefix', type=int, default=3, dest='min_prefix')
	de.add_argument('--with-suffix', action='store_true', dest='with_suffix')
	de.add_argument('--clean-pause', action='store_true', dest='clean_pause')
	de.add_argument('--out', required=True)

	sf = sub.add_parser('sakha-fst')
	sf.add_argument('--csv', nargs='+', required=True)
	sf.add_argument('--n', type=int, default=3)
	sf.add_argument('--out', required=True)

	tr = sub.add_parser('translate')
	tr.add_argument('--inp', required=True)
	tr.add_argument('--out', required=True)
	tr.add_argument('--src', choices=['zh', 'ru'], default='zh')
	tr.add_argument('--model', default='deepseek/deepseek-v4-flash')
	tr.add_argument('--base-url', default=None, dest='base_url')
	tr.add_argument('--key-env', default=None, dest='key_env')
	tr.add_argument('--cache', default='exp/logs_dict/cache_api.jsonl')
	tr.add_argument('--batch-size', type=int, default=20, dest='batch_size')
	tr.add_argument('--workers', type=int, default=6)
	tr.add_argument('--max-tokens', type=int, default=4096, dest='max_tokens')
	tr.add_argument('--extra-body', default='{"reasoning": {"enabled": false}}', dest='extra_body')
	tr.add_argument('--limit', type=int, default=0)

	bd = sub.add_parser('build-dicts')
	bd.add_argument('--apertium', default=None)
	bd.add_argument('--abvd', default=None)
	bd.add_argument('--ilrdf', default=None)
	bd.add_argument('--out', default='data_dict')
	return p


if __name__ == '__main__':
	args = make_parser().parse_args()
	{'dict-extract': cmd_dict_extract, 'sakha-fst': cmd_sakha_fst, 'translate': cmd_translate, 'build-dicts': cmd_build_dicts}[args.cmd](args)
