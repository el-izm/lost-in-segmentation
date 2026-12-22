# automated test suite covering text/projection, rules, jackknife, LLM gates/cache/combination, packaging, and neural safetensors
from __future__ import annotations

import csv
import json
import os
import sys
import tempfile
import types
import unittest
import zipfile
from collections import Counter

from src.evaluate import package_submission, paired_bootstrap, sent_error
from src.jackknife import align_morphemes, build as jk_build, split as jk_split
from src.llm_client import LLMClient
from src.llm_combine import build_pairwise_prompt, parse_judge_reply, strict_merge_sentence
from src.llm_regloss import Retriever, inventory, parse_reply, read_pool, validate_word_edit
from src.prep_data import HeldFilter, recover_ainu_row, relabel_to_dev
from src.rules import (
	apply_digits_inplace,
	check_word_lookup_loo,
	copy_roots,
	dict_choice,
	even_key,
	find_r2_updates,
	find_r5_updates,
	mukri_arabic_key,
	mukri_key,
	rewrite_rows,
)
from src.text import (
	bounds_to_morphs,
	char_seq,
	clean_row,
	clear_lemma_cache,
	lemmas,
	morph_bounds,
	norm_gloss,
	norm_source,
	parse_file,
	project,
	row_morphs,
	surface_words,
	surface_words_raw,
)

try:
	import torch
	import safetensors  # noqa: F401
	HAS_TORCH = True
except ImportError:
	HAS_TORCH = False


class _FakeSimplemma:
	@staticmethod
	def lemmatize(word: str, lang: str = 'en') -> str:
		en_map = {'moose': 'moose', 'saw': 'see', 'dogs': 'dog', 'walked': 'walk', 'arrived': 'arrive'}
		ru_map = {'богатые': 'богатый', 'люди': 'человек', 'собаки': 'собака'}
		table = ru_map if lang == 'ru' else en_map
		return table.get(word.lower(), word.lower())


class TestPurePipeline(unittest.TestCase):
	def setUp(self) -> None:
		self._orig_simplemma = sys.modules.get('simplemma')
		if self._orig_simplemma is None:
			sys.modules['simplemma'] = _FakeSimplemma()
		clear_lemma_cache()

	def tearDown(self) -> None:
		if self._orig_simplemma is None:
			sys.modules.pop('simplemma', None)
		clear_lemma_cache()

	def test_graphemes_and_nivkh_norm(self) -> None:
		# r + combining caron must stay 1 grapheme so boundary indices never shift
		w = 'ч-ир\u030C-т\u2019'
		self.assertEqual(char_seq(w.replace('-', '')), ['ч', 'и', 'р\u030C', 'т', '\u2019'])
		self.assertEqual(morph_bounds(w), [0, 2, 4])
		self.assertEqual(bounds_to_morphs(['ч', 'и', 'р\u030C', 'т', '\u2019'], [1, 0, 1, 0, 1]), ['ч', 'ир\u030C', 'т\u2019'])
		# cyrillic homoglyph С inside Latin tag -> C; proper name preserved when absent from known_lower
		self.assertEqual(norm_gloss('СOMPL?', known_lower={'дом'}), 'COMPL')
		self.assertEqual(norm_gloss('Амур', known_lower={'дом'}), 'Амур')
		self.assertEqual(norm_gloss('Дом', known_lower={'дом'}), 'дом')
		self.assertEqual(norm_source("п'ур\u02C7"), 'п\u2019ур\u030C')

	def test_pause_cleaning_and_no_global_mutation(self) -> None:
		row = {
			'transcription': 'moso--,_ XX ha^hocngʉ eain==ca .',
			'segmentation': 'moso--,_ XX ha^hocngʉ eain==ca',
			'glosses': 'AUX.AF see-PF house',
		}
		cleaned, status = clean_row(row)
		self.assertEqual(status, 'xx')
		self.assertEqual(cleaned['transcription'], 'moso hahocngʉ eainca')
		# clean_pause=False leaves marks untouched; clean_pause=True strips them without mutating state
		self.assertEqual(surface_words('to,_ a= ne', clean_pause=False), ['to,_', 'ane'])
		self.assertEqual(surface_words('to,_ a= ne', clean_pause=True), ['to', 'ane'])
		self.assertEqual(surface_words_raw('a= ne', clean_pause=False), ['a=ne'])
		res = row_morphs(row, 'surface', clean_pause=True)
		self.assertIsNotNone(res)
		self.assertEqual(len(res[0]), 3)

	def test_surface_projection_and_ainu_recovery(self) -> None:
		# non-concatenative stem alternation projected cleanly onto surface letters
		self.assertEqual(project('hlentxwi', ['hlen', 'txw']), ['hlen', 'txwi'])
		bad_ainu = {
			'transcription': 'orano orano an=an',
			'segmentation': 'orano orano an=an',
			'glosses': 'then-then exist.SG=4.S',
		}
		rec = recover_ainu_row(bad_ainu)
		self.assertIsNotNone(rec)
		self.assertEqual(rec['glosses'], 'then then exist.SG-4.S')

	def test_igt_parser_merged_blocks_and_speaker_codes(self) -> None:
		sample = (
			'# header comment\n'
			'1_2>\tГЛ:\tнивх-гу\t(ага)\tви-дь\n'
			'1_2<\tГЛ:\tчеловек-PL\t(ага)\tидти-IND\n'
			'1_2=\tЛюди идут.\n'
		)
		with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8') as f:
			f.write(sample)
			p = f.name
		try:
			exs = parse_file(p, warn=lambda _: None)
			self.assertEqual(len(exs), 1)
			self.assertEqual(exs[0].src, ['нивх-гу', 'ви-дь'])
			self.assertEqual(exs[0].gloss, ['человек-PL', 'идти-IND'])
		finally:
			os.remove(p)

	def test_lemmatizer_language_cache_isolation(self) -> None:
		# calling en and ru on the same string in one process must not cross-contaminate @lru_cache
		en_res = lemmas('и богатые the moose', lang='en')
		ru_res = lemmas('и богатые the moose', lang='ru')
		self.assertIn('и', en_res)
		self.assertNotIn('the', en_res)
		self.assertNotIn('и', ru_res)
		self.assertIn('the', ru_res)

	def test_jackknife_split_align_and_build(self) -> None:
		# exact, under-segmentation (majority overlap), and over-segmentation (<mask>)
		self.assertEqual(align_morphemes(['walk', 'ed'], ['walk', 'ed'], ['walk', 'PST']), ['walk', 'PST'])
		self.assertEqual(align_morphemes(['walked'], ['walk', 'ed'], ['walk', 'PST']), ['walk'])
		self.assertEqual(align_morphemes(['wa', 'lk', 'ed'], ['walk', 'ed'], ['walk', 'PST']), ['walk', '<mask>', 'PST'])

		with tempfile.TemporaryDirectory() as tmp:
			data_dir = os.path.join(tmp, 'Gitksan')
			os.makedirs(data_dir)
			with open(os.path.join(data_dir, 'glottocode.info'), 'w', encoding='utf-8') as f:
				f.write('gitx1241\n')
			lines = []
			for i in range(1, 6):
				lines += [f'{i}>\twalk-ed\tmoose', f'{i}<\twalk-PST\tmoose', f'{i}=\tThe moose walked.', '']
			with open(os.path.join(data_dir, 'train.txt'), 'w', encoding='utf-8') as f:
				f.write('\n'.join(lines))
			jk_dir = os.path.join(tmp, 'jk')
			noisy_dir = os.path.join(tmp, 'noisy')
			jk_split(data_dir, jk_dir, folds=5, seed=0)
			for fold in range(5):
				h_csv = os.path.join(jk_dir, f'fold{fold}', 'Gitksan', 'heldout.csv')
				s_csv = os.path.join(jk_dir, f'fold{fold}', 'Gitksan', 'seg.csv')
				with open(h_csv, encoding='utf-8') as fh:
					rows = list(csv.DictReader(fh))
				for r in rows:
					r['segmentation'] = 'wa-lk-ed moose'
				with open(s_csv, 'w', encoding='utf-8', newline='') as fh:
					w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
					w.writeheader()
					w.writerows(rows)
			jk_build(data_dir, jk_dir, pred_name='seg', noisy=noisy_dir)
			with open(os.path.join(noisy_dir, 'Gitksan', 'train_noisy.txt'), encoding='utf-8') as f:
				noisy_txt = f.read()
			self.assertIn('walk-<mask>-PST\tmoose', noisy_txt)

	def test_loo_gate_and_four_lexical_rules(self) -> None:
		with tempfile.TemporaryDirectory() as tmp:
			tr_consistent = os.path.join(tmp, 'consistent.txt')
			with open(tr_consistent, 'w', encoding='utf-8') as f:
				f.write('\n'.join(f'{i}>\tab-cd\n{i}<\tx-PFV\n{i}=\tx\n' for i in range(1, 35)))
			on, right, fired, acc = check_word_lookup_loo(tr_consistent, gate=0.95, min_fired=30)
			self.assertTrue(on)
			self.assertEqual((right, fired, acc), (34, 34, 1.0))

			tr_ambig = os.path.join(tmp, 'ambig.txt')
			with open(tr_ambig, 'w', encoding='utf-8') as f:
				lines = [f'{i}>\tab-cd\n{i}<\tx-PFV\n{i}=\tx\n' for i in range(1, 20)]
				lines += [f'{i}>\tabcd\n{i}<\tx\n{i}=\tx\n' for i in range(20, 40)]
				f.write('\n'.join(lines))
			on2, _, _, _ = check_word_lookup_loo(tr_ambig, gate=0.95, min_fired=10)
			self.assertFalse(on2)

		# C1 lemma copy + digits
		ms = [['xadaa'], ['1995', 'hl']]
		gs = [['when'], ['NUM', 'CN']]
		cf = [[0.15], [0.2, 0.99]]
		copied = copy_roots(ms, gs, cf, ['moose'], {'hl': 'CN'}, tau=0.3)
		n_dig = apply_digits_inplace(ms, gs)
		self.assertEqual(copied, 1)
		self.assertEqual(n_dig, 1)
		self.assertEqual(gs, [['moose'], ['1995', 'CN']])

		# R5 dictionary lookup + Mukri/Even coarse keys
		self.assertEqual(mukri_arabic_key('کوردی'), mukri_key('kurdī'))
		self.assertEqual(even_key('орон'), even_key('oron'))
		ch, _ = dict_choice(['river; arrive, come'], {'arrive'})
		self.assertEqual(ch, 'arrive')
		rows = [
			{'id': '1', 'segmentation': 'bakw-hl xadaa', 'glosses': 'come-CN when', 'translation': 'The moose arrived.'},
			{'id': '2', 'segmentation': 'xadaa', 'glosses': 'tree', 'translation': 'I saw the moose.'},
		]
		r5 = find_r5_updates(rows, {'hl'}, {'bakw': ['come; arrive']}, dict_key='plain')
		self.assertEqual(r5, {(0, 0, 0): 'arrive'})
		rows = rewrite_rows(rows, r5)
		r2 = find_r2_updates(rows, {'hl'}, copy_lang='en', locked=set(r5))
		self.assertEqual(r2, {(0, 1, 0): 'moose', (1, 0, 0): 'moose'})

	def test_relabel_and_leak_filter(self) -> None:
		tr = [{'m': [['mi'], ['ho']], 'g': [['R.AF'], ['and']], 't': 'x'}]
		ref = [
			{'m': [['mi'], ['ho']], 'g': [['AUX.AF'], ['CONJ']], 't': 'y'},
			{'m': [['mi'], ['ho']], 'g': [['AUX.AF'], ['CONJ']], 't': 'z'},
		]
		out = relabel_to_dev(tr, ref)
		self.assertEqual(out[0]['g'], [['AUX.AF'], ['CONJ']])

		with tempfile.NamedTemporaryFile('w', suffix='.csv', delete=False, encoding='utf-8', newline='') as f:
			w = csv.DictWriter(f, fieldnames=['id', 'transcription'])
			w.writeheader()
			w.writerow({'id': '1', 'transcription': 'Ii na gya ahl xadaa'})
			hp = f.name
		try:
			hf = HeldFilter([hp], near=0.8)
			self.assertEqual(hf.hit('ii na gya ahl xadaa'), 'exact')
			self.assertEqual(hf.hit('ii na gya ahl xadaa extra'), 'near')
			self.assertEqual(hf.hit('completely different sentence here'), '')
		finally:
			os.remove(hp)

	def test_retriever_and_four_llm_validation_gates(self) -> None:
		with tempfile.NamedTemporaryFile('w', suffix='.txt', delete=False, encoding='utf-8') as f:
			f.write(
				'1>\tbakw-hl\txadaa\n1<\tarrive-CN\tmoose\n1=\tThe moose arrived.\n\n'
				'2>\tgyaa-hl\tbisdey\n2<\tsee-CN\tgrouse\n2=\tSaw the grouse.\n'
			)
			pool_p = f.name
		try:
			pool = read_pool([pool_p])
			inv = inventory(pool)
			self.assertEqual(inv[0][0], 'CN')
			ret = Retriever(pool)
			# target sentence itself must be excluded to prevent label leakage
			hits = ret.top(['bakwhl', 'xadaa'], ['xadaa'], k=5, exclude_text='bakwhlxadaa')
			self.assertEqual(len(hits), 1)
			self.assertEqual(hits[0]['gl_line'], 'see-CN grouse')
		finally:
			os.remove(pool_p)

		# 1) malformed JSON rejected
		self.assertEqual(parse_reply('not json at all'), {})
		inv_big = {f'TAG{i}' for i in range(90)} | {'PFV', 'CN'}
		# 2) morpheme-count mismatch (when neither seg nor backbone seg count matches) rejected in strict regloss
		s, g, why = validate_word_edit('bakwhl', ['bakw', 'hl'], (['bakwhl'], ['arrive', 'PFV', 'CN']), inv_big)
		self.assertIsNone(g)
		self.assertEqual(why, 'morpheme_count')
		# 3) spelling mismatch falls back to gloss-only when counts match, or rejected when counts differ
		s, g, why = validate_word_edit('bakwhl', ['bakw', 'hl'], (['wrong', 'seg'], ['arrive', 'CN']), inv_big)
		self.assertIsNone(s)
		self.assertEqual(g, ['arrive', 'CN'])
		self.assertEqual(why, 'gloss_only')
		# 4) outside-inventory grammatical tag rejected on >= 80-tag corpus
		s, g, why = validate_word_edit('bakwhl', ['bakw', 'hl'], (['bakw', 'hl'], ['arrive', 'BOGUSTAG']), inv_big, min_inv_strict=80)
		self.assertIsNone(g)
		self.assertEqual(why, 'outside_inventory')
		# valid edit accepted cleanly
		s, g, why = validate_word_edit('bakwhl', ['bakw', 'hl'], (['bakw', 'hl'], ['arrive', 'CN']), inv_big)
		self.assertEqual((s, g, why), (['bakw', 'hl'], ['arrive', 'CN'], 'ok'))

	def test_llm_client_cache_never_poisons_on_empty_or_truncated(self) -> None:
		calls = []

		class _FakeCompletions:
			def __init__(self, responses):
				self._responses = list(responses)

			def create(self, **kw):
				calls.append(kw)
				txt, reason = self._responses.pop(0)
				msg = types.SimpleNamespace(content=txt)
				choice = types.SimpleNamespace(message=msg, finish_reason=reason)
				return types.SimpleNamespace(choices=[choice])

		def make_fake(responses):
			return types.SimpleNamespace(chat=types.SimpleNamespace(completions=_FakeCompletions(responses)))

		with tempfile.TemporaryDirectory() as tmp:
			cache_p = os.path.join(tmp, 'cache.jsonl')
			# first run: 1 empty reply, 1 length-truncated reply, 1 valid JSON reply -> only 1 line written to cache!
			c1 = LLMClient(
				'test-model',
				cache_path=cache_p,
				workers=1,
				client=make_fake([
					('', 'stop'),
					('{"words": [{"n": 1', 'length'),
					('{"words": [{"n": 1, "seg": "a-b", "gloss": "go-PFV"}]}', 'stop'),
				]),
			)
			res1 = c1.run_batch('sys', ['p_empty', 'p_trunc', 'p_valid'])
			self.assertEqual(len(res1), 3)
			with open(cache_p, encoding='utf-8') as f:
				cached_lines = [l for l in f if l.strip()]
			self.assertEqual(len(cached_lines), 1)

			# second run: p_valid comes from cache (0 API call), while p_empty & p_trunc are retried cleanly!
			calls.clear()
			c2 = LLMClient(
				'test-model',
				cache_path=cache_p,
				workers=1,
				client=make_fake([
					('{"words": [{"n": 1, "seg": "x", "gloss": "fixed1"}]}', 'stop'),
					('{"words": [{"n": 1, "seg": "y", "gloss": "fixed2"}]}', 'stop'),
				]),
			)
			res2 = c2.run_batch('sys', ['p_empty', 'p_trunc', 'p_valid'])
			self.assertEqual(len(calls), 2)
			self.assertIn('fixed1', res2[0])
			self.assertIn('go-PFV', res2[2])

	def test_strict_consensus_and_grounded_pairwise_alternation(self) -> None:
		# Strict Consensus normalizes '=' vs '-' and keeps base on disagreement
		seg, gl, n_ad = strict_merge_sentence(
			'mehl-i-t wilt',
			'tell-T-3.II LVB',
			'mehl-i-t wil-t',
			'tell-TR-3.II LVB=3.II',
			'mehl-i-t wil-t',
			'tell-T-3.II LVB-3.II',
			update_seg=False,
		)
		self.assertEqual(seg, 'mehl-i-t wilt')
		self.assertEqual(gl, 'tell-T-3.II LVB=3.II')
		self.assertEqual(n_ad, 1)

		# Grounded Pairwise alternates Option A / Option B order across disagreed positions
		prompt = build_pairwise_prompt(
			'Nivkh',
			'Russian',
			{'translation': 'Богатые люди'},
			['ӄ’ола', 'нивхгу'],
			[('ӄ’о-ла', 'богатый-ATR'), ('нивх-гу', 'человек-PL')],
			[('ӄ’о-ла', 'быть.богатым-ATR'), ('нивх-гу', 'люди-PL')],
			[0, 1],
			{0: False, 1: True},
			[],
			[],
			[('ATR', 5, ['ла'])],
			[],
			'',
			gloss_lang='Russian',
		)
		self.assertIn('1. ?? ӄ’ола -> Option A: ӄ’о-ла = богатый-ATR | Option B: ӄ’о-ла = быть.богатым-ATR', prompt)
		self.assertIn('2. ?? нивхгу -> Option A: нивх-гу = люди-PL | Option B: нивх-гу = человек-PL', prompt)
		picks = parse_judge_reply('{"choices": [{"n": 1, "pick": "B"}, {"n": 2, "pick": "B"}]}')
		self.assertEqual(picks, {0: 'B', 1: 'B'})

	def test_bootstrap_and_submission_packaging(self) -> None:
		gold = ['a-b c', 'd-e-f g', 'h i-j']
		e0 = [sent_error(x, x) for x in gold]
		e1 = [sent_error('x-y z', g) for g in gold]
		neg = paired_bootstrap({'L1': (e0, e0)}, n_boot=500, seed=42)['L1']
		pos = paired_bootstrap({'L1': (e0, e1)}, n_boot=500, seed=42)['L1']
		self.assertEqual((neg[2], neg[3], neg[4]), (0.0, 0.0, 0.0))
		self.assertAlmostEqual(pos[2], 100.0, places=5)

		with tempfile.TemporaryDirectory() as tmp:
			test_p = os.path.join(tmp, 'test.csv')
			p1 = os.path.join(tmp, 'p1.csv')
			out_csv = os.path.join(tmp, 'sub.csv')
			out_zip = os.path.join(tmp, 'predictions.zip')
			fields = ['id', 'glottocode', 'language', 'transcription', 'segmentation', 'glosses', 'translation']
			with open(test_p, 'w', encoding='utf-8', newline='') as f:
				w = csv.DictWriter(f, fieldnames=fields)
				w.writeheader()
				w.writerow({'id': 's1', 'glottocode': 'gitx1241', 'language': 'Gitxsan', 'transcription': 'bakwhl xadaa', 'segmentation': '', 'glosses': '', 'translation': 'The moose arrived.'})
			with open(p1, 'w', encoding='utf-8', newline='') as f:
				w = csv.DictWriter(f, fieldnames=fields)
				w.writeheader()
				w.writerow({'id': 's1', 'glottocode': 'gitx1241', 'language': 'Gitxsan', 'transcription': 'bakwhl xadaa', 'segmentation': 'bakw-hl xadaa', 'glosses': 'arrive-CN moose', 'translation': 'The moose arrived.'})
			package_submission(test_p, [p1], out_csv, out_zip)
			with zipfile.ZipFile(out_zip) as z:
				self.assertEqual(z.namelist(), ['predictions.csv'])

	def test_hf_checkpoint_discovery_skips_fold_segmenters(self) -> None:
		from src.hf_hub_tools import discover_checkpoints
		with tempfile.TemporaryDirectory() as tmp:
			for rel in (
				'exp/models_final/st_Gitksan/seg_conv-d4_s42',
				'exp/models_final/st_Gitksan/tagger_multi-jk-ft_s42',
				'exp/models_final/st_multi/tagger_multi_s42',
				'exp/models_ns5/st_Amis/tagger_ft_s42',
				'exp/models_niv_final/seg_conv-caps_s42',
				'exp/models_niv_final/tagger_bilstm-jk_s42',
				'exp/models_niv_final/jk_f0_seg_conv-d4',
				'exp/models_niv_final/jk2_f4_seg_conv-caps-r5',
			):
				p = os.path.join(tmp, rel)
				os.makedirs(os.path.dirname(p), exist_ok=True)
				with open(p + '.ckpt', 'wb') as f:
					f.write(b'stub')
				with open(p + '.vocab.json', 'w', encoding='utf-8') as f:
					f.write('{}')
			all_pairs = discover_checkpoints(tmp, include_pretrain=True)
			no_pre = discover_checkpoints(tmp, include_pretrain=False)
			rels_all = [r.replace('\\', '/') for _, r in all_pairs]
			rels_nopre = [r.replace('\\', '/') for _, r in no_pre]
			self.assertEqual(len(rels_all), 6)
			self.assertEqual(len(rels_nopre), 5)
			self.assertFalse(any('f0_seg' in r or 'f4_seg' in r for r in rels_all))
			self.assertIn('track1/st_Gitksan/tagger_multi-jk-ft_s42', rels_all)
			self.assertIn('nivkh/tagger_bilstm-jk_s42', rels_all)
			from src.hf_hub_tools import MODEL_CARD_TEMPLATE
			card = MODEL_CARD_TEMPLATE.replace('{repo_id}', 'el-izm/lost-in-segmentation-models')
			self.assertIn('el-izm/lost-in-segmentation-models', card)
			self.assertNotIn('{repo_id}', card)


@unittest.skipUnless(HAS_TORCH, 'torch and safetensors required for neural model tests')
class TestNeuralAndSafetensors(unittest.TestCase):
	def setUp(self) -> None:
		self._orig_simplemma = sys.modules.get('simplemma')
		if self._orig_simplemma is None:
			sys.modules['simplemma'] = _FakeSimplemma()
		clear_lemma_cache()

	def tearDown(self) -> None:
		if self._orig_simplemma is None:
			sys.modules.pop('simplemma', None)
		clear_lemma_cache()

	def test_models_safetensors_roundtrip_and_backbone_rerank(self) -> None:
		import torch.nn.functional as F
		from src.backbone import predict_rows
		from src.encoders import sentence_index
		from src.models import CapsSegmenter, Segmenter, SegmentTagger, load_model, save_safetensors

		torch.manual_seed(7)
		char_vocab = {'<pad>': 0, '<unk>': 1, '<s>': 2, '</s>': 3, 'a': 4, 'b': 5, 'c': 6, 'd': 7}
		gloss_vocab = {'<pad>': 0, '<unk>': 1, '<s>': 2, '</s>': 3, 'walk': 4, 'PFV': 5, 'dog': 6}
		trans_vocab = {'<pad>': 0, '<unk>': 1, '<s>': 2, '</s>': 3}

		seg_lin = Segmenter(char_vocab_size=len(char_vocab)).eval()
		seg_cap3 = CapsSegmenter(char_vocab_size=len(char_vocab), routing_iters=3).eval()
		seg_cap5 = CapsSegmenter(char_vocab_size=len(char_vocab), routing_iters=5).eval()
		tagger = SegmentTagger(char_vocab_size=len(char_vocab), gloss_vocab_size=len(gloss_vocab), n_langs=2).eval()
		self.assertIsNone(tagger.translation_encoder)
		tagger.extend_glosses(2)
		self.assertEqual(tagger.classifier.out_features, len(gloss_vocab) + 2)
		self.assertEqual(tuple(tagger.lang_mask.shape), (2, len(gloss_vocab) + 2))

		src = torch.tensor([[4, 5, 6, 7, 0, 0], [6, 7, 4, 0, 0, 0]], dtype=torch.long)
		ln = torch.tensor([4, 3], dtype=torch.long)
		si, pi = sentence_index([2])
		bnd = torch.tensor([[0.0, 1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 0.0, 0.0]])
		feats = F.one_hot(src, num_classes=len(char_vocab)).float()
		lang_ids = torch.zeros(2, dtype=torch.long)

		with tempfile.TemporaryDirectory() as tmp:
			sv = {'char_vocab': char_vocab, 'max_src_len': 6, 'threshold': 0.5}
			tv = {
				'char_vocab': char_vocab,
				'gloss_vocab': {**gloss_vocab, 'NEW1': 7, 'NEW2': 8},
				'trans_vocab': trans_vocab,
				'max_src_len': 6,
				'max_tgt_len': 6,
				'max_trans_len': 6,
				'langs': ['L1', 'L2'],
				'by_lang': {'L1': {'lexicon': {'cd': 'PFV'}, 'unambiguous': ['cd']}, 'L2': {'lexicon': {}, 'unambiguous': []}},
			}
			for name, mdl, voc in (
				('lin', seg_lin, sv),
				('cap3', seg_cap3, sv),
				('cap5', seg_cap5, sv),
				('tag', tagger, tv),
			):
				p = save_safetensors(mdl, voc, os.path.join(tmp, name))
				reloaded, _ = load_model(p, 'cpu')
				with torch.no_grad():
					if name == 'tag':
						a_out = mdl(feats, ln, bnd, si, pi, lang=lang_ids)
						b_out = reloaded(feats, ln, bnd, si, pi, lang=lang_ids)
					else:
						a_out = mdl.bound_probs(src, ln, si, pi)
						b_out = reloaded.bound_probs(src, ln, si, pi)
				diff = float((a_out - b_out).abs().max().item())
				self.assertLess(diff, 1e-6)

			rows = [{'id': 'r1', 'transcription': 'ab=cd cda', 'translation': 'The dogs walked.'}]
			res, dumps = predict_rows(
				rows,
				[(tagger, tv)],
				[(seg_lin, sv), (seg_cap3, sv), (seg_cap5, sv)],
				lang='L1',
				hybrid='unamb',
				copy_tau=0.3,
				rerank_alpha=0.5,
				rerank_taggers=[(tagger, tv)],
				lookup={'cda': Counter({'cd-a': 3})},
				keep_clitics=True,
			)
			self.assertEqual(len(res), 1)
			# explicit '=' clitic lock on 'ab=cd' and word-lookup on 'cda' -> 'cd-a'
			self.assertIn('ab', res[0][0][0][0])
			self.assertEqual(res[0][0][1], ['cd', 'a'])
			self.assertEqual(res[0][1][1][0], 'PFV')
			self.assertEqual(len(dumps), 1)

	def test_one_epoch_trainer_save_and_reload(self) -> None:
		from src.models import load_model
		from src.train import make_parser, train_segmenter, train_tagger

		with tempfile.TemporaryDirectory() as tmp:
			lang_dir = os.path.join(tmp, 'Gitksan')
			os.makedirs(lang_dir)
			sample = '1>\tab-cd\tcd\n1<\twalk-PFV\tPFV\n1=\tWalked.\n\n2>\tab-cd\tab\n2<\twalk-PFV\twalk\n2=\tWalk.\n'
			for fn in ('train.txt', 'dev.txt', 'test.txt'):
				with open(os.path.join(lang_dir, fn), 'w', encoding='utf-8') as f:
					f.write(sample)
			p = make_parser()
			seg_out = os.path.join(tmp, 'seg_caps.safetensors')
			a_seg = p.parse_args(['segmenter', '--input', lang_dir, '--head', 'caps', '--epochs', '1', '--fixed-epochs', '--device', 'cpu', '--out', seg_out])
			st_seg = train_segmenter(a_seg)
			self.assertTrue(os.path.exists(st_seg))
			m_seg, _ = load_model(st_seg, 'cpu')
			self.assertEqual(m_seg.export_config()['arch'], 'CapsSegmenter')

			tag_out = os.path.join(tmp, 'tagger.safetensors')
			a_tag = p.parse_args(['tagger', '--input', lang_dir, '--epochs', '1', '--fixed-epochs', '--device', 'cpu', '--out', tag_out])
			st_tag = train_tagger(a_tag)
			self.assertTrue(os.path.exists(st_tag))
			m_tag, _ = load_model(st_tag, 'cpu')
			self.assertEqual(m_tag.export_config()['arch'], 'SegmentTagger')


if __name__ == '__main__':
	unittest.main()
