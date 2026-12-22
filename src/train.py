# unified training CLI for segmenters (linear, caps-3, caps-5) and glossers (multilingual pretrain and fine-tuning)
from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict

import pytorch_lightning as pl
import torch
import torch.nn.functional as F
from pytorch_lightning.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint

from src.dataset import (
	MASK,
	WordGlossingDataModule,
	make_logger,
	morph_forms,
	progress_bar,
	report_logger,
	resolve_accelerator,
	resolve_torch_device,
)
from src.models import CapsSegmenter, Segmenter, SegmentTagger, load_model, save_safetensors, stem_of
from src.text import char_seq


def eval_segmenter(model: Segmenter, loader, dev: torch.device, threshold: float) -> tuple[float, float, float, float]:
	tp = fp = fn = exact = total = 0
	with torch.no_grad():
		for b in loader:
			b = [x.to(dev) for x in b]
			src, src_len, _, _, _, bnd, _ = b[:7]
			pred = model.predict_bounds(src, src_len, threshold, *b[7:])
			valid = torch.arange(src.size(1), device=dev).unsqueeze(0) < src_len.unsqueeze(1)
			last = F.one_hot((src_len - 1).clamp(min=0), num_classes=src.size(1)).bool()
			m = valid & ~last
			tp += int(((pred == 1) & (bnd == 1) & m).sum())
			fp += int(((pred == 1) & (bnd == 0) & m).sum())
			fn += int(((pred == 0) & (bnd == 1) & m).sum())
			exact += int(((pred == bnd) | ~valid).all(dim=1).sum())
			total += src.size(0)
	p = tp / (tp + fp) if tp + fp else 0.0
	r = tp / (tp + fn) if tp + fn else 0.0
	f1 = 2 * p * r / (p + r) if p + r else 0.0
	return p, r, f1, exact / total if total else 0.0


def eval_tagger(model: SegmentTagger, loader, dev: torch.device, inv: dict[int, str]) -> tuple[float, float]:
	w_ok = w_tot = m_ok = m_tot = 0
	with torch.no_grad():
		for b in loader:
			b = [x.to(dev) for x in b]
			preds = model.predict_glosses(b, inv)
			for pred, row, k in zip(preds, b[6], b[4].long().tolist(), strict=True):
				gold = [inv.get(x, '<unk>') for x in row[:k].tolist() if x != -100]
				pt = [t for t in pred.split('-') if t]
				w_tot += 1
				w_ok += int(pt == gold and '<unk>' not in pt)
				for i, g in enumerate(gold):
					m_tot += 1
					m_ok += int(i < len(pt) and pt[i] == g and pt[i] != '<unk>')
	return w_ok / max(w_tot, 1), m_ok / max(m_tot, 1)


def train_segmenter(a: argparse.Namespace) -> str:
	pl.seed_everything(a.train_seed, workers=True)
	torch.set_float32_matmul_precision('high')
	init_vocab = None
	if a.init:
		with open(stem_of(a.init) + '.vocab.json', encoding='utf-8') as f:
			init_vocab = json.load(f)
	dm = WordGlossingDataModule(
		a.input,
		batch_size=a.batch,
		split_by=a.split_by,
		seed=a.seed,
		train_ratio=a.train_ratio,
		dev_ratio=a.dev_ratio,
		normalize=a.normalize,
		context=(a.encoder_type == 'convtagger' or a.multi),
		multi=a.multi,
		lang_alpha=a.lang_alpha,
		vocab=init_vocab,
	)
	dm.setup()
	cls = CapsSegmenter if a.head == 'caps' else Segmenter
	if a.init:
		model, _ = load_model(a.init, 'cpu', learning_rate=a.lr)
		lang = os.path.basename(os.path.normpath(a.input[0]))
		model.fixed_lang = init_vocab['langs'].index(lang)
	else:
		kw = dict(
			char_vocab_size=len(dm.char_vocab),
			num_layers=a.layers,
			dropout=a.dropout,
			learning_rate=a.lr,
			weight_decay=a.weight_decay,
			pos_weight=a.pos_weight,
			encoder_type=a.encoder_type,
			conv_windows=a.conv_windows,
			conv_hidden=a.conv_hidden,
			conv_emb=a.conv_emb,
			conv_lstm=a.conv_lstm,
			conv_attention=a.conv_attention,
			n_langs=len(dm.langs) if a.multi else 1,
			lr_schedule=a.lr_schedule,
			lr_tmax=a.epochs,
		)
		if a.head == 'caps':
			kw.update(max_morph=a.max_morph, caps_dim=a.caps_dim, routing_iters=a.routing_iters, margin_weight=a.margin_weight)
		model = cls(**kw)
	model.lr_schedule = a.lr_schedule
	model.lr_tmax = max(1, int(a.epochs))

	stem = stem_of(a.out)
	ckpt_tmp = stem + '.ckpt'
	os.makedirs(os.path.dirname(ckpt_tmp) or '.', exist_ok=True)
	mon, mode = ('val_exact', 'max') if a.select_by == 'exact' else ('val_loss', 'min')
	ck = ModelCheckpoint(
		dirpath=os.path.dirname(ckpt_tmp) or '.',
		filename=os.path.basename(stem),
		monitor=None if a.fixed_epochs else mon,
		mode=mode,
		save_top_k=1,
	)
	stop = [] if a.fixed_epochs else [EarlyStopping(monitor=mon, mode=mode, patience=a.patience)]
	acc, devs = resolve_accelerator(a.device)
	logger = make_logger(stem)
	trainer = pl.Trainer(
		max_epochs=a.epochs,
		accelerator=acc,
		devices=devs,
		deterministic=True,
		logger=logger,
		callbacks=[ck, *stop, LearningRateMonitor(logging_interval='epoch'), progress_bar()],
	)
	trainer.fit(model, dm)
	report_logger(logger, mon, mode)
	best = ck.best_model_path or ckpt_tmp
	if os.path.exists(best) and best != ckpt_tmp:
		os.replace(best, ckpt_tmp)
	dev = resolve_torch_device(acc, devs)
	if os.path.exists(ckpt_tmp):
		model = cls.load_from_checkpoint(ckpt_tmp, map_location=dev).to(dev).eval()
	else:
		model = model.to(dev).eval()
	vocab = {
		'char_vocab': dm.char_vocab,
		'max_src_len': dm.max_src_len,
		'threshold': a.threshold,
		**({'capsules': True} if a.head == 'caps' else {}),
		**({'gloss_vocab': dm.gloss_vocab, 'trans_vocab': dm.trans_vocab, 'langs': dm.langs} if a.multi else {}),
	}
	st_path = save_safetensors(model, vocab, a.out)
	if not a.out.endswith('.ckpt') and os.path.exists(ckpt_tmp):
		os.remove(ckpt_tmp)
	for split_name, loader in (('DEV', dm.val_dataloader()), ('TEST', dm.test_dataloader())):
		p, r, f1, ex = eval_segmenter(model, loader, dev, a.threshold)
		print(f'{split_name} P {p:.1%} R {r:.1%} F1 {f1:.1%} word_exact {ex:.1%}')
	print(f'saved -> {st_path}')
	return st_path


def train_tagger(a: argparse.Namespace) -> str:
	pl.seed_everything(a.train_seed, workers=True)
	torch.set_float32_matmul_precision('high')
	multi = a.lang_mode != 'none' or a.init is not None
	init_vocab = None
	if a.init:
		with open(stem_of(a.init) + '.vocab.json', encoding='utf-8') as f:
			init_vocab = json.load(f)
		a.max_src_len, a.max_tgt_len, a.max_trans_len = (
			init_vocab[k] for k in ('max_src_len', 'max_tgt_len', 'max_trans_len')
		)
	dm = WordGlossingDataModule(
		a.input,
		batch_size=a.batch,
		train_ratio=a.train_ratio,
		dev_ratio=a.dev_ratio,
		seed=a.seed,
		max_src_len=a.max_src_len,
		max_tgt_len=a.max_tgt_len,
		max_trans_len=a.max_trans_len,
		split_by=a.split_by,
		normalize=a.normalize,
		context=True,
		multi=multi,
		lang_alpha=a.lang_alpha,
		vocab=init_vocab,
	)
	dm.setup()
	if a.init:
		model, _ = load_model(a.init, 'cpu', learning_rate=a.lr)
		if a.extend_vocab:
			new = sorted({g for w in dm.train_words for g in w.gloss if g not in (MASK, '') and g not in dm.gloss_vocab})
			for g in new:
				dm.gloss_vocab[g] = len(dm.gloss_vocab)
			model.extend_glosses(len(new))
			for w in dm.train_words:
				for g in w.gloss:
					if g in dm.gloss_vocab and g != MASK:
						model.lang_mask[w.lang, dm.gloss_vocab[g]] = True
			unk = sum(ch not in dm.char_vocab for w in dm.train_words for ch in char_seq(w.src))
			print(f'extend vocab: {len(new)} new glosses, {unk} unknown train chars')
	else:
		model = SegmentTagger(
			char_vocab_size=len(dm.char_vocab),
			gloss_vocab_size=len(dm.gloss_vocab),
			trans_vocab_size=len(dm.trans_vocab),
			embed_dim=a.embdim,
			num_heads=a.numheads,
			ff_dim=a.ffdim,
			num_layers=a.layers,
			seg_layers=a.seg_layers,
			dropout=a.dropout,
			learning_rate=a.lr,
			gloss_pad_idx=dm.gloss_vocab['<pad>'],
			trans_pad_idx=dm.trans_vocab['<pad>'],
			weight_decay=a.weight_decay,
			use_translation=a.use_translation,
			label_smoothing=a.label_smoothing,
			warmup_steps=a.warmup_steps,
			n_langs=len(dm.langs) if multi else 1,
			lr_schedule=a.lr_schedule,
			lr_tmax=a.epochs,
		)
		if multi:
			model.lang_mask.copy_(dm.lang_mask)
	model.lr_schedule = a.lr_schedule
	model.lr_tmax = max(1, int(a.epochs))

	stem = stem_of(a.out)
	ckpt_tmp = stem + '.ckpt'
	os.makedirs(os.path.dirname(ckpt_tmp) or '.', exist_ok=True)
	mon, mode = {'acc': ('val_acc', 'max'), 'morph': ('val_morph', 'max'), 'loss': ('val_loss', 'min')}[a.select_by]
	ck = ModelCheckpoint(
		dirpath=os.path.dirname(ckpt_tmp) or '.',
		filename=os.path.basename(stem),
		monitor=None if a.fixed_epochs else mon,
		mode=mode,
		save_top_k=1,
	)
	stop = [] if a.fixed_epochs else [EarlyStopping(monitor=mon, mode=mode, patience=a.patience)]
	acc, devs = resolve_accelerator(a.device)
	logger = make_logger(stem)
	trainer = pl.Trainer(
		max_epochs=a.epochs,
		accelerator=acc,
		devices=devs,
		deterministic=True,
		log_every_n_steps=5,
		logger=logger,
		callbacks=[ck, *stop, LearningRateMonitor(logging_interval='epoch'), progress_bar()],
	)
	trainer.fit(model, dm)
	report_logger(logger, mon, mode)
	best = ck.best_model_path or ckpt_tmp
	if os.path.exists(best) and best != ckpt_tmp:
		os.replace(best, ckpt_tmp)
	dev = resolve_torch_device(acc, devs)
	if os.path.exists(ckpt_tmp):
		model = SegmentTagger.load_from_checkpoint(ckpt_tmp, map_location=dev).to(dev).eval()
	else:
		model = model.to(dev).eval()

	m2g = defaultdict(Counter)
	for w in dm.train_words:
		for m, g in zip(morph_forms(w), w.gloss, strict=True):
			if g != MASK:
				m2g[m][g] += 1
	lexicon = {m: c.most_common(1)[0][0] for m, c in m2g.items()}
	unambiguous = sorted(m for m, c in m2g.items() if len(c) == 1)
	by_lang = {}
	if multi:
		for i, lang in enumerate(dm.langs):
			lg = defaultdict(Counter)
			for w in dm.train_words:
				if w.lang == i:
					for m, g in zip(morph_forms(w), w.gloss, strict=True):
						if g != MASK:
							lg[m][g] += 1
			if lg:
				by_lang[lang] = {
					'lexicon': {m: c.most_common(1)[0][0] for m, c in lg.items()},
					'unambiguous': sorted(m for m, c in lg.items() if len(c) == 1),
				}
	vocab = {
		'char_vocab': dm.char_vocab,
		'gloss_vocab': dm.gloss_vocab,
		'trans_vocab': dm.trans_vocab,
		'max_src_len': a.max_src_len,
		'max_tgt_len': a.max_tgt_len,
		'max_trans_len': a.max_trans_len,
		'lexicon': lexicon,
		'unambiguous': unambiguous,
		'split_by': a.split_by,
		'seed': a.seed,
		'train_ratio': a.train_ratio,
		'dev_ratio': a.dev_ratio,
		'normalize': a.normalize,
		'batch': a.batch,
		**({'langs': dm.langs, 'by_lang': by_lang} if multi else {}),
	}
	st_path = save_safetensors(model, vocab, a.out)
	if not a.out.endswith('.ckpt') and os.path.exists(ckpt_tmp):
		os.remove(ckpt_tmp)
	inv = {i: t for t, i in dm.gloss_vocab.items()}
	dw, dmm = eval_tagger(model, dm.val_dataloader(), dev, inv)
	tw, tmm = eval_tagger(model, dm.test_dataloader(), dev, inv)
	print(f'DEV  word {dw:.1%} morpheme {dmm:.1%}')
	print(f'TEST word {tw:.1%} morpheme {tmm:.1%}')
	print(f'saved -> {st_path}')
	return st_path


def make_parser() -> argparse.ArgumentParser:
	p = argparse.ArgumentParser(description='train morpheme segmenters and glossers')
	sub = p.add_subparsers(dest='cmd', required=True)

	def add_shared(sp: argparse.ArgumentParser) -> None:
		sp.add_argument('--input', nargs='+', required=True)
		sp.add_argument('--out', required=True)
		sp.add_argument('--epochs', type=int, default=50)
		sp.add_argument('--patience', type=int, default=10)
		sp.add_argument('--fixed-epochs', action='store_true', dest='fixed_epochs')
		sp.add_argument('--lr-schedule', choices=['plateau', 'cosine', 'constant', 'wsd', 'wsd50'], default='wsd', dest='lr_schedule')
		sp.add_argument('--split-by', choices=['sentence', 'file', 'name'], default='name', dest='split_by')
		sp.add_argument('--seed', type=int, default=42)
		sp.add_argument('--train-seed', type=int, default=42, dest='train_seed')
		sp.add_argument('--train-ratio', type=float, default=0.8, dest='train_ratio')
		sp.add_argument('--dev-ratio', type=float, default=0.1, dest='dev_ratio')
		sp.add_argument('--no-normalize', action='store_false', dest='normalize', default=False)
		sp.add_argument('--normalize', action='store_true', dest='normalize')
		sp.add_argument('--device', default='auto')
		sp.add_argument('--init', default=None)

	s = sub.add_parser('segmenter')
	add_shared(s)
	s.add_argument('--head', choices=['linear', 'caps'], default='linear')
	s.add_argument('--routing-iters', type=int, default=3, dest='routing_iters')
	s.add_argument('--max-morph', type=int, default=8, dest='max_morph')
	s.add_argument('--caps-dim', type=int, default=16, dest='caps_dim')
	s.add_argument('--margin-weight', type=float, default=1.0, dest='margin_weight')
	s.add_argument('--batch', type=int, default=16)
	s.add_argument('--layers', type=int, default=3)
	s.add_argument('--dropout', type=float, default=0.2)
	s.add_argument('--lr', type=float, default=5e-4)
	s.add_argument('--weight-decay', type=float, default=0.0, dest='weight_decay')
	s.add_argument('--pos-weight', type=float, default=1.0, dest='pos_weight')
	s.add_argument('--threshold', type=float, default=0.5)
	s.add_argument('--encoder', choices=['convtagger', 'convtagger-word'], default='convtagger', dest='encoder_type')
	s.add_argument('--conv-windows', type=int, nargs='+', default=[3], dest='conv_windows')
	s.add_argument('--conv-hidden', type=int, nargs='+', default=[128], dest='conv_hidden')
	s.add_argument('--conv-emb', type=int, default=32, dest='conv_emb')
	s.add_argument('--no-conv-lstm', action='store_false', dest='conv_lstm', default=True)
	s.add_argument('--no-conv-attention', action='store_false', dest='conv_attention', default=True)
	s.add_argument('--select-by', choices=['exact', 'loss'], default='exact', dest='select_by')
	s.add_argument('--multi', action='store_true')
	s.add_argument('--lang-alpha', type=float, default=0.5, dest='lang_alpha')

	t = sub.add_parser('tagger')
	add_shared(t)
	t.add_argument('--batch', type=int, default=6)
	t.add_argument('--layers', type=int, default=2)
	t.add_argument('--seg-layers', type=int, default=2, dest='seg_layers')
	t.add_argument('--embdim', type=int, default=128)
	t.add_argument('--ffdim', type=int, default=512)
	t.add_argument('--numheads', type=int, default=8)
	t.add_argument('--dropout', type=float, default=0.1)
	t.add_argument('--lr', type=float, default=1e-3)
	t.add_argument('--weight-decay', type=float, default=0.01, dest='weight_decay')
	t.add_argument('--label-smoothing', type=float, default=0.1, dest='label_smoothing')
	t.add_argument('--warmup-steps', type=int, default=0, dest='warmup_steps')
	t.add_argument('--max-src-len', type=int, default=20, dest='max_src_len')
	t.add_argument('--max-tgt-len', type=int, default=10, dest='max_tgt_len')
	t.add_argument('--max-trans-len', type=int, default=25, dest='max_trans_len')
	t.add_argument('--use-translation', action='store_true', dest='use_translation', default=False)
	t.add_argument('--no-translation', action='store_false', dest='use_translation')
	t.add_argument('--select-by', choices=['acc', 'morph', 'loss'], default='morph', dest='select_by')
	t.add_argument('--lang-mode', choices=['none', 'emb'], default='none', dest='lang_mode')
	t.add_argument('--lang-alpha', type=float, default=0.5, dest='lang_alpha')
	t.add_argument('--extend-vocab', action='store_true', dest='extend_vocab')
	return p


def main() -> None:
	a = make_parser().parse_args()
	if a.cmd == 'segmenter':
		train_segmenter(a)
	else:
		train_tagger(a)


if __name__ == '__main__':
	main()
