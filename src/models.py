# segmenter (linear and monotonic dynamic-routing capsules) and glosser models + safetensors serialization
from __future__ import annotations

import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

from src.encoders import ConvTaggerEncoder, SentenceCharBiLSTM, aggregate_segments

UNUSED_STATE_KEYS = {'is_gram', 'count_head.weight', 'count_head.bias'}


def build_optimizer(
	params,
	lr: float,
	weight_decay: float,
	schedule: str,
	tmax: int,
	lr_factor: float = 0.5,
	lr_patience: int = 5,
) -> dict:
	opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
	if schedule == 'constant':
		sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0)
		return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'interval': 'epoch'}}
	if schedule in ('wsd', 'wsd50'):
		tm = max(1, int(tmax))
		flat = min(int(tm * (0.7 if schedule == 'wsd' else 0.5)), max(0, tm - 1))
		decay = max(1, tm - flat)

		def lr_fn(ep: int) -> float:
			if tm <= 1 or ep < flat:
				return 1.0
			p = min(1.0, (ep - flat + 1) / decay)
			return 0.1 + 0.45 * (1.0 + math.cos(math.pi * p))

		sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
		return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'interval': 'epoch'}}
	if schedule == 'cosine':
		sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, int(tmax)), eta_min=lr * 0.05)
		return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'interval': 'epoch'}}
	sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode='min', factor=lr_factor, patience=lr_patience)
	return {'optimizer': opt, 'lr_scheduler': {'scheduler': sch, 'monitor': 'val_loss'}}


def squash(s: torch.Tensor, dim: int = -1) -> torch.Tensor:
	n2 = (s * s).sum(dim, keepdim=True)
	return n2 / (1.0 + n2) * s / torch.sqrt(n2 + 1e-8)


def assign(p: torch.Tensor, mask: torch.Tensor, k: int) -> torch.Tensor:
	bsz, seq_len = p.shape
	p = p * mask
	q = p.new_zeros(bsz, k)
	q[:, 0] = 1.0
	cs = []
	for i in range(seq_len):
		cs.append(q)
		pi = p[:, i:i + 1]
		shifted = torch.cat([q.new_zeros(bsz, 1), q[:, :-2], q[:, -2:].sum(1, keepdim=True)], 1) if k > 1 else q
		q = q * (1.0 - pi) + shifted * pi
	return torch.stack(cs, 1) * mask.unsqueeze(-1)


class Segmenter(pl.LightningModule):
	def __init__(
		self,
		char_vocab_size: int,
		num_layers: int = 3,
		dropout: float = 0.2,
		learning_rate: float = 5e-4,
		weight_decay: float = 0.0,
		pos_weight: float = 1.0,
		lr_patience: int = 5,
		lr_factor: float = 0.5,
		encoder_type: str = 'convtagger',
		conv_windows: tuple[int, ...] | list[int] = (3,),
		conv_hidden: tuple[int, ...] | list[int] = (128,),
		conv_emb: int = 32,
		conv_lstm: bool = True,
		conv_attention: bool = True,
		n_langs: int = 1,
		fixed_lang: int = -1,
		lr_schedule: str = 'wsd',
		lr_tmax: int = 1,
		**_,
	) -> None:
		super().__init__()
		self.save_hyperparameters()
		self.encoder = ConvTaggerEncoder(
			char_vocab_size,
			emb_dim=conv_emb,
			n_layers=num_layers,
			windows=conv_windows,
			hidden=conv_hidden,
			dropout=dropout,
			use_lstm=conv_lstm,
			use_attention=conv_attention,
			sentence=(encoder_type == 'convtagger'),
		)
		d = self.encoder.embed_dim
		self.n_langs = n_langs
		self.fixed_lang = fixed_lang
		self.lang_emb = nn.Embedding(n_langs, d) if n_langs > 1 else None
		self.head = nn.Linear(d, 1)
		self.pos_weight = pos_weight
		self.learning_rate = learning_rate
		self.weight_decay = weight_decay
		self.lr_patience = lr_patience
		self.lr_factor = lr_factor
		self.lr_schedule = lr_schedule
		self.lr_tmax = max(1, int(lr_tmax))

	def encode(
		self,
		src_features: torch.Tensor,
		src_lengths: torch.Tensor,
		sent_idx: torch.Tensor | None = None,
		pos_idx: torch.Tensor | None = None,
		lang: torch.Tensor | None = None,
	) -> torch.Tensor:
		if self.encoder.needs_sentences:
			enc = self.encoder(src_features, src_lengths, sent_idx, pos_idx)
		else:
			enc = self.encoder(src_features, src_lengths)
		if self.lang_emb is None:
			return enc
		if lang is None:
			if self.fixed_lang < 0:
				raise ValueError('multilingual segmenter requires lang ids or fixed_lang >= 0')
			lang = torch.full((enc.size(0),), self.fixed_lang, dtype=torch.long, device=enc.device)
		return enc + self.lang_emb(lang).unsqueeze(1)

	def forward(
		self,
		src_features: torch.Tensor,
		src_lengths: torch.Tensor,
		sent_idx: torch.Tensor | None = None,
		pos_idx: torch.Tensor | None = None,
		lang: torch.Tensor | None = None,
	) -> torch.Tensor:
		return self.head(self.encode(src_features, src_lengths, sent_idx, pos_idx, lang)).squeeze(-1)

	def _step(self, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		src, src_len, _, _, n_morph, bnd, _ = batch[:7]
		feats = F.one_hot(src, num_classes=self.encoder.input_size).float()
		logits = self(feats, src_len, *batch[7:])
		mask = (torch.arange(src.size(1), device=src.device).unsqueeze(0) < src_len.unsqueeze(1)).float()
		lab = (n_morph > 0).float().unsqueeze(1)
		pw = torch.tensor(self.pos_weight, device=src.device)
		loss = F.binary_cross_entropy_with_logits(logits, bnd, weight=mask * lab, pos_weight=pw)
		return loss, logits, bnd, mask

	def _seg_stats(self, logits: torch.Tensor, bnd: torch.Tensor, mask: torch.Tensor, src_len: torch.Tensor) -> tuple[torch.Tensor, int, int, int]:
		pred = (logits.detach() > 0).float() * mask
		last = (src_len - 1).clamp(min=0).unsqueeze(1)
		pred = pred.scatter(1, last, 1.0)
		ok = ((pred == bnd) | (mask == 0)).all(1).float()
		inner = mask.scatter(1, last, 0.0) == 1
		p1, g1 = (pred == 1) & inner, (bnd == 1) & inner
		return ok, int((p1 & g1).sum()), int((p1 & ~g1).sum()), int((~p1 & g1).sum())

	def _accum(self, stage: str, ok: torch.Tensor, tp: int, fp: int, fn: int) -> None:
		a = self.__dict__.setdefault('_epoch_stats', {}).setdefault(stage, [0.0, 0, 0, 0, 0])
		for j, val in enumerate((float(ok.sum()), ok.numel(), tp, fp, fn)):
			a[j] += val

	def _flush(self, stage: str) -> None:
		a = self.__dict__.get('_epoch_stats', {}).pop(stage, None)
		if not a or not a[1]:
			return
		ex, n, tp, fp, fn = a
		p = tp / (tp + fp) if tp + fp else 0.0
		r = tp / (tp + fn) if tp + fn else 0.0
		self.log(f'{stage}_exact', ex / n)
		self.log(f'{stage}_p', p)
		self.log(f'{stage}_r', r)
		self.log(f'{stage}_f1', 2 * p * r / (p + r) if p + r else 0.0)

	def training_step(self, batch, i: int) -> torch.Tensor:
		loss, logits, bnd, mask = self._step(batch)
		self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=batch[0].size(0))
		self._accum('train', *self._seg_stats(logits, bnd, mask, batch[1]))
		return loss

	def on_train_epoch_end(self) -> None:
		self._flush('train')

	def validation_step(self, batch, i: int) -> torch.Tensor:
		loss, logits, bnd, mask = self._step(batch)
		self.log('val_loss', loss, on_step=False, on_epoch=True, batch_size=batch[0].size(0))
		self._accum('val', *self._seg_stats(logits, bnd, mask, batch[1]))
		return loss

	def on_validation_epoch_end(self) -> None:
		self._flush('val')

	@torch.no_grad()
	def bound_probs(
		self,
		src: torch.Tensor,
		src_len: torch.Tensor,
		sent_idx: torch.Tensor | None = None,
		pos_idx: torch.Tensor | None = None,
		lang: torch.Tensor | None = None,
	) -> torch.Tensor:
		feats = F.one_hot(src, num_classes=self.encoder.input_size).float()
		p = torch.sigmoid(self(feats, src_len, sent_idx, pos_idx, lang))
		valid = (torch.arange(src.size(1), device=src.device).unsqueeze(0) < src_len.unsqueeze(1)).float()
		p = p * valid
		p.scatter_(1, (src_len - 1).clamp(min=0).unsqueeze(1), 1.0)
		return p

	@torch.no_grad()
	def predict_bounds(
		self,
		src: torch.Tensor,
		src_len: torch.Tensor,
		threshold: float = 0.5,
		sent_idx: torch.Tensor | None = None,
		pos_idx: torch.Tensor | None = None,
		lang: torch.Tensor | None = None,
	) -> torch.Tensor:
		p = self.bound_probs(src, src_len, sent_idx, pos_idx, lang)
		pred = (p > threshold).float()
		pred.scatter_(1, (src_len - 1).clamp(min=0).unsqueeze(1), 1.0)
		return pred

	def configure_optimizers(self) -> dict:
		return build_optimizer(
			self.parameters(),
			self.learning_rate,
			self.weight_decay,
			self.lr_schedule,
			self.lr_tmax,
			self.lr_factor,
			self.lr_patience,
		)

	def export_config(self) -> dict:
		return {
			'arch': 'Segmenter',
			'char_vocab_size': int(self.encoder.input_size),
			'num_layers': len(self.encoder.layers),
			'dropout': float(self.hparams.get('dropout', 0.2)),
			'encoder_type': 'convtagger' if self.encoder.sentence else 'convtagger-word',
			'conv_windows': [int(c.kernel_size[0]) for c in self.encoder.layers[0]],
			'conv_hidden': [int(c.out_channels) for c in self.encoder.layers[0]],
			'conv_emb': int(self.encoder.emb.out_features),
			'conv_lstm': self.encoder.lstm is not None,
			'conv_attention': self.encoder.attn is not None,
			'n_langs': int(self.n_langs),
			'fixed_lang': int(self.fixed_lang),
		}


class CapsSegmenter(Segmenter):
	def __init__(
		self,
		char_vocab_size: int,
		max_morph: int = 8,
		caps_dim: int = 16,
		routing_iters: int = 3,
		margin_weight: float = 1.0,
		boundary_noise: float = 0.0,
		**kw,
	) -> None:
		super().__init__(char_vocab_size, **kw)
		d = self.encoder.embed_dim
		self.max_morph = max_morph
		self.caps_dim = caps_dim
		self.routing_iters = routing_iters
		self.margin_weight = margin_weight
		self.boundary_noise = boundary_noise
		self.prim = nn.Linear(d, caps_dim)
		self.W = nn.Parameter(torch.randn(max_morph, caps_dim, caps_dim) * 0.1)
		self.route_scale = nn.Parameter(torch.tensor(1.0))
		self.save_hyperparameters()

	def forward(
		self,
		src_features: torch.Tensor,
		src_lengths: torch.Tensor,
		sent_idx: torch.Tensor | None = None,
		pos_idx: torch.Tensor | None = None,
		lang: torch.Tensor | None = None,
	) -> torch.Tensor:
		enc = self.encode(src_features, src_lengths, sent_idx, pos_idx, lang)
		_, seq_len, _ = enc.shape
		mask = (torch.arange(seq_len, device=enc.device).unsqueeze(0) < src_lengths.unsqueeze(1)).float()
		logits0 = self.head(enc).squeeze(-1)
		if self.training and self.boundary_noise > 0:
			logits0 = logits0 + self.boundary_noise * torch.randn_like(logits0)
		u = squash(self.prim(enc))
		uhat = torch.einsum('bld,kde->blke', u, self.W)
		uhat_n = F.normalize(uhat, dim=-1)
		b = logits0
		for it in range(self.routing_iters):
			c = assign(torch.sigmoid(b), mask, self.max_morph)
			v = squash((c.unsqueeze(-1) * uhat).sum(1))
			if it == self.routing_iters - 1:
				break
			a = (uhat_n * v.unsqueeze(1)).sum(-1)
			nxt = a[:, 1:]
			stay = (c[:, :-1] * nxt).sum(-1)
			move = (c[:, :-1, :-1] * nxt[:, :, 1:]).sum(-1)
			b = b + self.route_scale * F.pad(move - stay, (0, 1))
		self._aux = (logits0, v.norm(dim=-1))
		return b

	def _step(self, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
		src, src_len, _, _, n_morph, bnd, _ = batch[:7]
		feats = F.one_hot(src, num_classes=self.encoder.input_size).float()
		logits = self(feats, src_len, *batch[7:])
		logits0, exist = self._aux
		mask = (torch.arange(src.size(1), device=src.device).unsqueeze(0) < src_len.unsqueeze(1)).float()
		pw = torch.tensor(self.pos_weight, device=src.device)
		loss = F.binary_cross_entropy_with_logits(logits, bnd, weight=mask, pos_weight=pw)
		loss = loss + F.binary_cross_entropy_with_logits(logits0, bnd, weight=mask, pos_weight=pw)
		t = (torch.arange(self.max_morph, device=src.device).unsqueeze(0) < n_morph.unsqueeze(1)).float()
		margin = t * F.relu(0.9 - exist) ** 2 + 0.5 * (1.0 - t) * F.relu(exist - 0.1) ** 2
		loss = loss + self.margin_weight * margin.sum(1).mean()
		return loss, logits, bnd, mask

	def export_config(self) -> dict:
		cfg = super().export_config()
		cfg.update({
			'arch': 'CapsSegmenter',
			'max_morph': int(self.max_morph),
			'caps_dim': int(self.caps_dim),
			'routing_iters': int(self.routing_iters),
			'margin_weight': float(self.margin_weight),
		})
		return cfg


class SegmentTagger(pl.LightningModule):
	def __init__(
		self,
		char_vocab_size: int,
		gloss_vocab_size: int,
		trans_vocab_size: int = 4,
		embed_dim: int = 128,
		num_heads: int = 8,
		ff_dim: int = 512,
		num_layers: int = 2,
		seg_layers: int = 2,
		dropout: float = 0.1,
		learning_rate: float = 1e-3,
		gloss_pad_idx: int = 0,
		trans_pad_idx: int = 0,
		weight_decay: float = 0.01,
		use_translation: bool = False,
		lr_patience: int = 5,
		lr_factor: float = 0.5,
		label_smoothing: float = 0.1,
		warmup_steps: int = 0,
		n_langs: int = 1,
		lr_schedule: str = 'wsd',
		lr_tmax: int = 1,
		**_,
	) -> None:
		super().__init__()
		self.save_hyperparameters()
		self.encoder = SentenceCharBiLSTM(char_vocab_size, embed_dim, num_layers, dropout)
		layer = nn.TransformerEncoderLayer(
			d_model=embed_dim,
			nhead=num_heads,
			dim_feedforward=ff_dim,
			dropout=dropout,
			batch_first=True,
		)
		self.seg_encoder = nn.TransformerEncoder(layer, num_layers=seg_layers)
		self.use_translation = use_translation
		self.trans_pad_idx = trans_pad_idx
		self.translation_encoder = nn.Embedding(trans_vocab_size, embed_dim) if use_translation else None
		self.classifier = nn.Linear(embed_dim, gloss_vocab_size)
		self.n_langs = n_langs
		if n_langs > 1:
			self.lang_emb = nn.Embedding(n_langs, embed_dim)
			self.register_buffer('lang_mask', torch.ones(n_langs, gloss_vocab_size, dtype=torch.bool))
		self.criterion = nn.CrossEntropyLoss(ignore_index=-100, label_smoothing=label_smoothing)
		self.learning_rate = learning_rate
		self.weight_decay = weight_decay
		self.warmup_steps = warmup_steps
		self.lr_patience = lr_patience
		self.lr_factor = lr_factor
		self.lr_schedule = lr_schedule
		self.lr_tmax = max(1, int(lr_tmax))
		self.gloss_pad_idx = gloss_pad_idx

	def extend_glosses(self, n: int) -> None:
		if n <= 0:
			return
		old = self.classifier
		new = nn.Linear(old.in_features, old.out_features + n).to(old.weight.device)
		with torch.no_grad():
			new.weight[:old.out_features] = old.weight
			new.bias[:old.out_features] = old.bias
			new.bias[old.out_features:] = old.bias.mean()
		self.classifier = new
		if hasattr(self, 'lang_mask'):
			self.lang_mask = torch.cat([self.lang_mask, self.lang_mask.new_zeros(self.lang_mask.size(0), n)], 1)
		self.hparams.gloss_vocab_size = new.out_features

	def lang_masked(self, logits: torch.Tensor, lang: torch.Tensor | None) -> torch.Tensor:
		if self.n_langs == 1 or lang is None:
			return logits
		return logits.masked_fill(~self.lang_mask[lang].unsqueeze(1), -1e4)

	def encode(
		self,
		src_features: torch.Tensor,
		src_lengths: torch.Tensor,
		gold_seg: torch.Tensor,
		sent_idx: torch.Tensor,
		pos_idx: torch.Tensor,
		lang: torch.Tensor | None = None,
		trans: torch.Tensor | None = None,
	) -> torch.Tensor:
		enc = self.encoder(src_features, src_lengths, sent_idx, pos_idx)
		seg = aggregate_segments(enc, gold_seg, src_lengths)
		if self.use_translation and self.translation_encoder is not None and trans is not None:
			mask = (trans != self.trans_pad_idx).unsqueeze(-1).float()
			trep = (self.translation_encoder(trans) * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1.0)
			seg = seg + trep
		seg = self.seg_encoder(seg)
		if self.n_langs > 1:
			if lang is None:
				raise ValueError('multilingual SegmentTagger requires lang ids')
			seg = seg + self.lang_emb(lang).unsqueeze(1)
		return seg

	def forward(
		self,
		src_features: torch.Tensor,
		src_lengths: torch.Tensor,
		gold_seg: torch.Tensor,
		sent_idx: torch.Tensor,
		pos_idx: torch.Tensor,
		lang: torch.Tensor | None = None,
		trans: torch.Tensor | None = None,
	) -> torch.Tensor:
		h = self.encode(src_features, src_lengths, gold_seg, sent_idx, pos_idx, lang=lang, trans=trans)
		return self.lang_masked(self.classifier(h), lang)

	def _step(self, batch) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
		src, src_len, _, trans, _, bnd, seg_labels = batch[:7]
		sent_idx, pos_idx = batch[7], batch[8]
		lang = batch[9] if self.n_langs > 1 else None
		feats = F.one_hot(src, num_classes=self.encoder.input_size).float()
		h = self.encode(feats, src_len, bnd, sent_idx, pos_idx, lang=lang, trans=trans)
		logits = self.classifier(h)
		n = min(logits.size(1), seg_labels.size(1))
		if logits.size(1) < seg_labels.size(1):
			pad = logits.new_zeros(logits.size(0), seg_labels.size(1) - logits.size(1), logits.size(2))
			logits = torch.cat([logits, pad], dim=1)
			n = seg_labels.size(1)
		loss = self.criterion(logits[:, :n].reshape(-1, logits.size(-1)), seg_labels[:, :n].reshape(-1))
		return loss, self.lang_masked(logits, lang), seg_labels

	def _log_acc(self, stage: str, logits: torch.Tensor, seg_labels: torch.Tensor) -> None:
		n = seg_labels.size(1)
		m = seg_labels != -100
		hit = logits[:, :n].argmax(-1) == seg_labels
		w = (hit | ~m).all(1).float()
		mo = hit[m].float()
		self.log(f'{stage}_acc', w.mean(), on_step=False, on_epoch=True, batch_size=w.numel())
		self.log(f'{stage}_morph', mo.mean(), on_step=False, on_epoch=True, batch_size=max(mo.numel(), 1))

	def training_step(self, batch, batch_idx: int) -> torch.Tensor:
		loss, logits, seg_labels = self._step(batch)
		self.log('train_loss', loss, on_step=True, on_epoch=True, batch_size=batch[0].size(0))
		self._log_acc('train', logits.detach(), seg_labels)
		return loss

	def validation_step(self, batch, batch_idx: int) -> torch.Tensor:
		loss, logits, seg_labels = self._step(batch)
		self.log('val_loss', loss, on_step=False, on_epoch=True, batch_size=batch[0].size(0))
		self._log_acc('val', logits, seg_labels)
		return loss

	@torch.no_grad()
	def predict_glosses(self, batch, inv_gloss: dict[int, str]) -> list[str]:
		src, src_len, _, trans, n_morph, bnd, _ = batch[:7]
		sent_idx, pos_idx = batch[7], batch[8]
		lang = batch[9] if self.n_langs > 1 else None
		feats = F.one_hot(src, num_classes=self.encoder.input_size).float()
		pred = self(feats, src_len, bnd, sent_idx, pos_idx, lang=lang, trans=trans).argmax(-1)
		out = []
		for i, k in enumerate(n_morph.long().tolist()):
			toks = [inv_gloss.get(x, '<unk>') for x in pred[i, :k].tolist()]
			toks = [t for t in toks if t not in ('<pad>', '<s>', '</s>')]
			out.append('-'.join(toks) if toks else '<unk>')
		return out

	def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None) -> None:
		if self.warmup_steps > 0 and self.trainer.global_step < self.warmup_steps:
			scale = float(self.trainer.global_step + 1) / float(self.warmup_steps)
			for pg in optimizer.param_groups:
				pg['lr'] = scale * self.learning_rate
		super().optimizer_step(epoch, batch_idx, optimizer, optimizer_closure)

	def configure_optimizers(self) -> dict:
		return build_optimizer(
			self.parameters(),
			self.learning_rate,
			self.weight_decay,
			self.lr_schedule,
			self.lr_tmax,
			self.lr_factor,
			self.lr_patience,
		)

	def export_config(self) -> dict:
		l0 = self.seg_encoder.layers[0]
		return {
			'arch': 'SegmentTagger',
			'char_vocab_size': int(self.encoder.input_size),
			'gloss_vocab_size': int(self.classifier.out_features),
			'trans_vocab_size': int(self.translation_encoder.num_embeddings) if self.translation_encoder is not None else 4,
			'embed_dim': int(self.classifier.in_features),
			'num_heads': int(l0.self_attn.num_heads),
			'ff_dim': int(l0.linear1.out_features),
			'num_layers': int(self.encoder.lstm.num_layers),
			'seg_layers': len(self.seg_encoder.layers),
			'dropout': float(self.hparams.get('dropout', 0.1)),
			'use_translation': bool(self.use_translation),
			'n_langs': int(self.n_langs),
		}


MODEL_CLASSES = {
	'Segmenter': Segmenter,
	'CapsSegmenter': CapsSegmenter,
	'SegmentTagger': SegmentTagger,
}


def stem_of(path: str) -> str:
	for ext in ('.safetensors', '.ckpt'):
		if path.endswith(ext):
			return path[:-len(ext)]
	return path


def clean_state_dict(sd: dict[str, torch.Tensor], use_translation: bool = False) -> dict[str, torch.Tensor]:
	out: dict[str, torch.Tensor] = {}
	for k, v in sd.items():
		if k in UNUSED_STATE_KEYS:
			continue
		if not use_translation and k.startswith('translation_encoder.'):
			continue
		out[k] = v.detach().cpu().contiguous()
	return out


def config_from_legacy_ckpt(hp: dict, sd: dict[str, torch.Tensor]) -> dict:
	if 'seg_encoder.layers.0.linear1.weight' in sd:
		use_tr = bool(hp.get('use_translation', False))
		return {
			'arch': 'SegmentTagger',
			'char_vocab_size': int(sd['encoder.emb.weight'].shape[1]),
			'gloss_vocab_size': int(sd['classifier.weight'].shape[0]),
			'trans_vocab_size': int(sd['translation_encoder.weight'].shape[0]) if use_tr and 'translation_encoder.weight' in sd else 4,
			'embed_dim': int(sd['classifier.weight'].shape[1]),
			'num_heads': int(hp.get('num_heads', 8)),
			'ff_dim': int(sd['seg_encoder.layers.0.linear1.weight'].shape[0]),
			'num_layers': int(hp.get('num_layers', 2)),
			'seg_layers': int(hp.get('seg_layers', 2)),
			'dropout': float(hp.get('dropout', 0.1)),
			'use_translation': use_tr,
			'n_langs': int(sd['lang_emb.weight'].shape[0]) if 'lang_emb.weight' in sd else 1,
		}
	cfg = {
		'arch': 'CapsSegmenter' if 'W' in sd else 'Segmenter',
		'char_vocab_size': int(sd['encoder.emb.weight'].shape[1]),
		'num_layers': int(hp.get('num_layers', 3)),
		'dropout': float(hp.get('dropout', 0.2)),
		'encoder_type': str(hp.get('encoder_type', 'convtagger')),
		'conv_windows': list(hp.get('conv_windows', (3,))),
		'conv_hidden': list(hp.get('conv_hidden', (128,))),
		'conv_emb': int(sd['encoder.emb.weight'].shape[0]),
		'conv_lstm': 'encoder.lstm.weight_ih_l0' in sd,
		'conv_attention': 'encoder.attn.in_proj_weight' in sd,
		'n_langs': int(sd['lang_emb.weight'].shape[0]) if 'lang_emb.weight' in sd else 1,
		'fixed_lang': int(hp.get('fixed_lang', -1)),
	}
	if 'W' in sd:
		cfg.update({
			'max_morph': int(sd['W'].shape[0]),
			'caps_dim': int(sd['W'].shape[1]),
			'routing_iters': int(hp.get('routing_iters', 3)),
			'margin_weight': float(hp.get('margin_weight', 1.0)),
		})
	return cfg


def save_safetensors(model: pl.LightningModule, vocab: dict, out_path: str) -> str:
	from safetensors.torch import save_file
	stem = stem_of(out_path)
	st_path = stem + '.safetensors'
	os.makedirs(os.path.dirname(st_path) or '.', exist_ok=True)
	cfg = model.export_config()
	sd = clean_state_dict(model.state_dict(), use_translation=bool(cfg.get('use_translation', False)))
	save_file(sd, st_path)
	with open(stem + '.config.json', 'w', encoding='utf-8') as f:
		json.dump(cfg, f, ensure_ascii=False, indent=1)
	with open(stem + '.vocab.json', 'w', encoding='utf-8') as f:
		json.dump(vocab, f, ensure_ascii=False, indent=1)
	return st_path


def load_model(path: str, device: torch.device | str = 'cpu', *, learning_rate: float | None = None) -> tuple[pl.LightningModule, dict]:
	stem = stem_of(path)
	dev = torch.device(device)
	with open(stem + '.vocab.json', encoding='utf-8') as f:
		vocab = json.load(f)
	st_path = stem + '.safetensors'
	cfg_path = stem + '.config.json'
	if os.path.exists(st_path) and os.path.exists(cfg_path):
		from safetensors.torch import load_file
		with open(cfg_path, encoding='utf-8') as f:
			cfg = json.load(f)
		sd = load_file(st_path, device='cpu')
	elif os.path.exists(stem + '.ckpt'):
		raw = torch.load(stem + '.ckpt', map_location='cpu', weights_only=False)
		cfg = config_from_legacy_ckpt(raw.get('hyper_parameters', {}), raw['state_dict'])
		sd = clean_state_dict(raw['state_dict'], use_translation=bool(cfg.get('use_translation', False)))
	else:
		raise FileNotFoundError(f'missing model files at {stem!r} (.safetensors or .ckpt)')
	kw = {k: v for k, v in cfg.items() if k != 'arch'}
	if learning_rate is not None:
		kw['learning_rate'] = learning_rate
	cls = MODEL_CLASSES[cfg['arch']]
	model = cls(**kw)
	model.load_state_dict(sd, strict=True)
	return model.to(dev).eval(), vocab
