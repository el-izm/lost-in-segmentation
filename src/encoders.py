# character and sentence encoders for segmenters and glossers
from __future__ import annotations

import torch
import torch.nn as nn


def sentence_index(sent_sizes: list[int], device=None) -> tuple[torch.Tensor, torch.Tensor]:
	s = [i for i, n in enumerate(sent_sizes) for _ in range(n)]
	p = [j for n in sent_sizes for j in range(n)]
	return torch.tensor(s, dtype=torch.long, device=device), torch.tensor(p, dtype=torch.long, device=device)


def aggregate_segments(
	encoder_outputs: torch.Tensor,
	segmentation_mask: torch.Tensor,
	word_lengths: torch.Tensor | None = None,
) -> torch.Tensor:
	bsz, seq_len, dim = encoder_outputs.size()
	segments = []
	for b in range(bsz):
		w_enc = encoder_outputs[b]
		mask = segmentation_mask[b]
		length = int(word_lengths[b].item()) if word_lengths is not None else seq_len
		length = max(1, min(length, seq_len))
		reps, start = [], 0
		for i in range(length):
			if mask[i] >= 0.5:
				if i >= start:
					reps.append(w_enc[start:i + 1].mean(dim=0))
				start = i + 1
		if start < length:
			reps.append(w_enc[start:length].mean(dim=0))
		if not reps:
			reps.append(w_enc[:length].mean(dim=0))
		segments.append(torch.stack(reps, dim=0))
	max_seg = max(s.size(0) for s in segments)
	out = encoder_outputs.new_zeros(bsz, max_seg, dim)
	for b, s in enumerate(segments):
		out[b, :s.size(0)] = s
	return out


class ConvTaggerEncoder(nn.Module):
	needs_sentences = True

	def __init__(
		self,
		input_size: int,
		emb_dim: int = 32,
		n_layers: int = 3,
		windows: tuple[int, ...] | list[int] = (3,),
		hidden: tuple[int, ...] | list[int] = (128,),
		dropout: float = 0.2,
		use_lstm: bool = True,
		use_attention: bool = True,
		sentence: bool = True,
	) -> None:
		super().__init__()
		win, hid = list(windows), list(hidden)
		if len(hid) == 1 and len(win) > 1:
			hid = hid * len(win)
		self.input_size = input_size
		self.embed_dim = 128
		self.sentence = sentence
		self.needs_sentences = sentence
		self.emb = nn.Linear(input_size, emb_dim)
		self.sep = nn.Parameter(torch.zeros(emb_dim))
		self.layers = nn.ModuleList()
		d = emb_dim
		for _ in range(n_layers):
			self.layers.append(nn.ModuleList(nn.Conv1d(d, h, w, padding=(w - 1) // 2) for h, w in zip(hid, win, strict=True)))
			d = sum(hid)
		self.drop = nn.Dropout(dropout)
		self.lstm = nn.LSTM(d, 256, batch_first=True, bidirectional=True) if use_lstm else None
		self.lstm_proj = nn.Linear(512, d) if use_lstm else None
		self.attn = nn.MultiheadAttention(d, 4, dropout=dropout, batch_first=True) if use_attention else None
		self.attn_norm = nn.LayerNorm(d) if use_attention else None
		self.dense = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Dropout(dropout))

	def _run(self, x: torch.Tensor, pad: torch.Tensor) -> torch.Tensor:
		h = x.transpose(1, 2)
		for convs in self.layers:
			h = self.drop(torch.relu(torch.cat([c(h) for c in convs], 1))).masked_fill(pad.unsqueeze(1), 0.0)
		h = h.transpose(1, 2)
		if self.lstm is not None:
			lengths = (~pad).sum(1).clamp(min=1).cpu()
			packed = nn.utils.rnn.pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
			y, _ = self.lstm(packed)
			h = self.lstm_proj(nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=h.size(1))[0])
		if self.attn is not None:
			a, _ = self.attn(h, h, h, key_padding_mask=pad, need_weights=False)
			h = self.attn_norm(h + a)
		return self.dense(h)

	def forward(
		self,
		src_features: torch.Tensor,
		src_lengths: torch.Tensor,
		sent_idx: torch.Tensor | None = None,
		pos_idx: torch.Tensor | None = None,
	) -> torch.Tensor:
		n, l, _ = src_features.shape
		e = self.emb(src_features)
		m = torch.arange(l, device=e.device).unsqueeze(0) < src_lengths.unsqueeze(1)
		if not self.sentence:
			return self._run(e, ~m)
		if sent_idx is None or pos_idx is None:
			raise ValueError('convtagger requires sent_idx and pos_idx')
		slot = src_lengths + 1
		cum = torch.cumsum(slot, 0) - slot
		start = cum - cum[pos_idx == 0][sent_idx]
		s = int(sent_idx.max()) + 1
		total = torch.zeros(s, dtype=torch.long, device=e.device).index_add_(0, sent_idx, slot)
		seq = e.new_zeros(s, int(total.max()), e.size(-1))
		pos = start.unsqueeze(1) + torch.arange(l, device=e.device).unsqueeze(0)
		rows = sent_idx.unsqueeze(1).expand(n, l)
		seq[rows[m], pos[m]] = e[m]
		seq[sent_idx, start + src_lengths] = self.sep
		pad = torch.arange(seq.size(1), device=e.device).unsqueeze(0) >= total.unsqueeze(1)
		y = self._run(seq, pad)
		out = y.new_zeros(n, l, y.size(-1))
		out[m] = y[rows[m], pos[m]]
		return out


class SentenceCharBiLSTM(nn.Module):
	def __init__(self, input_size: int, dim: int = 128, layers: int = 2, dropout: float = 0.1) -> None:
		super().__init__()
		self.input_size = input_size
		self.emb = nn.Linear(input_size, dim)
		self.sep = nn.Parameter(torch.zeros(dim))
		self.lstm = nn.LSTM(
			dim,
			dim // 2,
			num_layers=layers,
			bidirectional=True,
			batch_first=True,
			dropout=dropout if layers > 1 else 0.0,
		)
		self.drop = nn.Dropout(dropout)

	def forward(
		self,
		x: torch.Tensor,
		lengths: torch.Tensor,
		sent_idx: torch.Tensor,
		pos_idx: torch.Tensor,
	) -> torch.Tensor:
		n, l, _ = x.shape
		e = self.drop(self.emb(x))
		slot = lengths + 1
		cum = torch.cumsum(slot, 0) - slot
		start = cum - cum[pos_idx == 0][sent_idx]
		s = int(sent_idx.max()) + 1
		total = torch.zeros(s, dtype=torch.long, device=x.device).index_add_(0, sent_idx, slot)
		seq = e.new_zeros(s, int(total.max()), e.size(-1))
		m = torch.arange(l, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
		pos = start.unsqueeze(1) + torch.arange(l, device=x.device).unsqueeze(0)
		rows = sent_idx.unsqueeze(1).expand(n, l)
		seq[rows[m], pos[m]] = e[m]
		seq[sent_idx, start + lengths] = self.sep
		packed = nn.utils.rnn.pack_padded_sequence(seq, total.cpu(), batch_first=True, enforce_sorted=False)
		y, _ = self.lstm(packed)
		y, _ = nn.utils.rnn.pad_packed_sequence(y, batch_first=True, total_length=seq.size(1))
		out = e.new_zeros(n, l, e.size(-1))
		out[m] = y[rows[m], pos[m]]
		return self.drop(out)
