# pytorch lightning data module and training logger utilities
from __future__ import annotations

import csv
import os
import sys
from collections import Counter, namedtuple
from functools import partial

import torch
from pytorch_lightning import LightningDataModule
from pytorch_lightning.callbacks import TQDMProgressBar
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.encoders import sentence_index
from src.text import (
	WordExample,
	char_seq,
	collect_known_lower,
	find_files,
	flatten_words,
	normalize_corpus,
	parse_corpus,
	split_examples,
	split_files,
)

SPECIAL = ['<pad>', '<unk>', '<s>', '</s>']
MASK = '<mask>'
LangWord = namedtuple('LangWord', WordExample._fields + ('lang',))


def build_vocab(items) -> dict[str, int]:
	v = {t: i for i, t in enumerate(SPECIAL)}
	for curr in sorted(set(items)):
		if curr not in v:
			v[curr] = len(v)
	return v


def morph_forms(w) -> list[str]:
	chars = char_seq(w.src)
	out, start = [], 0
	for b in w.bounds:
		out.append(''.join(chars[start:b + 1]))
		start = b + 1
	return out


class WordGlossDataset(Dataset):
	def __init__(self, items: list) -> None:
		self.items = items

	def __len__(self) -> int:
		return len(self.items)

	def __getitem__(self, i: int):
		return self.items[i]


def collate(
	batch: list,
	char_vocab: dict[str, int],
	gloss_vocab: dict[str, int],
	trans_vocab: dict[str, int],
	max_src: int,
	max_tgt: int,
	max_trans: int,
) -> tuple[torch.Tensor, ...]:
	src, src_len, gloss, trans, n_morph, bounds, seg_labels = [], [], [], [], [], [], []
	max_seg = max_tgt - 2
	for w in batch:
		c = [char_vocab.get(ch, char_vocab['<unk>']) for ch in char_seq(w.src)][:max_src]
		src_len.append(max(1, len(c)))
		src.append(c + [char_vocab['<pad>']] * (max_src - len(c)))
		g = (['<s>'] + w.gloss + ['</s>'])[:max_tgt]
		g = [gloss_vocab.get(m, gloss_vocab['<unk>']) for m in g]
		gloss.append(g + [gloss_vocab['<pad>']] * (max_tgt - len(g)))
		t = [trans_vocab.get(tok, trans_vocab['<unk>']) for tok in w.trans][:max_trans]
		trans.append(t + [trans_vocab['<pad>']] * (max_trans - len(t)))
		n_morph.append(w.n)
		b = [0.0] * max_src
		for idx in w.bounds:
			if idx < max_src:
				b[idx] = 1.0
		bounds.append(b)
		lab = [-100 if m == MASK else gloss_vocab.get(m, gloss_vocab['<unk>']) for m in w.gloss][:max_seg]
		seg_labels.append(lab + [-100] * (max_seg - len(lab)))
	return (
		torch.tensor(src, dtype=torch.long),
		torch.tensor(src_len, dtype=torch.long),
		torch.tensor(gloss, dtype=torch.long),
		torch.tensor(trans, dtype=torch.long),
		torch.tensor(n_morph, dtype=torch.float),
		torch.tensor(bounds, dtype=torch.float),
		torch.tensor(seg_labels, dtype=torch.long),
	)


def group_sentences(words: list) -> list[list]:
	out: list[list] = []
	for w in words:
		if out and out[-1][-1].sent_ids is w.sent_ids:
			out[-1].append(w)
		else:
			out.append([w])
	return out


def collate_sent(batch: list[list], multi: bool = False, **kw) -> tuple[torch.Tensor, ...]:
	words = [w for sent in batch for w in sent]
	out = collate(words, **kw) + sentence_index([len(sent) for sent in batch])
	if multi:
		out = out + (torch.tensor([w.lang for w in words], dtype=torch.long),)
	return out


class WordGlossingDataModule(LightningDataModule):
	def __init__(
		self,
		input_paths: list[str],
		batch_size: int = 32,
		train_ratio: float = 0.8,
		dev_ratio: float = 0.1,
		seed: int = 42,
		max_src_len: int = 20,
		max_tgt_len: int = 10,
		max_trans_len: int = 25,
		split_by: str = 'name',
		strip_hyphens: bool = True,
		normalize: bool = False,
		context: bool = True,
		multi: bool = False,
		lang_alpha: float = 0.5,
		vocab: dict | None = None,
	) -> None:
		super().__init__()
		self.input = input_paths
		self.batch_size = batch_size
		self.train_ratio = train_ratio
		self.dev_ratio = dev_ratio
		self.seed = seed
		self.max_src_len = max_src_len
		self.max_tgt_len = max_tgt_len
		self.max_trans_len = max_trans_len
		self.split_by = split_by
		self.strip_hyphens = strip_hyphens
		self.normalize = normalize
		self.context = context
		self.multi = multi
		self.lang_alpha = lang_alpha
		self.vocab = vocab

	def setup(self, stage=None) -> None:
		if hasattr(self, 'train_words'):
			return
		paths = find_files(self.input)
		warn = lambda w: print('warning:', w)
		if self.multi:
			if self.split_by != 'name' or self.normalize or not self.context:
				raise ValueError('multilingual requires split_by=name, normalize=False, context=True')
			self.langs = self.vocab['langs'] if self.vocab else [os.path.basename(os.path.normpath(p)) for p in self.input]
			train_ex, dev_ex, test_ex = [], [], []
			self.train_words, self.dev_words, self.test_words = [], [], []
			for p in self.input:
				lang = self.langs.index(os.path.basename(os.path.normpath(p)))
				ps = find_files([p])
				for exs, ws, pre in (
					(train_ex, self.train_words, 'train'),
					(dev_ex, self.dev_words, 'dev'),
					(test_ex, self.test_words, 'test'),
				):
					ex = parse_corpus([x for x in ps if os.path.basename(x).startswith(pre)], warn=warn)
					exs += ex
					ws += [LangWord(*w, lang) for w in flatten_words(ex, strip_hyphens=self.strip_hyphens)]
		elif self.split_by == 'name':
			pick = lambda pre: [p for p in paths if os.path.basename(p).startswith(pre)]
			tr_p, dv_p, te_p = pick('train'), pick('dev'), pick('test')
			if not (tr_p and dv_p and te_p):
				raise ValueError('split_by=name requires train*, dev*, and test* files')
			train_ex = parse_corpus(tr_p, warn=warn)
			dev_ex = parse_corpus(dv_p, warn=warn)
			test_ex = parse_corpus(te_p, warn=warn)
		elif self.split_by == 'file':
			tr_p, dv_p, te_p = split_files(paths, self.train_ratio, self.dev_ratio, self.seed, warn=warn)
			train_ex = parse_corpus(tr_p, warn=warn)
			dev_ex = parse_corpus(dv_p, warn=warn)
			test_ex = parse_corpus(te_p, warn=warn)
		else:
			examples = parse_corpus(paths, warn=warn)
			train_ex, dev_ex, test_ex = split_examples(examples, self.train_ratio, self.dev_ratio, self.seed)

		if self.normalize:
			kl = collect_known_lower(train_ex + dev_ex + test_ex)
			train_ex = normalize_corpus(train_ex, warn=warn, known_lower=kl)
			dev_ex = normalize_corpus(dev_ex, known_lower=kl)
			test_ex = normalize_corpus(test_ex, known_lower=kl)

		if not self.multi:
			self.train_words = flatten_words(train_ex, strip_hyphens=self.strip_hyphens)
			self.dev_words = flatten_words(dev_ex, strip_hyphens=self.strip_hyphens)
			self.test_words = flatten_words(test_ex, strip_hyphens=self.strip_hyphens)

		if self.vocab:
			self.char_vocab = dict(self.vocab['char_vocab'])
			self.gloss_vocab = dict(self.vocab['gloss_vocab'])
			self.trans_vocab = dict(self.vocab['trans_vocab'])
		else:
			self.char_vocab = build_vocab(ch for w in self.train_words for ch in char_seq(w.src))
			self.gloss_vocab = build_vocab(m for w in self.train_words for m in w.gloss if m != MASK)
			self.trans_vocab = build_vocab(t for w in self.train_words for t in w.trans)

		self.collate_fn = partial(
			collate_sent if self.context else collate,
			char_vocab=self.char_vocab,
			gloss_vocab=self.gloss_vocab,
			trans_vocab=self.trans_vocab,
			max_src=self.max_src_len,
			max_tgt=self.max_tgt_len,
			max_trans=self.max_trans_len,
		)
		if self.multi:
			self.collate_fn = partial(self.collate_fn, multi=True)
			self.lang_mask = torch.zeros(len(self.langs), len(self.gloss_vocab), dtype=torch.bool)
			for w in self.train_words:
				for g in w.gloss:
					if g in self.gloss_vocab:
						self.lang_mask[w.lang, self.gloss_vocab[g]] = True
		print(f'sentences: train {len(train_ex)}, dev {len(dev_ex)}, test {len(test_ex)}')
		print(f'words: train {len(self.train_words)}, dev {len(self.dev_words)}, test {len(self.test_words)}')

	def loader(self, words: list, shuffle: bool = False, train: bool = False) -> DataLoader:
		items = group_sentences(words) if self.context else words
		if train and self.multi and self.lang_alpha != 1.0 and len({s[0].lang for s in items}) > 1:
			counts = Counter(s[0].lang for s in items)
			weights = [counts[s[0].lang] ** (self.lang_alpha - 1.0) for s in items]
			sampler = WeightedRandomSampler(weights, len(items))
			return DataLoader(WordGlossDataset(items), batch_size=self.batch_size, sampler=sampler, collate_fn=self.collate_fn)
		return DataLoader(WordGlossDataset(items), batch_size=self.batch_size, shuffle=shuffle, collate_fn=self.collate_fn)

	def train_dataloader(self) -> DataLoader:
		return self.loader(self.train_words, shuffle=True, train=True)

	def val_dataloader(self) -> DataLoader:
		return self.loader(self.dev_words)

	def test_dataloader(self) -> DataLoader:
		return self.loader(self.test_words)


def resolve_accelerator(device: str | None) -> tuple[str, list[int] | str]:
	if device in ('auto', None):
		return 'auto', 'auto'
	if device == 'cpu':
		return 'cpu', 'auto'
	_, _, idx = device.partition(':')
	return 'gpu', [int(idx)] if idx else 'auto'


def resolve_torch_device(acc: str, devs: list[int] | str) -> torch.device:
	if acc == 'gpu':
		return torch.device(f'cuda:{devs[0]}' if isinstance(devs, list) else 'cuda')
	return torch.device('cpu')


def make_logger(out_path: str) -> CSVLogger:
	name = os.path.splitext(os.path.basename(out_path))[0] + '_metrics'
	return CSVLogger(save_dir=os.path.dirname(out_path) or '.', name=name, version='')


def progress_bar() -> TQDMProgressBar:
	n = int(os.environ.get('PROGRESS', 0)) or (1 if sys.stderr.isatty() else 10 ** 9)
	return TQDMProgressBar(refresh_rate=n)


def report_logger(logger: CSVLogger, monitor: str, mode: str) -> None:
	path = os.path.join(logger.log_dir, 'metrics.csv')
	if not os.path.exists(path):
		return
	with open(path, encoding='utf-8') as f:
		rows = [r for r in csv.DictReader(f) if r.get(monitor)]
	if not rows:
		return
	key = lambda r: float(r[monitor])
	best = max(rows, key=key) if mode == 'max' else min(rows, key=key)
	print(f'epochs: {len(rows)}, best epoch: {int(best["epoch"]) + 1} ({monitor}={float(best[monitor]):.4f})')
