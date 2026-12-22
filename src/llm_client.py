# hardened openai-compatible client with non-poisoning flock JSONL cache
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
import json
import os
import re
import time
from typing import Callable

DEFAULT_BASE_URL = 'https://polza.ai/api/v1'


def resolve_api_credentials(base_url: str | None = None, key_env: str | None = None) -> tuple[str, str]:
	url = base_url or os.environ.get('OPENAI_BASE_URL') or DEFAULT_BASE_URL
	candidates = ([key_env] if key_env else []) + ['OPENAI_API_KEY', 'POLZA_API_KEY']
	for env_name in dict.fromkeys(candidates):
		if val := os.environ.get(env_name, '').strip():
			return url, val
	raise RuntimeError(f'missing API key: set {candidates[0]} (or OPENAI_API_KEY / POLZA_API_KEY)')


def has_json_object(text: str) -> bool:
	m = re.search(r'\{.*\}', text or '', re.S)
	if not m:
		return False
	try:
		return isinstance(json.loads(m.group()), dict)
	except json.JSONDecodeError:
		return False


class LLMClient:
	def __init__(
		self,
		model: str,
		*,
		base_url: str | None = None,
		key_env: str | None = None,
		cache_path: str | None = None,
		workers: int = 6,
		max_tokens: int = 1500,
		extra_body: dict | None = None,
		validator: Callable[[str], bool] | None = has_json_object,
		client=None,
	) -> None:
		self.model = model
		self.cache_path = cache_path
		self.workers = workers
		self.max_tokens = max_tokens
		self.extra = {'extra_body': extra_body} if extra_body else {}
		self.validator = validator
		if client is not None:
			self.client = client
		else:
			from openai import OpenAI
			url, key = resolve_api_credentials(base_url, key_env)
			self.client = OpenAI(base_url=url, api_key=key, timeout=120.0)
		self.done: dict[str, str] = {}
		if cache_path and os.path.exists(cache_path):
			with open(cache_path, encoding='utf-8') as f:
				for line in f:
					if not line.strip():
						continue
					try:
						rec = json.loads(line)
					except json.JSONDecodeError:
						continue
					txt = rec.get('text') or ''
					if rec.get('key') and txt and (self.validator is None or self.validator(txt)):
						self.done[rec['key']] = txt

	def _append_cache(self, key: str, text: str) -> None:
		if not self.cache_path:
			return
		os.makedirs(os.path.dirname(self.cache_path) or '.', exist_ok=True)
		payload = json.dumps({'key': key, 'model': self.model, 'text': text}, ensure_ascii=False) + '\n'
		with open(self.cache_path, 'a', encoding='utf-8') as f:
			fcntl.flock(f.fileno(), fcntl.LOCK_EX)
			try:
				f.write(payload)
				f.flush()
			finally:
				fcntl.flock(f.fileno(), fcntl.LOCK_UN)

	def call_one(self, system: str, user: str, max_tokens: int | None = None) -> tuple[str, str]:
		from openai import APIConnectionError, APIStatusError, APITimeoutError
		mt = max_tokens or self.max_tokens
		for attempt in range(5):
			try:
				resp = self.client.chat.completions.create(
					model=self.model,
					temperature=0.0,
					max_tokens=mt,
					messages=[{'role': 'system', 'content': system}, {'role': 'user', 'content': user}],
					**self.extra,
				)
				choice = resp.choices[0]
				return (choice.message.content or ''), (choice.finish_reason or '')
			except (APIConnectionError, APITimeoutError, APIStatusError) as e:
				transient = not isinstance(e, APIStatusError) or e.status_code == 429 or e.status_code >= 500
				if attempt == 4 or not transient:
					raise
				time.sleep(min(30, 2 * (2 ** attempt)))
		return '', 'exhausted'

	def cache_key(self, system: str, user: str, max_tokens: int | None = None) -> str:
		mt = max_tokens or self.max_tokens
		return hashlib.sha1(f'{self.model}\n{mt}\n{system}\n{user}'.encode('utf-8')).hexdigest()

	def run_batch(self, system: str, users: list[str], max_tokens: int | None = None) -> list[str]:
		mt = max_tokens or self.max_tokens
		keys = [self.cache_key(system, u, mt) for u in users]
		todo = [(k, u) for k, u in dict(zip(keys, users, strict=True)).items() if k not in self.done]
		print(f'api {self.model}: {len(users)} prompts, {len(users) - len(todo)} cached, {len(todo)} calls')
		skipped_cache = 0
		if todo:
			with ThreadPoolExecutor(max_workers=self.workers) as pool:
				results = list(pool.map(lambda item: self.call_one(system, item[1], mt), todo))
			for (k, _), (text, finish) in zip(todo, results, strict=True):
				ok = bool(text.strip()) and finish != 'length' and (self.validator is None or self.validator(text))
				if ok:
					self.done[k] = text
					self._append_cache(k, text)
				else:
					skipped_cache += 1
					self.done[k] = text
		if skipped_cache:
			print(f'warning: {skipped_cache} empty/truncated/unparsed replies not written to cache')
		return [self.done.get(k, '') for k in keys]
