#!/usr/bin/env python3
"""Общий английский текст для предобучения: FineWeb-Edu (HuggingFaceFW/fineweb-edu, ODC-By 1.0,
условия Common Crawl) — веб-страницы, отобранные классификатором по «образовательности».

Нужен только для языка (грамматика, связный текст, чтение абзаца); факты в ответах — только из
источников игры со ссылкой, этот текст в хранилище и в ответы не попадает.

Отбор:
  - оценка int_score >= MIN_SCORE (4 и 5 — самое «учебниковое», около четверти набора);
  - без страниц проектов Викимедиа (википедия и родственные — им не доверяем);
  - английский, не короче MIN_CHARS.
Документы — через <|endoftext|>, как в корпусе игры (tl-data export). Parquet читается pyarrow
из отдельного окружения (data/bench-venv), в проект он не входит:

    data/bench-venv/bin/python scripts/make_fineweb.py data/raw/fineweb-edu/000_00000.parquet \\
        data/fineweb-edu.txt [tokens≈200000000]
"""
import sys
from urllib.parse import urlparse

import pyarrow.parquet as pq

SRC, OUT = sys.argv[1], sys.argv[2]
TARGET_TOKENS = int(sys.argv[3]) if len(sys.argv) > 3 else 200_000_000
MIN_SCORE = 4
MIN_CHARS = 500
# все проекты Викимедиа, не только сама википедия
WIKIMEDIA = ('wikipedia.org', 'wikimedia.org', 'wiktionary.org', 'wikibooks.org', 'wikiquote.org',
             'wikisource.org', 'wikiversity.org', 'wikivoyage.org', 'wikinews.org', 'wikidata.org',
             'wikispecies.org', 'mediawiki.org')


def wikimedia(url: str) -> bool:
    host = (urlparse(url).hostname or '').lower()
    return any(host == d or host.endswith('.' + d) for d in WIKIMEDIA)


f = pq.ParquetFile(SRC)
kept = tokens = seen = no_wiki = low = 0
with open(OUT, 'w', encoding='utf-8') as out:
    for batch in f.iter_batches(batch_size=20000, columns=['text', 'url', 'language', 'int_score', 'token_count']):
        b = batch.to_pydict()
        for text, url, lang, score, ntok in zip(b['text'], b['url'], b['language'], b['int_score'], b['token_count']):
            seen += 1
            if wikimedia(url or ''):
                no_wiki += 1
                continue
            if lang != 'en' or (score or 0) < MIN_SCORE or len(text) < MIN_CHARS:
                low += 1
                continue
            out.write(text.replace('<|endoftext|>', ' '))
            out.write('<|endoftext|>')
            kept += 1
            tokens += ntok or 0
        if tokens >= TARGET_TOKENS:
            break
print(f'pages seen {seen}, kept {kept} (~{tokens / 1e6:.0f}M GPT-2 tokens), '
      f'dropped: wikimedia {no_wiki}, score < {MIN_SCORE} / short / not en {low} -> {OUT}')
