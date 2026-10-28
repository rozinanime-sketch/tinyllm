#!/usr/bin/env python3
"""Пары для переводчика вопросов RU -> EN (data/translate-v1/{train,eval}.jsonl, формат tl-train sft).

Переводчик стоит перед поиском и моделью: они работают по-английски, на языке корпуса, а
русский своей модели почти не нужен. Данные:
  - вопросы генератора (tl-rag dump-translate): тот же вопрос по-русски и по-английски,
    имена уже заменены на английские, как при ответе; деление по сущности, как у make-qa;
  - Tatoeba (tatoeba.org, CC BY 2.0 FR): обычные русские фразы и их английский перевод —
    «почему», «что случилось», «расскажи» и прочие слова, которых в шаблонах нет.

Английские куски (имена, названия, цитаты) — за метками #1, #2… с обеих сторон, как при
переводе (tl_rag::translate::protect): переводчик учится их переносить, а не переписывать.

    python3 scripts/make_translate.py   (нужны data/translate-lore.tsv и data/raw/tatoeba)
"""
import json
import os
import random
import re

LORE = 'data/translate-lore.tsv'
TAT = 'data/raw/tatoeba/'
OUT = 'data/translate-v2'
MAX_CHARS = 160      # длинные предложения Tatoeba раздули бы дополнение батча
TATOEBA_OTHER = 200000  # кроме вопросов — столько обычных предложений (просьбы, «расскажи о…»)
LORE_REPEAT = 1      # с метками шаблонов лора мало, повторы приучили бы подгонять под них
rng = random.Random(1)


def fnv(s: str) -> int:
    h = 0xcbf29ce484222325
    for b in s.encode():
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


CYR = re.compile('[\u0400-\u04FF]')


def latin(w: str) -> bool:
    return any(c.isascii() and c.isalnum() for c in w) and not CYR.search(w)


def protect(q: str):
    """Как tl_rag::translate::protect: (вопрос с метками, куски по порядку)."""
    spans, out, i = [], [], 0

    def put(span):
        if span not in spans:
            spans.append(span)
        out.append(f'#{spans.index(span) + 1}')

    while i < len(q):
        rest = q[i:]
        quoted = False
        for o, c in (('«', '»'), ('"', '"'), ('“', '”')):
            if rest.startswith(o):
                end = rest.find(c, 1)
                if end > 0 and latin(rest[1:end]):
                    out.append(o)
                    put(rest[1:end])
                    out.append(c)
                    i += end + 1
                    quoted = True
                break
        if quoted:
            continue
        words = rest.split(' ')
        n = 0
        while n < len(words) and latin(words[n]):
            n += 1
        if n:
            joined = ' '.join(words[:n])
            span = joined.rstrip('?!.,:;»"“”')
            put(span)
            out.append(joined[len(span):])
            i += len(joined)
            continue
        out.append(rest[0])
        i += 1
    return ''.join(out), spans


def mark(ru: str, en: str):
    """Пара с метками; None — если какого-то куска нет в английском (метку не перенести)."""
    q, spans = protect(ru)
    # длинные куски первыми: «Ch'en the Holungday» раньше «Ch'en»
    order = sorted(range(len(spans)), key=lambda k: -len(spans[k]))
    for k in order:
        if spans[k] not in en:
            return None
        # метка — между служебными символами, чтобы следующий кусок её не задел
        en = en.replace(spans[k], f'\x00{k + 1}\x01')
    return q, en.replace('\x00', '#').replace('\x01', '')


def example(ru: str, en: str, kind: str) -> dict:
    # «ru:» — язык вопроса: потом так же добавится «zh:»
    return {'kind': kind, 'lang': 'ru', 'gold': 0, 'prompt': f'<|user|>\nru: {ru}\n<|assistant|>\n', 'answer': en}


train, held = [], []
for line in open(LORE):
    ru, en, kind, entity = line.rstrip('\n').split('\t')
    # «Кто в сцене S говорит …» по-английски записан без сцены: переводчик научился бы её терять
    if kind == 'who_said' and 'сцен' in ru:
        continue
    m = mark(ru, en)
    if m is None:
        continue
    ex = example(*m, 'lore:' + kind)
    if fnv(entity) % 20 == 0:  # qa::is_eval — те же сущности, что отложены у make-qa
        held.append(ex)
    else:
        train += [ex] * LORE_REPEAT

ru = {}
for line in open(TAT + 'rus_sentences.tsv'):
    i, _, t = line.rstrip('\n').split('\t', 2)
    ru[i] = t
en = {}
for line in open(TAT + 'eng_sentences.tsv'):
    i, _, t = line.rstrip('\n').split('\t', 2)
    en[i] = t
pairs = {}
for line in open(TAT + 'rus-eng_links.tsv'):
    a, b = line.split()
    if a in ru and b in en and len(ru[a]) <= MAX_CHARS and len(en[b]) <= MAX_CHARS:
        pairs.setdefault(ru[a], en[b])  # у русского предложения — первый перевод
items = sorted(pairs.items())
rng.shuffle(items)
questions = [p for p in items if p[0].endswith('?')]
other = [p for p in items if not p[0].endswith('?')][:TATOEBA_OTHER]
for k, (r, e) in enumerate(questions + other):
    m = mark(r, e)
    if m is None:
        continue
    ex = example(*m, 'tatoeba:question' if r.endswith('?') else 'tatoeba:other')
    (held if k % 100 == 0 else train).append(ex)

rng.shuffle(train)
os.makedirs(OUT, exist_ok=True)
for name, rows in [('train', train), ('eval', held)]:
    with open(f'{OUT}/{name}.jsonl', 'w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
from collections import Counter
print('train', len(train), dict(Counter(r['kind'].split(':')[0] for r in train)))
print('eval', len(held), dict(Counter(r['kind'].split(':')[0] for r in held)))
