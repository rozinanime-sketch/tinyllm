#!/usr/bin/env python3
"""Пары для переводчика вопросов RU/ZH -> EN (data/translate-v3/{train,eval}.jsonl, формат tl-train sft).

Переводчик стоит перед поиском и моделью: они работают по-английски, на языке корпуса, а
русский своей модели почти не нужен. Данные:
  - вопросы генератора (tl-rag dump-translate): тот же вопрос по-русски и по-английски,
    имена уже заменены на английские, как при ответе; деление по сущности, как у make-qa;
  - Tatoeba (tatoeba.org, CC BY 2.0 FR): обычные русские фразы и их английский перевод —
    «почему», «что случилось», «расскажи» и прочие слова, которых в шаблонах нет;
  - по-китайски: те же вопросы генератора по китайским шаблонам (ZH), китайская Tatoeba и
    реплики сюжета (китайская и английская выгрузки игры совпадают построчно).
    Китайские названия заменяются до переводчика (tl-data aliases-cn), поэтому в шаблонах —
    только метки английских имён.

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
OUT = 'data/translate-v3'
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
# как tl_rag::names::is_cjk: иероглифы и китайская пунктуация
CJK = re.compile('[\u3000-\u303F\u3400-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF]')


def latin(w: str) -> bool:
    return any(c.isascii() and c.isalnum() for c in w) and not CYR.search(w) and not CJK.search(w)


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
        # только целым словом: имя оператора «W» не должно попасть в «What»
        pat = re.compile(r'(?<![A-Za-z0-9])' + re.escape(spans[k]) + r'(?![A-Za-z0-9])')
        if not pat.search(en):
            return None
        # метка — между служебными символами, чтобы следующий кусок её не задел
        en = pat.sub(lambda _: f'\x00{k + 1}\x01', en)
    return q, en.replace('\x00', '#').replace('\x01', '')


def example(q: str, en: str, kind: str, lang: str = 'ru') -> dict:
    # «ru:» / «zh:» — язык вопроса
    return {'kind': kind, 'lang': lang, 'gold': 0, 'prompt': f'<|user|>\n{lang}: {q}\n<|assistant|>\n', 'answer': en}


# Китайские вопросы по лору — по английским шаблонам генератора (с метками): вид -> (шаблон
# английского вопроса, китайские варианты). Английские имена — за метками и отделены пробелами,
# как после Names::normalize («Yato 是什么种族？»).
ZH = {
    'who_is': [(r'(?:Who is|Tell me about|Who is the operator) (#\d+)[.?]', ['{0} 是谁？', '介绍一下 {0}。', '{0} 是什么人？', '说说 {0} 吧。'])],
    'field:race': [(r'.*?(#\d+).*', ['{0} 是什么种族？', '{0} 的种族是什么？', '{0} 属于哪个种族？'])],
    'field:place_of_birth': [(r'.*?(#\d+).*', ['{0} 来自哪里？', '{0} 的出生地是哪里？', '{0} 是哪里人？'])],
    'field:date_of_birth': [(r'.*?(#\d+).*', ['{0} 的生日是哪天？', '{0} 是什么时候出生的？'])],
    'field:height': [(r'.*?(#\d+).*', ['{0} 有多高？', '{0} 的身高是多少？'])],
    'field:gender': [(r'.*?(#\d+).*', ['{0} 是男是女？', '{0} 的性别是什么？'])],
    'field:combat_experience': [(r'.*?(#\d+).*', ['{0} 有多少战斗经验？', '{0} 战斗了多久？'])],
    'field:faction': [(r'.*?(#\d+).*', ['{0} 属于哪个阵营？', '{0} 是哪个势力的？', '{0} 属于哪个组织？'])],
    'field:class': [(r'.*?(#\d+).*', ['{0} 是什么职业？', '{0} 属于哪个职业？'])],
    'skill': [(r"What does (#\d+)'s skill (#\d+) do\?", ['{0} 的技能 {1} 有什么效果？', '{0} 的技能“{1}”是做什么的？', '介绍一下 {0} 的技能 {1}。'])],
    'module': [(r"What is (#\d+)'s module (#\d+) about\?", ['{0} 的模组 {1} 讲的是什么？', '介绍一下 {0} 的模组“{1}”。'])],
    'summary': [(r'(?:Summarize|What happens in|What is) (#\d+)(?: about)?[.?]', ['{0} 讲了什么？', '概括一下 {0}。', '{0} 发生了什么？'])],
    'enemy': [(r'What is the enemy (#\d+)\?', ['敌人 {0} 是什么？', '介绍一下敌人 {0}。', '{0} 是什么敌人？'])],
    'who_said': [(r'Who says "(#\d+)"\?', ['“{0}”是谁说的？', '谁说了“{0}”？', '这句话是谁说的：“{0}”？'])],
}


def renumber(q: str, en: str):
    """Метки — по порядку появления в вопросе (#1, #2…), как их ставит protect; в английском —
    те же замены. Китайский шаблон мог поставить их в другом порядке («#2 的技能 #1»)."""
    order = []
    for k in re.findall(r'#(\d+)', q):
        if k not in order:
            order.append(k)
    new = {k: str(i + 1) for i, k in enumerate(order)}
    sub = lambda t: re.sub(r'#(\d+)', lambda x: '#' + new.get(x.group(1), x.group(1)), t)
    return sub(q), sub(en)


def zh_question(kind: str, en: str):
    for pattern, variants in ZH.get(kind, []):
        m = re.fullmatch(pattern, en)
        if m:
            return rng.choice(variants).format(*m.groups())
    return None


train, held = [], []
for line in open(LORE):
    ru, en, kind, entity = line.rstrip('\n').split('\t')
    # «Кто в сцене S говорит …» по-английски записан без сцены: переводчик научился бы её терять
    if kind == 'who_said' and 'сцен' in ru:
        continue
    m = mark(ru, en)
    if m is None:
        continue
    exs = [example(*m, 'lore:' + kind)]
    # тот же вопрос по-китайски — по английскому шаблону
    zq = zh_question(kind, m[1])
    if zq is not None:
        exs.append(example(*renumber(zq, m[1]), 'lore-zh:' + kind, 'zh'))
    if fnv(entity) % 20 == 0:  # qa::is_eval — те же сущности, что отложены у make-qa
        held += exs
    else:
        train += exs * LORE_REPEAT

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

# Tatoeba по-китайски (те же условия): все пары — их немного
zh = {}
for line in open(TAT + 'cmn_sentences.tsv'):
    i, _, t = line.rstrip('\n').split('\t', 2)
    zh[i] = t
zpairs = {}
for line in open(TAT + 'cmn-eng_links.tsv'):
    a, b = line.split()
    if a in zh and b in en and len(zh[a]) <= MAX_CHARS and len(en[b]) <= MAX_CHARS:
        zpairs.setdefault(zh[a], en[b])
zitems = sorted(zpairs.items())
rng.shuffle(zitems)
for k, (z, e) in enumerate(zitems):
    m = mark(z, e)
    if m is None:
        continue
    q = z.endswith(('？', '?'))
    ex = example(*m, 'tatoeba-zh:question' if q else 'tatoeba-zh:other', 'zh')
    (held if k % 100 == 0 else train).append(ex)

# реплики сюжета: китайская и английская выгрузки совпадают построчно (в сценах с одинаковым
# числом реплик) — точные пары из самого лора
STORY = 'data/raw/arknights-gamedata-2026/{}/gamedata/story'
STORY_PAIRS = 150000
NAME = re.compile(r'^\[name="([^"]*)"\]\s*(.*)$', re.I)


def scene_lines(path):
    out = []
    for line in open(path, encoding='utf-8', errors='replace'):
        line = line.strip()
        m = NAME.match(line)
        if m:
            out.append(m.group(2).strip())
        elif line and not line.startswith('['):
            out.append(line)
    return out


spairs = {}
for root, _, files in sorted(os.walk(STORY.format('cn'))):
    for f in sorted(files):
        cp = os.path.join(root, f)
        ep = cp.replace(STORY.format('cn'), STORY.format('en'), 1)
        if not f.endswith('.txt') or not os.path.exists(ep):
            continue
        c, e = scene_lines(cp), scene_lines(ep)
        if len(c) != len(e):
            continue
        for z, x in zip(c, e):
            if 2 <= len(z) <= MAX_CHARS and 4 <= len(x) <= MAX_CHARS and CJK.search(z):
                spairs.setdefault(z, x)
sitems = sorted(spairs.items())
rng.shuffle(sitems)
for k, (z, e) in enumerate(sitems[:STORY_PAIRS]):
    m = mark(z, e)
    if m is None:
        continue
    ex = example(*m, 'story-zh:line', 'zh')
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
