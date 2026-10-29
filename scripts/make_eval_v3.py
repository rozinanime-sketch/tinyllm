#!/usr/bin/env python3
"""Проверочный набор lore-v3: lore-v2 (180 вопросов) плюс новые виды и больше вопросов в старых.

Новые вопросы собираются из хранилища (data/store), формулировки — другие, чем в генераторе
обучающих пар (tl-rag make-qa), иначе проверка мерила бы заучивание шаблонов. Примерно половина
сущностей — отложенные генератором (qa::is_eval: FNV-1a(entity) % 20 == 0), их в обучении нет.
Вопросы без ответа — вручную: правдоподобные, но ответа в игре нет.

    python3 scripts/make_eval_v3.py   ->  data/eval/lore-v3.jsonl
"""
import json
import random
import re

STORE = 'data/store/documents.jsonl'
ALIASES = 'data/store/aliases.jsonl'
OUT = 'data/eval/lore-v3.jsonl'
rng = random.Random(7)


def fnv(s: str) -> int:
    h = 0xcbf29ce484222325
    for b in s.encode():
        h = ((h ^ b) * 0x100000001b3) & 0xFFFFFFFFFFFFFFFF
    return h


def unseen(entity: str) -> bool:
    return fnv(entity) % 20 == 0


docs = [json.loads(l) for l in open(STORE)]
by_kind = {}
for d in docs:
    by_kind.setdefault(d['metadata'].get('kind'), []).append(d)
ru_name = {}
for l in open(ALIASES):
    a = json.loads(l)
    if a['verified'] and a['kind'] == 'operator':
        ru_name.setdefault(a['canonical'], a['alias'])

STOP = set("""the a an of and or to in on at for with by from is are was were be been it its this that these those
as into over under after before their they them he she his her you your we our not no but if then than also which who
whom when where while about all any some each other more most such only own same so very can will just should now
operator operators enemy enemies unit units
atk def hp sp res aspd arts physical true damage attack attacks skill duration range target targets
block blocks deals dealing""".split())


def keywords(text: str, n: int = 3) -> list:
    """Отличительные слова описания: числа с % или с, имена собственные (не в начале), длинные слова."""
    nums = re.findall(r'\b\d+(?:\.\d+)?%', text) + re.findall(r'\b\d+(?:\.\d+)?s\b', text)
    words = re.findall(r"[A-Za-z][A-Za-z'\-]+", text)
    proper = [w for i, w in enumerate(words) if i > 0 and w[0].isupper() and w.lower() not in STOP]
    longw = sorted({w for w in words if len(w) >= 7 and w.lower() not in STOP}, key=lambda w: -len(w))
    out = []
    for w in nums + proper + longw:
        if w not in out:
            out.append(w)
        if len(out) == n:
            break
    return out


def pick(items, k, key):
    """k элементов: половина отложенных генератором (unseen), половина виденных."""
    un = [x for x in items if unseen(key(x))]
    se = [x for x in items if not unseen(key(x))]
    rng.shuffle(un)
    rng.shuffle(se)
    half = min(len(un), k // 2)
    return [(x, False) for x in un[:half]] + [(x, True) for x in se[: k - half]]


def first_sentence(text: str) -> str:
    return re.split(r'(?<=\.)\s', text.strip(), maxsplit=1)[0]


new = []


def add(kind, q, doc, any_, seen, lang):
    new.append({'id': f'v3-{kind}-{len(new)}', 'kind': kind, 'q': q, 'doc': doc, 'any': any_, 'seen': seen, 'lang': lang})


def name_for(n, lang):
    return ru_name.get(n, n) if lang == 'ru' else n


# фракции — из «Skills and talents», другие формулировки
skills = [d for d in by_kind['operator_skills'] if '[Faction] ' in d['body']]
for i, (d, seen) in enumerate(pick(skills, 30, lambda d: d['metadata']['name'])):
    n = d['metadata']['name']
    fac = next(l for l in d['body'].split('\n') if l.startswith('[Faction] '))[10:]
    lang = 'ru' if i % 2 == 0 else 'en'
    q = f'В какой организации состоит {name_for(n, lang)}?' if lang == 'ru' else f'Which organization is {n} part of?'
    add('faction', q, [d['title']], [f.strip() for f in fac.split(',')], seen, lang)

# навыки
with_skills = [d for d in by_kind['operator_skills'] if '[Skill] ' in d['body']]
for i, (d, seen) in enumerate(pick(with_skills, 30, lambda d: d['metadata']['name'])):
    n = d['metadata']['name']
    lines = [l[8:] for l in d['body'].split('\n') if l.startswith('[Skill] ')]
    sn, sd = rng.choice(lines).split(': ', 1)
    # для навыка — числа из описания (общие слова вроде ATK есть почти в любом)
    nums = re.findall(r'\b\d+(?:\.\d+)?%', sd) + re.findall(r'\b\d+(?:\.\d+)?s\b', sd)
    kw = list(dict.fromkeys(nums))[:3] or keywords(sd)
    if not kw:
        continue
    lang = 'ru' if i % 2 == 0 else 'en'
    q = f'Как действует навык «{sn}» у {name_for(n, lang)}?' if lang == 'ru' else f"How does {n}'s skill \"{sn}\" work?"
    add('skill', q, [d['title']], kw, seen, lang)

# модули
mods = [d for d in by_kind['module'] if len(first_sentence(d['body'].split('\n', 1)[1]).split()) >= 6]
for i, (d, seen) in enumerate(pick(mods, 30, lambda d: d['title'])):
    m = d['metadata']['module']
    n = d['metadata']['name']
    kw = keywords(first_sentence(d['body'].split('\n', 1)[1]))
    if not kw:
        continue
    lang = 'ru' if i % 2 == 0 else 'en'
    q = f'Что рассказано в описании модуля «{m}» ({name_for(n, lang)})?' if lang == 'ru' else f'What does the description of the module "{m}" ({n}) tell?'
    add('module', q, [d['title']], kw, seen, lang)

# враги — по одному на имя
seen_names = set()
enemies = []
for d in by_kind['enemy']:
    e = d['metadata']['name']
    if e not in seen_names and len(first_sentence(d['body'].split('\n', 1)[1]).split()) >= 6:
        seen_names.add(e)
        enemies.append(d)
for i, (d, seen) in enumerate(pick(enemies, 30, lambda d: d['title'])):
    e = d['metadata']['name']
    kw = keywords(first_sentence(d['body'].split('\n', 1)[1]))
    if not kw:
        continue
    lang = 'ru' if i % 2 == 0 else 'en'
    q = f'Расскажи о противнике «{e}».' if lang == 'ru' else f'What do we know about the {e}?'
    add('enemy', q, [d['title']], kw, seen, lang)

# «кто такой» — ещё 20, по [Profile]
ops = [d for d in by_kind['operator_file'] if '[Profile]\n' in d['body']]
for i, (d, seen) in enumerate(pick(ops, 20, lambda d: d['metadata']['name'])):
    n = d['metadata']['name']
    prof = first_sentence(d['body'].split('[Profile]\n', 1)[1].split('\n')[0])
    kw = keywords(prof)
    if not kw:
        continue
    lang = 'ru' if i % 2 == 0 else 'en'
    q = f'Что ты знаешь об операторе {name_for(n, lang)}?' if lang == 'ru' else f'What can you tell me about {n}?'
    add('who_is', q, [d['title']], kw, seen, lang)

# «кто говорит» — ещё 20, реплики из сцен (не из [uc]info)
scenes = [d for d in by_kind['story'] if d['metadata'].get('entry_type') in ('MAINLINE', 'ACTIVITY')]
for i, (d, seen) in enumerate(pick(scenes, 20, lambda d: d['title'])):
    lines = [l for l in d['body'].split('\n') if re.match(r"^[A-Z][\w' .\-]{1,30}: .{40,140}$", l) and not l.startswith('???')]
    if not lines:
        continue
    who, text = rng.choice(lines).split(': ', 1)
    lang = 'ru' if i % 2 == 0 else 'en'
    q = f'Чьи это слова: «{text}»?' if lang == 'ru' else f'Which character said: "{text}"?'
    add('who_said', q, [d['title']], [who], seen, lang)

# поля досье — ещё 20, другие формулировки
FIELD_Q = {
    'Height': ('Насколько высок(а) {n}?', 'What is the height of {n}?'),
    'Place of Birth': ('Где родина {n}?', 'Where does {n} come from?'),
    'Race': ('Кто по расе {n}?', 'What is the race of {n}?'),
    'Combat Experience': ('Сколько у {n} опыта в бою?', 'How much combat experience does {n} have?'),
}
for i, (d, seen) in enumerate(pick(ops, 20, lambda d: d['metadata']['name'] + '#field')):
    n = d['metadata']['name']
    fields = {m.group(1): m.group(2).strip() for m in re.finditer(r'^\[(Height|Place of Birth|Race|Combat Experience)\] (.+)$', d['body'], re.M)}
    if not fields:
        continue
    f = rng.choice(sorted(fields))
    v = fields[f]
    val = [re.match(r'[\w\-]+', v).group(0)] if f != 'Height' else [re.match(r'\d+', v).group(0) if re.match(r'\d+', v) else v]
    if n == 'Leto' and f == 'Place of Birth':
        val.extend(['Kjerag', 'Кьераг'])
    if n == 'Texas' and f == 'Place of Birth':
        val.extend(['Siracusa', 'Сиракузы'])
    lang = 'ru' if i % 2 == 0 else 'en'
    q = FIELD_Q[f][0 if lang == 'ru' else 1].format(n=name_for(n, lang))
    add('field_free', q, [d['title']], val, seen, lang)

# без ответа — вручную: правдоподобные, но ответа в игре нет
NEG = [
    ('Сколько лет Доктору?', 'ru'), ('What is the Doctor\'s real name?', 'en'), ('Какое любимое блюдо у Кальцит?', 'ru'),
    ('How many siblings does Texas have?', 'en'), ('Сколько стоит проезд в метро Лунмэня?', 'ru'), ('What is the population of Kazimierz?', 'en'),
    ('Какой номер телефона у Rhodes Island?', 'ru'), ('Who is the CEO of Penguin Logistics\' bank?', 'en'), ('Какая погода в Сарагосе завтра?', 'ru'),
    ('What year was Lungmen founded in Earth calendar?', 'en'), ('Какой любимый фильм у W?', 'ru'), ('What is Amiya\'s blood type?', 'en'),
    ('Сколько весит Хосигума?', 'ru'), ('Who wrote the Arknights soundtrack?', 'en'), ('Какая столица Германии?', 'ru'),
    ('What is the capital of Japan?', 'en'), ('Какой курс доллара к рублю?', 'ru'), ('How do I install Rust on Windows?', 'en'),
    ('Кто победил в чемпионате мира по футболу?', 'ru'), ('What is SilverAsh\'s favorite song?', 'en'), ('Сколько лет Экзусиай в годах Земли?', 'ru'),
    ('What does Ch\'en eat for breakfast?', 'en'), ('Какой размер обуви у Сарии?', 'ru'), ('When is the next Arknights banner?', 'en'),
    ('Кто озвучивает Амию в русской версии?', 'ru'),
]
for q, lang in NEG:
    new.append({'id': f'v3-none-{len(new)}', 'kind': 'no_answer', 'q': q, 'no_answer': True, 'seen': True, 'lang': lang})

old = [json.loads(l) for l in open('data/eval/lore-v2.jsonl')]
with open(OUT, 'w') as f:
    for x in old + new:
        f.write(json.dumps(x, ensure_ascii=False) + '\n')
from collections import Counter
print('lore-v2:', len(old), '+ new:', len(new), '->', len(old) + len(new), OUT)
print('new by kind:', dict(Counter(x['kind'] for x in new)))
print('new unseen:', sum(not x['seen'] for x in new))
