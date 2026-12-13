#!/usr/bin/env python3
"""Догружает в store то, что Rust-загрузчик игры сознательно пропускает.

`tl-data ingest arknights` берёт сюжет по `story_review_table.json` и намеренно
отбрасывает: служебные сцены (туториалы, гайды, боевые реплики), таблицы без
прозы и всё, что не попало в каталог. Здесь — то, что осталось и несёт текст:

  * письма внутриигровой почты   `display_meta_table.json`  (только CN)
  * названия глав                `chapter_table.json`       (только CN)
  * подсказки PRTS на загрузке   `meta_ui_table.json`       (только CN)
  * сцены «Рассказчика» из ИС    `roguelike_table.json`
  * сцены «Рекультивации»        `sandbox_table.json`
  * боевые реплики и туториалы   `story/*.txt`, которых нет в store

Почему отдельным скриптом, а не в Rust: это разовая догрузка, а не часть
канонического загрузчика. Формат — тот же `imported_*.jsonl`, что у вики:
`tl-data ingest-jsonl data/store/imported_game_extra.jsonl`.

Фрагменты сюжета склеиваются по группе (два первых сегмента пути), а не
пишутся по документу на файл: реплика в 15 слов — не документ, а обрывок.

Повторный запуск безопасен: документы с уже существующим ключом
(collection, lang, external_id) пропускаются.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw" / "arknights-gamedata-2026"
STORE = ROOT / "data" / "store" / "documents.jsonl"
OUT = ROOT / "data" / "store" / "imported_game_extra.jsonl"

COLLECTION = "arknights"
SOURCE = "gamedata"
TRUST_GAME = 1
LANGS = {"en": "en", "cn": "zh"}

# Сколько символов должно быть в склеенном фрагменте, чтобы он стал документом.
MIN_FRAGMENT_CHARS = 200

# Говорящий в боевых вставках задан как $avatar_<хвост charId>. Хвост совпадает с
# суффиксом charId, поэтому имя берём из character_table; для NPC без charId
# оставляем реплику без говорящего.
_AVATAR_NAMES = None


def _avatar_names():
    global _AVATAR_NAMES
    if _AVATAR_NAMES is None:
        table = _load(RAW / "en" / "gamedata" / "excel" / "character_table.json") or {}
        names = {}
        for char_id, char in table.items():
            name = (char or {}).get("name") or ""
            if name and char_id.startswith("char_") and char_id.count("_") >= 2:
                names[char_id.split("_", 2)[-1]] = name
        _AVATAR_NAMES = names
    return _AVATAR_NAMES


def _speaker(params):
    """Имя говорящего из параметра dialogHead, если он есть."""
    head = next((value for key, value in params if key == "dialoghead"), "") or ""
    if not head.startswith("$avatar_"):
        return None
    return _avatar_names().get(head[len("$avatar_"):])




# --------------------------------------------------------------------------
# Разбор скриптов игры: точный порт crates/tl-data/src/arknights/script.rs
# --------------------------------------------------------------------------

def _is_tag(inner: str) -> bool:
    """Похоже ли содержимое угловых скобок на разметку, а не на текст."""
    if not inner:
        return False
    first = inner[0]
    if not (first.isascii() and first.isalpha()) and first not in "/@$":
        return False
    return all((c.isascii() and c.isalnum()) or c in "/=#._@$" for c in inner)


def _clean(text: str) -> str:
    """Убирает разметку `<color=…>`, `</>`, `<@kw>` и схлопывает пробелы."""
    text = text.replace("{@nickname}", "Doctor").replace("\\n", " ")
    out = []
    rest = text
    while "<" in rest:
        i = rest.index("<")
        out.append(rest[:i])
        tail = rest[i:]
        j = tail.find(">")
        if j != -1 and j <= 24 and _is_tag(tail[1:j]):
            rest = tail[j + 1:]
        else:
            out.append("<")
            rest = tail[1:]
    out.append(rest)
    return " ".join("".join(out).split())


def _split_command(text: str):
    """Делит `[Команда(...)]хвост` на команду и хвост, учитывая кавычки."""
    quote = None
    for i, c in enumerate(text):
        if quote:
            if c == quote:
                quote = None
        elif c in "\"'":
            quote = c
        elif c == "]":
            return text[:i], text[i + 1:]
    return None


def _inside_parens(text: str) -> str:
    a, b = text.find("("), text.rfind(")")
    return text[a + 1:b] if a != -1 and b != -1 and a < b else ""


def _parse_params(text: str):
    """Разбирает `a=1, b='x', c=y` в список пар."""
    out, i, n = [], 0, len(text)
    while True:
        while i < n and (text[i].isspace() or text[i] == ","):
            i += 1
        j = i
        while j < n and text[j] != "=":
            j += 1
        key = text[i:j]
        if not key.strip():
            return out
        if j >= n:
            out.append((key.strip().lower(), ""))
            return out
        i = j + 1
        while i < n and text[i].isspace():
            i += 1
        if i < n and text[i] in "\"'":
            quote = text[i]
            i += 1
            k = i
            while k < n and text[k] != quote:
                k += 1
            value = text[i:k]
            i = k + 1
        else:
            k = i
            while k < n and text[k] != ",":
                k += 1
            value = text[i:k].strip()
            i = k
        out.append((key.strip().lower(), value))


def _push(out, speaker, text):
    text = _clean(text)
    if not any(c.isalnum() for c in text):
        return
    if speaker is not None:
        speaker = _clean(speaker)
        if speaker:
            out.append(f"{speaker}: {text}")
            return
    out.append(text)


def _join_continuations(text: str) -> str:
    """Склеивает многострочные команды: строка, кончающаяся `\\`, продолжается.

    Без этого хвосты `[Tutorial(...)]` попадают в текст как реплики — в файлах
    обучения и боевых вставок такие команды занимают 3–4 строки.
    """
    out, buf = [], ""
    for line in text.splitlines():
        buf = f"{buf} {line.strip()}" if buf else line.strip()
        if buf.endswith("\\"):
            buf = buf[:-1].rstrip()
            continue
        out.append(buf)
        buf = ""
    if buf:
        out.append(buf)
    return "\n".join(out)


def _script_to_text(src: str) -> str:
    """Оставляет только реплики, повествование и варианты ответа Доктора."""
    out = []
    for raw in _join_continuations(src).splitlines():
        line = raw.strip()
        if not line:
            continue
        if not line.startswith("["):
            _push(out, None, line)
            continue
        split = _split_command(line[1:])
        if split is None:
            continue
        cmd, after = split
        head_end = len(cmd)
        for ch in "(=":
            k = cmd.find(ch)
            if k != -1 and k < head_end:
                head_end = k
        head = cmd[:head_end].strip().lower()
        args = cmd if head == "name" else _inside_parens(cmd)
        params = _parse_params(args)
        get = lambda name: next((v for k, v in params if k == name), None)  # noqa: E731
        if head in ("name", "multiline"):
            _push(out, get("name"), after)
        elif head in ("subtitle", "sticker", "narration"):
            _push(out, None, get("text") or after)
        elif head in ("popupdialog", "tutorial"):
            # боевые и обучающие вставки: текст идёт после `]`, говорящий — в dialogHead
            _push(out, _speaker(params), after)
        elif head == "decision":
            options = get("options")
            if options:
                _push(out, "Doctor", " / ".join(x.strip() for x in options.split(";")))
    return "\n".join(out)


# --------------------------------------------------------------------------
# Документы
# --------------------------------------------------------------------------

def _doc(external_id, title, body, lang, kind, extra=None):
    metadata = {"kind": kind, "trust": TRUST_GAME, "origin": "arknights-gamedata"}
    if extra:
        metadata.update(extra)
    return {
        "collection": COLLECTION,
        "source": SOURCE,
        "external_id": external_id,
        "title": title,
        "url": None,
        "canon": True,
        "lang": lang,
        "metadata": metadata,
        "body": body,
    }


def _existing_keys():
    """Пары (lang, external_id), уже лежащие в store."""
    keys = set()
    if not STORE.exists():
        return keys
    with STORE.open(encoding="utf-8") as fh:
        for line in fh:
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            keys.add((d.get("lang"), d.get("external_id")))
    return keys


def _label(group: str) -> str:
    if group.startswith("activities"):
        return "Event in-battle dialogue"
    if group.startswith("obt/tutorial"):
        return "Tutorial dialogue"
    if group.startswith("obt/guide"):
        return "Guide dialogue"
    if group.startswith("obt/rogue"):
        return "Integrated Strategies in-battle dialogue"
    if group.startswith("obt/sandboxperm"):
        return "Reclamation Algorithm in-battle dialogue"
    if group.startswith("obt/record"):
        return "Record dialogue"
    return "In-battle dialogue"


def story_fragments(existing):
    """Сцены, которых нет в store, склеенные по группам."""
    docs = []
    for dirname, lang in LANGS.items():
        story = RAW / dirname / "gamedata" / "story"
        if not story.is_dir():
            continue
        groups = {}
        for path in story.rglob("*.txt"):
            stem = path.relative_to(story).as_posix()[:-4]
            if stem.startswith("[uc]info"):
                continue  # это сводки сцен, они уже в тексте сюжета
            if (lang, f"story:{stem}") in existing:
                continue
            group = stem.rsplit("/", 1)[0] if "/" in stem else ""
            groups.setdefault(group, []).append((stem, path))
        for group, items in sorted(groups.items()):
            items.sort()
            chunks = []
            for _stem, path in items:
                try:
                    text = _script_to_text(path.read_text(encoding="utf-8", errors="replace"))
                except OSError:
                    continue
                if text.strip():
                    chunks.append(text)
            if not chunks:
                continue
            body = "\n\n".join(chunks)
            if len(body) < MIN_FRAGMENT_CHARS:
                continue
            title = f"{_label(group)} — {group}"
            docs.append(_doc(
                f"story:{group}", title, title + "\n\n" + body, lang,
                "story_fragment", {"group": group, "files": len(items)},
            ))
    return docs


def _load(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def table_docs():
    """Пять таблиц, которые Rust-загрузчик не читает."""
    docs = []
    cn = RAW / "cn" / "gamedata" / "excel"
    en = RAW / "en" / "gamedata" / "excel"

    # 1. Письма внутриигровой почты — только CN.
    data = _load(cn / "display_meta_table.json")
    if data:
        letters = data.get("mailArchiveData", {}).get("mailArchiveInfoDict", {})
        senders = data.get("mailSenderData", {}).get("senderDict", {})
        for lid, letter in sorted(letters.items()):
            title = (letter.get("title") or "").strip()
            content = (letter.get("content") or "").strip()
            if not title or not content:
                continue
            sender = (senders.get(letter.get("senderId") or "", {}) or {}).get("senderName", "")
            head = f"{title} — {sender}" if sender else title
            docs.append(_doc(
                f"mail:{lid}", title, head + "\n\n" + content, "zh",
                "mail", {"letter_id": lid, "sender": sender},
            ))

    # 2. Названия глав — только CN.
    data = _load(cn / "chapter_table.json")
    if data:
        lines = []
        for chapter in data.values():
            name = (chapter.get("chapterName") or "").strip()
            name2 = (chapter.get("chapterName2") or "").strip()
            if name:
                lines.append(f"{name} ({name2})" if name2 else name)
        if lines:
            body = "Chapters\n\n" + "\n".join(lines)
            docs.append(_doc("chapters", "Chapters", body, "zh", "chapter", {"count": len(lines)}))

    # 3. Подсказки PRTS на загрузке — только CN.
    data = _load(cn / "meta_ui_table.json")
    if data:
        tips = []
        for group in data.get("tipsMetaList", []):
            for tip in group.get("tips", []) or []:
                text = (tip.get("tip") or "").strip()
                if text:
                    tips.append(text)
        if tips:
            body = "PRTS loading tips\n\n" + "\n".join(tips)
            docs.append(_doc("meta_tips", "PRTS loading tips", body, "zh", "meta_tip", {"count": len(tips)}))

    # 4. Сцены «Рассказчика» и концовки Integrated Strategies.
    #    en и cn побайтово одинаковы, поэтому берём CN — текст всё равно китайский.
    data = _load(cn / "roguelike_table.json")
    if data:
        scenes = []
        for scene in (data.get("choiceScenes") or {}).values():
            title = (scene.get("title") or "").strip()
            desc = (scene.get("description") or "").strip()
            if desc:
                scenes.append(f"[{title}] {desc}" if title else desc)
        for ending in (data.get("endings") or {}).values():
            name = (ending.get("name") or "").strip()
            desc = (ending.get("description") or "").strip()
            if desc:
                scenes.append(f"[{name}] {desc}" if name else desc)
        if scenes:
            body = "Integrated Strategies — story scenes\n\n" + "\n\n".join(scenes)
            docs.append(_doc("rogue_scenes", "Integrated Strategies — story scenes", body, "zh",
                             "rogue_scene", {"count": len(scenes)}))

    # 5. Сцены «Рекультивации» (Reclamation Algorithm).
    data = _load(cn / "sandbox_table.json")
    if data:
        scenes = []
        for act in (data.get("sandboxActTables") or {}).values():
            for scene in (act.get("eventSceneDatas") or {}).values():
                title = (scene.get("title") or "").strip()
                desc = (scene.get("description") or "").strip()
                if desc:
                    scenes.append(f"[{title}] {desc}" if title else desc)
        if scenes:
            body = "Reclamation Algorithm — story scenes\n\n" + "\n\n".join(scenes)
            docs.append(_doc("sandbox_scenes", "Reclamation Algorithm — story scenes", body, "zh",
                             "sandbox_scene", {"count": len(scenes)}))

    return docs


def main(argv):
    dry = "--dry-run" in argv
    existing = _existing_keys()
    docs = story_fragments(existing) + table_docs()

    if dry:
        print(f"store: {len(existing)} ключей, документов к добавлению: {len(docs)}")
        for d in docs:
            print(f"  {d['lang']}  {d['metadata']['kind']:16} {len(d['body']):8}  {d['title'][:70]}")
        return 0

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8") as fh:
        for d in docs:
            fh.write(json.dumps(d, ensure_ascii=False) + "\n")

    total = sum(len(d["body"]) for d in docs)
    print(f"записано {len(docs)} документов, {total} символов → {OUT.relative_to(ROOT)}")
    print("залить в store: tl-data ingest-jsonl data/store/imported_game_extra.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
