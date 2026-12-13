#!/usr/bin/env python3
"""Ingest verified PRTS Wiki in-universe documents, reports, and lore compendiums into tinyllm RAG.

Documents included:
1. Газета Колумбии «Большой вестник первопроходцев» (Pioneer's Grand Gazette / 大拓荒周报, 1099 г.)
2. Официальный полицейский отчёт Урсуса по Reunion (Investigation Report on the Reunion Movement)
3. Хронограф древнейшей эры Терры с PRTS (Предшественники, Тейказы, падение Галлии)
4. Экологический бестиарий PRTS: Феранмуты, Владыки Зверей, Левиафаны и расовая биология
5. Военно-политический атлас PRTS: Война Четырёх Наций, исчезновение Галлии и баланс сил
"""

import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path("/home/alex/Проекты/tinyllm")
STORE_DIR = PROJECT_ROOT / "data" / "store"
DOCUMENTS_JSONL = STORE_DIR / "documents.jsonl"
ALIASES_JSONL = STORE_DIR / "aliases.jsonl"


def create_doc(external_id: str, title: str, body: str, category: str, trust: int = 2) -> dict:
    return {
        "collection": "arknights",
        "source": "prts_wiki_in_universe",
        "external_id": external_id,
        "title": title.strip(),
        "url": "https://prts.wiki",
        "canon": True,
        "lang": "ru",
        "metadata": {
            "trust": trust,
            "kind": "lore",
            "category": category,
        },
        "body": body.strip(),
    }


def build_prts_documents() -> list[dict]:
    docs = []

    # 1. Pioneer's Grand Gazette (Columbia 1099)
    gazette_text = """Внутримировая периодика Колумбии: Газета «Большой вестник первопроходцев» (Pioneer's Grand Gazette / 《大拓荒周报》, № 2891 от 8 февраля 1099 года).
- Источник: официальное приложение к настольной игре Nomad City: The Founders (Hypergryph / PRTS Wiki).
- География и фронтир:
  • Территория фронтира № 105 (Район освоения 105): расположен на крайнем юго-западе Колумбии вдоль величественного горного хребта Костамарка (Costamarca Ridge).
  • Хребет Костамарка служит естественной географической границей между Колумбией и восточными пустошами Боливара (где проходит маршрут кочевого сектора Ла-Унидада).
  • Подвижные города региона: в газете зафиксированы два новейших колумбийских мобильных города — Новая Ла-Плата (New La Plata / 新拉普拉塔) и Нью-Ричмонд (New Richmond / 新里士满), курсирующие вдоль равнинных пастбищ за горным хребтом.
- Экономика и организации:
  • Rhodes Island Pharmaceutical: названа одной из самых примечательных молодых фармацевтических и охранных компаний, стремительно расширяющей влияние в пограничных пустошах и открывающей полевые офисы для скрининга на Орипатию.
  • Репортаж о Поле Тильмане: конфликт за права на аренду ориджиниумовых разработок и водные скважины между колумбийскими пионерами-переселенцами и крупными консорциумами.
- Быт и культура фронтира:
  • Биржевые сводки цен на цистозверей и синтетическое зерно.
  • «Анекдоты о рудокопах Ориджиниума»: бытовой фольклор колумбийских шахтеров о технике безопасности и пылевых бурях Катастроф."""
    docs.append(create_doc(
        "lore:prts:pioneer_grand_gazette_1099",
        "Газета Колумбии «Большой вестник первопроходцев» (1099 г.): Новая Ла-Плата, горы Костамарка и фронтир № 105",
        gazette_text,
        "in_universe_periodicals"
    ))

    # 2. Reunion Investigation Report
    reunion_text = """Секретные архивные материалы: «Отчёт о расследовании Движения Воссоединения» (Investigation Report on the Reunion Movement / 《整合运动调查报告》).
- Источник: официальное приложение Жандармерии Урсуса и контрразведки к энциклопедии 《大地巡旅》 (Terra: A Journey / PRTS Wiki).
- Происхождение и идеология:
  • Движение Reunion зародилось в таёжных пустошах северного Урсуса в конце 1080-х годов под руководством Талулы (Talulah) и сельской учительницы Алины (Alina) как мирная взаимопомощь преследуемых Заражённых.
  • После гибели Алины и прихода радикальных лидеров движение перешло к открытому вооружённому мятежу против репрессивного аппарата Урсуса.
- Структура боевых отрядов и полевые командиры:
  • Гвардия Патриота (Shieldguards of Patriot / Бульдрокас'ти): костяк тяжелой пехоты движения. Ветераны урсусской армии с непробиваемыми щитами, соблюдавшие строгий кодекс чести и защищавшие мирных жителей.
  • Снежный Патруль (FrostNova's Snow Patrol / Елена): элитный диверсионный отряд магов льда, специализировавшийся на засадах в метель и спасении каторжников с урановых и ориджиниумовых рудников.
  • «Стадо» Мефисто (Mephisto's Herd / Енох): безжалостные отряды уличных сирот и радикалов, применявшие биомагию регенерации и обращавшие погибших бойцов в живые бомбы.
  • Снайперский корпус Фауста (Faust / Саша): подразделение арбалетчиков-невидимок с тяжелыми болтами Искусств.
  • Отряд скрытных операций Краунслейер (Crownslayer / Людмила): мастера проникновения и дымовых завес, мстившие высшим чиновникам Урсуса за убийство учёных Чернобога.
- Выводы следственной комиссии Урсуса:
  • Движение не имело единого источника финансирования и существовало за счет захвата полевых складов армии Урсуса, пока не подверглось тайной манипуляции со стороны герцога Кощея (Duke Kashchey) через ментальную ассимиляцию сознания Талулы."""
    docs.append(create_doc(
        "lore:prts:reunion_investigation_report",
        "Досье Жандармерии Урсуса: Отчёт о расследовании Движения Reunion (структура отрядов, Патриот, Фростнова, Мефисто, Кощей)",
        reunion_text,
        "police_intelligence_dossier"
    ))

    # 3. Ancient Era & Precursors Chronology
    ancient_text = """Сквозной хронограф PRTS Wiki: Древняя эра Терры и Цивилизация Предшественников (Precursors / First Civilization).
- Эра до Катастроф (Эпоха Предшественников):
  • Высокоразвитый космический вид людей (Доктор, Пристесс / Priestess, Тревор Фристон).
  • Цивилизация обладала технологиями межзвездных перелётов, квантового терраформирования и контроля материи.
  • Столкнувшись с непреодолимой угрозой из глубин вселенной («Наблюдатели» / Observers), цивилизация разработала план консервации: создание минерала Ориджиниум (проект Priestess) как информационно-биологического хранилища всего сущего, установку атмосферного купола изоляции («Фальшивое Небо» / The Pod) и погружение ключевых специалистов в криостазис Саркофагов.
- Эра Первобытной Терры (заселение Тейказами):
  • Первоначальные коренные обитатели Терры — раса Тейказов (Teekaz, древние предки Сарказов). Они жили в гармонии с биосферой Терры до появления гуманоидных видов.
  • Появление Древних (Ancients) и Старейших (Elders): новые народы вытеснили сарказов с плодородных земель, что положило начало тысячелетней войне за выживание Казделя.
- Падение Империи Галлия (Gaulish War):
  • 1031 год: кульминация Войны Четырёх Наций (Виктория, Лейтания и Урсус объединились против Галльской империи императора Корсики I).
  • Галлия была полностью стёрта с политической карты Терры: её мобильные города разделены между победителями, культура запрещена, а язык стал мёртвым аристократическим наречием."""
    docs.append(create_doc(
        "lore:prts:ancient_era_precursors_timeline",
        "Хронограф древней истории Терры (PRTS Wiki): Предшественники (Precursors), Тейказы, Наблюдатели и гибель Галлии 1031 года",
        ancient_text,
        "ancient_history"
    ))

    # 4. Ecological Survey: Feranmut & Beast Lords
    ecology_text = """Бестиарий PRTS Wiki: «Экологический отчёт Терры» — Высшие сущности (Феранмуты, Владыки Зверей, Левиафаны).
- Феранмуты (Feranmut / 巨兽):
  • Древние богоподобные гиганты Терры, существовавшие задолго до падения метеоритов Ориджиниума.
  • Биология и магия: полностью иммунны к заражению Орипатией. Их сила исходит из прямой связи с ландшафтом и концептуальными законами природы (погода, картины, сны, кулинария, пространство).
  • Раскол Бога Суй (Sui, Великий Дракон Яня): был побеждён армией императора Яня и расколот на 12 сущностей («братья и сестры Суй» — Чун'юэ, Лин, Дуск, Шу, Ниан). При гибели или пробуждении осколки стремятся к слиянию обратно в Первородного Бога.
- Владыки Зверей (Beast Lords / 兽主):
  • Разумные бессмертные существа в облике говорящих животных. В отличие от смертных рас, они не подвержены старению и не могут заразиться Орипатией.
  • Примеры: Император (Emperor, пингвин-магнат лейбла Monster Siren Records), Дак (Duck Lord), Великая Волчица (Grandma / волчий лорд, воспитавший Проект Ред).
  • Способны материализоваться и исчезать по собственной воле, воспринимая историю смертных как временный спектакль.
- Морские Левиафаны (Leviathans of the Ocean):
  • Громадные Перворожденные сущности океанских глубин Эгира, направляющие эволюционный рой Сиборнов к поглощению суши."""
    docs.append(create_doc(
        "lore:prts:ecological_survey_feranmut_beastlords",
        "Экологический отчёт PRTS Wiki: Боги Феранмуты (Feranmut / Суй), Владыки Зверей (Beast Lords) и Левиафаны Эгира",
        ecology_text,
        "ecology_and_metaphysics"
    ))

    # 5. Geopolitical Atlas: Four Nations War & Great Empires
    geopolitics_text = """Военно-политический атлас PRTS Wiki: Баланс сил великих держав и наследие Войны Четырёх Наций.
- Война Четырёх Наций (Battle of the Four Nations):
  • Крупнейший мировой конфликт Нового времени, определивший границы современных Виктории, Лейтании и Урсуса.
  • После уничтожения Галлии три державы заключили хрупкий пакт о ненападении, однако соперничество перешло в гибридную фазу (борьба за влияние в Боливаре, Сами и на фронтирах Колумбии).
- Политический профиль сверхдержав:
  • Виктория: парламентская система пэров и Палаты лордов, опирающаяся на мощь паровых броненосцев и парящих военных кораблей. Ослаблена кризисом престолонаследия после казни короля в 1072 году.
  • Лейтания: система курфюрстов под властью Императриц-близнецов. Музыкально-магическая бюрократия, где статус гражданина определяется способностью резонировать с заклинаниями симфоний.
  • Урсус: консервативная дворянско-военная хунта, возглавляемая молодым императором Фёдором, зажатым между реформаторами председателя Витте и старыми армейскими генералами."""
    docs.append(create_doc(
        "lore:prts:geopolitical_balance_four_nations",
        "Военно-политический атлас PRTS Wiki: Война Четырёх Наций, раздел Галлии и баланс сил сверхдержав (Виктория, Урсус, Лейтания)",
        geopolitics_text,
        "geopolitics"
    ))

    return docs


def collect_new_aliases() -> list[dict]:
    """Terminology aliases for PRTS documents."""
    pairs = [
        ("Новая Ла-Плата", "New La Plata", "location"),
        ("Нью-Ричмонд", "New Richmond", "location"),
        ("Костамарка", "Costamarca", "location"),
        ("Хребет Костамарка", "Costamarca Ridge", "location"),
        ("Большой вестник первопроходцев", "Pioneer's Grand Gazette", "media"),
        ("Тейказы", "Teekaz", "race"),
        ("Тейказ", "Teekaz", "race"),
        ("Древняя эра", "Pre-Calamity Era", "period"),
        ("Война Четырёх Наций", "Battle of the Four Nations", "event"),
        ("Братья и сестры Суй", "Sui Siblings", "organization"),
        ("Суй", "Sui", "character"),
    ]
    aliases = []
    for ru, en, kind in pairs:
        aliases.append({
            "collection": "arknights",
            "alias": ru,
            "canonical": en,
            "kind": kind,
            "source": "prts_in_universe",
            "verified": True,
        })
    return aliases


def main():
    print("=== Ingesting Curated PRTS Wiki In-Universe Lore ===")
    docs = build_prts_documents()
    print(f"Extracted {len(docs)} PRTS Wiki in-universe documents:")
    for d in docs:
        print(f"  - [{d['external_id']}] '{d['title']}' ({len(d['body'])} chars)")

    out_file = STORE_DIR / "imported_prts_in_universe.jsonl"
    with open(out_file, "w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Saved to {out_file}")

    # Ingest using tl-data
    cmd = ["cargo", "run", "--release", "-p", "tl-data", "--", "ingest-jsonl", str(out_file)]
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)

    # Append aliases to aliases.jsonl
    new_aliases = collect_new_aliases()
    existing_aliases = set()
    if ALIASES_JSONL.exists():
        with open(ALIASES_JSONL, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    existing_aliases.add((item.get("collection"), item.get("alias"), item.get("canonical")))

    added_aliases = 0
    with open(ALIASES_JSONL, "a", encoding="utf-8") as f:
        for a in new_aliases:
            key = (a["collection"], a["alias"], a["canonical"])
            if key not in existing_aliases:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
                existing_aliases.add(key)
                added_aliases += 1
    print(f"Added {added_aliases} new aliases to {ALIASES_JSONL}")

    # Rebuild index
    cmd_idx = ["cargo", "run", "--release", "-p", "tl-rag", "--bin", "tl-rag", "--", "index"]
    subprocess.run(cmd_idx, cwd=PROJECT_ROOT, check=True)
    print("=== Done ===")


if __name__ == "__main__":
    main()
