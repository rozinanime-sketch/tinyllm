# tinyllm

Языковая модель с нуля на Rust и RAG по лору Arknights.

| Крейт | Что делает | Статус |
|---|---|---|
| `tl-tensor` | тензоры, автоград, блочное INT8 квантование (Q8_0) и AVX2 SIMD векторизация | ✅ |
| `tl-nn` | Linear, LayerNorm, RMSNorm, SwiGLU, RoPE, Embedding, AdamW | ✅ |
| `tl-data` | сбор текстов в своё хранилище на файлах (документы, досье, псевдонимы) | ✅ (данные игры Arknights) |
| `tl-tokenizer` | byte-level BPE-токенизатор (словарь 4k и 8k со спецтокенами и русским языком) | ✅ |
| `tl-model` | мини-Llama (RMSNorm, RoPE, SwiGLU), CopyHead, спекулятивный Prompt Lookup Decoding, Q8_0 | ✅ |
| `tl-train` | претрейнинг, SFT с цитированием, квантование (`tl-train quantize`), спекулятивная генерация | ✅ |
| `tl-web`, `tl-web-ui` | веб-интерфейс (Axum + Leptos WASM): общий чат со стримингом, логи, авто-подбор токенизатора | ✅ |
| `tl-rag` | BM25 + стеммер Porter2 + GBDT-реранкер + Lore Knowledge Graph (многошаговый RAG) | ✅ |

## Хранилище

Своё, без базы данных: каталог `data/store` (другой — через `TL_STORE`) с файлами
`documents.jsonl` (документы) и `aliases.jsonl` (русские названия). Корпус — десятки мегабайт,
поэтому `tl-rag` и `tl-web` читают его целиком и строят индекс поиска в памяти при запуске
(меньше секунды).

## Шкала доверия к источникам

У каждого документа есть уровень доверия (`metadata.trust`, см. `tl_data::trust`); новый источник
получает уровень до того, как попадёт в хранилище. Чем меньше число, тем больше доверия:

| уровень | что | сейчас в данных |
|---|---|---|
| 1 | **игра**: выгрузка клиента — сюжет, досье, реплики, модули, навыки, враги, предметы… | всё (8681 документ) |
| 2 | **официальные тексты вне игры**: сайты Yostar и Hypergryph, книга «Terra: A Journey» | — |
| 3 | **вики** | только русские названия (сверены с игрой, в обучение не идут) |
| 4 | **адаптации и сборники**: комиксы, антологии, аниме — детали могут отличаться от игры | — |
| 5 | **всё остальное**: теории, пересказы, мнения (`canon = false`, в ответах — пометка `(fan)`) | — |

Пиратские копии книг и комиксов не берём. Википедию как источник не используем.

Не про лор, а только про язык — переводчик вопросов RU→EN (`tl_rag::translate`): в хранилище и
в ответы это не попадает. Его обучающие пары: вопросы генератора и русско-английские пары
предложений [Tatoeba](https://tatoeba.org) (CC BY 2.0 FR), `scripts/make_translate.py`.

## Сбор данных Arknights

```sh
# тексты игры (сюжет и нужные таблицы, ~120 МБ) — автоматическая выгрузка из клиента,
# обновляется после патчей (старый Kengxxiao/ArknightsGameData_YoStar стоит с ноября 2025)
git clone --depth 1 --filter=blob:none --sparse \
  https://github.com/ArknightsAssets/ArknightsGamedata data/raw/arknights-gamedata-2026
git -C data/raw/arknights-gamedata-2026 sparse-checkout set --no-cone 'en/gamedata/story/' \
  '/en/gamedata/excel/character_table.json' '/en/gamedata/excel/handbook_info_table.json' \
  '/en/gamedata/excel/story_review_table.json' '/en/gamedata/excel/charword_table.json' \
  '/en/gamedata/excel/uniequip_table.json' '/en/gamedata/excel/enemy_handbook_table.json'

cargo run --release -p tl-data -- ingest arknights data/raw/arknights-gamedata-2026/en/gamedata
cargo run --release -p tl-data -- stats
cargo run --release -p tl-data -- search arknights "Kal'tsit Babel"
cargo run --release -p tl-data -- export arknights data/arknights_corpus.txt   # корпус для обучения
```

Тексты игры принадлежат Hypergryph / Yostar: собранные данные и корпус только для личного использования, не публикуйте их.

## Токенизатор

```sh
cargo run --release -p tl-tokenizer -- train data/arknights_corpus.txt data/models/arknights-4k.bpe 4096
cargo run --release -p tl-tokenizer -- stats data/models/arknights-4k.bpe data/arknights_corpus.txt
cargo run --release -p tl-tokenizer -- encode data/models/arknights-4k.bpe "Kal'tsit: Doctor, Rhodes Island needs you."
```

Спецтокены: `<|endoftext|>`, `<|user|>`, `<|assistant|>`, `<|context|>` — ids сразу после слияний.

## Модель

| Конфиг | D | слоёв | голов | d_ff | контекст | параметров (V=4096 / V=8192) | Размер FP32 | Размер Q8_0 |
|---|---|---|---|---|---|---|---|---|
| `Config::debug` | 128 | 2 | 4 | 352 | 64 | ~0.93M | 3.7 МБ | 1.1 МБ |
| `Config::small` | 256 | 4 | 4 | 704 | 256 | ~4.26M / 5.3M | 21 МБ | 6.0 МБ |
| `Config::base` | 768 | 12 | 12 | 2048 | 512 | ~88.5M / 91.2M | 348 МБ | **97.9 МБ** |
| `Config::large` | 1280 | 24 | 16 | 3456 | 512 | ~486M (V=8192) | 1.9 ГБ | **540 МБ** |
| `Config::xl` (1B) | 2048 | 20 | 16 | 5504 | 1024 | ~1.03B (V=8192) | 4.1 ГБ | **1.15 ГБ** |

```sh
cargo run --release -p tl-model --example bench_step small 8 256   # скорость шага обучения
```

### Квантование INT8 (Q8_0)
Собственная реализация блочного квантования (чистый Rust `std`): 32 значения `f32` сжимаются в масштаб `d: f32` + 32 байта `i8` (36 байт вместо 128 байт, сжатие в **3.56 раза**). Векторизовано через AVX2/FMA.

```sh
# квантование чекпоинта из FP32 в Q8_0 (348 МБ -> 98 МБ)
cargo run --release -p tl-train -- quantize data/models/molab/base-sft-best.tlm data/models/molab/base-sft-best-q8.tlm
```

### Спекулятивное декодирование (Prompt Lookup Decoding)
При цитировании источников генерация ускоряется в **~2 раза** без дополнительной модели-драфтера: совпадения n-грамм ищутся прямо в промпте (источниках), формируя спекулятивный драфт токенов, проверяемый за один прямой проход трансформера:

```sh
cargo run --release -p tl-train -- generate data/models/molab/base-sft-best-q8.tlm data/models/arknights-v3-8k.bpe \
    --prompt "According to [1] Fang is" --speculative
```

## Обучение и генерация

```sh
# один раз: токенизировать корпус (каждый 20-й документ уходит в val)
cargo run --release -p tl-train -- prepare data/arknights_corpus.txt data/models/arknights-4k.bpe data/tokens

# обучение: каждые --eval-every шагов val loss, пример текста и сохранение last.tlm / best.tlm
cargo run --release -p tl-train -- train --data data/tokens --tokenizer data/models/arknights-4k.bpe \
    --config debug --steps 8000 --out data/models/debug

# генерация
cargo run --release -p tl-train -- generate data/models/debug/best.tlm data/models/arknights-4k.bpe \
    --prompt "Kal'tsit:" --temperature 0.8 --top-k 40 --top-p 0.95
```

Продолжить с сохранённых весов: `--init data/models/debug/last.tlm` (состояние AdamW начинается заново).

## Вопросы по лору (RAG) и Граф сущностей (LoreGraph)

В `tl-rag` встроен связный граф знаний лора ([`LoreGraph`](crates/tl-rag/src/graph.rs)):
- Связывает отряды (Reserve Teams A1, A4, A6, Action 4...), фракции (Rhodes Island, Penguin Logistics, Karlan Trade, Rhine Lab, Glasgow...), лидеров, семьи (SilverAsh/Pramanix/Cliffheart, Nearl...) и соперников.
- **Multi-Hop RAG**: автоматически расширяет сложные многошаговые запросы (например, «Кто командир отряда, где служит Кроос?» $\to$ Reserve Op Team A1 $\to$ Fang).

```sh
cargo run --release -p tl-rag -- index                                   # нарезать документы на фрагменты (~67k)
cargo run --release -p tl-rag -- search "Who is the leader of Penguin Logistics?"
cargo run --release -p tl-rag -- ask "Who is the leader of the squad Kroos belongs to?"  # Multi-Hop RAG
cargo run --release -p tl-rag -- ask "Кто командир отряда, где служит Кроос?" --model data/models/molab/base-sft-best-q8.tlm
cargo run --release -p tl-rag -- ask "Кто такая Тереза?" --backend openai  # внешняя LLM
```

Своя модель — вариант по умолчанию: `--model` (`data/models/sft/best.tlm`) и `--tokenizer`
(`data/models/arknights-ru-4k.bpe`), или переменные `TL_MODEL`, `TL_TOKENIZER`. Промпт строится так же,
как в обучающих парах: 3 сжатых источника. К русскому вопросу дописываются английские слова из словаря
(раса → race, рост → height, ...), а русские имена заменяются английскими по словарю из русской вики
(«Какая раса у Амии?» → «Какая раса у Amiya?», падежи учитываются). `--show-prompt` показывает промпт.

Словарь имён (операторы, персонажи, фракции, места, расы) с arknights.wiki.gg/ru, сверенный с нашими данными:

```sh
cargo run --release -p tl-data -- aliases   # ~1 минута, около 20 запросов к вики с паузой
```

LLM — любой OpenAI-совместимый сервер. По умолчанию Ollama:

```sh
sudo pacman -S ollama-cuda && sudo systemctl enable --now ollama
ollama pull qwen2.5:3b
```

Другой сервер или модель: `--llm-url`, `--llm-model` или переменные `TL_LLM_URL`, `TL_LLM_MODEL`, `TL_LLM_API_KEY`.
Русские вопросы сначала переводятся на английский этой же LLM: тексты игры английские, поиск по словам иначе ничего не найдёт.

## Скорость

Сборка идёт под процессор этой машины (`.cargo/config.toml`, AVX2 + FMA). Если бинарник нужен для другого CPU — удалите этот файл.

| | было (1 поток) | стало |
|---|---|---|
| шаг обучения `small` (8 × 256 токенов) | 4,2 с, 485 ток/с | 1,2 с, ~1740 ток/с |
| генерация `small` (промпт 128) | ~24 ток/с | ~570 ток/с (KV-кэш) |

- `TL_THREADS=N` — число потоков (по умолчанию все ядра).
- `TL_PROFILE=1` — время обратного прохода по операциям (`tl_tensor::profile_report()`).
- Бенчмарки: `cargo run --release -p tl-tensor --example bench_ops`, `-p tl-model --example bench_step`, `-p tl-model --example bench_generate`.

### Видеокарта

`crates/tl-gpu` — вычисления на видеокарте через Vulkan без сторонних библиотек: функции
`libvulkan.so` объявлены вручную, шейдеры (`crates/tl-gpu/shaders/*.comp`) свои, их при сборке
компилирует системный `glslc` (пакет shaderc). Для сборки нужны `glslc` и `libvulkan.so`.

С `--gpu true` у `tl-train train`/`sft` параметры модели переносятся в видеопамять, и прямой
проход, обратный и шаг AdamW идут там. Операции записываются в общий пакет команд и
отправляются, когда процессору нужен результат (например, `loss.item()`). Каждая операция
сверяется с CPU-версией (`cargo test -p tl-gpu`), модель целиком — `cargo test -p tl-model --test gpu`.

GTX 1650 (4 ГБ), шаг обучения, `bench_step … gpu`:

| | CPU (12 потоков) | GPU | память GPU |
|---|---|---|---|
| `small`, 4 × 512 | ~2300 ток/с | ~19 300 ток/с | 0,9 ГБ |
| `small`, 8 × 512 | — | ~21 300 ток/с | 2,6 ГБ |
| `medium` (27M), 4 × 512 | — | ~5 400 ток/с | 3,2 ГБ |

На настоящем обучении (`small` с копирующей головой и подмесью) — ~19 000 ток/с против
~1200–1800 на процессоре.

Память: самые большие тензоры — внимание [B, H, T, T]. Масштаб, причинная маска и softmax
слиты в одну операцию `causal_softmax`, а буфер временного входа, который обратному проходу
не нужен (q·kᵀ, выходы проекций до permute), отпускается сразу. Градиенты промежуточных
узлов освобождаются после их обратного шага.

- Умножение матриц: `cargo run --release -p tl-gpu --example bench_gemm` (~1,9 TFLOPS при потолке
  карты ~2,8: `--example peak`), перебор параметров ядра — `--example sweep_gemm`.

## Обучающие пары для своей модели

```sh
cargo run --release -p tl-rag -- make-qa data/sft-v2   # -> train.jsonl, eval.jsonl
```

Около 14,7 тыс. примеров (EN + RU): поля досье (раса, рост, место и дата рождения, пол, боевой опыт, класс),
краткие содержания сцен, «кто говорит эту реплику». В каждом примере 3 сжатых источника, нужный — на случайном
месте среди похожих отвлекающих; ~15% примеров без нужного источника (ответ «в источниках нет ответа»).
Персонажи и сцены из eval не встречаются в train — оценка проверяет чтение источников, а не память.

## SFT: дообучение отвечать по источникам

```sh
# loss только по токенам ответа; при каждой оценке модель отвечает на --eval-qa вопросов из eval
cargo run --release -p tl-train -- sft --init data/models/small/best.tlm --tokenizer data/models/arknights-4k.bpe \
    --data data/sft --steps 2000 --out data/models/sft

# метрики: точный ответ, правильная ссылка на источник, «нет ответа» там, где его нет
cargo run --release -p tl-train -- eval-qa data/models/sft/best.tlm data/models/arknights-4k.bpe data/sft/eval.jsonl --n 200
```

Новую модель с другим контекстом можно создать флагом `--ctx`: `train --config small --ctx 512`.

## Копирование из источников

Маленькая модель после обычного SFT подставляла запомненные имена и значения вместо тех, что в источнике
(«12F» → «Fartooth»). Известная проблема: Longpre и др. 2021 (knowledge conflicts), Chan и др. 2022
(in-context vs in-weights learning). Что сделано:

- **Шаблоны ответов**: имя стоит после пробела, как в вопросе («The race of 12F is…»), иначе BPE режет его
  на другие токены и скопировать его нельзя.
- **Копирующая голова** (`--copy-head true`, `crates/tl-model/src/copy.rs`): pointer sentinel
  (Merity и др. 2016) — модель смешивает предсказание по словарю с копированием любого токена контекста.
  Две операции в `tl-tensor` (`scatter_cols`, `pointer_mix`) держат цену головы около 13% времени шага.
- **Подмесь в предобучение** (Olsson и др. 2022; Allen-Zhu, Li 2024): `--copy-rate` — строки с куском корпуса,
  повторённым дважды (растит induction heads), `--qa-rate` + `--qa-data` — строки с QA-парами из train.jsonl.

```sh
scripts/pretrain_copy.sh   # small-copy (предобучение) -> sft-copy (SFT), логи в data/models/*-train.log
```

Синтетический тест механизма копирования: `cargo run --release -p tl-model --example copy_task`.
`make-qa` умеет `--sources N` (число источников в примере) и `--synthetic N` (выдуманные досье; не используется).

## Токенизатор с русским (основной для small и SFT)

```sh
# корпус + вопросы и ответы из SFT-пар (весь русский текст проекта)
python3 scripts/extract_qa_text.py data/sft/train.jsonl data/tokenizer_extra_qa.txt
cat data/arknights_corpus.txt data/tokenizer_extra_qa.txt > data/tokenizer_corpus_ru.txt
cargo run --release -p tl-tokenizer -- train data/tokenizer_corpus_ru.txt data/models/arknights-ru-4k.bpe 4096
cargo run --release -p tl-train -- prepare data/arknights_corpus.txt data/models/arknights-ru-4k.bpe data/tokens-ru
```

Русские вопросы и ответы стали в ~3,6 раза короче, сжатие английского не изменилось.
`arknights-4k.bpe` (без русского) остался только для старой debug-модели.

Предобучение small:

```sh
cargo run --release -p tl-train -- train --data data/tokens-ru --tokenizer data/models/arknights-ru-4k.bpe \
    --config small --ctx 512 --batch 4 --accum 2 --steps 3000 --lr 6e-4 --warmup 200 --eval-every 250 --out data/models/small
```

## Веб-интерфейс

Сервер `tl-web` (axum) и страница `tl-web-ui` (Leptos, WebAssembly) — всё на Rust.

```sh
rustup target add wasm32-unknown-unknown && cargo install trunk --locked   # один раз
(cd crates/tl-web-ui && trunk build --release)                              # собрать страницу
cargo run --release -p tl-web                                               # http://127.0.0.1:3030
```

- **Чат** общий для всех открытых окон: вопрос из одного окна и ответ (по мере генерации) видны во всех.
  Ссылки `[n]` в ответе ведут к источникам, можно посмотреть промпт модели.
- **Обучение**: запуски из `data/models/*/log.csv`, график train и val loss, живой лог `data/models/<имя>-train.log`.
- **Модели**: чекпоинты `.tlm`, выбор модели для чата, оценка на 100 вопросах из `data/sft/eval.jsonl`.
- **Данные**: статистика базы, поиск по фрагментам, словарь русских имён.

Порт 3030 (8080 занят Airflow). Сервер слушает только localhost. Модель по умолчанию — `data/models/sft/best.tlm`,
если её нет — `data/models/small/best.tlm`. Токенизатор — `arknights-ru-4k.bpe`, поэтому старые debug-модели
(обучены на `arknights-4k.bpe`) в чате отвечают бессмыслицей.
