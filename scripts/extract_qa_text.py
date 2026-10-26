"""Вопросы и ответы из SFT-пар одним текстом — добавка к корпусу для обучения токенизатора.

Источники в промптах не нужны: они и так есть в корпусе.
Запуск: python3 scripts/extract_qa_text.py data/sft/train.jsonl data/tokenizer_extra_qa.txt
"""

import json
import sys


def main(src: str, dst: str) -> None:
    n = 0
    with open(src, encoding="utf-8") as f, open(dst, "w", encoding="utf-8") as out:
        for line in f:
            r = json.loads(line)
            question = r["prompt"].rsplit("<|user|>\n", 1)[1].replace("\n<|assistant|>\n", "")
            out.write(question + "\n" + r["answer"] + "<|endoftext|>")
            n += 1
    print(f"pairs: {n} -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
