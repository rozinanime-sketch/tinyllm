//! Prompt Lookup Decoding (Suffix Drafter): ускорение генерации за счёт
//! спекулятивного извлечения повторяющихся n-грамм из промпта и контекста.
//!
//! Написано с нуля на чистом Rust без сторонних зависимостей.
//!
//! Идея: когда языковая модель отвечает по источникам (RAG) или пишет код,
//! значительная часть выводимых слов (имена, термины, цитаты, синтаксис)
//! уже присутствует в контексте (в промпте).
//!
//! Алгоритм:
//! 1. Ведётся быстрый хэш-индекс триграмм (`[usize; 3] -> Vec<usize>`).
//! 2. По текущему суффиксу (последним 3 токенам) находится самое длинное
//!    совпадение в ранее встреченном тексте.
//! 3. Следующие K токенов (черновик / draft) извлекаются без вызова модели.
//! 4. Модель проверяет весь черновик за **один** прямой проход.

use std::collections::HashMap;

/// Суффиксный экстрактор токенов для спекулятивного декодирования.
#[derive(Clone, Debug)]
pub struct PromptLookup {
    min_match: usize,
    max_draft: usize,
    tokens: Vec<usize>,
    table: HashMap<[usize; 3], Vec<usize>>,
}

impl PromptLookup {
    /// Создаёт пустой экстрактор.
    /// `min_match` — минимальная длина совпадения назад (обычно 3 токена).
    /// `max_draft` — максимальное число токенов в одном черновике (обычно 3..6).
    pub fn new(min_match: usize, max_draft: usize) -> Self {
        PromptLookup {
            min_match: min_match.max(2),
            max_draft: max_draft.max(1),
            tokens: Vec::new(),
            table: HashMap::new(),
        }
    }

    /// Инициализирует экстрактор исходным промптом.
    pub fn from_prompt(prompt: &[usize], min_match: usize, max_draft: usize) -> Self {
        let mut lookup = Self::new(min_match, max_draft);
        lookup.append_slice(prompt);
        lookup
    }

    /// Добавляет один токен в историю и обновляет индекс триграмм.
    pub fn append(&mut self, token: usize) {
        self.tokens.push(token);
        let n = self.tokens.len();
        if n >= 3 {
            let key = [self.tokens[n - 3], self.tokens[n - 2], self.tokens[n - 1]];
            let pos = n - 1;
            self.table.entry(key).or_default().push(pos);
        }
    }

    /// Добавляет срез токенов.
    pub fn append_slice(&mut self, tokens: &[usize]) {
        for &t in tokens {
            self.append(t);
        }
    }

    /// Возвращает текущее число накопленных токенов.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Все токены контекста.
    pub fn tokens(&self) -> &[usize] {
        &self.tokens
    }

    /// Предлагает следующий черновик токенов по текущему окончанию.
    /// Если совпадений в контексте нет или совпадение короче `min_match`, возвращает None.
    pub fn propose(&self) -> Option<Vec<usize>> {
        let n = self.tokens.len();
        if n < self.min_match || n < 3 {
            return None;
        }

        let cur_key = [self.tokens[n - 3], self.tokens[n - 2], self.tokens[n - 1]];
        let positions = self.table.get(&cur_key)?;

        let cur_end = n - 1;
        let mut best_pos = None;
        let mut best_len = 0;

        for &pos in positions {
            // Игнорируем совпадение с самим текущим концом строки
            if pos >= cur_end {
                continue;
            }

            // Считаем длину совпадения назад от позиции `pos` и `cur_end`
            let mut match_len = 0;
            while match_len <= pos
                && match_len <= cur_end
                && self.tokens[pos - match_len] == self.tokens[cur_end - match_len]
            {
                match_len += 1;
            }

            if match_len >= self.min_match && match_len > best_len {
                best_len = match_len;
                best_pos = Some(pos);
            }
        }

        let pos = best_pos?;
        // Черновик — следующие токены сразу после найденной позиции
        let draft_start = pos + 1;
        let draft_end = (draft_start + self.max_draft).min(cur_end);

        if draft_start >= draft_end {
            return None;
        }

        Some(self.tokens[draft_start..draft_end].to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finds_matching_continuation() {
        // Промпт: "The race of Amiya is Cautus/Chimera [1]."
        let prompt = vec![10, 20, 30, 40, 50, 60, 70, 80, 90];
        let mut lookup = PromptLookup::from_prompt(&prompt, 3, 4);

        // Модель сгенерировала: "The race of Amiya is"
        lookup.append_slice(&[10, 20, 30, 40, 50]);

        // Хвост [30, 40, 50] совпадает с промптом (pos 4), продолжение: [60, 70, 80, 90]
        let draft = lookup.propose();
        assert_eq!(draft, Some(vec![60, 70, 80, 90]));
    }

    #[test]
    fn rejects_short_match() {
        let prompt = vec![1, 2, 3, 4, 5, 6, 7];
        let mut lookup = PromptLookup::from_prompt(&prompt, 4, 3); // min_match = 4

        // Совпали только 3 токена
        lookup.append_slice(&[99, 2, 3, 4]);
        assert_eq!(lookup.propose(), None);
    }

    #[test]
    fn ignores_self_suffix() {
        let prompt = vec![1, 2, 3];
        let lookup = PromptLookup::from_prompt(&prompt, 3, 2);
        // Не должен предлагать совпадение с самим собой
        assert_eq!(lookup.propose(), None);
    }
}
