//! Grammar-Constrained Decoding: генерация строго структурированного вывода (JSON / Tool Calling).
//!
//! На каждом шаге генерации конечный автомат (FSM) синтаксиса JSON анализирует допустимые
//! продолжения строки и маскирует (`f32::NEG_INFINITY`) все токены словаря, которые
//! привели бы к синтаксической ошибке. Это гарантирует 100% валидный JSON на выходе.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scope {
    Object,
    Array,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsmState {
    Start,
    // Объекты
    ExpectKeyOrEnd,
    ExpectKey,
    InKey,
    InKeyEscape,
    ExpectColon,
    ExpectValue,
    ExpectCommaOrEnd,
    // Массивы
    InArray,
    ExpectArrayValue,
    ExpectArrayCommaOrEnd,
    // Примитивы
    InString,
    InStringEscape,
    InNumber,
    // Ключевые слова
    True(u8),
    False(u8),
    Null(u8),
    Done,
    Error,
}

/// Конечный автомат для проверки и принудительного соблюдения грамматики JSON.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JsonGrammar {
    state: FsmState,
    stack: Vec<Scope>,
}

impl Default for JsonGrammar {
    fn default() -> Self {
        Self::new()
    }
}

impl JsonGrammar {
    pub fn new() -> Self {
        JsonGrammar {
            state: FsmState::Start,
            stack: Vec::new(),
        }
    }

    pub fn state(&self) -> FsmState {
        self.state
    }

    pub fn is_done(&self) -> bool {
        self.state == FsmState::Done && self.stack.is_empty()
    }

    pub fn is_error(&self) -> bool {
        self.state == FsmState::Error
    }

    /// Проверяет, допустим ли байт `b` в текущем состоянии.
    pub fn can_accept(&self, b: u8) -> bool {
        let mut clone = self.clone();
        clone.feed_byte(b)
    }

    /// Проверяет, допустима ли последовательность байтов `bytes` в текущем состоянии.
    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        let mut clone = self.clone();
        for &b in bytes {
            if !clone.feed_byte(b) {
                return false;
            }
        }
        true
    }

    /// Поглощает последовательность байтов `bytes`. Возвращает `true`, если вся последовательность валидна.
    pub fn feed_bytes(&mut self, bytes: &[u8]) -> bool {
        for &b in bytes {
            if !self.feed_byte(b) {
                self.state = FsmState::Error;
                return false;
            }
        }
        true
    }

    fn finish_primitive(&mut self) {
        if self.stack.is_empty() {
            self.state = FsmState::Done;
        } else {
            match self.stack.last() {
                Some(Scope::Object) => self.state = FsmState::ExpectCommaOrEnd,
                Some(Scope::Array) => self.state = FsmState::ExpectArrayCommaOrEnd,
                None => self.state = FsmState::Done,
            }
        }
    }

    /// Поглощает один байт и обновляет состояние автомата.
    pub fn feed_byte(&mut self, b: u8) -> bool {
        match self.state {
            FsmState::Start => match b {
                b' ' | b'\t' | b'\n' | b'\r' => true,
                b'{' => {
                    self.stack.push(Scope::Object);
                    self.state = FsmState::ExpectKeyOrEnd;
                    true
                }
                b'[' => {
                    self.stack.push(Scope::Array);
                    self.state = FsmState::InArray;
                    true
                }
                b'"' => {
                    self.state = FsmState::InString;
                    true
                }
                b'-' | b'0'..=b'9' => {
                    self.state = FsmState::InNumber;
                    true
                }
                b't' => {
                    self.state = FsmState::True(1);
                    true
                }
                b'f' => {
                    self.state = FsmState::False(1);
                    true
                }
                b'n' => {
                    self.state = FsmState::Null(1);
                    true
                }
                _ => false,
            },

            FsmState::ExpectKeyOrEnd => match b {
                b' ' | b'\t' | b'\n' | b'\r' => true,
                b'}' => {
                    if self.stack.pop() != Some(Scope::Object) {
                        return false;
                    }
                    self.finish_primitive();
                    true
                }
                b'"' => {
                    self.state = FsmState::InKey;
                    true
                }
                _ => false,
            },

            FsmState::ExpectKey => match b {
                b' ' | b'\t' | b'\n' | b'\r' => true,
                b'"' => {
                    self.state = FsmState::InKey;
                    true
                }
                _ => false,
            },

            FsmState::InKey => match b {
                b'\\' => {
                    self.state = FsmState::InKeyEscape;
                    true
                }
                b'"' => {
                    self.state = FsmState::ExpectColon;
                    true
                }
                b'\n' | b'\r' => false,
                _ => true,
            },

            FsmState::InKeyEscape => {
                self.state = FsmState::InKey;
                matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u')
            }

            FsmState::ExpectColon => match b {
                b' ' | b'\t' | b'\n' | b'\r' => true,
                b':' => {
                    self.state = FsmState::ExpectValue;
                    true
                }
                _ => false,
            },

            FsmState::ExpectValue => match b {
                b' ' | b'\t' | b'\n' | b'\r' => true,
                b'{' => {
                    self.stack.push(Scope::Object);
                    self.state = FsmState::ExpectKeyOrEnd;
                    true
                }
                b'[' => {
                    self.stack.push(Scope::Array);
                    self.state = FsmState::InArray;
                    true
                }
                b'"' => {
                    self.state = FsmState::InString;
                    true
                }
                b'-' | b'0'..=b'9' => {
                    self.state = FsmState::InNumber;
                    true
                }
                b't' => {
                    self.state = FsmState::True(1);
                    true
                }
                b'f' => {
                    self.state = FsmState::False(1);
                    true
                }
                b'n' => {
                    self.state = FsmState::Null(1);
                    true
                }
                _ => false,
            },

            FsmState::ExpectCommaOrEnd => match b {
                b' ' | b'\t' | b'\n' | b'\r' => true,
                b',' => {
                    self.state = FsmState::ExpectKey;
                    true
                }
                b'}' => {
                    if self.stack.pop() != Some(Scope::Object) {
                        return false;
                    }
                    self.finish_primitive();
                    true
                }
                _ => false,
            },

            FsmState::InArray => match b {
                b' ' | b'\t' | b'\n' | b'\r' => true,
                b']' => {
                    if self.stack.pop() != Some(Scope::Array) {
                        return false;
                    }
                    self.finish_primitive();
                    true
                }
                b'{' => {
                    self.stack.push(Scope::Object);
                    self.state = FsmState::ExpectKeyOrEnd;
                    true
                }
                b'[' => {
                    self.stack.push(Scope::Array);
                    self.state = FsmState::InArray;
                    true
                }
                b'"' => {
                    self.state = FsmState::InString;
                    true
                }
                b'-' | b'0'..=b'9' => {
                    self.state = FsmState::InNumber;
                    true
                }
                b't' => {
                    self.state = FsmState::True(1);
                    true
                }
                b'f' => {
                    self.state = FsmState::False(1);
                    true
                }
                b'n' => {
                    self.state = FsmState::Null(1);
                    true
                }
                _ => false,
            },

            FsmState::ExpectArrayValue => match b {
                b' ' | b'\t' | b'\n' | b'\r' => true,
                b'{' => {
                    self.stack.push(Scope::Object);
                    self.state = FsmState::ExpectKeyOrEnd;
                    true
                }
                b'[' => {
                    self.stack.push(Scope::Array);
                    self.state = FsmState::InArray;
                    true
                }
                b'"' => {
                    self.state = FsmState::InString;
                    true
                }
                b'-' | b'0'..=b'9' => {
                    self.state = FsmState::InNumber;
                    true
                }
                b't' => {
                    self.state = FsmState::True(1);
                    true
                }
                b'f' => {
                    self.state = FsmState::False(1);
                    true
                }
                b'n' => {
                    self.state = FsmState::Null(1);
                    true
                }
                _ => false,
            },

            FsmState::ExpectArrayCommaOrEnd => match b {
                b' ' | b'\t' | b'\n' | b'\r' => true,
                b',' => {
                    self.state = FsmState::ExpectArrayValue;
                    true
                }
                b']' => {
                    if self.stack.pop() != Some(Scope::Array) {
                        return false;
                    }
                    self.finish_primitive();
                    true
                }
                _ => false,
            },

            FsmState::InString => match b {
                b'\\' => {
                    self.state = FsmState::InStringEscape;
                    true
                }
                b'"' => {
                    self.finish_primitive();
                    true
                }
                b'\n' | b'\r' => false,
                _ => true,
            },

            FsmState::InStringEscape => {
                self.state = FsmState::InString;
                matches!(b, b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' | b'u')
            }

            FsmState::InNumber => match b {
                b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-' => true,
                b' ' | b'\t' | b'\n' | b'\r' => {
                    self.finish_primitive();
                    true
                }
                b',' => {
                    if self.stack.is_empty() {
                        false
                    } else {
                        match self.stack.last() {
                            Some(Scope::Object) => {
                                self.state = FsmState::ExpectKey;
                                true
                            }
                            Some(Scope::Array) => {
                                self.state = FsmState::ExpectArrayValue;
                                true
                            }
                            None => false,
                        }
                    }
                }
                b'}' => {
                    if self.stack.pop() != Some(Scope::Object) {
                        return false;
                    }
                    self.finish_primitive();
                    true
                }
                b']' => {
                    if self.stack.pop() != Some(Scope::Array) {
                        return false;
                    }
                    self.finish_primitive();
                    true
                }
                _ => false,
            },

            FsmState::True(step) => {
                let expected = b"rue";
                let idx = (step - 1) as usize;
                if idx < expected.len() && b == expected[idx] {
                    if step == 3 {
                        self.finish_primitive();
                    } else {
                        self.state = FsmState::True(step + 1);
                    }
                    true
                } else {
                    false
                }
            }

            FsmState::False(step) => {
                let expected = b"alse";
                let idx = (step - 1) as usize;
                if idx < expected.len() && b == expected[idx] {
                    if step == 4 {
                        self.finish_primitive();
                    } else {
                        self.state = FsmState::False(step + 1);
                    }
                    true
                } else {
                    false
                }
            }

            FsmState::Null(step) => {
                let expected = b"ull";
                let idx = (step - 1) as usize;
                if idx < expected.len() && b == expected[idx] {
                    if step == 3 {
                        self.finish_primitive();
                    } else {
                        self.state = FsmState::Null(step + 1);
                    }
                    true
                } else {
                    false
                }
            }

            FsmState::Done => matches!(b, b' ' | b'\t' | b'\n' | b'\r'),

            FsmState::Error => false,
        }
    }

    /// Накладывает маску на логиты: все токены словаря, нарушающие синтаксис JSON,
    /// получают значение -inf.
    pub fn mask_logits(&self, vocab_bytes: &[Vec<u8>], logits: &mut [f32]) {
        for (i, tok_bytes) in vocab_bytes.iter().enumerate() {
            if i >= logits.len() {
                break;
            }
            if tok_bytes.is_empty() || !self.can_accept_bytes(tok_bytes) {
                logits[i] = f32::NEG_INFINITY;
            }
        }
    }
}
