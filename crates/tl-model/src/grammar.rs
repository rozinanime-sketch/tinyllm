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

/// Состояния разбора JSON-числа согласно RFC 8259:
/// `number = [ minus ] int [ frac ] [ exp ]`
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumState {
    /// Прочитан начальный минус '-'
    Minus,
    /// Прочитан ноль '0' или '-0'. Следующий символ не может быть цифрой (01, 00 недопустимы).
    IntZero,
    /// Прочитана ведущая ненулевая цифра '1'..='9' и возможно последующие цифры.
    IntDigits,
    /// Прочитана точка '.' после целой части. Обязательна хотя бы одна цифра дроби.
    Dot,
    /// Прочитана хотя бы одна цифра после точки.
    FracDigits,
    /// Прочитан символ экспоненты 'e' или 'E'.
    Exp,
    /// Прочитан знак экспоненты '+' или '-'.
    ExpSign,
    /// Прочитана хотя бы одна цифра экспоненты.
    ExpDigits,
}

impl NumState {
    /// Проверяет, является ли текущее состояние числа завершённым и валидным.
    #[inline]
    pub fn is_complete(&self) -> bool {
        matches!(
            self,
            NumState::IntZero | NumState::IntDigits | NumState::FracDigits | NumState::ExpDigits
        )
    }
}

/// Состояния проверки корректности многобайтовых последовательностей UTF-8 (RFC 3629).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Utf8Cont {
    /// Ожидается 1 байт продолжения в диапазоне [min, max]
    Tail1 { min: u8, max: u8 },
    /// Ожидается 1 байт в [min, max], затем 1 байт в [0x80, 0xBF]
    Tail2 { min: u8, max: u8 },
    /// Ожидается 1 байт в [min, max], затем 2 байта в [0x80, 0xBF]
    Tail3 { min: u8, max: u8 },
}

impl Utf8Cont {
    #[inline]
    pub fn step(self, b: u8) -> Option<Option<Utf8Cont>> {
        match self {
            Utf8Cont::Tail1 { min, max } => {
                if (min..=max).contains(&b) {
                    Some(None)
                } else {
                    None
                }
            }
            Utf8Cont::Tail2 { min, max } => {
                if (min..=max).contains(&b) {
                    Some(Some(Utf8Cont::Tail1 { min: 0x80, max: 0xBF }))
                } else {
                    None
                }
            }
            Utf8Cont::Tail3 { min, max } => {
                if (min..=max).contains(&b) {
                    Some(Some(Utf8Cont::Tail2 { min: 0x80, max: 0xBF }))
                } else {
                    None
                }
            }
        }
    }
}

#[inline]
fn classify_utf8_lead(b: u8) -> Option<Option<Utf8Cont>> {
    match b {
        0x00..=0x1F => None,
        0x20..=0x7F => Some(None),
        0xC2..=0xDF => Some(Some(Utf8Cont::Tail1 { min: 0x80, max: 0xBF })),
        0xE0 => Some(Some(Utf8Cont::Tail2 { min: 0xA0, max: 0xBF })),
        0xE1..=0xEC | 0xEE..=0xEF => Some(Some(Utf8Cont::Tail2 { min: 0x80, max: 0xBF })),
        0xED => Some(Some(Utf8Cont::Tail2 { min: 0x80, max: 0x9F })),
        0xF0 => Some(Some(Utf8Cont::Tail3 { min: 0x90, max: 0xBF })),
        0xF1..=0xF3 => Some(Some(Utf8Cont::Tail3 { min: 0x80, max: 0xBF })),
        0xF4 => Some(Some(Utf8Cont::Tail3 { min: 0x80, max: 0x8F })),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FsmState {
    Start,
    // Объекты
    ExpectKeyOrEnd,
    ExpectKey,
    InKey,
    InKeyEscape,
    InKeyUnicode(u8),
    InKeyUtf8(Utf8Cont),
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
    InStringUnicode(u8),
    InStringUtf8(Utf8Cont),
    InNumber(NumState),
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
        if !self.stack.is_empty() {
            return false;
        }
        match self.state {
            FsmState::Done => true,
            FsmState::InNumber(num_st) => num_st.is_complete(),
            _ => false,
        }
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
                b'-' => {
                    self.state = FsmState::InNumber(NumState::Minus);
                    true
                }
                b'0' => {
                    self.state = FsmState::InNumber(NumState::IntZero);
                    true
                }
                b'1'..=b'9' => {
                    self.state = FsmState::InNumber(NumState::IntDigits);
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
                _ => match classify_utf8_lead(b) {
                    Some(None) => true,
                    Some(Some(cont)) => {
                        self.state = FsmState::InKeyUtf8(cont);
                        true
                    }
                    None => false,
                },
            },

            FsmState::InKeyUtf8(cont) => match cont.step(b) {
                Some(None) => {
                    self.state = FsmState::InKey;
                    true
                }
                Some(Some(next_cont)) => {
                    self.state = FsmState::InKeyUtf8(next_cont);
                    true
                }
                None => false,
            },

            FsmState::InKeyEscape => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.state = FsmState::InKey;
                    true
                }
                b'u' => {
                    self.state = FsmState::InKeyUnicode(0);
                    true
                }
                _ => false,
            },

            FsmState::InKeyUnicode(count) => {
                if b.is_ascii_hexdigit() {
                    if count == 3 {
                        self.state = FsmState::InKey;
                    } else {
                        self.state = FsmState::InKeyUnicode(count + 1);
                    }
                    true
                } else {
                    false
                }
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
                b'-' => {
                    self.state = FsmState::InNumber(NumState::Minus);
                    true
                }
                b'0' => {
                    self.state = FsmState::InNumber(NumState::IntZero);
                    true
                }
                b'1'..=b'9' => {
                    self.state = FsmState::InNumber(NumState::IntDigits);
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
                b'-' => {
                    self.state = FsmState::InNumber(NumState::Minus);
                    true
                }
                b'0' => {
                    self.state = FsmState::InNumber(NumState::IntZero);
                    true
                }
                b'1'..=b'9' => {
                    self.state = FsmState::InNumber(NumState::IntDigits);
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
                b'-' => {
                    self.state = FsmState::InNumber(NumState::Minus);
                    true
                }
                b'0' => {
                    self.state = FsmState::InNumber(NumState::IntZero);
                    true
                }
                b'1'..=b'9' => {
                    self.state = FsmState::InNumber(NumState::IntDigits);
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
                _ => match classify_utf8_lead(b) {
                    Some(None) => true,
                    Some(Some(cont)) => {
                        self.state = FsmState::InStringUtf8(cont);
                        true
                    }
                    None => false,
                },
            },

            FsmState::InStringUtf8(cont) => match cont.step(b) {
                Some(None) => {
                    self.state = FsmState::InString;
                    true
                }
                Some(Some(next_cont)) => {
                    self.state = FsmState::InStringUtf8(next_cont);
                    true
                }
                None => false,
            },

            FsmState::InStringEscape => match b {
                b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                    self.state = FsmState::InString;
                    true
                }
                b'u' => {
                    self.state = FsmState::InStringUnicode(0);
                    true
                }
                _ => false,
            },

            FsmState::InStringUnicode(count) => {
                if b.is_ascii_hexdigit() {
                    if count == 3 {
                        self.state = FsmState::InString;
                    } else {
                        self.state = FsmState::InStringUnicode(count + 1);
                    }
                    true
                } else {
                    false
                }
            }

            FsmState::InNumber(num_st) => {
                // 1. Попытка продолжить число новыми символами
                let next_st = match num_st {
                    NumState::Minus => match b {
                        b'0' => Some(NumState::IntZero),
                        b'1'..=b'9' => Some(NumState::IntDigits),
                        _ => None,
                    },
                    NumState::IntZero => match b {
                        b'.' => Some(NumState::Dot),
                        b'e' | b'E' => Some(NumState::Exp),
                        _ => None,
                    },
                    NumState::IntDigits => match b {
                        b'0'..=b'9' => Some(NumState::IntDigits),
                        b'.' => Some(NumState::Dot),
                        b'e' | b'E' => Some(NumState::Exp),
                        _ => None,
                    },
                    NumState::Dot => match b {
                        b'0'..=b'9' => Some(NumState::FracDigits),
                        _ => None,
                    },
                    NumState::FracDigits => match b {
                        b'0'..=b'9' => Some(NumState::FracDigits),
                        b'e' | b'E' => Some(NumState::Exp),
                        _ => None,
                    },
                    NumState::Exp => match b {
                        b'+' | b'-' => Some(NumState::ExpSign),
                        b'0'..=b'9' => Some(NumState::ExpDigits),
                        _ => None,
                    },
                    NumState::ExpSign => match b {
                        b'0'..=b'9' => Some(NumState::ExpDigits),
                        _ => None,
                    },
                    NumState::ExpDigits => match b {
                        b'0'..=b'9' => Some(NumState::ExpDigits),
                        _ => None,
                    },
                };

                if let Some(st) = next_st {
                    self.state = FsmState::InNumber(st);
                    return true;
                }

                // 2. Если байт не является частью числа, число может завершиться
                // только если оно находится в корректном полном состоянии
                if !num_st.is_complete() {
                    return false;
                }

                match b {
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
                }
            }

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
