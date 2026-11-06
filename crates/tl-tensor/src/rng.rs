//! Маленький детерминированный генератор случайных чисел (SplitMix64).
//! Никаких внешних зависимостей: всё своё.

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Равномерное число в [0, 1).
    pub fn next_f32(&mut self) -> f32 {
        // берём 24 старших бита: ровно столько помещается в мантиссу f32
        ((self.next_u64() >> 40) as f32) / (1u32 << 24) as f32
    }

    /// Равномерное целое в [0, n).
    pub fn gen_range(&mut self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        (self.next_u64() % n as u64) as usize
    }

    /// Стандартное нормальное N(0, 1), преобразование Бокса-Мюллера.
    pub fn normal(&mut self) -> f32 {
        let u1 = self.next_f32().max(1e-12);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}
