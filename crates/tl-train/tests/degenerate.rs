//! Короткие окна и короткие данные: сэмплер не должен уходить в вычитание с переходом через ноль.

use tl_tensor::Rng;
use tl_train::data::{Batches, CopyTask, TokenData};

fn data(n: usize) -> TokenData {
    TokenData { vocab_size: 100, tokens: (0..n).map(|i| (i % 97) as u16).collect() }
}

#[test]
fn copy_task_survives_short_windows() {
    let d = data(500);
    for seq_len in [1usize, 7, 8, 13, 14, 15, 64, 256] {
        let task = CopyTask { data: &d, seq_len };
        let mut rng = Rng::new(1);
        let batch = task.sample(4, &mut rng);
        assert_eq!(batch.ids.len(), 4 * seq_len, "seq_len {seq_len}");
        assert_eq!(batch.targets.len(), 4 * seq_len, "seq_len {seq_len}");
    }
}

#[test]
fn copy_task_survives_short_data() {
    // Данных меньше длины окна: span ужимается, а не уходит в минус
    let d = data(9);
    for seq_len in [8usize, 64] {
        let task = CopyTask { data: &d, seq_len };
        let mut rng = Rng::new(7);
        let batch = task.sample(2, &mut rng);
        assert_eq!(batch.ids.len(), 2 * seq_len);
    }
}
