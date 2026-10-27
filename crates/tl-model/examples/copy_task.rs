//! Проверка, умеет ли архитектура учиться копировать из контекста (induction heads):
//! последовательность из случайных токенов повторяется дважды, loss — только на повторе.
//! Без копирования точность на повторе ≈ 1/V, с копированием — около 100%.
//!
//!   cargo run --release -p tl-model --example copy_task [steps=1500]

use tl_model::{Config, Model};
use tl_nn::{AdamW, AdamWConfig, Module};
use tl_tensor::{no_grad, Rng, IGNORE};

fn main() {
    let steps: usize = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(1500);
    let (v, half, batch) = (64, 24, 16);
    let model = Model::new(Config::debug(v), &mut Rng::new(0));
    let mut opt = AdamW::new(model.parameters(), AdamWConfig { lr: 1e-3, weight_decay: 0.0, ..AdamWConfig::default() });
    let mut rng = Rng::new(1);

    let make = |rng: &mut Rng| {
        let (mut ids, mut targets) = (Vec::new(), Vec::new());
        for _ in 0..batch {
            let seq: Vec<usize> = (0..half).map(|_| rng.gen_range(v)).collect();
            let full: Vec<usize> = seq.iter().chain(&seq).copied().collect();
            ids.extend(&full[..2 * half - 1]);
            // цель в позиции j — токен j+1; первую половину угадать нельзя
            targets.extend((1..2 * half).map(|j| if j < half { IGNORE } else { full[j] }));
        }
        (ids, targets)
    };

    for step in 1..=steps {
        let (ids, targets) = make(&mut rng);
        let loss = model.loss(&ids, &targets, batch);
        opt.zero_grad();
        loss.backward();
        opt.step();
        if step % 100 == 0 {
            let (ids, targets) = make(&mut Rng::new(999));
            let logits = no_grad(|| model.forward(&ids, batch)).to_vec();
            let (mut hit, mut n) = (0, 0);
            for (pos, &t) in targets.iter().enumerate().filter(|(_, &t)| t != IGNORE) {
                let row = &logits[pos * v..(pos + 1) * v];
                let best = (0..v).max_by(|&a, &b| row[a].total_cmp(&row[b])).unwrap();
                hit += (best == t) as usize;
                n += 1;
            }
            println!("step {step:5} | loss {:.3} | copy accuracy {:.1}%", loss.item(), 100.0 * hit as f32 / n as f32);
        }
    }
}
