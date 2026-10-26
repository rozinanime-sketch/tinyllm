//! Обучаем маленькую MLP на XOR одним лишь tl-tensor: автоград + ручной SGD.
//! Запуск: cargo run --release -p tl-tensor --example xor

use tl_tensor::{Rng, Tensor};

fn main() {
    let mut rng = Rng::new(1);

    let x = Tensor::from_vec(vec![0., 0., 0., 1., 1., 0., 1., 1.], &[4, 2]);
    let y = Tensor::from_vec(vec![0., 1., 1., 0.], &[4, 1]);

    let w1 = Tensor::randn(&[2, 8], 0.8, &mut rng).into_param();
    let b1 = Tensor::zeros(&[8]).into_param();
    let w2 = Tensor::randn(&[8, 1], 0.8, &mut rng).into_param();
    let b2 = Tensor::zeros(&[1]).into_param();
    let params = [&w1, &b1, &w2, &b2];

    let lr = 0.3;
    let mut last = f32::MAX;
    for step in 0..=2000 {
        let h = (&x.matmul(&w1) + &b1).tanh();
        let pred = &h.matmul(&w2) + &b2;
        let diff = &pred - &y;
        let loss = (&diff * &diff).mean();

        for p in params {
            p.zero_grad();
        }
        loss.backward();
        for p in params {
            p.update(|d, g| {
                for (w, gw) in d.iter_mut().zip(g) {
                    *w -= lr * gw;
                }
            });
        }

        last = loss.item();
        if step % 400 == 0 {
            println!("step {step:4}  loss {last:.6}");
        }
    }

    let h = (&x.matmul(&w1) + &b1).tanh();
    let pred = &h.matmul(&w2) + &b2;
    println!("предсказания: {:?}", pred.to_vec());
    println!("ожидалось:    [0, 1, 1, 0]");
    assert!(last < 1e-2, "XOR не обучился, loss = {last}");
}
