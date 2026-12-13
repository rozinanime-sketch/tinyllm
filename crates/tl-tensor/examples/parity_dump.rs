//! Дамп операций для сверки с numpy.
//!
//! Запуск:  cargo run --release -p tl-tensor --example parity_dump
//! Сверка:  python3 scripts/check_tensor_parity.py
//!
//! Пишет входы и выходы каждой операции в `data/parity/*.bin` (little-endian f32)
//! и манифест `data/parity/cases.txt`. Входы пишутся на диск, чтобы Python считал
//! эталон по тем же самым числам, а не по своей генерации.

use std::fs;
use std::path::Path;

use tl_tensor::Tensor;

/// Детерминированные данные в [-1, 1): линейный конгруэнтный генератор.
fn fill(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            x = x.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (x >> 9) as f32 / 4_194_304.0 - 1.0
        })
        .collect()
}

fn shape_str(shape: &[usize]) -> String {
    shape.iter().map(|v| v.to_string()).collect::<Vec<_>>().join("x")
}

fn dump(dir: &Path, name: &str, data: &[f32]) {
    let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(dir.join(format!("{name}.bin")), bytes).expect("write");
}

/// ids для embedding и цели для cross_entropy — одна формула на Rust и Python.
fn ids(n: usize, modulo: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 3 + 1) % modulo).collect()
}

/// Строка манифеста: имя | операция | формы входов | форма выхода.
fn record(manifest: &mut Vec<String>, name: &str, op: &str, inputs: &[&Tensor], out: &Tensor) {
    manifest.push(format!(
        "{name}|{op}|{}|{}",
        inputs.iter().map(|t| shape_str(t.shape())).collect::<Vec<_>>().join(";"),
        shape_str(out.shape())
    ));
}

fn main() {
    let dir = Path::new("data/parity");
    fs::create_dir_all(dir).expect("mkdir");
    let mut manifest: Vec<String> = Vec::new();

    // 1. Умножение матриц
    let a = Tensor::from_vec(fill(6 * 4, 1), &[6, 4]);
    let b = Tensor::from_vec(fill(4 * 5, 2), &[4, 5]);
    let y = a.matmul(&b);
    dump(dir, "matmul.in0", &a.to_vec());
    dump(dir, "matmul.in1", &b.to_vec());
    dump(dir, "matmul.out", &y.to_vec());
    record(&mut manifest, "matmul", "matmul", &[&a, &b], &y);

    // 2. Батчевое умножение: [2,3,4] × [4,5]
    let a = Tensor::from_vec(fill(2 * 3 * 4, 3), &[2, 3, 4]);
    let b = Tensor::from_vec(fill(4 * 5, 4), &[4, 5]);
    let y = a.matmul(&b);
    dump(dir, "matmul_batch.in0", &a.to_vec());
    dump(dir, "matmul_batch.in1", &b.to_vec());
    dump(dir, "matmul_batch.out", &y.to_vec());
    record(&mut manifest, "matmul_batch", "matmul", &[&a, &b], &y);

    // 3. Сложение с вещанием: [2,3,4] + [4]
    let a = Tensor::from_vec(fill(24, 5), &[2, 3, 4]);
    let b = Tensor::from_vec(fill(4, 6), &[4]);
    let y = a.add(&b);
    dump(dir, "add_bcast.in0", &a.to_vec());
    dump(dir, "add_bcast.in1", &b.to_vec());
    dump(dir, "add_bcast.out", &y.to_vec());
    record(&mut manifest, "add_bcast", "add", &[&a, &b], &y);

    // 4. Умножение с вещанием: [2,3,4] * [1,3,1]
    let a = Tensor::from_vec(fill(24, 7), &[2, 3, 4]);
    let b = Tensor::from_vec(fill(3, 8), &[1, 3, 1]);
    let y = a.mul(&b);
    dump(dir, "mul_bcast.in0", &a.to_vec());
    dump(dir, "mul_bcast.in1", &b.to_vec());
    dump(dir, "mul_bcast.out", &y.to_vec());
    record(&mut manifest, "mul_bcast", "mul", &[&a, &b], &y);

    // 5. Softmax по последней оси
    let a = Tensor::from_vec(fill(4 * 7, 9), &[4, 7]);
    let y = a.softmax();
    dump(dir, "softmax.in0", &a.to_vec());
    dump(dir, "softmax.out", &y.to_vec());
    record(&mut manifest, "softmax", "softmax", &[&a], &y);

    // 6. Причинная softmax с масштабом
    let a = Tensor::from_vec(fill(5 * 5, 10), &[5, 5]);
    let y = a.causal_softmax(0.7);
    dump(dir, "causal_softmax.in0", &a.to_vec());
    dump(dir, "causal_softmax.out", &y.to_vec());
    record(&mut manifest, "causal_softmax", "causal_softmax:0.7", &[&a], &y);

    // 7. RMSNorm
    let x = Tensor::from_vec(fill(4 * 8, 11), &[4, 8]);
    let gamma = Tensor::from_vec(fill(8, 12), &[8]);
    let y = x.rms_norm(&gamma, 1e-5);
    dump(dir, "rms_norm.in0", &x.to_vec());
    dump(dir, "rms_norm.in1", &gamma.to_vec());
    dump(dir, "rms_norm.out", &y.to_vec());
    record(&mut manifest, "rms_norm", "rms_norm:1e-5", &[&x, &gamma], &y);

    // 8. Активации
    let x = Tensor::from_vec(fill(9, 13), &[9]);
    for (op, out) in [("gelu", x.gelu()), ("silu", x.silu())] {
        let name = op.to_string();
        dump(dir, &format!("{name}.in0"), &x.to_vec());
        dump(dir, &format!("{name}.out"), &out.to_vec());
        record(&mut manifest, &name, op, &[&x], &out);
    }

    // 9. Сумма по последней оси
    let x = Tensor::from_vec(fill(3 * 4, 14), &[3, 4]);
    let y = x.sum_last();
    dump(dir, "sum_last.in0", &x.to_vec());
    dump(dir, "sum_last.out", &y.to_vec());
    record(&mut manifest, "sum_last", "sum_last", &[&x], &y);

    // 10. Таблица эмбеддингов
    let w = Tensor::from_vec(fill(7 * 3, 15), &[7, 3]);
    let table = ids(5, 7);
    let y = w.embedding(&table);
    dump(dir, "embedding.in0", &w.to_vec());
    dump(dir, "embedding.out", &y.to_vec());
    record(&mut manifest, "embedding", "embedding:5,7", &[&w], &y);

    // 11. Кросс-энтропия
    let logits = Tensor::from_vec(fill(5 * 11, 16), &[5, 11]);
    let targets = ids(5, 11);
    let y = logits.cross_entropy(&targets);
    dump(dir, "cross_entropy.in0", &logits.to_vec());
    dump(dir, "cross_entropy.out", &y.to_vec());
    record(&mut manifest, "cross_entropy", "cross_entropy:5,11", &[&logits], &y);

    fs::write(dir.join("cases.txt"), manifest.join("\n") + "\n").expect("manifest");
    println!("дамп готов: {} кейсов в {}", manifest.len(), dir.display());
}
