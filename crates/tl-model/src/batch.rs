//! Генерация пачкой: несколько промптов разной длины отвечаются одновременно.
//!
//! По одному каждый новый токен — это проход модели с матрицами [1, D]: видеокарта
//! почти простаивает, а время уходит на запуск ядер и ожидание. Пачкой те же проходы
//! идут с [B, D], и B ответов получаются почти за время одного.
//!
//! ```text
//! промпты (дополнены справа до общей длины)  → один проход, как при обучении;
//!                                               K, V каждого слоя — в кэш [B, H, T, Dh]
//! шаг: по токену на строку, у каждой своя позиция → K, V дописываются на её место,
//!      внимание — по кэшу, только позиции ≤ своей (ядро attn_decode)
//! ```
//!
//! Дополнение справа ничему не мешает: из-за причинности позиции промпта его не видят,
//! а при генерации оно закрыто маской и перезаписывается новыми токенами.

use tl_tensor::{no_grad, Tensor};

use crate::copy::{CopyHead, EPS};
use crate::{Attention, Block, Model};

/// Токен для дополнения: его позиции никто не видит, подойдёт любой.
const PAD: usize = 0;

/// Самый длинный кусок, повтор которого считается зацикливанием (см. [`greedy_no_repeat`]).
pub const LOOP_MAX_PERIOD: usize = 6;

/// Жадный выбор токена по `logits`, кроме тех, что зациклили бы ответ `out`: после такого
/// токена конец ответа — один и тот же кусок длиной 1..=[`LOOP_MAX_PERIOD`] трижды подряд
/// («The The The», «val: val: val:», «er er er»). Маленькая модель при жадном выборе так
/// зацикливается. Запрет любого повтора тройки токенов был бы строже, но ломал ответ после
/// цитаты: значение из «Цитата [1]: «[Height] 169cm»» нельзя было бы переписать в ответ.
/// При равенстве — последний из лучших, как у `Sampler::greedy`.
pub fn greedy_no_repeat(logits: &[f32], out: &[usize]) -> usize {
    let loops = |t: usize| {
        (1..=LOOP_MAX_PERIOD).any(|p| {
            let n = out.len() + 1;
            if n < 3 * p {
                return false;
            }
            // элемент i с конца нового ответа (0 — сам t)
            let at = |i: usize| if i == 0 { t } else { out[out.len() - i] };
            (0..p).all(|i| at(i) == at(i + p) && at(i) == at(i + 2 * p))
        })
    };
    (0..logits.len())
        .filter(|&t| !loops(t))
        .max_by(|&x, &y| logits[x].total_cmp(&logits[y]))
        .unwrap_or(0)
}

/// KV-кэш пачки: по тензору [B, H, T, Dh] ключей и значений на слой, а для копирующей
/// головы — её ключи [B, 1, T, Dc] и токены всех позиций.
struct Caches {
    k: Vec<Tensor>,
    v: Vec<Tensor>,
    copy_k: Option<Tensor>,
    ids: Vec<usize>,
    /// Длина кэша по оси T.
    t: usize,
}

impl Model {
    /// Жадно продолжает каждый промпт (максимум на `max_new` токенов, до `stop`, если он задан;
    /// промпт с ответом — не длиннее контекста модели). То же, что [`crate::Session`] по одному промпту,
    /// но все промпты сразу.
    pub fn generate_batch(&self, prompts: &[Vec<usize>], max_new: usize, stop: Option<usize>) -> Vec<Vec<usize>> {
        let b = prompts.len();
        let mut out = vec![Vec::new(); b];
        if b == 0 || max_new == 0 {
            return out;
        }
        let max = self.cfg.max_seq_len;
        assert!(prompts.iter().all(|p| !p.is_empty() && p.len() <= max), "prompts must be 1..={max} tokens");
        let lens: Vec<usize> = prompts.iter().map(Vec::len).collect();
        let longest = *lens.iter().max().unwrap();
        let total = (longest + max_new).min(max);
        no_grad(|| {
            let mut c = self.caches(b, total);
            let mut logits = self.prefill(prompts, &lens, &mut c);
            // позиция последнего поданного токена каждой строки
            let mut pos: Vec<usize> = lens.iter().map(|l| l - 1).collect();
            let mut done = vec![false; b];
            let v = self.cfg.vocab_size;
            for step in 0..max_new {
                let data = logits.to_vec();
                let mut next = vec![PAD; b];
                for i in 0..b {
                    // промпт и ответ вместе — не длиннее контекста модели
                    if done[i] || lens[i] + out[i].len() >= max {
                        done[i] = true;
                        continue;
                    }
                    let row = &data[i * v..(i + 1) * v];
                    let tok = greedy_no_repeat(row, &out[i]);
                    if Some(tok) == stop {
                        done[i] = true;
                        continue;
                    }
                    out[i].push(tok);
                    next[i] = tok;
                }
                if step + 1 == max_new || done.iter().all(|&d| d) {
                    break;
                }
                // закончившие строки шагают на месте: их выход больше никто не смотрит
                for i in 0..b {
                    if !done[i] {
                        pos[i] += 1;
                    }
                }
                logits = self.decode(&next, &pos, &mut c);
            }
            out
        })
    }

    fn caches(&self, b: usize, t: usize) -> Caches {
        let gpu = self.tok_emb.weight.is_gpu();
        let zeros = |shape: &[usize]| {
            let z = Tensor::zeros(shape);
            if gpu {
                z.to_gpu();
            }
            z
        };
        let (h_kv, dh) = (self.cfg.n_kv_heads, self.cfg.head_dim());
        let layers = self.cfg.n_layers;
        Caches {
            k: (0..layers).map(|_| zeros(&[b, h_kv, t, dh])).collect(),
            v: (0..layers).map(|_| zeros(&[b, h_kv, t, dh])).collect(),
            copy_k: self.copy.as_ref().map(|_| zeros(&[b, 1, t, dh])),
            ids: vec![PAD; b * t],
            t,
        }
    }

    /// Все промпты одним проходом; кэш заполняется с позиции 0. Логиты после последнего
    /// токена каждого промпта, [B, V].
    fn prefill(&self, prompts: &[Vec<usize>], lens: &[usize], c: &mut Caches) -> Tensor {
        let (b, d) = (prompts.len(), self.cfg.d_model);
        let tp = *lens.iter().max().unwrap();
        let mut ids = vec![PAD; b * tp];
        for (i, p) in prompts.iter().enumerate() {
            ids[i * tp..i * tp + p.len()].copy_from_slice(p);
            c.ids[i * c.t..i * c.t + p.len()].copy_from_slice(p);
        }
        let mut x = self.tok_emb.forward(&ids).reshape(&[b, tp, d]);
        for (li, block) in self.blocks.iter().enumerate() {
            let a = block.attn.prefill(&block.attn_norm.forward(&x), &self.rope, &c.k[li], &c.v[li]);
            x = &x + &a;
            x = &x + &block.ffn.forward(&block.ffn_norm.forward(&x));
        }
        let h = self.norm.forward(&x);
        let rows: Vec<usize> = (0..b).collect();
        if let (Some(copy), Some(ck)) = (&self.copy, &c.copy_k) {
            let keys = copy.wk.forward(&h);
            ck.write_rows(&keys.reshape(&[b, 1, tp, keys.shape()[2]]), &rows, &vec![0; b]);
        }
        // строка последнего токена каждого промпта (embedding по [B·T, D] — выборка строк)
        let last: Vec<usize> = (0..b).map(|i| i * tp + lens[i] - 1).collect();
        let h_last = h.reshape(&[b * tp, d]).embedding(&last);
        let pos: Vec<usize> = lens.iter().map(|l| l - 1).collect();
        self.batch_logits(&h_last, &pos, c)
    }

    /// Один новый токен на строку, `pos[i]` — его позиция. Логиты [B, V].
    fn decode(&self, tokens: &[usize], pos: &[usize], c: &mut Caches) -> Tensor {
        let (b, d) = (tokens.len(), self.cfg.d_model);
        let mut x = self.tok_emb.forward(tokens).reshape(&[b, 1, d]);
        for (li, block) in self.blocks.iter().enumerate() {
            x = block.decode(&x, &self.rope, &c.k[li], &c.v[li], pos);
        }
        let h_last = self.norm.forward(&x).reshape(&[b, d]);
        let rows: Vec<usize> = (0..b).collect();
        if let (Some(copy), Some(ck)) = (&self.copy, &c.copy_k) {
            let keys = copy.wk.forward(&h_last);
            ck.write_rows(&keys.reshape(&[b, 1, 1, keys.shape()[1]]), &rows, pos);
        }
        for (i, (&tok, &p)) in tokens.iter().zip(pos).enumerate() {
            c.ids[i * c.t + p] = tok;
        }
        self.batch_logits(&h_last, pos, c)
    }

    /// Логиты [B, V] из `h_last` [B, D] после финальной нормы; с копирующей головой —
    /// log p смеси, где копирование смотрит на позиции 0..=pos[i] своей строки.
    fn batch_logits(&self, h_last: &Tensor, pos: &[usize], c: &Caches) -> Tensor {
        let logits = h_last.matmul_t(&self.tok_emb.weight);
        match (&self.copy, &c.copy_k) {
            (Some(copy), Some(ck)) => copy_logits(copy, h_last, &logits, ck, pos, c),
            _ => logits,
        }
    }
}

fn copy_logits(copy: &CopyHead, h_last: &Tensor, logits: &Tensor, ck: &Tensor, pos: &[usize], c: &Caches) -> Tensor {
    let (b, v) = (logits.shape()[0], logits.shape()[1]);
    let dc = ck.shape()[3];
    let mask: Vec<f32> =
        pos.iter().flat_map(|&p| (0..c.t).map(move |j| if j <= p { 0.0 } else { f32::NEG_INFINITY })).collect();
    let q = copy.wq.forward(h_last).reshape(&[b, 1, dc]);
    let scores = q.matmul_t(&ck.reshape(&[b, c.t, dc])).mul_scalar(copy.scale());
    let alpha = (&scores + &Tensor::from_vec(mask, &[b, 1, c.t])).softmax();
    let p_copy = alpha.scatter_cols(&c.ids, v);
    let gate = copy.gate.forward(h_last).reshape(&[b, 1, 1]);
    logits.reshape(&[b, 1, v]).pointer_mix(&gate, &p_copy, EPS).reshape(&[b, v])
}

impl Block {
    fn decode(&self, x: &Tensor, rope: &tl_nn::Rope, k: &Tensor, v: &Tensor, pos: &[usize]) -> Tensor {
        let x = x + &self.attn.decode(&self.attn_norm.forward(x), rope, k, v, pos);
        &x + &self.ffn.forward(&self.ffn_norm.forward(&x))
    }
}

impl Attention {
    /// Как обычный проход по [B, T, D], но ключи и значения ещё и пишутся в кэш с позиции 0.
    fn prefill(&self, x: &Tensor, rope: &tl_nn::Rope, kc: &Tensor, vc: &Tensor) -> Tensor {
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let (h, dh) = (self.n_heads, d / self.n_heads);
        let h_kv = self.n_kv_heads;
        let heads_kv = |y: Tensor| y.reshape(&[b, t, h_kv, dh]).permute(&[0, 2, 1, 3]);
        let q = rope.apply_heads(&self.wq.forward(x).reshape(&[b, t, h, dh]));
        let k_raw = rope.apply_heads(&self.wk.forward(x).reshape(&[b, t, h_kv, dh]));
        let v_raw = heads_kv(self.wv.forward(x));
        let rows: Vec<usize> = (0..b).collect();
        kc.write_rows(&k_raw, &rows, &vec![0; b]);
        vc.write_rows(&v_raw, &rows, &vec![0; b]);
        let (k, v) = if h_kv == h {
            (k_raw, v_raw)
        } else {
            let groups = h / h_kv;
            (k_raw.repeat_kv(groups), v_raw.repeat_kv(groups))
        };
        let attn = q.matmul(&k.transpose()).causal_softmax(1.0 / (dh as f32).sqrt());
        let out = attn.matmul(&v);
        self.wo.forward(&out.permute(&[0, 2, 1, 3]).reshape(&[b, t, d]))
    }

    /// x [B, 1, D]: по токену на строку, на позициях `pos`. Внимание — по кэшу, строка i
    /// видит позиции 0..=pos[i].
    fn decode(&self, x: &Tensor, rope: &tl_nn::Rope, kc: &Tensor, vc: &Tensor, pos: &[usize]) -> Tensor {
        let (b, d) = (x.shape()[0], x.shape()[2]);
        let (h, dh) = (self.n_heads, d / self.n_heads);
        let h_kv = self.n_kv_heads;
        let heads_q = |y: Tensor| y.reshape(&[b, 1, h, dh]).permute(&[0, 2, 1, 3]);
        let heads_kv = |y: Tensor| y.reshape(&[b, 1, h_kv, dh]).permute(&[0, 2, 1, 3]);
        let q = rope.apply_at(&heads_q(self.wq.forward(x)), pos);
        let k = rope.apply_at(&heads_kv(self.wk.forward(x)), pos);
        let v = heads_kv(self.wv.forward(x));
        let rows: Vec<usize> = (0..b).collect();
        kc.write_rows(&k, &rows, pos);
        vc.write_rows(&v, &rows, pos);
        let out = q.attn_decode(kc, vc, pos, 1.0 / (dh as f32).sqrt()); // [B, H, 1, Dh]
        self.wo.forward(&out.permute(&[0, 2, 1, 3]).reshape(&[b, 1, d]))
    }
}

#[cfg(test)]
mod tests {
    use crate::{Config, Model, Session};
    use tl_tensor::Rng;

    /// Жадно по одному промпту через Session — эталон.
    fn one_by_one(model: &Model, prompt: &[usize], max_new: usize, stop: Option<usize>) -> Vec<usize> {
        let mut s = Session::new(model);
        let mut logits = s.feed(prompt);
        let mut out = Vec::new();
        for _ in 0..max_new {
            let tok = super::greedy_no_repeat(&logits, &out);
            if s.tokens().len() >= model.cfg.max_seq_len || Some(tok) == stop {
                break;
            }
            out.push(tok);
            if out.len() < max_new {
                logits = s.feed(&[tok]);
            }
        }
        out
    }

    fn check(copy_head: bool) {
        let cfg = Config { max_seq_len: 48, copy_head, ..Config::debug(64) };
        let model = Model::new(cfg, &mut Rng::new(3));
        let mut rng = Rng::new(9);
        let prompts: Vec<Vec<usize>> =
            [5, 17, 1, 30, 9].iter().map(|&n| (0..n).map(|_| rng.gen_range(64)).collect()).collect();
        // стоп — частый токен, чтобы какие-то строки закончились раньше других
        let got = model.generate_batch(&prompts, 20, Some(7));
        for (p, g) in prompts.iter().zip(&got) {
            assert_eq!(g, &one_by_one(&model, p, 20, Some(7)), "prompt of {} tokens", p.len());
        }
        // упирается в контекст: 30 + 20 > 48
        assert!(got[3].len() <= 48 - 30);
        assert!(got.iter().any(|g| g.len() < 20), "some rows should stop early");
    }

    #[test]
    fn no_repeat_blocks_loops_but_allows_copying_once() {
        let mut logits = vec![0.0f32; 6];
        logits[3] = 9.0;
        logits[4] = 1.0;
        // третий одинаковый подряд — нельзя
        assert_eq!(super::greedy_no_repeat(&logits, &[0, 3, 3]), 4);
        // «1 3 1 3 1» + 3 — кусок «1 3» трижды
        assert_eq!(super::greedy_no_repeat(&logits, &[1, 3, 1, 3, 1]), 4);
        // повторить кусок один раз (цитата -> ответ) — можно
        assert_eq!(super::greedy_no_repeat(&logits, &[2, 3, 5, 0, 2]), 3);
        assert_eq!(super::greedy_no_repeat(&logits, &[1, 3, 0, 1]), 3);
    }

    #[test]
    fn batch_matches_one_by_one() {
        check(false);
    }

    #[test]
    fn batch_matches_one_by_one_with_copy_head() {
        check(true);
    }
}
