//! Состояние обучения для продолжения прерванного прогона: номер шага, счётчик AdamW,
//! лучший val loss и моменты оптимизатора. Свой бинарный формат, только стандартная библиотека.
//!
//! ```text
//! b"TLST"  u32 версия
//! u64 шаг   i32 t (AdamW)   f32 лучший val loss   u32 число тензоров
//! затем для каждого тензора: u32 длина, f32 × длина (m), f32 × длина (v)
//! ```
//! Все числа little-endian. Моменты хранятся в том же порядке, что `Model::named_parameters()`.

use std::fs::File;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::Path;

use tl_tensor::Tensor;

const MAGIC: &[u8; 4] = b"TLST";
const VERSION: u32 = 1;

/// Восстановленное состояние обучения.
pub struct TrainState {
    /// Сколько шагов оптимизатора уже сделано.
    pub step: usize,
    /// Счётчик AdamW: от него зависит коррекция смещения моментов.
    pub adam_t: i32,
    /// Лучший val loss на момент сохранения.
    pub best_val: f32,
    /// Моменты первого порядка по параметрам.
    pub moments_m: Vec<Vec<f32>>,
    /// Моменты второго порядка по параметрам.
    pub moments_v: Vec<Vec<f32>>,
}

/// Сохраняет состояние обучения. `params` нужны для порядка обхода и сверки размеров.
pub fn save_state(
    path: &Path,
    step: usize,
    adam_t: i32,
    best_val: f32,
    params: &[Tensor],
    moments: (&[Tensor], &[Tensor]),
) -> io::Result<()> {
    let (m, v) = moments;
    if m.len() != params.len() || v.len() != params.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("моментов {} / {} на {} параметров", m.len(), v.len(), params.len()),
        ));
    }
    let mut w = BufWriter::new(File::create(path)?);
    w.write_all(MAGIC)?;
    w.write_all(&VERSION.to_le_bytes())?;
    w.write_all(&(step as u64).to_le_bytes())?;
    w.write_all(&adam_t.to_le_bytes())?;
    w.write_all(&best_val.to_le_bytes())?;
    w.write_all(&(params.len() as u32).to_le_bytes())?;
    for ((p, mi), vi) in params.iter().zip(m).zip(v) {
        let n = p.numel();
        if mi.numel() != n || vi.numel() != n {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("момент формы {:?} на параметр формы {:?}", mi.shape(), p.shape()),
            ));
        }
        w.write_all(&(n as u32).to_le_bytes())?;
        for x in mi.data().iter() {
            w.write_all(&x.to_le_bytes())?;
        }
        for x in vi.data().iter() {
            w.write_all(&x.to_le_bytes())?;
        }
    }
    w.flush()
}

/// Читает состояние, записанное [`save_state`].
pub fn load_state(path: &Path) -> io::Result<TrainState> {
    let mut r = BufReader::new(File::open(path)?);
    let mut head = [0u8; 4];
    r.read_exact(&mut head)?;
    if &head != MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "это не файл состояния обучения (ожидался заголовок TLST)",
        ));
    }
    let version = read_u32(&mut r)?;
    if version != VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("версия состояния {version}, поддерживается {VERSION}"),
        ));
    }
    let step = read_u32(&mut r)? as u64 | ((read_u32(&mut r)? as u64) << 32);
    let adam_t = read_u32(&mut r)? as i32;
    let best_val = f32::from_bits(read_u32(&mut r)?);
    let count = read_u32(&mut r)? as usize;

    let (mut moments_m, mut moments_v) = (Vec::with_capacity(count), Vec::with_capacity(count));
    for index in 0..count {
        let n = read_u32(&mut r)? as usize;
        let mut buf = vec![0u8; n * 4];
        r.read_exact(&mut buf)?;
        let m: Vec<f32> = buf.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        r.read_exact(&mut buf)?;
        let v: Vec<f32> = buf.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect();
        if m.len() != n {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("тензор {index}: ожидалось {n} значений"),
            ));
        }
        moments_m.push(m);
        moments_v.push(v);
    }
    Ok(TrainState { step: step as usize, adam_t, best_val, moments_m, moments_v })
}

fn read_u32(r: &mut impl Read) -> io::Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_roundtrip() {
        let dir = std::env::temp_dir().join(format!("tl-resume-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("train-state.bin");

        let a = Tensor::zeros(&[3, 2]);
        a.set_data(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b = Tensor::zeros(&[4]);
        b.set_data(vec![-1.0, 0.5, 0.0, 7.0]);
        let params = vec![a.clone(), b.clone()];
        let m = vec![a, b];
        let v: Vec<Tensor> = params.iter().map(|p| Tensor::zeros(p.shape())).collect();

        save_state(&path, 42, 7, 1.25, &params, (&m, &v)).unwrap();
        let st = load_state(&path).unwrap();
        assert_eq!(st.step, 42);
        assert_eq!(st.adam_t, 7);
        assert_eq!(st.best_val, 1.25);
        assert_eq!(st.moments_m[0], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(st.moments_m[1], vec![-1.0, 0.5, 0.0, 7.0]);
        assert_eq!(st.moments_v[0].len(), 6);
        assert!(st.moments_v.iter().all(|t| t.iter().all(|&x| x == 0.0)));

        // Большой шаг переживает сериализацию (u64 целиком).
        save_state(&path, 5_000_000_000, 1_000_000, 2.5, &params, (&m, &v)).unwrap();
        let st = load_state(&path).unwrap();
        assert_eq!(st.step, 5_000_000_000);
        assert_eq!(st.adam_t, 1_000_000);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn mismatched_second_moment_is_rejected() {
        // Только v не совпадает по длине: проверка должна ловить и этот случай,
        // а не только расхождение числа тензоров.
        let dir = std::env::temp_dir().join(format!("tl-resume-badv-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("badv.bin");
        let params = vec![Tensor::zeros(&[4])];
        let m = vec![Tensor::zeros(&[4])];
        let v: Vec<Tensor> = Vec::new(); // моментов второго порядка меньше, чем параметров
        let err = save_state(&path, 1, 1, 0.0, &params, (&m, &v)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn wrong_shape_is_rejected() {
        let dir = std::env::temp_dir().join(format!("tl-resume-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("bad.bin");
        let params = vec![Tensor::zeros(&[4])];
        let m = vec![Tensor::zeros(&[3])];
        let v = vec![Tensor::zeros(&[4])];
        let err = save_state(&path, 1, 1, 0.0, &params, (&m, &v)).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
