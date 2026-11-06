//! Персистентный пул рабочих потоков для ускорения matvec и матричных операций.
//! Потоки создаются один раз при старте программы, устраняя системные вызовы `clone`/`pthread_create`.

use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub struct ThreadPool {
    num_workers: usize,
    caller_lock: Mutex<()>,
    state: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
}

struct PoolState {
    epoch: usize,
    total: usize,
    chunk_size: usize,
    done_count: usize,
    shutdown: bool,
    task: Option<&'static (dyn Fn(usize, usize) + Send + Sync)>,
}

unsafe impl Send for PoolState {}
unsafe impl Sync for PoolState {}

impl ThreadPool {
    pub fn global() -> &'static ThreadPool {
        static POOL: OnceLock<ThreadPool> = OnceLock::new();
        POOL.get_or_init(|| {
            let n = crate::gemm::num_threads();
            ThreadPool::new(n.saturating_sub(1)) // N-1 воркеров + вызывающий поток
        })
    }

    pub fn new(num_workers: usize) -> Self {
        let state = Arc::new((
            Mutex::new(PoolState {
                epoch: 0,
                total: 0,
                chunk_size: 0,
                done_count: 0,
                shutdown: false,
                task: None,
            }),
            Condvar::new(), // work available
            Condvar::new(), // all done
        ));

        for worker_id in 0..num_workers {
            let state_clone = Arc::clone(&state);
            std::thread::Builder::new()
                .name(format!("tl-worker-{worker_id}"))
                .spawn(move || {
                    // Привязка потока к физическому ядру CPU (Core Affinity) для предотвращения инвалидации L1/L2 кэша
                    #[cfg(target_os = "linux")]
                    unsafe {
                        let num_cpus = libc::sysconf(libc::_SC_NPROCESSORS_ONLN).max(1) as usize;
                        let target_cpu = (worker_id + 1) % num_cpus;
                        let mut cpuset: libc::cpu_set_t = std::mem::zeroed();
                        libc::CPU_SET(target_cpu, &mut cpuset);
                        libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &cpuset);
                    }

                    let (lock, cvar_work, cvar_done) = &*state_clone;
                    let mut my_epoch = 0;
                    loop {
                        let (task_opt, start, end) = {
                            let mut s = lock.lock().unwrap();
                            while s.epoch == my_epoch && !s.shutdown {
                                s = cvar_work.wait(s).unwrap();
                            }
                            if s.shutdown {
                                break;
                            }
                            my_epoch = s.epoch;
                            let start = worker_id * s.chunk_size;
                            let end = (start + s.chunk_size).min(s.total);
                            (s.task, start, end)
                        };

                        if let Some(task) = task_opt {
                            if start < end {
                                task(start, end);
                            }
                        }

                        let mut s = lock.lock().unwrap();
                        s.done_count += 1;
                        if s.done_count == num_workers {
                            cvar_done.notify_all();
                        }
                    }
                })
                .expect("failed to spawn worker thread");
        }

        ThreadPool {
            num_workers,
            caller_lock: Mutex::new(()),
            state,
        }
    }

    /// Параллельное выполнение диапазона 0..total.
    /// Вызывающий поток также участвует в вычислениях.
    pub fn par_for<F>(&self, total: usize, f: F)
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        if total == 0 {
            return;
        }
        if self.num_workers == 0 {
            f(0, total);
            return;
        }

        // Защищаем глобальный пул от интерференции при одновременных вызовах из разных потоков
        let _caller_guard = self.caller_lock.lock().unwrap();

        let total_threads = self.num_workers + 1;
        let chunk_size = total.div_ceil(total_threads);
        let f_ref: &(dyn Fn(usize, usize) + Send + Sync) = &f;
        let static_ref: &'static (dyn Fn(usize, usize) + Send + Sync) = unsafe { std::mem::transmute(f_ref) };
        let (lock, cvar_work, cvar_done) = &*self.state;

        // 1. Активируем воркеров
        {
            let mut s = lock.lock().unwrap();
            s.total = total;
            s.chunk_size = chunk_size;
            s.done_count = 0;
            s.task = Some(static_ref);
            s.epoch = s.epoch.wrapping_add(1);
            cvar_work.notify_all();
        }

        // 2. Вызывающий поток выполняет последний чанк
        let master_start = self.num_workers * chunk_size;
        if master_start < total {
            f(master_start, total);
        }

        // 3. Ждем пока все воркеры отчитаются о завершении
        let mut s = lock.lock().unwrap();
        while s.done_count < self.num_workers {
            s = cvar_done.wait(s).unwrap();
        }
        s.task = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_pool_parallel_for_computes_correctly() {
        let pool = ThreadPool::new(4);
        let n = 1000;
        let mut data = vec![0.0f32; n];
        let ptr = data.as_mut_ptr() as usize;

        pool.par_for(n, |start, end| {
            let slice = unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, n) };
            for (offset, item) in slice[start..end].iter_mut().enumerate() {
                *item = ((start + offset) * 2) as f32;
            }
        });

        for (i, &val) in data.iter().enumerate() {
            assert_eq!(val, (i * 2) as f32);
        }
    }

    #[test]
    fn thread_pool_handles_concurrent_callers_safely() {
        let pool = Arc::new(ThreadPool::new(2));
        let mut handles = Vec::new();

        for thread_idx in 0..4 {
            let p = Arc::clone(&pool);
            handles.push(std::thread::spawn(move || {
                let n = 200;
                let mut data = vec![0.0f32; n];
                let ptr = data.as_mut_ptr() as usize;

                p.par_for(n, |start, end| {
                    let slice = unsafe { std::slice::from_raw_parts_mut(ptr as *mut f32, n) };
                    for (offset, item) in slice[start..end].iter_mut().enumerate() {
                        *item = ((start + offset) * 10 + thread_idx) as f32;
                    }
                });

                for (i, &val) in data.iter().enumerate() {
                    assert_eq!(val, (i * 10 + thread_idx) as f32);
                }
            }));
        }

        for h in handles {
            h.join().unwrap();
        }
    }
}

