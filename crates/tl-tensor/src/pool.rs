//! Персистентный пул рабочих потоков для ускорения matvec и матричных операций.
//! Потоки создаются один раз при старте программы, устраняя системные вызовы `clone`/`pthread_create`.

use std::sync::{Arc, Condvar, Mutex, OnceLock};

pub struct ThreadPool {
    num_workers: usize,
    caller_lock: Mutex<()>,
    state: Arc<(Mutex<PoolState>, Condvar, Condvar)>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

struct PoolState {
    epoch: usize,
    total: usize,
    chunk_size: usize,
    done_count: usize,
    shutdown: bool,
    task: Option<&'static (dyn Fn(usize, usize) + Send + Sync)>,
    worker_panic: Option<Box<dyn std::any::Any + Send>>,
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
                worker_panic: None,
            }),
            Condvar::new(), // work available
            Condvar::new(), // all done
        ));

        let mut workers = Vec::with_capacity(num_workers);
        for worker_id in 0..num_workers {
            let state_clone = Arc::clone(&state);
            let handle = std::thread::Builder::new()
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
                                let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    task(start, end);
                                }));
                                if let Err(payload) = res {
                                    let mut s = lock.lock().unwrap();
                                    if s.worker_panic.is_none() {
                                        s.worker_panic = Some(payload);
                                    }
                                }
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
            workers.push(handle);
        }

        ThreadPool {
            num_workers,
            caller_lock: Mutex::new(()),
            state,
            workers,
        }
    }

    /// Останавливает рабочие потоки пула и ожидает их завершения.
    pub fn shutdown(&mut self) {
        {
            let (lock, cvar_work, _) = &*self.state;
            let mut s = lock.lock().unwrap();
            s.shutdown = true;
            cvar_work.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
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
        // Отравленный мьютекс (паника в прошлом вызове) не должен ломать пул.
        let guard = self.caller_lock.lock().unwrap_or_else(|e| e.into_inner());
        let payload = self.run(total, &f);
        drop(guard); // отпускаем ДО возобновления паники, иначе мьютекс отравится
        if let Some(payload) = payload {
            std::panic::resume_unwind(payload);
        }
    }

    /// То же, но **не ждёт**: если пул уже занят другим вызывающим, возвращает false
    /// и ничего не считает. Нужно для одновременных умножений из разных потоков —
    /// вызывающий сам решит, как посчитать (например, через `std::thread::scope`).
    pub fn try_par_for<F>(&self, total: usize, f: F) -> bool
    where
        F: Fn(usize, usize) + Send + Sync,
    {
        if total == 0 {
            return true;
        }
        if self.num_workers == 0 {
            f(0, total);
            return true;
        }
        let Ok(guard) = self.caller_lock.try_lock() else {
            return false;
        };
        let payload = self.run(total, &f);
        drop(guard);
        if let Some(payload) = payload {
            std::panic::resume_unwind(payload);
        }
        true
    }

    /// Тело параллельного запуска. Вызывающий обязан держать `caller_lock`.
    /// Панику не возобновляет, а возвращает: иначе блокировка осталась бы отравленной.
    fn run(&self, total: usize, f: &(dyn Fn(usize, usize) + Send + Sync)) -> Option<Box<dyn std::any::Any + Send>> {
        let total_threads = self.num_workers + 1;
        let chunk_size = total.div_ceil(total_threads);
        let static_ref: &'static (dyn Fn(usize, usize) + Send + Sync) = unsafe { std::mem::transmute(f) };
        let (lock, cvar_work, cvar_done) = &*self.state;

        // 1. Активируем воркеров
        {
            let mut s = lock.lock().unwrap();
            s.total = total;
            s.chunk_size = chunk_size;
            s.done_count = 0;
            s.task = Some(static_ref);
            s.worker_panic = None;
            s.epoch = s.epoch.wrapping_add(1);
            cvar_work.notify_all();
        }

        // 2. Вызывающий поток выполняет свой чанк, отлавливая панику
        let master_start = self.num_workers * chunk_size;
        let master_res = if master_start < total {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                f(master_start, total);
            }))
        } else {
            Ok(())
        };

        // 3. Ждем пока все воркеры отчитаются о завершении (даже если кто-то паниковал)
        let mut s = lock.lock().unwrap();
        while s.done_count < self.num_workers {
            s = cvar_done.wait(s).unwrap();
        }
        s.task = None;
        let worker_panic = s.worker_panic.take();
        drop(s);

        // 4. Панику отдаём наверх: возобновит вызывающий, уже отпустив блокировку.
        if let Err(payload) = master_res {
            return Some(payload);
        }
        worker_panic
    }
}

impl Drop for ThreadPool {
    fn drop(&mut self) {
        self.shutdown();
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
            let slice = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(start), end - start) };
            for (offset, item) in slice.iter_mut().enumerate() {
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
                    let slice = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(start), end - start) };
                    for (offset, item) in slice.iter_mut().enumerate() {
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

    #[test]
    fn thread_pool_recovers_from_worker_panic_without_deadlock() {
        let pool = ThreadPool::new(2);

        // Первый вызов: один из воркеров паникует
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.par_for(100, |start, _| {
                if start < 50 {
                    panic!("deliberate worker panic");
                }
            });
        }));
        assert!(res.is_err(), "Master must observe worker panic");

        // Второй вызов: пул должен оставаться полностью работоспособным!
        let mut data = vec![0.0f32; 100];
        let ptr = data.as_mut_ptr() as usize;
        pool.par_for(100, |start, end| {
            let slice = unsafe { std::slice::from_raw_parts_mut((ptr as *mut f32).add(start), end - start) };
            for item in slice.iter_mut() {
                *item = 42.0;
            }
        });
        assert!(data.iter().all(|&v| v == 42.0), "ThreadPool must recover and process subsequent tasks");
    }

    #[test]
    fn thread_pool_handles_master_panic_safely() {
        let pool = ThreadPool::new(2);

        // Паника в вызывающем потоке на его чанке
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.par_for(100, |start, _| {
                if start >= 66 {
                    panic!("deliberate master panic");
                }
            });
        }));
        assert!(res.is_err(), "Master panic must be caught");

        // Последующий нормальный вызов должен работать без проблем
        let sum = Mutex::new(0usize);
        pool.par_for(10, |_start, _end| {
            let mut g = sum.lock().unwrap();
            *g += 1;
        });
        assert!(*sum.lock().unwrap() > 0);
    }

    #[test]
    fn thread_pool_drops_and_joins_workers_cleanly() {
        let mut pool = ThreadPool::new(3);
        assert_eq!(pool.workers.len(), 3);
        pool.par_for(30, |_, _| {});
        // Ручной или автоматический shutdown очищает список воркеров и останавливает потоки
        pool.shutdown();
        assert!(pool.workers.is_empty());
        drop(pool);
    }
}

