//! Свой минимальный FFI к драйверу CUDA (`libcuda.so`, Driver API) — второй бэкенд рядом
//! с Vulkan: там, где Vulkan в контейнере недоступен (Kaggle, Colab), CUDA есть всегда.
//!
//! Библиотека загружается при запуске (`dlopen`), а не при сборке: без драйвера NVIDIA
//! программа по-прежнему собирается и работает на Vulkan. Ядра — fatbin, собранный `nvcc` при
//! сборке (build.rs): машинный код под известные поколения карт и PTX для остальных.

#![allow(non_snake_case, non_camel_case_types)]

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};

pub type CUresult = c_int;
pub type CUdevice = c_int;
pub type CUcontext = *mut c_void;
pub type CUmodule = *mut c_void;
pub type CUfunction = *mut c_void;
pub type CUstream = *mut c_void;
pub type CUevent = *mut c_void;
pub type CUdeviceptr = u64;

pub const SUCCESS: CUresult = 0;
/// CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR / MINOR
pub const ATTR_CC_MAJOR: c_int = 75;
pub const ATTR_CC_MINOR: c_int = 76;
/// CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES
const JIT_ERROR_LOG_BUFFER: c_int = 5;
const JIT_ERROR_LOG_BUFFER_SIZE_BYTES: c_int = 6;
const RTLD_NOW: c_int = 2;

extern "C" {
    fn dlopen(file: *const c_char, mode: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
}

/// Функции драйвера, найденные в `libcuda.so.1`.
macro_rules! api {
    ($($name:ident: fn($($arg:ty),*);)*) => {
        pub struct Api {
            $(pub $name: unsafe extern "C" fn($($arg),*) -> CUresult,)*
        }

        impl Api {
            /// Загружает драйвер; None — если его нет (нет NVIDIA или драйвер без CUDA).
            pub fn load() -> Option<Api> {
                unsafe {
                    let lib = ["libcuda.so.1", "libcuda.so"]
                        .iter()
                        .map(|n| dlopen(CString::new(*n).unwrap().as_ptr(), RTLD_NOW))
                        .find(|h| !h.is_null())?;
                    Some(Api {
                        $($name: {
                            // у части функций в драйвере суффикс версии (cuMemAlloc_v2)
                            let sym = [concat!(stringify!($name), "_v2"), stringify!($name)]
                                .iter()
                                .map(|s| dlsym(lib, CString::new(*s).unwrap().as_ptr()))
                                .find(|p| !p.is_null())?;
                            std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> CUresult>(sym)
                        },)*
                    })
                }
            }
        }
    };
}

api! {
    cuInit: fn(c_uint);
    cuDeviceGetCount: fn(*mut c_int);
    cuDeviceGet: fn(*mut CUdevice, c_int);
    cuDeviceGetName: fn(*mut c_char, c_int, CUdevice);
    cuDeviceTotalMem: fn(*mut usize, CUdevice);
    cuDeviceGetAttribute: fn(*mut c_int, c_int, CUdevice);
    cuDevicePrimaryCtxRetain: fn(*mut CUcontext, CUdevice);
    cuDevicePrimaryCtxRelease: fn(CUdevice);
    cuCtxSetCurrent: fn(CUcontext);
    cuModuleLoadDataEx: fn(*mut CUmodule, *const c_void, c_uint, *mut c_int, *mut *mut c_void);
    cuModuleGetFunction: fn(*mut CUfunction, CUmodule, *const c_char);
    cuModuleUnload: fn(CUmodule);
    cuMemAlloc: fn(*mut CUdeviceptr, usize);
    cuMemFree: fn(CUdeviceptr);
    cuMemcpyHtoD: fn(CUdeviceptr, *const c_void, usize);
    cuMemcpyDtoH: fn(*mut c_void, CUdeviceptr, usize);
    cuMemcpyHtoDAsync: fn(CUdeviceptr, *const c_void, usize, CUstream);
    cuMemHostAlloc: fn(*mut *mut c_void, usize, c_uint);
    cuMemFreeHost: fn(*mut c_void);
    cuLaunchKernel: fn(CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream, *mut *mut c_void, *mut *mut c_void);
    cuStreamCreate: fn(*mut CUstream, c_uint);
    cuStreamSynchronize: fn(CUstream);
    cuStreamDestroy: fn(CUstream);
    cuEventCreate: fn(*mut CUevent, c_uint);
    cuEventRecord: fn(CUevent, CUstream);
    cuEventSynchronize: fn(CUevent);
    cuEventElapsedTime: fn(*mut f32, CUevent, CUevent);
    cuEventDestroy: fn(CUevent);
    cuGetErrorString: fn(CUresult, *mut *const c_char);
}

impl Api {
    /// Текст ошибки драйвера.
    pub fn error(&self, r: CUresult) -> String {
        let mut s: *const c_char = std::ptr::null();
        unsafe {
            if (self.cuGetErrorString)(r, &mut s) == SUCCESS && !s.is_null() {
                return format!("{} ({r})", CStr::from_ptr(s).to_string_lossy());
            }
        }
        format!("CUresult {r}")
    }

    pub fn check(&self, r: CUresult, what: &str) -> Result<(), String> {
        if r == SUCCESS {
            Ok(())
        } else {
            Err(format!("{what} failed: {}", self.error(r)))
        }
    }

    pub fn ok(&self, r: CUresult, what: &str) {
        self.check(r, what).unwrap_or_else(|e| panic!("{e}"));
    }

    /// Загружает модуль из fatbin; ошибка — с журналом компилятора драйвера (если дошло до PTX).
    pub fn load_module(&self, fatbin: &[u8]) -> Result<CUmodule, String> {
        let mut log = vec![0u8; 8192];
        let mut opts = [JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
        let mut vals = [log.as_mut_ptr() as *mut c_void, log.len() as *mut c_void];
        let mut m = std::ptr::null_mut();
        let r = unsafe { (self.cuModuleLoadDataEx)(&mut m, fatbin.as_ptr() as *const c_void, 2, opts.as_mut_ptr(), vals.as_mut_ptr()) };
        if r != SUCCESS {
            let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
            return Err(format!("cuModuleLoadDataEx: {}\n{}", self.error(r), String::from_utf8_lossy(&log[..end])));
        }
        Ok(m)
    }
}
