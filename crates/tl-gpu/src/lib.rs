//! tl-gpu: вычисления на видеокарте через Vulkan или CUDA, без сторонних библиотек.
//!
//! ```no_run
//! let gpu = tl_gpu::Gpu::new().unwrap();
//! let a = gpu.upload(&[1.0, 2.0]);
//! let b = gpu.upload(&[3.0, 4.0]);
//! let c = gpu.zeros(2);
//! let mut batch = gpu.batch();
//! batch.add(&a, &b, &c);
//! batch.submit();
//! assert_eq!(c.download(), vec![4.0, 6.0]);
//! ```
//!
//! Устройство:
//! - [`Gpu`] — видеокарта, очередь команд и готовые ядра (шейдеры);
//! - [`Buffer`] — массив f32 в видеопамяти;
//! - [`Batch`] — пакет запусков ядер: записывается целиком, отправляется одним разом
//!   и ждётся. Между запусками ставится барьер: следующее ядро видит результат предыдущего.
//!
//! Бэкенд — Vulkan (шейдеры `shaders/*.comp`, SPIR-V от glslc) или CUDA (`cuda/kernels.cu`,
//! fatbin от nvcc): там, где Vulkan в контейнере недоступен (Kaggle, Colab). Выбор —
//! `TL_GPU_BACKEND=vulkan|cuda`, по умолчанию Vulkan, а если его нет — CUDA.

mod cuda;
mod ops;
mod vk;

pub use ops::{embedding_index, scatter_index, AdamW, Binary, ScatterIndex, Side, Unary, IGNORE};

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_void, CStr};
use std::ptr::{null, null_mut};
use std::rc::Rc;

const ENTRY: &CStr = c"main";
/// Сколько запусков ядер помещается в один пакет (по набору дескрипторов на запуск).
const MAX_DISPATCHES: u32 = 4096;
/// Сколько рабочих групп умножения нужно, чтобы занять видеокарту (у GTX 1650 14 мультипроцессоров).
const SPLIT_K_GROUPS: usize = 48;
const MAX_BINDINGS: u32 = 8;

fn check(r: vk::Result, what: &str) -> Result<(), String> {
    if r == vk::SUCCESS {
        Ok(())
    } else {
        Err(format!("{what} failed: VkResult {r}"))
    }
}

fn ok(r: vk::Result, what: &str) {
    check(r, what).unwrap_or_else(|e| panic!("{e}"));
}

/// Устройство Vulkan.
struct VkDev {
    instance: vk::Instance,
    device: vk::Device,
    queue: vk::Queue,
    mem: vk::PhysicalDeviceMemoryProperties,
    cmd_pool: vk::CommandPool,
    /// [0] — для пакетов ядер, [1] — для копирования в видеопамять и обратно
    cmd: [vk::CommandBuffer; 2],
    fence: vk::Fence,
    desc_pool: vk::DescriptorPool,
    queries: Option<vk::QueryPool>,
    timestamp_ns: f64,
}

/// Устройство CUDA: контекст, поток (команды в нём выполняются по порядку — барьеры не нужны),
/// модуль с ядрами и события для замера времени.
struct CuDev {
    api: cuda::Api,
    dev: cuda::CUdevice,
    stream: cuda::CUstream,
    module: cuda::CUmodule,
    /// [0], [1] — начало и конец пакета, дальше — конец каждого запуска (профиль)
    events: Vec<cuda::CUevent>,
    total_mem: u64,
}

enum Dev {
    Vk(Box<VkDev>),
    Cu(Box<CuDev>),
}

/// Всё, что нужно буферам и ядрам для освобождения ресурсов; уничтожается последним.
struct Ctx {
    dev: Dev,
    /// Освобождённые буферы по (размеру в байтах, виду): выделение памяти в Vulkan дорогое,
    /// а формы тензоров на каждом шаге обучения одни и те же — буферы переиспользуются.
    pool: RefCell<HashMap<(u64, Kind), Vec<Raw>>>,
    /// Записывается пакет. Буферы из пула в это время могут быть заняты его командами,
    /// поэтому отдельные копирования (`write`, `download`) запрещены до отправки.
    busy: Cell<bool>,
    /// Сколько раз пул не нашёл буфер и память выделялась заново (vkAllocateMemory).
    allocations: Cell<u64>,
    /// Байт видеопамяти, выделенных и ещё не отданных драйверу (промежуточные буферы
    /// в памяти процессора не считаются).
    allocated: Cell<u64>,
    /// Байт в буферах, которые сейчас кому-то отданы (не в пуле), и наибольшее их число.
    in_use: Cell<u64>,
    peak_in_use: Cell<u64>,
    /// Делить ли длинное k в градиентах весов (split-K); `TL_SPLITK=0` — выключить, для сравнения.
    split_k: bool,
    /// Умножать в fp16, где это быстрее (см. [`Gpu::set_fp16`]).
    fp16: Cell<bool>,
    /// С `TL_GPU_PROFILE=1` — время видеокарты по ядрам: имя -> (секунды, запуски).
    profile: Option<RefCell<BTreeMap<&'static str, (f64, u64)>>>,
}

/// Вид буфера в пуле.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Device,
    Upload,
    Readback,
}

/// Буфер Vulkan с памятью; для промежуточных (staging) — ещё и отображённый указатель.
/// У CUDA: `buf` — адрес в видеопамяти, у промежуточных — только `ptr` (закреплённая память).
struct Raw {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    ptr: *mut c_void,
    bytes: u64,
}

impl Ctx {
    fn vk(&self) -> &VkDev {
        match &self.dev {
            Dev::Vk(v) => v,
            Dev::Cu(_) => unreachable!("Vulkan call on a CUDA device"),
        }
    }

    /// Буфер из пула или новый.
    fn take(&self, bytes: u64, kind: Kind) -> Result<Raw, String> {
        let raw = self.take_raw(bytes, kind)?;
        self.in_use.set(self.in_use.get() + bytes);
        self.peak_in_use.set(self.peak_in_use.get().max(self.in_use.get()));
        Ok(raw)
    }

    fn take_raw(&self, bytes: u64, kind: Kind) -> Result<Raw, String> {
        if let Some(raw) = self.pool.borrow_mut().get_mut(&(bytes, kind)).and_then(Vec::pop) {
            return Ok(raw);
        }
        self.allocations.set(self.allocations.get() + 1);
        if kind == Kind::Device {
            self.allocated.set(self.allocated.get() + bytes);
        }
        if std::env::var("TL_GPU_DEBUG").is_ok_and(|v| v == "alloc") {
            let what = match kind {
                Kind::Device => "device",
                Kind::Upload => "upload",
                Kind::Readback => "readback",
            };
            eprintln!("gpu alloc #{}: {what} {bytes} bytes", self.allocations.get());
        }
        if let Dev::Cu(cu) = &self.dev {
            let a = &cu.api;
            return if kind == Kind::Device {
                let mut p = 0;
                a.check(unsafe { (a.cuMemAlloc)(&mut p, bytes.max(4) as usize) }, "cuMemAlloc")
                    .map_err(|e| format!("out of GPU memory allocating {bytes} bytes ({e})"))?;
                Ok(Raw { buf: p, mem: 0, ptr: null_mut(), bytes })
            } else {
                // закреплённая память: асинхронное копирование в видеопамять идёт из неё напрямую
                let mut h = null_mut();
                a.check(unsafe { (a.cuMemHostAlloc)(&mut h, bytes.max(4) as usize, 0) }, "cuMemHostAlloc")?;
                Ok(Raw { buf: 0, mem: 0, ptr: h, bytes })
            };
        }
        let transfer = vk::BUFFER_USAGE_TRANSFER_SRC_BIT | vk::BUFFER_USAGE_TRANSFER_DST_BIT;
        let host = vk::MEMORY_PROPERTY_HOST_VISIBLE_BIT | vk::MEMORY_PROPERTY_HOST_COHERENT_BIT;
        let local = vk::MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        let (buf, mem) = match kind {
            Kind::Device => self.buffer(bytes, vk::BUFFER_USAGE_STORAGE_BUFFER_BIT | transfer, local, local)?,
            Kind::Upload => self.buffer(bytes, transfer, host, host)?,
            // процессор будет читать: нужна кэшируемая память, чтение некэшируемой в разы медленнее
            Kind::Readback => self.buffer(bytes, transfer, host | vk::MEMORY_PROPERTY_HOST_CACHED_BIT, host)?,
        };
        let mut ptr = null_mut();
        if kind != Kind::Device {
            ok(unsafe { vk::vkMapMemory(self.vk().device, mem, 0, u64::MAX, 0, &mut ptr) }, "vkMapMemory");
        }
        Ok(Raw { buf, mem, ptr, bytes })
    }

    fn give(&self, bytes: u64, kind: Kind, raw: Raw) {
        self.in_use.set(self.in_use.get().saturating_sub(bytes));
        self.pool.borrow_mut().entry((bytes, kind)).or_default().push(raw);
    }

    fn free(&self, raw: Raw) {
        // у буферов видеопамяти нет отображённого указателя
        if raw.ptr.is_null() {
            self.allocated.set(self.allocated.get().saturating_sub(raw.bytes));
        }
        match &self.dev {
            Dev::Cu(cu) => unsafe {
                if raw.ptr.is_null() {
                    (cu.api.cuMemFree)(raw.buf);
                } else {
                    (cu.api.cuMemFreeHost)(raw.ptr);
                }
            },
            Dev::Vk(v) => unsafe {
                if !raw.ptr.is_null() {
                    vk::vkUnmapMemory(v.device, raw.mem);
                }
                vk::vkDestroyBuffer(v.device, raw.buf, null());
                vk::vkFreeMemory(v.device, raw.mem, null());
            },
        }
    }

    /// Первый подходящий тип памяти с флагами `want`, а если такого нет — с `fallback`.
    fn memory_type(&self, bits: u32, want: u32, fallback: u32) -> u32 {
        let mem = &self.vk().mem;
        let find = |flags: u32| {
            (0..mem.memoryTypeCount).find(|&i| bits & (1 << i) != 0 && mem.memoryTypes[i as usize].propertyFlags & flags == flags)
        };
        find(want).or_else(|| find(fallback)).unwrap_or_else(|| panic!("no Vulkan memory type with flags {fallback:#x}"))
    }

    fn buffer(&self, bytes: u64, usage: u32, props: u32, fallback: u32) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let info = vk::BufferCreateInfo {
            sType: vk::STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            pNext: null(),
            flags: 0,
            size: bytes.max(4),
            usage,
            sharingMode: vk::SHARING_MODE_EXCLUSIVE,
            queueFamilyIndexCount: 0,
            pQueueFamilyIndices: null(),
        };
        let device = self.vk().device;
        unsafe {
            let mut buf = 0;
            ok(vk::vkCreateBuffer(device, &info, null(), &mut buf), "vkCreateBuffer");
            let mut req = vk::MemoryRequirements::default();
            vk::vkGetBufferMemoryRequirements(device, buf, &mut req);
            let alloc = vk::MemoryAllocateInfo {
                sType: vk::STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
                pNext: null(),
                allocationSize: req.size,
                memoryTypeIndex: self.memory_type(req.memoryTypeBits, props, fallback),
            };
            let mut mem = 0;
            let r = vk::vkAllocateMemory(device, &alloc, null(), &mut mem);
            if r != vk::SUCCESS {
                vk::vkDestroyBuffer(device, buf, null());
                return Err(format!("out of GPU memory allocating {bytes} bytes (VkResult {r})"));
            }
            ok(vk::vkBindBufferMemory(device, buf, mem, 0), "vkBindBufferMemory");
            Ok((buf, mem))
        }
    }

    fn begin(&self, cb: vk::CommandBuffer) {
        let info = vk::CommandBufferBeginInfo {
            sType: vk::STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            pNext: null(),
            flags: vk::COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            pInheritanceInfo: null(),
        };
        unsafe {
            ok(vk::vkResetCommandBuffer(cb, 0), "vkResetCommandBuffer");
            ok(vk::vkBeginCommandBuffer(cb, &info), "vkBeginCommandBuffer");
        }
    }

    /// Завершает запись, отправляет и ждёт окончания.
    fn submit_and_wait(&self, cb: vk::CommandBuffer) {
        let submit = vk::SubmitInfo {
            sType: vk::STRUCTURE_TYPE_SUBMIT_INFO,
            pNext: null(),
            waitSemaphoreCount: 0,
            pWaitSemaphores: null(),
            pWaitDstStageMask: null(),
            commandBufferCount: 1,
            pCommandBuffers: &cb,
            signalSemaphoreCount: 0,
            pSignalSemaphores: null(),
        };
        let v = self.vk();
        unsafe {
            ok(vk::vkEndCommandBuffer(cb), "vkEndCommandBuffer");
            ok(vk::vkResetFences(v.device, 1, &v.fence), "vkResetFences");
            ok(vk::vkQueueSubmit(v.queue, 1, &submit, v.fence), "vkQueueSubmit");
            ok(vk::vkWaitForFences(v.device, 1, &v.fence, 1, u64::MAX), "vkWaitForFences");
        }
    }

    /// Копирование между буферами одной отдельной отправкой.
    fn copy(&self, src: vk::Buffer, dst: vk::Buffer, bytes: u64) {
        let cb = self.vk().cmd[1];
        self.begin(cb);
        let region = vk::BufferCopy { srcOffset: 0, dstOffset: 0, size: bytes };
        unsafe { vk::vkCmdCopyBuffer(cb, src, dst, 1, &region) };
        self.submit_and_wait(cb);
    }
}

impl Drop for Ctx {
    fn drop(&mut self) {
        if let Dev::Cu(cu) = &self.dev {
            unsafe { (cu.api.cuStreamSynchronize)(cu.stream) };
        }
        for (_, raws) in self.pool.take() {
            raws.into_iter().for_each(|r| self.free(r));
        }
        match &self.dev {
            Dev::Cu(cu) => unsafe {
                let a = &cu.api;
                cu.events.iter().for_each(|&e| {
                    (a.cuEventDestroy)(e);
                });
                (a.cuModuleUnload)(cu.module);
                (a.cuStreamDestroy)(cu.stream);
                (a.cuDevicePrimaryCtxRelease)(cu.dev);
            },
            Dev::Vk(v) => unsafe {
                vk::vkDeviceWaitIdle(v.device);
                if let Some(q) = v.queries {
                    vk::vkDestroyQueryPool(v.device, q, null());
                }
                vk::vkDestroyDescriptorPool(v.device, v.desc_pool, null());
                vk::vkDestroyFence(v.device, v.fence, null());
                vk::vkDestroyCommandPool(v.device, v.cmd_pool, null());
                vk::vkDestroyDevice(v.device, null());
                vk::vkDestroyInstance(v.instance, null());
            },
        }
    }
}

/// Массив f32 в видеопамяти.
pub struct Buffer {
    ctx: Rc<Ctx>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    len: usize,
}

impl Buffer {
    fn bytes(len: usize) -> u64 {
        (len.max(1) * 4) as u64
    }
}

impl Buffer {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Записывает `data` в начало буфера.
    pub fn write(&self, data: &[f32]) {
        assert!(data.len() <= self.len, "writing {} floats into a buffer of {}", data.len(), self.len);
        assert!(!self.ctx.busy.get(), "Buffer::write while a batch is recorded: use Batch::upload");
        let bytes = (data.len() * 4) as u64;
        if bytes == 0 {
            return;
        }
        if let Dev::Cu(cu) = &self.ctx.dev {
            let a = &cu.api;
            a.ok(unsafe { (a.cuMemcpyHtoD)(self.buf, data.as_ptr() as *const c_void, bytes as usize) }, "cuMemcpyHtoD");
            return;
        }
        let staging = Staging::new(&self.ctx, bytes, false);
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), staging.ptr() as *mut f32, data.len()) };
        self.ctx.copy(staging.buf(), self.buf, bytes);
    }

    pub fn download(&self) -> Vec<f32> {
        assert!(!self.ctx.busy.get(), "Buffer::download while a batch is recorded: submit it first");
        let bytes = (self.len * 4) as u64;
        if bytes == 0 {
            return Vec::new();
        }
        if let Dev::Cu(cu) = &self.ctx.dev {
            let a = &cu.api;
            let mut out = vec![0.0f32; self.len];
            a.ok(unsafe { (a.cuMemcpyDtoH)(out.as_mut_ptr() as *mut c_void, self.buf, bytes as usize) }, "cuMemcpyDtoH");
            return out;
        }
        let staging = Staging::new(&self.ctx, bytes, true);
        self.ctx.copy(self.buf, staging.buf(), bytes);
        let mut out = vec![0.0; self.len];
        unsafe { std::ptr::copy_nonoverlapping(staging.ptr() as *const f32, out.as_mut_ptr(), self.len) };
        out
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        let raw = Raw { buf: self.buf, mem: self.mem, ptr: null_mut(), bytes: Buffer::bytes(self.len) };
        self.ctx.give(Buffer::bytes(self.len), Kind::Device, raw);
    }
}

/// Временный буфер в памяти, видимой процессору: через него данные идут в видеопамять и обратно.
struct Staging<'a> {
    ctx: &'a Ctx,
    bytes: u64,
    kind: Kind,
    raw: Option<Raw>,
}

impl<'a> Staging<'a> {
    fn new(ctx: &'a Ctx, bytes: u64, readback: bool) -> Staging<'a> {
        let kind = if readback { Kind::Readback } else { Kind::Upload };
        let bytes = bytes.max(4);
        Staging { ctx, bytes, kind, raw: Some(ctx.take(bytes, kind).unwrap_or_else(|e| panic!("{e}"))) }
    }

    fn buf(&self) -> vk::Buffer {
        self.raw.as_ref().unwrap().buf
    }

    fn ptr(&self) -> *mut c_void {
        self.raw.as_ref().unwrap().ptr
    }
}

impl Drop for Staging<'_> {
    fn drop(&mut self) {
        self.ctx.give(self.bytes, self.kind, self.raw.take().unwrap());
    }
}

/// Скомпилированный шейдер с раскладкой: `bindings` буферов и `push` слов параметров.
/// У CUDA — функция модуля и размер блока (как local_size у шейдера).
pub struct Kernel {
    ctx: Rc<Ctx>,
    module: vk::ShaderModule,
    set_layout: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    func: cuda::CUfunction,
    block: [u32; 3],
    bindings: u32,
    push: u32,
    /// Имя для профиля (`TL_GPU_PROFILE`).
    name: &'static str,
}

/// Параметры ядра CUDA — одной структурой: адреса буферов и слова push-констант, как у шейдера.
#[repr(C)]
struct CuArgs {
    bufs: [u64; MAX_BINDINGS as usize],
    push: [u32; MAX_PUSH],
}
const MAX_PUSH: usize = 16;

impl Kernel {
    /// Ядро CUDA `func` из модуля (имя функции в cuda/kernels.cu), блок `block` потоков.
    fn cuda(ctx: &Rc<Ctx>, func: &str, block: [u32; 3], bindings: u32, push: u32, name: &'static str) -> Result<Kernel, String> {
        let Dev::Cu(cu) = &ctx.dev else { unreachable!() };
        assert!(bindings <= MAX_BINDINGS && push as usize <= MAX_PUSH);
        let mut f = null_mut();
        let cname = std::ffi::CString::new(func).unwrap();
        cu.api.check(unsafe { (cu.api.cuModuleGetFunction)(&mut f, cu.module, cname.as_ptr()) }, &format!("kernel {func}"))?;
        Ok(Kernel { ctx: ctx.clone(), module: 0, set_layout: 0, layout: 0, pipeline: 0, func: f, block, bindings, push, name })
    }

    fn new(ctx: &Rc<Ctx>, spirv: &[u8], bindings: u32, push: u32, name: &'static str) -> Result<Kernel, String> {
        assert!(spirv.len().is_multiple_of(4) && bindings <= MAX_BINDINGS);
        // SPIR-V — массив u32; include_bytes! не гарантирует выравнивание, поэтому копия
        let code: Vec<u32> = spirv.as_chunks::<4>().0.iter().map(|w| u32::from_le_bytes(*w)).collect();
        let d = ctx.vk().device;
        unsafe {
            let info = vk::ShaderModuleCreateInfo {
                sType: vk::STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                pNext: null(),
                flags: 0,
                codeSize: spirv.len(),
                pCode: code.as_ptr(),
            };
            let mut module = 0;
            check(vk::vkCreateShaderModule(d, &info, null(), &mut module), "vkCreateShaderModule")?;

            let binds: Vec<vk::DescriptorSetLayoutBinding> = (0..bindings)
                .map(|i| vk::DescriptorSetLayoutBinding {
                    binding: i,
                    descriptorType: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    descriptorCount: 1,
                    stageFlags: vk::SHADER_STAGE_COMPUTE_BIT,
                    pImmutableSamplers: null(),
                })
                .collect();
            let info = vk::DescriptorSetLayoutCreateInfo {
                sType: vk::STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                pNext: null(),
                flags: 0,
                bindingCount: bindings,
                pBindings: binds.as_ptr(),
            };
            let mut set_layout = 0;
            check(vk::vkCreateDescriptorSetLayout(d, &info, null(), &mut set_layout), "vkCreateDescriptorSetLayout")?;

            let range = vk::PushConstantRange { stageFlags: vk::SHADER_STAGE_COMPUTE_BIT, offset: 0, size: push * 4 };
            let info = vk::PipelineLayoutCreateInfo {
                sType: vk::STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
                pNext: null(),
                flags: 0,
                setLayoutCount: 1,
                pSetLayouts: &set_layout,
                pushConstantRangeCount: (push > 0) as u32,
                pPushConstantRanges: &range,
            };
            let mut layout = 0;
            check(vk::vkCreatePipelineLayout(d, &info, null(), &mut layout), "vkCreatePipelineLayout")?;

            let info = vk::ComputePipelineCreateInfo {
                sType: vk::STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                pNext: null(),
                flags: 0,
                stage: vk::PipelineShaderStageCreateInfo {
                    sType: vk::STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                    pNext: null(),
                    flags: 0,
                    stage: vk::SHADER_STAGE_COMPUTE_BIT,
                    module,
                    pName: ENTRY.as_ptr(),
                    pSpecializationInfo: null(),
                },
                layout,
                basePipelineHandle: 0,
                basePipelineIndex: -1,
            };
            let mut pipeline = 0;
            check(vk::vkCreateComputePipelines(d, 0, 1, &info, null(), &mut pipeline), "vkCreateComputePipelines")?;
            Ok(Kernel { ctx: ctx.clone(), module, set_layout, layout, pipeline, func: null_mut(), block: [0; 3], bindings, push, name })
        }
    }
}

impl Drop for Kernel {
    fn drop(&mut self) {
        // у CUDA функции принадлежат модулю: выгружаются вместе с ним
        let Dev::Vk(v) = &self.ctx.dev else { return };
        let d = v.device;
        unsafe {
            vk::vkDestroyPipeline(d, self.pipeline, null());
            vk::vkDestroyPipelineLayout(d, self.layout, null());
            vk::vkDestroyDescriptorSetLayout(d, self.set_layout, null());
            vk::vkDestroyShaderModule(d, self.module, null());
        }
    }
}

/// Готовые ядра: имя поля — имя шейдера в shaders/ (или варианта из build.rs).
macro_rules! kernels {
    ($($name:ident: $file:literal, $bindings:expr, $push:expr;)*) => {
        struct Kernels {
            $($name: Kernel,)*
        }

        impl Kernels {
            fn new(ctx: &Rc<Ctx>) -> Result<Kernels, String> {
                Ok(Kernels {
                    $($name: match ctx.dev {
                        Dev::Vk(_) => Kernel::new(ctx, include_bytes!(concat!(env!("OUT_DIR"), "/", $file, ".spv")), $bindings, $push, stringify!($name))?,
                        Dev::Cu(_) => {
                            let (func, block) = cuda_kernel(stringify!($name));
                            Kernel::cuda(ctx, func, block, $bindings, $push, stringify!($name))?
                        }
                    },)*
                })
            }
        }
    };
}

kernels! {
    add: "add", 3, 1;
    gemm64: "gemm", 3, 7;
    gemm128: "gemm128", 3, 7;
    gemm128v4: "gemm128v4", 3, 7;
    unary: "unary", 2, 3;
    unary_grad: "unary_grad", 4, 4;
    binary: "binary", 3, 14;
    binary_grad: "binary_grad", 4, 15;
    binary_grad_red: "binary_grad_red", 4, 15;
    sum_slices: "sum_slices", 2, 3;
    permute: "permute", 2, 10;
    expand_rows: "expand_rows", 2, 3;
    sum_rows: "sum_rows", 2, 4;
    softmax: "softmax", 2, 2;
    softmax_grad: "softmax_grad", 3, 3;
    cross_entropy: "cross_entropy", 4, 2;
    cross_entropy_grad: "cross_entropy_grad", 5, 4;
    embedding: "embedding", 3, 2;
    embedding_grad: "embedding_grad", 4, 3;
    adamw: "adamw", 4, 9;
    scatter_cols: "scatter_cols", 5, 5;
    scatter_cols_grad: "scatter_cols_grad", 3, 5;
    pointer_mix: "pointer_mix", 4, 3;
    pointer_mix_grad: "pointer_mix_grad", 7, 4;
    fill: "fill", 1, 2;
    causal_softmax: "causal_softmax", 2, 3;
    causal_softmax_grad: "causal_softmax_grad", 3, 4;
    rms_norm: "rms_norm", 4, 3;
    rms_norm_grad: "rms_norm_grad", 5, 3;
    rms_norm_grad_gamma: "rms_norm_grad_gamma", 4, 3;
    col_sum: "col_sum", 2, 3;
    rope: "rope", 4, 7;
    silu_mul: "silu_mul", 4, 3;
    silu_mul_grad: "silu_mul_grad", 5, 3;
    write_rows: "write_rows", 3, 5;
    attn_decode: "attn_decode", 5, 6;
    repeat_kv: "repeat_kv", 2, 3;
    repeat_kv_grad: "repeat_kv_grad", 2, 4;
    flash_attn_causal: "flash_attn_causal", 4, 6;
    flash_attn_causal_grad: "flash_attn_causal_grad", 8, 6;
}

/// Функция CUDA и её блок для ядра `name`: у всех вариантов умножения — одно ядро `gemm`
/// (плитка [`CUDA_GEMM_TILE`]), у остальных — то же имя и 256 потоков, как local_size шейдеров.
fn cuda_kernel(name: &str) -> (&str, [u32; 3]) {
    if name.starts_with("gemm") {
        ("gemm", [16, 16, 1])
    } else {
        (name, [256, 1, 1])
    }
}

/// Плитка результата на блок у ядра умножения CUDA.
const CUDA_GEMM_TILE: usize = 64;

/// Вариант ядра умножения матриц: размер плитки результата на рабочую группу.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tile {
    /// Выбрать по размерам.
    Auto,
    /// 64×64, поток считает 4×4.
    T64,
    /// 128×128, поток считает 8×8: быстрее, если плиток хватает на всю видеокарту.
    T128,
    /// 128×128 с чтением по 4 числа; только если m, k, n кратны 4.
    T128V4,
    /// Как T128V4, но арифметика fp16 (см. [`Gpu::has_fp16`]); память по-прежнему fp32.
    T128H,
}

/// Видеокарта.
pub struct Gpu {
    // ядра объявлены раньше ctx, чтобы уничтожаться раньше устройства
    kernels: Kernels,
    /// Умножение с арифметикой fp16 (если видеокарта умеет), см. `gemm.comp` с HALF.
    gemm_f16: Option<Kernel>,
    /// Узкие плитки fp16: 128×64 (n ≤ 64) и 64×128 (m ≤ 64).
    gemm_f16_n64: Option<Kernel>,
    gemm_f16_m64: Option<Kernel>,
    ctx: Rc<Ctx>,
    name: String,
}

impl Gpu {
    /// Видеокарта: `TL_GPU_BACKEND=vulkan|cuda`, по умолчанию Vulkan, а если его нет
    /// (контейнер без графической части драйвера) — CUDA.
    pub fn new() -> Result<Gpu, String> {
        match std::env::var("TL_GPU_BACKEND").as_deref() {
            Ok("cuda") => Gpu::new_cuda(),
            Ok("vulkan") => Gpu::new_vulkan(),
            _ => Gpu::new_vulkan().or_else(|v| Gpu::new_cuda().map_err(|c| format!("Vulkan: {v}; CUDA: {c}"))),
        }
    }

    /// Первая видеокарта NVIDIA через драйвер CUDA; ядра — fatbin из cuda/kernels.cu.
    pub fn new_cuda() -> Result<Gpu, String> {
        const FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin"));
        if FATBIN.is_empty() {
            return Err("built without nvcc: no CUDA kernels".into());
        }
        let api = cuda::Api::load().ok_or("no CUDA driver (libcuda.so)")?;
        unsafe {
            let a = &api;
            a.check((a.cuInit)(0), "cuInit")?;
            let mut count = 0;
            a.check((a.cuDeviceGetCount)(&mut count), "cuDeviceGetCount")?;
            if count == 0 {
                return Err("no CUDA devices".into());
            }
            let mut dev = 0;
            a.check((a.cuDeviceGet)(&mut dev, 0), "cuDeviceGet")?;
            let mut buf = [0 as std::ffi::c_char; 256];
            a.check((a.cuDeviceGetName)(buf.as_mut_ptr(), 256, dev), "cuDeviceGetName")?;
            let (mut major, mut minor) = (0, 0);
            a.check((a.cuDeviceGetAttribute)(&mut major, cuda::ATTR_CC_MAJOR, dev), "cuDeviceGetAttribute")?;
            a.check((a.cuDeviceGetAttribute)(&mut minor, cuda::ATTR_CC_MINOR, dev), "cuDeviceGetAttribute")?;
            // в имени — что это CUDA и какое поколение карты (sm_75 у Turing: GTX 1650, T4)
            let name = format!("{} (CUDA sm_{major}{minor})", CStr::from_ptr(buf.as_ptr()).to_string_lossy());
            let mut total = 0usize;
            a.check((a.cuDeviceTotalMem)(&mut total, dev), "cuDeviceTotalMem")?;
            let mut ctx = null_mut();
            a.check((a.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            a.check((a.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
            let module = a.load_module(FATBIN)?;
            let mut stream = null_mut();
            a.check((a.cuStreamCreate)(&mut stream, 0), "cuStreamCreate")?;
            let profile = std::env::var("TL_GPU_PROFILE").is_ok_and(|v| v != "0");
            let n_events = if profile { 2 + MAX_DISPATCHES as usize } else { 2 };
            let mut events = Vec::with_capacity(n_events);
            for _ in 0..n_events {
                let mut e = null_mut();
                a.check((a.cuEventCreate)(&mut e, 0), "cuEventCreate")?;
                events.push(e);
            }
            let ctx = Rc::new(Ctx {
                dev: Dev::Cu(Box::new(CuDev { api, dev, stream, module, events, total_mem: total as u64 })),
                pool: RefCell::new(HashMap::new()),
                allocations: Cell::new(0),
                allocated: Cell::new(0),
                in_use: Cell::new(0),
                peak_in_use: Cell::new(0),
                split_k: std::env::var("TL_SPLITK").map_or(true, |v| v != "0"),
                fp16: Cell::new(false),
                profile: profile.then(|| RefCell::new(BTreeMap::new())),
                busy: Cell::new(false),
            });
            let kernels = Kernels::new(&ctx)?;
            // fp16-умножение — на тензорных ядрах (gemm_tc, плитка 128×128); TL_FP16=0 — без него
            let fp16 = std::env::var("TL_FP16").map_or(true, |v| v != "0");
            let gemm_f16 = if fp16 { Some(Kernel::cuda(&ctx, "gemm_tc", [256, 1, 1], 3, 7, "gemm_tc")?) } else { None };
            Ok(Gpu { kernels, gemm_f16, gemm_f16_n64: None, gemm_f16_m64: None, ctx, name })
        }
    }

    /// Берёт первую дискретную видеокарту (иначе встроенную, иначе любое устройство Vulkan).
    pub fn new_vulkan() -> Result<Gpu, String> {
        unsafe {
            let app = vk::ApplicationInfo {
                sType: vk::STRUCTURE_TYPE_APPLICATION_INFO,
                pNext: null(),
                pApplicationName: c"tinyllm".as_ptr(),
                applicationVersion: 0,
                pEngineName: c"tl-gpu".as_ptr(),
                engineVersion: 0,
                apiVersion: vk::API_VERSION_1_1,
            };
            let info = vk::InstanceCreateInfo {
                sType: vk::STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                pNext: null(),
                flags: 0,
                pApplicationInfo: &app,
                enabledLayerCount: 0,
                ppEnabledLayerNames: null(),
                enabledExtensionCount: 0,
                ppEnabledExtensionNames: null(),
            };
            let mut instance = null_mut();
            check(vk::vkCreateInstance(&info, null(), &mut instance), "vkCreateInstance")?;

            let mut count = 0;
            vk::vkEnumeratePhysicalDevices(instance, &mut count, null_mut());
            let mut pds = vec![null_mut(); count as usize];
            vk::vkEnumeratePhysicalDevices(instance, &mut count, pds.as_mut_ptr());
            let props: Vec<Box<vk::PhysicalDeviceProperties>> = pds
                .iter()
                .map(|&pd| {
                    let mut p: Box<vk::PhysicalDeviceProperties> = Box::new(std::mem::zeroed());
                    vk::vkGetPhysicalDeviceProperties(pd, &mut *p);
                    p
                })
                .collect();
            let rank = |t: u32| match t {
                vk::PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 0,
                vk::PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 1,
                _ => 2,
            };
            let Some(best) = (0..pds.len()).min_by_key(|&i| rank(props[i].deviceType)) else {
                vk::vkDestroyInstance(instance, null());
                return Err("no Vulkan devices".into());
            };
            let pd = pds[best];
            let p = &props[best];
            let name = CStr::from_ptr(p.deviceName.as_ptr()).to_string_lossy().into_owned();

            let mut count = 0;
            vk::vkGetPhysicalDeviceQueueFamilyProperties(pd, &mut count, null_mut());
            let mut families = vec![vk::QueueFamilyProperties::default(); count as usize];
            vk::vkGetPhysicalDeviceQueueFamilyProperties(pd, &mut count, families.as_mut_ptr());
            let family = families
                .iter()
                .position(|f| f.queueFlags & vk::QUEUE_COMPUTE_BIT != 0)
                .ok_or("no compute queue")? as u32;
            let timestamps = families[family as usize].timestampValidBits > 0;

            let priority = 1.0f32;
            let qinfo = vk::DeviceQueueCreateInfo {
                sType: vk::STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
                pNext: null(),
                flags: 0,
                queueFamilyIndex: family,
                queueCount: 1,
                pQueuePriorities: &priority,
            };
            // арифметика fp16 в шейдерах (VK_KHR_shader_float16_int8): у Turing — вдвое быстрее fp32
            // на парах чисел. Нет её — ядра fp16 просто не создаются
            let mut atomic_float = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT {
                sType: vk::STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
                pNext: null_mut(),
                shaderBufferFloat32Atomics: 0,
                shaderBufferFloat32AtomicAdd: 0,
                shaderBufferFloat64Atomics: 0,
                shaderBufferFloat64AtomicAdd: 0,
                shaderSharedFloat32Atomics: 0,
                shaderSharedFloat32AtomicAdd: 0,
                shaderSharedFloat64Atomics: 0,
                shaderSharedFloat64AtomicAdd: 0,
                shaderImageFloat32Atomics: 0,
                shaderImageFloat32AtomicAdd: 0,
                sparseImageFloat32Atomics: 0,
                sparseImageFloat32AtomicAdd: 0,
            };
            let mut f16 = vk::PhysicalDeviceShaderFloat16Int8Features {
                sType: vk::STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                pNext: &mut atomic_float as *mut _ as *mut c_void,
                shaderFloat16: 0,
                shaderInt8: 0,
            };
            let mut features = vk::PhysicalDeviceFeatures2 {
                sType: vk::STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
                pNext: &mut f16 as *mut _ as *mut c_void,
                features: [0; 55],
            };
            vk::vkGetPhysicalDeviceFeatures2(pd, &mut features);
            let fp16 = f16.shaderFloat16 != 0 && std::env::var("TL_FP16").map_or(true, |v| v != "0");
            let has_atomic = atomic_float.shaderBufferFloat32AtomicAdd != 0;

            let mut ext: Vec<*const i8> = Vec::new();
            if fp16 {
                ext.push(c"VK_KHR_shader_float16_int8".as_ptr());
            }
            if has_atomic {
                ext.push(c"VK_EXT_shader_atomic_float".as_ptr());
            }

            let enable_f16 = vk::PhysicalDeviceShaderFloat16Int8Features {
                sType: vk::STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
                pNext: null_mut(),
                shaderFloat16: 1,
                shaderInt8: 0,
            };
            let enable_atomic = vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT {
                sType: vk::STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT,
                pNext: if fp16 { &enable_f16 as *const _ as *mut c_void } else { null_mut() },
                shaderBufferFloat32Atomics: 0,
                shaderBufferFloat32AtomicAdd: 1,
                shaderBufferFloat64Atomics: 0,
                shaderBufferFloat64AtomicAdd: 0,
                shaderSharedFloat32Atomics: 0,
                shaderSharedFloat32AtomicAdd: 0,
                shaderSharedFloat64Atomics: 0,
                shaderSharedFloat64AtomicAdd: 0,
                shaderImageFloat32Atomics: 0,
                shaderImageFloat32AtomicAdd: 0,
                sparseImageFloat32Atomics: 0,
                sparseImageFloat32AtomicAdd: 0,
            };

            let p_next = if has_atomic {
                &enable_atomic as *const _ as *const c_void
            } else if fp16 {
                &enable_f16 as *const _ as *const c_void
            } else {
                null()
            };

            let dinfo = vk::DeviceCreateInfo {
                sType: vk::STRUCTURE_TYPE_DEVICE_CREATE_INFO,
                pNext: p_next,
                flags: 0,
                queueCreateInfoCount: 1,
                pQueueCreateInfos: &qinfo,
                enabledLayerCount: 0,
                ppEnabledLayerNames: null(),
                enabledExtensionCount: ext.len() as u32,
                ppEnabledExtensionNames: if ext.is_empty() { null() } else { ext.as_ptr() },
                pEnabledFeatures: null(),
            };
            let mut device = null_mut();
            check(vk::vkCreateDevice(pd, &dinfo, null(), &mut device), "vkCreateDevice")?;
            let mut queue = null_mut();
            vk::vkGetDeviceQueue(device, family, 0, &mut queue);
            let mut mem: vk::PhysicalDeviceMemoryProperties = std::mem::zeroed();
            vk::vkGetPhysicalDeviceMemoryProperties(pd, &mut mem);

            let info = vk::CommandPoolCreateInfo {
                sType: vk::STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                pNext: null(),
                flags: vk::COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
                queueFamilyIndex: family,
            };
            let mut cmd_pool = 0;
            check(vk::vkCreateCommandPool(device, &info, null(), &mut cmd_pool), "vkCreateCommandPool")?;
            let info = vk::CommandBufferAllocateInfo {
                sType: vk::STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
                pNext: null(),
                commandPool: cmd_pool,
                level: vk::COMMAND_BUFFER_LEVEL_PRIMARY,
                commandBufferCount: 2,
            };
            let mut cmd = [null_mut(); 2];
            check(vk::vkAllocateCommandBuffers(device, &info, cmd.as_mut_ptr()), "vkAllocateCommandBuffers")?;

            let info = vk::FenceCreateInfo { sType: vk::STRUCTURE_TYPE_FENCE_CREATE_INFO, pNext: null(), flags: 0 };
            let mut fence = 0;
            check(vk::vkCreateFence(device, &info, null(), &mut fence), "vkCreateFence")?;

            let size = vk::DescriptorPoolSize {
                ty: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptorCount: MAX_DISPATCHES * MAX_BINDINGS,
            };
            let info = vk::DescriptorPoolCreateInfo {
                sType: vk::STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                pNext: null(),
                flags: 0,
                maxSets: MAX_DISPATCHES,
                poolSizeCount: 1,
                pPoolSizes: &size,
            };
            let mut desc_pool = 0;
            check(vk::vkCreateDescriptorPool(device, &info, null(), &mut desc_pool), "vkCreateDescriptorPool")?;

            let queries = if timestamps {
                let info = vk::QueryPoolCreateInfo {
                    sType: vk::STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                    pNext: null(),
                    flags: 0,
                    queryType: vk::QUERY_TYPE_TIMESTAMP,
                    // 0 и 1 — начало и конец пакета, дальше — конец каждого запуска (профиль)
                    queryCount: 2 + MAX_DISPATCHES,
                    pipelineStatistics: 0,
                };
                let mut q = 0;
                check(vk::vkCreateQueryPool(device, &info, null(), &mut q), "vkCreateQueryPool")?;
                Some(q)
            } else {
                None
            };

            let ctx = Rc::new(Ctx {
                dev: Dev::Vk(Box::new(VkDev {
                    instance,
                    device,
                    queue,
                    mem,
                    cmd_pool,
                    cmd,
                    fence,
                    desc_pool,
                    queries,
                    timestamp_ns: p.limits.timestamp_period() as f64,
                })),
                pool: RefCell::new(HashMap::new()),
                allocations: Cell::new(0),
                allocated: Cell::new(0),
                in_use: Cell::new(0),
                peak_in_use: Cell::new(0),
                split_k: std::env::var("TL_SPLITK").map_or(true, |v| v != "0"),
                fp16: Cell::new(false),
                profile: (std::env::var("TL_GPU_PROFILE").is_ok_and(|v| v != "0") && queries.is_some())
                    .then(|| RefCell::new(BTreeMap::new())),
                busy: Cell::new(false),
            });
            let kernels = Kernels::new(&ctx)?;
            let gemm_f16 = if fp16 {
                let spv = include_bytes!(concat!(env!("OUT_DIR"), "/gemm128h.spv"));
                Some(Kernel::new(&ctx, spv, 3, 7, "gemm128h")?)
            } else {
                None
            };
            let narrow = |file: &[u8], name: &'static str| -> Result<Option<Kernel>, String> {
                Ok(if fp16 { Some(Kernel::new(&ctx, file, 3, 7, name)?) } else { None })
            };
            let gemm_f16_n64 = narrow(include_bytes!(concat!(env!("OUT_DIR"), "/gemm128x64h.spv")), "gemm128x64h")?;
            let gemm_f16_m64 = narrow(include_bytes!(concat!(env!("OUT_DIR"), "/gemm64x128h.spv")), "gemm64x128h")?;
            Ok(Gpu { kernels, gemm_f16, gemm_f16_n64, gemm_f16_m64, ctx, name })
        }
    }

    /// Есть ли арифметика fp16 (ядро [`Tile::T128H`]).
    pub fn has_fp16(&self) -> bool {
        self.gemm_f16.is_some()
    }

    /// Умножать матрицы в fp16, где это быстрее (k ≥ 64, размеры кратны 4). Числа в памяти
    /// остаются fp32; маленькие (< 6e-5) теряют точность, поэтому при обучении градиенты
    /// нужно масштабировать (loss scaling). Возвращает, включено ли.
    pub fn set_fp16(&self, on: bool) -> bool {
        self.ctx.fp16.set(on && self.has_fp16());
        self.ctx.fp16.get()
    }

    /// Название устройства, например «NVIDIA GeForce GTX 1650».
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Буфер из `len` чисел в видеопамяти, содержимое не определено.
    pub fn alloc(&self, len: usize) -> Buffer {
        self.try_alloc(len).unwrap_or_else(|e| panic!("{e}"))
    }

    /// Как `alloc`, но нехватка видеопамяти — ошибка, а не паника: вызывающий может
    /// освободить пул ([`Gpu::trim`]) и попробовать снова.
    pub fn try_alloc(&self, len: usize) -> Result<Buffer, String> {
        let raw = self.ctx.take(Buffer::bytes(len), Kind::Device)?;
        Ok(Buffer { ctx: self.ctx.clone(), buf: raw.buf, mem: raw.mem, len })
    }

    pub fn zeros(&self, len: usize) -> Buffer {
        let b = self.alloc(len);
        b.write(&vec![0.0; len]);
        b
    }

    pub fn upload(&self, data: &[f32]) -> Buffer {
        let b = self.alloc(data.len());
        b.write(data);
        b
    }

    /// Целые числа (индексы токенов, цели): в буфере лежат их биты, шейдер читает их как uint.
    pub fn upload_u32(&self, data: &[u32]) -> Buffer {
        let bits: Vec<f32> = data.iter().map(|&u| f32::from_bits(u)).collect();
        self.upload(&bits)
    }

    /// Ядро из своего SPIR-V: `bindings` буферов (binding 0…), `push` слов u32 параметров.
    /// Только на Vulkan.
    pub fn kernel(&self, spirv: &[u8], bindings: u32, push: u32) -> Result<Kernel, String> {
        match self.ctx.dev {
            Dev::Vk(_) => Kernel::new(&self.ctx, spirv, bindings, push, "custom"),
            Dev::Cu(_) => Err("custom SPIR-V kernels need the Vulkan backend".into()),
        }
    }

    /// Бэкенд: "vulkan" или "cuda".
    pub fn backend(&self) -> &'static str {
        match self.ctx.dev {
            Dev::Vk(_) => "vulkan",
            Dev::Cu(_) => "cuda",
        }
    }

    /// Время видеокарты по ядрам с `TL_GPU_PROFILE=1`: (имя, секунды, запуски), дольше — первыми.
    /// Без переменной — пусто.
    pub fn kernel_profile(&self) -> Vec<(&'static str, f64, u64)> {
        let Some(p) = &self.ctx.profile else { return Vec::new() };
        let mut v: Vec<_> = p.borrow().iter().map(|(&k, &(s, n))| (k, s, n)).collect();
        v.sort_by(|a, b| b.1.total_cmp(&a.1));
        v
    }

    pub fn reset_kernel_profile(&self) {
        if let Some(p) = &self.ctx.profile {
            p.borrow_mut().clear();
        }
    }

    /// Размер видеопамяти (самая большая куча DEVICE_LOCAL), байт.
    pub fn vram_bytes(&self) -> u64 {
        let m = match &self.ctx.dev {
            Dev::Cu(cu) => return cu.total_mem,
            Dev::Vk(v) => &v.mem,
        };
        (0..m.memoryHeapCount as usize).filter(|&i| m.memoryHeaps[i].flags & 1 != 0).map(|i| m.memoryHeaps[i].size).max().unwrap_or(0)
    }

    /// Освобождает простаивающие в пуле буферы, самые большие первыми, пока выделенного
    /// у драйвера не станет не больше `target` байт. Не во время записи пакета: его команды
    /// могут ссылаться на буферы, уже вернувшиеся в пул.
    pub fn release_to(&self, target: u64) {
        assert!(!self.ctx.busy.get(), "release_to() while a batch is being recorded");
        let mut pool = self.ctx.pool.borrow_mut();
        let mut keys: Vec<(u64, Kind)> = pool.iter().filter(|(_, v)| !v.is_empty()).map(|(k, _)| *k).collect();
        keys.sort_by_key(|k| std::cmp::Reverse(k.0));
        for key in keys {
            while self.ctx.allocated.get() > target {
                let Some(raw) = pool.get_mut(&key).and_then(Vec::pop) else { break };
                self.ctx.free(raw);
            }
        }
    }

    /// Сколько байт видеопамяти выделено у драйвера сейчас (живые буферы и лежащие в пуле).
    pub fn allocated_bytes(&self) -> u64 {
        self.ctx.allocated.get()
    }

    /// Наибольшее число байт, отданных буферам одновременно (с последнего [`Gpu::reset_peak`]).
    pub fn peak_bytes(&self) -> u64 {
        self.ctx.peak_in_use.get()
    }

    pub fn reset_peak(&self) {
        self.ctx.peak_in_use.set(self.ctx.in_use.get());
    }

    /// Сколько байт лежит в пуле без дела.
    pub fn pooled_bytes(&self) -> u64 {
        self.ctx.pool.borrow().values().flatten().map(|r| r.bytes).sum()
    }

    /// Сколько раз память выделялась заново (пул не нашёл готового буфера).
    pub fn allocations(&self) -> u64 {
        self.ctx.allocations.get()
    }

    /// Освобождает память буферов, лежащих в пуле без дела. Не во время записи пакета:
    /// его команды могут ссылаться на буферы, уже вернувшиеся в пул.
    pub fn trim(&self) {
        assert!(!self.ctx.busy.get(), "trim() while a batch is being recorded");
        for (_, raws) in self.ctx.pool.take() {
            raws.into_iter().for_each(|r| self.ctx.free(r));
        }
    }

    /// Начинает пакет запусков. Пакет за раз может быть только один.
    pub fn batch(&self) -> Batch<'_> {
        assert!(!self.ctx.busy.replace(true), "another batch is being recorded");
        match &self.ctx.dev {
            Dev::Cu(cu) => {
                let a = &cu.api;
                a.ok(unsafe { (a.cuEventRecord)(cu.events[0], cu.stream) }, "cuEventRecord");
            }
            Dev::Vk(v) => {
                ok(unsafe { vk::vkResetDescriptorPool(v.device, v.desc_pool, 0) }, "vkResetDescriptorPool");
                let cb = v.cmd[0];
                self.ctx.begin(cb);
                if let Some(q) = v.queries {
                    unsafe {
                        vk::vkCmdResetQueryPool(cb, q, 0, 2 + MAX_DISPATCHES);
                        vk::vkCmdWriteTimestamp(cb, vk::PIPELINE_STAGE_TOP_OF_PIPE_BIT, q, 0);
                    }
                }
            }
        }
        Batch { gpu: self, dispatches: 0, commands: 0, staged: Vec::new(), names: Vec::new(), temps: Vec::new(), label: None }
    }
}

/// Крупная плитка выгоднее, пока рабочих групп хватает, чтобы занять всю видеокарту
/// (на GTX 1650 — 14 мультипроцессоров; даже 32 плитки 128×128 обгоняют 128 плиток 64×64).
/// Чтение по 4 числа ещё +3–4%, когда размеры позволяют.
fn auto_tile(batch: usize, m: usize, k: usize, n: usize) -> Tile {
    if batch * m.div_ceil(128) * n.div_ceil(128) < 16 {
        Tile::T64
    } else if m.is_multiple_of(4) && k.is_multiple_of(4) && n.is_multiple_of(4) {
        Tile::T128V4
    } else {
        Tile::T128
    }
}

/// Записываемый пакет запусков ядер. Ничего не выполняется до [`Batch::submit`].
///
/// Команды выполняются строго по порядку (между ними барьеры), поэтому буфер, вернувшийся
/// в пул после своей последней команды, можно сразу отдать следующей: она начнётся позже.
pub struct Batch<'a> {
    gpu: &'a Gpu,
    dispatches: u32,
    /// Записанных команд всего (запуски и копирования).
    commands: u32,
    /// Промежуточные буферы загрузок: вернутся в пул после выполнения пакета.
    staged: Vec<(u64, Raw)>,
    /// Ядра по порядку запуска (только при профилировании).
    names: Vec<&'static str>,
    /// Временные буферы самого пакета (частичные произведения split-K): живут до его конца.
    temps: Vec<Buffer>,
    /// Имя следующего запуска в профиле вместо имени ядра.
    label: Option<&'static str>,
}

impl Batch<'_> {
    /// Сколько запусков ядер уже записано (в пакет помещается не больше 4096).
    pub fn len(&self) -> usize {
        self.dispatches as usize
    }

    pub fn is_empty(&self) -> bool {
        self.dispatches == 0
    }

    /// Временный буфер для промежуточных результатов внутри пакета; отдать его [`Batch::keep`],
    /// чтобы он дожил до конца выполнения пакета.
    pub(crate) fn temp(&mut self, len: usize) -> Buffer {
        self.gpu.try_alloc(len).unwrap_or_else(|e| panic!("{e}"))
    }

    pub(crate) fn keep(&mut self, b: Buffer) {
        self.temps.push(b);
    }

    /// Запуск ядра на `groups` рабочих групп.
    pub fn run(&mut self, k: &Kernel, bufs: &[&Buffer], push: &[u32], groups: [u32; 3]) {
        assert_eq!(bufs.len() as u32, k.bindings, "kernel takes {} buffers", k.bindings);
        assert_eq!(push.len() as u32, k.push, "kernel takes {} push words", k.push);
        assert!(self.dispatches < MAX_DISPATCHES, "more than {MAX_DISPATCHES} dispatches in one batch");
        let ctx = &self.gpu.ctx;
        if let Dev::Cu(cu) = &ctx.dev {
            // запуски в одном потоке CUDA идут строго по порядку: барьеры не нужны
            let mut args = CuArgs { bufs: [0; MAX_BINDINGS as usize], push: [0; MAX_PUSH] };
            for (i, b) in bufs.iter().enumerate() {
                args.bufs[i] = b.buf;
            }
            args.push[..push.len()].copy_from_slice(push);
            let mut params = [&mut args as *mut CuArgs as *mut c_void];
            let [bx, by, bz] = k.block;
            let a = &cu.api;
            a.ok(
                unsafe { (a.cuLaunchKernel)(k.func, groups[0], groups[1], groups[2], bx, by, bz, 0, cu.stream, params.as_mut_ptr(), null_mut()) },
                k.name,
            );
            if ctx.profile.is_some() {
                a.ok(unsafe { (a.cuEventRecord)(cu.events[2 + self.dispatches as usize], cu.stream) }, "cuEventRecord");
                self.names.push(self.label.take().unwrap_or(k.name));
            }
            self.dispatches += 1;
            self.commands += 1;
            return;
        }
        let v = ctx.vk();
        let cb = v.cmd[0];
        unsafe {
            let info = vk::DescriptorSetAllocateInfo {
                sType: vk::STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                pNext: null(),
                descriptorPool: v.desc_pool,
                descriptorSetCount: 1,
                pSetLayouts: &k.set_layout,
            };
            let mut set = 0;
            ok(vk::vkAllocateDescriptorSets(v.device, &info, &mut set), "vkAllocateDescriptorSets");
            let infos: Vec<vk::DescriptorBufferInfo> =
                bufs.iter().map(|b| vk::DescriptorBufferInfo { buffer: b.buf, offset: 0, range: u64::MAX }).collect();
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| vk::WriteDescriptorSet {
                    sType: vk::STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    pNext: null(),
                    dstSet: set,
                    dstBinding: i as u32,
                    dstArrayElement: 0,
                    descriptorCount: 1,
                    descriptorType: vk::DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    pImageInfo: null(),
                    pBufferInfo: info,
                    pTexelBufferView: null(),
                })
                .collect();
            vk::vkUpdateDescriptorSets(v.device, writes.len() as u32, writes.as_ptr(), 0, null());

            self.barrier();
            vk::vkCmdBindPipeline(cb, vk::PIPELINE_BIND_POINT_COMPUTE, k.pipeline);
            vk::vkCmdBindDescriptorSets(cb, vk::PIPELINE_BIND_POINT_COMPUTE, k.layout, 0, 1, &set, 0, null());
            if !push.is_empty() {
                let bytes = (push.len() * 4) as u32;
                vk::vkCmdPushConstants(cb, k.layout, vk::SHADER_STAGE_COMPUTE_BIT, 0, bytes, push.as_ptr() as *const c_void);
            }
            vk::vkCmdDispatch(cb, groups[0], groups[1], groups[2]);
            if let (Some(_), Some(q)) = (&ctx.profile, v.queries) {
                // барьеры между запусками: метка после запуска — конец именно его работы
                vk::vkCmdWriteTimestamp(cb, vk::PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, q, 2 + self.dispatches);
                self.names.push(self.label.take().unwrap_or(k.name));
            }
        }
        self.dispatches += 1;
    }

    /// Следующая команда видит результат предыдущих и начинается после их окончания.
    fn barrier(&mut self) {
        if self.commands > 0 {
            let barrier = vk::MemoryBarrier {
                sType: vk::STRUCTURE_TYPE_MEMORY_BARRIER,
                pNext: null(),
                srcAccessMask: vk::ACCESS_SHADER_WRITE_BIT | vk::ACCESS_TRANSFER_WRITE_BIT,
                dstAccessMask: vk::ACCESS_SHADER_READ_BIT
                    | vk::ACCESS_SHADER_WRITE_BIT
                    | vk::ACCESS_TRANSFER_READ_BIT
                    | vk::ACCESS_TRANSFER_WRITE_BIT,
            };
            let stages = vk::PIPELINE_STAGE_COMPUTE_SHADER_BIT | vk::PIPELINE_STAGE_TRANSFER_BIT;
            let cb = self.gpu.ctx.vk().cmd[0];
            unsafe { vk::vkCmdPipelineBarrier(cb, stages, stages, 0, 1, &barrier, 0, null(), 0, null()) };
        }
        self.commands += 1;
    }

    /// Загрузка `data` в начало `dst` — командой пакета, по порядку с остальными.
    pub fn upload(&mut self, data: &[f32], dst: &Buffer) {
        assert!(data.len() <= dst.len, "uploading {} floats into a buffer of {}", data.len(), dst.len);
        if data.is_empty() {
            return;
        }
        let bytes = (data.len() * 4) as u64;
        let raw = self.gpu.ctx.take(bytes, Kind::Upload).unwrap_or_else(|e| panic!("{e}"));
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), raw.ptr as *mut f32, data.len()) };
        if let Dev::Cu(cu) = &self.gpu.ctx.dev {
            // из закреплённой памяти, в том же потоке — по порядку с запусками
            let a = &cu.api;
            a.ok(unsafe { (a.cuMemcpyHtoDAsync)(dst.buf, raw.ptr, bytes as usize, cu.stream) }, "cuMemcpyHtoDAsync");
            self.commands += 1;
            self.staged.push((bytes, raw));
            return;
        }
        self.barrier();
        let region = vk::BufferCopy { srcOffset: 0, dstOffset: 0, size: bytes };
        unsafe { vk::vkCmdCopyBuffer(self.gpu.ctx.vk().cmd[0], raw.buf, dst.buf, 1, &region) };
        self.staged.push((bytes, raw));
    }

    /// c = a + b.
    pub fn add(&mut self, a: &Buffer, b: &Buffer, c: &Buffer) {
        let n = a.len();
        assert!(b.len() == n && c.len() == n, "add: lengths {} {} {}", n, b.len(), c.len());
        self.run(&self.gpu.kernels.add, &[a, b, c], &[n as u32], [n.div_ceil(256) as u32, 1, 1]);
    }

    /// `c (+)= op(a) · op(b)` — как `tl_tensor::gemm`, но с выбором: прибавлять к `c` или перезаписать.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&mut self, a: &Buffer, a_trans: bool, b: &Buffer, b_trans: bool, c: &Buffer, m: usize, k: usize, n: usize, accumulate: bool) {
        self.gemm_batched(a, a_trans, b, b_trans, c, 1, m, k, n, accumulate);
    }

    /// `batch` независимых умножений, лежащих в буферах подряд.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_batched(
        &mut self,
        a: &Buffer,
        a_trans: bool,
        b: &Buffer,
        b_trans: bool,
        c: &Buffer,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        accumulate: bool,
    ) {
        if let Some(slices) = self.split_k(batch, m, k, n, a_trans, b_trans) {
            // aᵀ·b, обе хранятся по k: куски по k лежат подряд — это пачка из `slices` умножений
            // с k/slices, а их результаты складываются. Иначе у градиента весов [256 × 4096]·[4096 × 256]
            // всего 4–16 рабочих групп на 14 мультипроцессоров
            if let Ok(t) = self.gpu.try_alloc(slices * m * n) {
                self.gemm_tiled(a, true, b, false, &t, slices, m, k / slices, n, false, Tile::Auto);
                let push = [(m * n) as u32, slices as u32, accumulate as u32];
                self.run(&self.gpu.kernels.sum_slices, &[&t, c], &push, ops::flat_groups(m * n));
                self.temps.push(t);
                return;
            }
        }
        self.gemm_tiled(a, a_trans, b, b_trans, c, batch, m, k, n, accumulate, Tile::Auto);
    }

    /// С какого k умножать в fp16 (короче — fp32 быстрее).
    fn fp16_min_k(&self) -> usize {
        match self.gpu.ctx.dev {
            Dev::Vk(_) => 64,
            Dev::Cu(_) => 128,
        }
    }

    /// На сколько частей делить k, если умножению не хватает рабочих групп; `None` — не делить.
    fn split_k(&self, batch: usize, m: usize, k: usize, n: usize, a_trans: bool, b_trans: bool) -> Option<usize> {
        if !self.gpu.ctx.split_k || batch != 1 || !a_trans || b_trans || k < 1024 {
            return None;
        }
        let tiles = m.div_ceil(128) * n.div_ceil(128);
        if tiles >= SPLIT_K_GROUPS {
            return None;
        }
        // частей — сколько нужно до SPLIT_K_GROUPS групп, но кусок k не короче 256
        (2..=8).rev().find(|&s| k.is_multiple_of(s) && k / s >= 256 && tiles * s <= 2 * SPLIT_K_GROUPS).filter(|&s| s > 1)
    }

    /// То же с явным выбором варианта ядра (для замеров).
    #[allow(clippy::too_many_arguments)]
    pub fn gemm_tiled(
        &mut self,
        a: &Buffer,
        a_trans: bool,
        b: &Buffer,
        b_trans: bool,
        c: &Buffer,
        batch: usize,
        m: usize,
        k: usize,
        n: usize,
        accumulate: bool,
        tile: Tile,
    ) {
        assert!(a.len() >= batch * m * k && b.len() >= batch * k * n && c.len() >= batch * m * n, "gemm: buffers too small");
        let tile = match tile {
            Tile::Auto => match auto_tile(batch, m, k, n) {
                // совсем короткое k — fp32 (при k = 64 у внимания fp16 на Vulkan уже на 3% быстрее,
                // а тензорные ядра CUDA на двух шагах по k не окупают подготовку плитки: 0.69× на T4)
                Tile::T128V4 if self.gpu.ctx.fp16.get() && k >= self.fp16_min_k() => Tile::T128H,
                t => t,
            },
            t => t,
        };
        let ks = &self.gpu.kernels;
        // (ядро, строк плитки, столбцов плитки)
        let (kernel, bm, bn) = match tile {
            Tile::T64 | Tile::Auto => (&ks.gemm64, 64, 64),
            Tile::T128 => (&ks.gemm128, 128, 128),
            Tile::T128V4 => {
                assert!(m.is_multiple_of(4) && k.is_multiple_of(4) && n.is_multiple_of(4), "T128V4 needs m, k, n divisible by 4");
                (&ks.gemm128v4, 128, 128)
            }
            Tile::T128H => {
                assert!(m.is_multiple_of(4) && k.is_multiple_of(4) && n.is_multiple_of(4), "T128H needs m, k, n divisible by 4");
                let g = &self.gpu;
                match (&g.gemm_f16_n64, &g.gemm_f16_m64) {
                    (Some(k64), _) if n <= 64 && m > 64 => (k64, 128, 64),
                    (_, Some(k64)) if m <= 64 && n > 64 => (k64, 64, 128),
                    _ => (g.gemm_f16.as_ref().expect("this GPU has no fp16 arithmetic"), 128, 128),
                }
            }
        };
        // у CUDA fp32 — одно ядро умножения на все варианты, со своей плиткой (fp16 — gemm_tc, 128×128)
        let (bm, bn) = if matches!(self.gpu.ctx.dev, Dev::Cu(_)) && tile != Tile::T128H { (CUDA_GEMM_TILE, CUDA_GEMM_TILE) } else { (bm, bn) };
        // TL_GPU_PROFILE=shapes — профиль умножений по формам (имя с размерами; строки утекают,
        // но форм за программу — десятки)
        if self.gpu.ctx.profile.is_some() && std::env::var("TL_GPU_PROFILE").is_ok_and(|v| v == "shapes") {
            let label = format!("{} {batch}×{m}×{k}×{n} t{}{}", kernel.name, a_trans as u8, b_trans as u8);
            self.label = Some(Box::leak(label.into_boxed_str()));
        }
        let flags = a_trans as u32 | (b_trans as u32) << 1 | (accumulate as u32) << 2;
        let push = [m, k, n, flags as usize, m * k, k * n, m * n].map(|x| x as u32);
        let groups = [n.div_ceil(bn) as u32, m.div_ceil(bm) as u32, batch as u32];
        self.run(kernel, &[a, b, c], &push, groups);
    }

    /// Отправляет пакет и ждёт. Возвращает время работы видеокарты в секундах
    /// (по её собственным часам, без учёта записи пакета процессором).
    pub fn submit(mut self) -> f64 {
        let ctx = &self.gpu.ctx;
        if let Dev::Cu(cu) = &ctx.dev {
            let a = &cu.api;
            let ev = &cu.events;
            a.ok(unsafe { (a.cuEventRecord)(ev[1], cu.stream) }, "cuEventRecord");
            a.ok(unsafe { (a.cuEventSynchronize)(ev[1]) }, "cuEventSynchronize (a kernel failed?)");
            let ms = |from: cuda::CUevent, to: cuda::CUevent| {
                let mut t = 0f32;
                a.ok(unsafe { (a.cuEventElapsedTime)(&mut t, from, to) }, "cuEventElapsedTime");
                t as f64 * 1e-3
            };
            let secs = ms(ev[0], ev[1]);
            if let Some(profile) = &ctx.profile {
                let mut p = profile.borrow_mut();
                let mut prev = ev[0];
                for (i, name) in self.names.iter().enumerate() {
                    let e = p.entry(name).or_default();
                    e.0 += ms(prev, ev[2 + i]);
                    e.1 += 1;
                    prev = ev[2 + i];
                }
            }
            for (bytes, raw) in self.staged.drain(..) {
                ctx.give(bytes, Kind::Upload, raw);
            }
            self.temps.clear();
            return secs;
        }
        let v = ctx.vk();
        let cb = v.cmd[0];
        if let Some(q) = v.queries {
            unsafe { vk::vkCmdWriteTimestamp(cb, vk::PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, q, 1) };
        }
        ctx.submit_and_wait(cb);
        let mut secs = 0.0;
        if let Some(q) = v.queries {
            let mut ts = [0u64; 2];
            let flags = vk::QUERY_RESULT_64_BIT | vk::QUERY_RESULT_WAIT_BIT;
            ok(
                unsafe { vk::vkGetQueryPoolResults(v.device, q, 0, 2, 16, ts.as_mut_ptr() as *mut c_void, 8, flags) },
                "vkGetQueryPoolResults",
            );
            secs = ts[1].wrapping_sub(ts[0]) as f64 * v.timestamp_ns * 1e-9;
            if let Some(profile) = &ctx.profile {
                let n = self.names.len();
                let mut ends = vec![0u64; n];
                if n > 0 {
                    ok(
                        unsafe {
                            vk::vkGetQueryPoolResults(v.device, q, 2, n as u32, 8 * n, ends.as_mut_ptr() as *mut c_void, 8, flags)
                        },
                        "vkGetQueryPoolResults",
                    );
                }
                // запуск длится от конца предыдущего (или начала пакета) до своего конца;
                // копирования между запусками достаются следующему ядру
                let mut prev = ts[0];
                let mut p = profile.borrow_mut();
                for (name, &end) in self.names.iter().zip(&ends) {
                    let e = p.entry(name).or_default();
                    e.0 += end.wrapping_sub(prev) as f64 * v.timestamp_ns * 1e-9;
                    e.1 += 1;
                    prev = end;
                }
            }
        }
        for (bytes, raw) in self.staged.drain(..) {
            ctx.give(bytes, Kind::Upload, raw);
        }
        self.temps.clear();
        secs
    }
}

impl Drop for Batch<'_> {
    fn drop(&mut self) {
        // пакет, брошенный без submit, просто не выполнится: буфер команд перезапишется при следующем
        for (bytes, raw) in self.staged.drain(..) {
            self.gpu.ctx.give(bytes, Kind::Upload, raw);
        }
        self.gpu.ctx.busy.set(false);
    }
}
