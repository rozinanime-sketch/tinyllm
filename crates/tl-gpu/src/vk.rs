//! Ручные привязки к Vulkan 1.1: только то, что нужно для вычислений.
//! Раскладка структур — по спецификации (vulkan_core.h) для 64-битных систем.
//! Диспетчерские хэндлы (instance, device, queue, command buffer) — указатели,
//! остальные — 64-битные числа.

#![allow(dead_code, non_snake_case, non_camel_case_types, clippy::upper_case_acronyms)]

use std::ffi::{c_char, c_void};

pub type Result = i32;
pub const SUCCESS: Result = 0;

pub type Instance = *mut c_void;
pub type PhysicalDevice = *mut c_void;
pub type Device = *mut c_void;
pub type Queue = *mut c_void;
pub type CommandBuffer = *mut c_void;

pub type Buffer = u64;
pub type DeviceMemory = u64;
pub type ShaderModule = u64;
pub type DescriptorSetLayout = u64;
pub type PipelineLayout = u64;
pub type Pipeline = u64;
pub type DescriptorPool = u64;
pub type DescriptorSet = u64;
pub type CommandPool = u64;
pub type Fence = u64;
pub type QueryPool = u64;

const fn make_version(major: u32, minor: u32) -> u32 {
    (major << 22) | (minor << 12)
}
pub const API_VERSION_1_1: u32 = make_version(1, 1);

// VkStructureType
pub const STRUCTURE_TYPE_APPLICATION_INFO: u32 = 0;
pub const STRUCTURE_TYPE_INSTANCE_CREATE_INFO: u32 = 1;
pub const STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: u32 = 2;
pub const STRUCTURE_TYPE_DEVICE_CREATE_INFO: u32 = 3;
pub const STRUCTURE_TYPE_SUBMIT_INFO: u32 = 4;
pub const STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: u32 = 5;
pub const STRUCTURE_TYPE_FENCE_CREATE_INFO: u32 = 8;
pub const STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: u32 = 11;
pub const STRUCTURE_TYPE_BUFFER_CREATE_INFO: u32 = 12;
pub const STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: u32 = 16;
pub const STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: u32 = 18;
pub const STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: u32 = 29;
pub const STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: u32 = 30;
pub const STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: u32 = 32;
pub const STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: u32 = 33;
pub const STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: u32 = 34;
pub const STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: u32 = 35;
pub const STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: u32 = 39;
pub const STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: u32 = 40;
pub const STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: u32 = 42;
pub const STRUCTURE_TYPE_MEMORY_BARRIER: u32 = 46;
pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: u32 = 1000059000;
pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: u32 = 1000082000;
pub const STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT: u32 = 1000260000;

pub const PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const QUEUE_COMPUTE_BIT: u32 = 0x2;

pub const MEMORY_PROPERTY_DEVICE_LOCAL_BIT: u32 = 0x1;
pub const MEMORY_PROPERTY_HOST_VISIBLE_BIT: u32 = 0x2;
pub const MEMORY_PROPERTY_HOST_COHERENT_BIT: u32 = 0x4;
pub const MEMORY_PROPERTY_HOST_CACHED_BIT: u32 = 0x8;

pub const BUFFER_USAGE_TRANSFER_SRC_BIT: u32 = 0x1;
pub const BUFFER_USAGE_TRANSFER_DST_BIT: u32 = 0x2;
pub const BUFFER_USAGE_STORAGE_BUFFER_BIT: u32 = 0x20;
pub const SHARING_MODE_EXCLUSIVE: u32 = 0;

pub const DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const SHADER_STAGE_COMPUTE_BIT: u32 = 0x20;
pub const PIPELINE_BIND_POINT_COMPUTE: u32 = 1;

pub const COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: u32 = 0x2;
pub const COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: u32 = 0x1;

pub const PIPELINE_STAGE_TOP_OF_PIPE_BIT: u32 = 0x1;
pub const PIPELINE_STAGE_COMPUTE_SHADER_BIT: u32 = 0x800;
pub const PIPELINE_STAGE_TRANSFER_BIT: u32 = 0x1000;
pub const PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT: u32 = 0x2000;
pub const ACCESS_SHADER_READ_BIT: u32 = 0x20;
pub const ACCESS_SHADER_WRITE_BIT: u32 = 0x40;
pub const ACCESS_TRANSFER_READ_BIT: u32 = 0x800;
pub const ACCESS_TRANSFER_WRITE_BIT: u32 = 0x1000;

pub const QUERY_TYPE_TIMESTAMP: u32 = 2;
pub const QUERY_RESULT_64_BIT: u32 = 0x1;
pub const QUERY_RESULT_WAIT_BIT: u32 = 0x2;

#[repr(C)]
pub struct ApplicationInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub pApplicationName: *const c_char,
    pub applicationVersion: u32,
    pub pEngineName: *const c_char,
    pub engineVersion: u32,
    pub apiVersion: u32,
}

#[repr(C)]
pub struct InstanceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub pApplicationInfo: *const ApplicationInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
}

/// VkPhysicalDeviceProperties целиком (824 байта) нам не нужна: читаем первые поля,
/// остальное (VkPhysicalDeviceLimits и т. д.) — как непрозрачный хвост.
#[repr(C)]
pub struct PhysicalDeviceProperties {
    pub apiVersion: u32,
    pub driverVersion: u32,
    pub vendorID: u32,
    pub deviceID: u32,
    pub deviceType: u32,
    pub deviceName: [c_char; 256],
    pub pipelineCacheUUID: [u8; 16],
    pub limits: PhysicalDeviceLimits,
    pub sparse: [u32; 5],
}

/// VkPhysicalDeviceLimits: 504 байта, выровнено по 8. Из ~100 полей нужны два,
/// их смещения посчитаны по порядку полей в спецификации.
#[repr(C)]
pub struct PhysicalDeviceLimits {
    raw: [u64; 63],
}

impl PhysicalDeviceLimits {
    fn word(&self, offset: usize) -> u32 {
        let bytes: &[u8; 504] = unsafe { &*(self.raw.as_ptr() as *const [u8; 504]) };
        u32::from_ne_bytes(bytes[offset..offset + 4].try_into().unwrap())
    }
    pub fn max_compute_shared_memory_size(&self) -> u32 {
        self.word(216)
    }
    /// Сколько наносекунд в одном тике счётчика времени.
    pub fn timestamp_period(&self) -> f32 {
        f32::from_bits(self.word(424))
    }
}

const _: () = assert!(std::mem::size_of::<PhysicalDeviceProperties>() == 824);
const _: () = assert!(std::mem::size_of::<PhysicalDeviceMemoryProperties>() == 520);
const _: () = assert!(std::mem::size_of::<ComputePipelineCreateInfo>() == 96);
const _: () = assert!(std::mem::size_of::<WriteDescriptorSet>() == 64);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct QueueFamilyProperties {
    pub queueFlags: u32,
    pub queueCount: u32,
    pub timestampValidBits: u32,
    pub minImageTransferGranularity: [u32; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemoryType {
    pub propertyFlags: u32,
    pub heapIndex: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct MemoryHeap {
    pub size: u64,
    pub flags: u32,
}

#[repr(C)]
pub struct PhysicalDeviceMemoryProperties {
    pub memoryTypeCount: u32,
    pub memoryTypes: [MemoryType; 32],
    pub memoryHeapCount: u32,
    pub memoryHeaps: [MemoryHeap; 16],
}

#[repr(C)]
pub struct DeviceQueueCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueFamilyIndex: u32,
    pub queueCount: u32,
    pub pQueuePriorities: *const f32,
}

#[repr(C)]
pub struct DeviceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueCreateInfoCount: u32,
    pub pQueueCreateInfos: *const DeviceQueueCreateInfo,
    pub enabledLayerCount: u32,
    pub ppEnabledLayerNames: *const *const c_char,
    pub enabledExtensionCount: u32,
    pub ppEnabledExtensionNames: *const *const c_char,
    pub pEnabledFeatures: *const c_void,
}

/// VkPhysicalDeviceFeatures2: базовые возможности (55 флагов VkBool32) нам не нужны,
/// важна цепочка pNext с расширенными.
#[repr(C)]
pub struct PhysicalDeviceFeatures2 {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub features: [u32; 55],
}

/// VkPhysicalDeviceShaderFloat16Int8Features (VK_KHR_shader_float16_int8): арифметика fp16 в шейдерах.
#[repr(C)]
pub struct PhysicalDeviceShaderFloat16Int8Features {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub shaderFloat16: u32,
    pub shaderInt8: u32,
}

/// VkPhysicalDeviceShaderAtomicFloatFeaturesEXT (VK_EXT_shader_atomic_float): атомарные операции float32 в шейдерах.
#[repr(C)]
pub struct PhysicalDeviceShaderAtomicFloatFeaturesEXT {
    pub sType: u32,
    pub pNext: *mut c_void,
    pub shaderBufferFloat32Atomics: u32,
    pub shaderBufferFloat32AtomicAdd: u32,
    pub shaderBufferFloat64Atomics: u32,
    pub shaderBufferFloat64AtomicAdd: u32,
    pub shaderSharedFloat32Atomics: u32,
    pub shaderSharedFloat32AtomicAdd: u32,
    pub shaderSharedFloat64Atomics: u32,
    pub shaderSharedFloat64AtomicAdd: u32,
    pub shaderImageFloat32Atomics: u32,
    pub shaderImageFloat32AtomicAdd: u32,
    pub sparseImageFloat32Atomics: u32,
    pub sparseImageFloat32AtomicAdd: u32,
}

#[repr(C)]
pub struct BufferCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub size: u64,
    pub usage: u32,
    pub sharingMode: u32,
    pub queueFamilyIndexCount: u32,
    pub pQueueFamilyIndices: *const u32,
}

#[repr(C)]
#[derive(Default)]
pub struct MemoryRequirements {
    pub size: u64,
    pub alignment: u64,
    pub memoryTypeBits: u32,
}

#[repr(C)]
pub struct MemoryAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub allocationSize: u64,
    pub memoryTypeIndex: u32,
}

#[repr(C)]
pub struct ShaderModuleCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub codeSize: usize,
    pub pCode: *const u32,
}

#[repr(C)]
pub struct DescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptorType: u32,
    pub descriptorCount: u32,
    pub stageFlags: u32,
    pub pImmutableSamplers: *const c_void,
}

#[repr(C)]
pub struct DescriptorSetLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub bindingCount: u32,
    pub pBindings: *const DescriptorSetLayoutBinding,
}

#[repr(C)]
pub struct PushConstantRange {
    pub stageFlags: u32,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
pub struct PipelineLayoutCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub setLayoutCount: u32,
    pub pSetLayouts: *const DescriptorSetLayout,
    pub pushConstantRangeCount: u32,
    pub pPushConstantRanges: *const PushConstantRange,
}

#[repr(C)]
pub struct PipelineShaderStageCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: u32,
    pub module: ShaderModule,
    pub pName: *const c_char,
    pub pSpecializationInfo: *const c_void,
}

#[repr(C)]
pub struct ComputePipelineCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub stage: PipelineShaderStageCreateInfo,
    pub layout: PipelineLayout,
    pub basePipelineHandle: Pipeline,
    pub basePipelineIndex: i32,
}

#[repr(C)]
pub struct DescriptorPoolSize {
    pub ty: u32,
    pub descriptorCount: u32,
}

#[repr(C)]
pub struct DescriptorPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub maxSets: u32,
    pub poolSizeCount: u32,
    pub pPoolSizes: *const DescriptorPoolSize,
}

#[repr(C)]
pub struct DescriptorSetAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub descriptorPool: DescriptorPool,
    pub descriptorSetCount: u32,
    pub pSetLayouts: *const DescriptorSetLayout,
}

#[repr(C)]
pub struct DescriptorBufferInfo {
    pub buffer: Buffer,
    pub offset: u64,
    pub range: u64,
}

#[repr(C)]
pub struct WriteDescriptorSet {
    pub sType: u32,
    pub pNext: *const c_void,
    pub dstSet: DescriptorSet,
    pub dstBinding: u32,
    pub dstArrayElement: u32,
    pub descriptorCount: u32,
    pub descriptorType: u32,
    pub pImageInfo: *const c_void,
    pub pBufferInfo: *const DescriptorBufferInfo,
    pub pTexelBufferView: *const c_void,
}

#[repr(C)]
pub struct CommandPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queueFamilyIndex: u32,
}

#[repr(C)]
pub struct CommandBufferAllocateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub commandPool: CommandPool,
    pub level: u32,
    pub commandBufferCount: u32,
}

#[repr(C)]
pub struct CommandBufferBeginInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub pInheritanceInfo: *const c_void,
}

#[repr(C)]
pub struct SubmitInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub waitSemaphoreCount: u32,
    pub pWaitSemaphores: *const u64,
    pub pWaitDstStageMask: *const u32,
    pub commandBufferCount: u32,
    pub pCommandBuffers: *const CommandBuffer,
    pub signalSemaphoreCount: u32,
    pub pSignalSemaphores: *const u64,
}

#[repr(C)]
pub struct FenceCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct QueryPoolCreateInfo {
    pub sType: u32,
    pub pNext: *const c_void,
    pub flags: u32,
    pub queryType: u32,
    pub queryCount: u32,
    pub pipelineStatistics: u32,
}

#[repr(C)]
pub struct MemoryBarrier {
    pub sType: u32,
    pub pNext: *const c_void,
    pub srcAccessMask: u32,
    pub dstAccessMask: u32,
}

#[repr(C)]
pub struct BufferCopy {
    pub srcOffset: u64,
    pub dstOffset: u64,
    pub size: u64,
}

type Alloc = *const c_void;

#[link(name = "vulkan")]
extern "C" {
    pub fn vkCreateInstance(info: *const InstanceCreateInfo, alloc: Alloc, out: *mut Instance) -> Result;
    pub fn vkDestroyInstance(instance: Instance, alloc: Alloc);
    pub fn vkEnumeratePhysicalDevices(instance: Instance, count: *mut u32, out: *mut PhysicalDevice) -> Result;
    pub fn vkGetPhysicalDeviceProperties(pd: PhysicalDevice, out: *mut PhysicalDeviceProperties);
    pub fn vkGetPhysicalDeviceFeatures2(pd: PhysicalDevice, out: *mut PhysicalDeviceFeatures2);
    pub fn vkGetPhysicalDeviceQueueFamilyProperties(pd: PhysicalDevice, count: *mut u32, out: *mut QueueFamilyProperties);
    pub fn vkGetPhysicalDeviceMemoryProperties(pd: PhysicalDevice, out: *mut PhysicalDeviceMemoryProperties);

    pub fn vkCreateDevice(pd: PhysicalDevice, info: *const DeviceCreateInfo, alloc: Alloc, out: *mut Device) -> Result;
    pub fn vkDestroyDevice(device: Device, alloc: Alloc);
    pub fn vkGetDeviceQueue(device: Device, family: u32, index: u32, out: *mut Queue);
    pub fn vkDeviceWaitIdle(device: Device) -> Result;

    pub fn vkCreateBuffer(device: Device, info: *const BufferCreateInfo, alloc: Alloc, out: *mut Buffer) -> Result;
    pub fn vkDestroyBuffer(device: Device, buffer: Buffer, alloc: Alloc);
    pub fn vkGetBufferMemoryRequirements(device: Device, buffer: Buffer, out: *mut MemoryRequirements);
    pub fn vkAllocateMemory(device: Device, info: *const MemoryAllocateInfo, alloc: Alloc, out: *mut DeviceMemory) -> Result;
    pub fn vkFreeMemory(device: Device, memory: DeviceMemory, alloc: Alloc);
    pub fn vkBindBufferMemory(device: Device, buffer: Buffer, memory: DeviceMemory, offset: u64) -> Result;
    pub fn vkMapMemory(device: Device, memory: DeviceMemory, offset: u64, size: u64, flags: u32, out: *mut *mut c_void) -> Result;
    pub fn vkUnmapMemory(device: Device, memory: DeviceMemory);

    pub fn vkCreateShaderModule(device: Device, info: *const ShaderModuleCreateInfo, alloc: Alloc, out: *mut ShaderModule) -> Result;
    pub fn vkDestroyShaderModule(device: Device, module: ShaderModule, alloc: Alloc);
    pub fn vkCreateDescriptorSetLayout(
        device: Device,
        info: *const DescriptorSetLayoutCreateInfo,
        alloc: Alloc,
        out: *mut DescriptorSetLayout,
    ) -> Result;
    pub fn vkDestroyDescriptorSetLayout(device: Device, layout: DescriptorSetLayout, alloc: Alloc);
    pub fn vkCreatePipelineLayout(device: Device, info: *const PipelineLayoutCreateInfo, alloc: Alloc, out: *mut PipelineLayout) -> Result;
    pub fn vkDestroyPipelineLayout(device: Device, layout: PipelineLayout, alloc: Alloc);
    pub fn vkCreateComputePipelines(
        device: Device,
        cache: u64,
        count: u32,
        infos: *const ComputePipelineCreateInfo,
        alloc: Alloc,
        out: *mut Pipeline,
    ) -> Result;
    pub fn vkDestroyPipeline(device: Device, pipeline: Pipeline, alloc: Alloc);

    pub fn vkCreateDescriptorPool(device: Device, info: *const DescriptorPoolCreateInfo, alloc: Alloc, out: *mut DescriptorPool) -> Result;
    pub fn vkDestroyDescriptorPool(device: Device, pool: DescriptorPool, alloc: Alloc);
    pub fn vkResetDescriptorPool(device: Device, pool: DescriptorPool, flags: u32) -> Result;
    pub fn vkAllocateDescriptorSets(device: Device, info: *const DescriptorSetAllocateInfo, out: *mut DescriptorSet) -> Result;
    pub fn vkUpdateDescriptorSets(
        device: Device,
        write_count: u32,
        writes: *const WriteDescriptorSet,
        copy_count: u32,
        copies: *const c_void,
    );

    pub fn vkCreateCommandPool(device: Device, info: *const CommandPoolCreateInfo, alloc: Alloc, out: *mut CommandPool) -> Result;
    pub fn vkDestroyCommandPool(device: Device, pool: CommandPool, alloc: Alloc);
    pub fn vkAllocateCommandBuffers(device: Device, info: *const CommandBufferAllocateInfo, out: *mut CommandBuffer) -> Result;
    pub fn vkResetCommandBuffer(cb: CommandBuffer, flags: u32) -> Result;
    pub fn vkBeginCommandBuffer(cb: CommandBuffer, info: *const CommandBufferBeginInfo) -> Result;
    pub fn vkEndCommandBuffer(cb: CommandBuffer) -> Result;

    pub fn vkCmdBindPipeline(cb: CommandBuffer, bind_point: u32, pipeline: Pipeline);
    pub fn vkCmdBindDescriptorSets(
        cb: CommandBuffer,
        bind_point: u32,
        layout: PipelineLayout,
        first_set: u32,
        count: u32,
        sets: *const DescriptorSet,
        dynamic_count: u32,
        dynamic_offsets: *const u32,
    );
    pub fn vkCmdPushConstants(cb: CommandBuffer, layout: PipelineLayout, stages: u32, offset: u32, size: u32, values: *const c_void);
    pub fn vkCmdDispatch(cb: CommandBuffer, x: u32, y: u32, z: u32);
    pub fn vkCmdCopyBuffer(cb: CommandBuffer, src: Buffer, dst: Buffer, count: u32, regions: *const BufferCopy);
    pub fn vkCmdPipelineBarrier(
        cb: CommandBuffer,
        src_stages: u32,
        dst_stages: u32,
        dependency_flags: u32,
        memory_barrier_count: u32,
        memory_barriers: *const MemoryBarrier,
        buffer_barrier_count: u32,
        buffer_barriers: *const c_void,
        image_barrier_count: u32,
        image_barriers: *const c_void,
    );
    pub fn vkCmdResetQueryPool(cb: CommandBuffer, pool: QueryPool, first: u32, count: u32);
    pub fn vkCmdWriteTimestamp(cb: CommandBuffer, stage: u32, pool: QueryPool, query: u32);

    pub fn vkCreateQueryPool(device: Device, info: *const QueryPoolCreateInfo, alloc: Alloc, out: *mut QueryPool) -> Result;
    pub fn vkDestroyQueryPool(device: Device, pool: QueryPool, alloc: Alloc);
    pub fn vkGetQueryPoolResults(
        device: Device,
        pool: QueryPool,
        first: u32,
        count: u32,
        size: usize,
        data: *mut c_void,
        stride: u64,
        flags: u32,
    ) -> Result;

    pub fn vkQueueSubmit(queue: Queue, count: u32, submits: *const SubmitInfo, fence: Fence) -> Result;
    pub fn vkCreateFence(device: Device, info: *const FenceCreateInfo, alloc: Alloc, out: *mut Fence) -> Result;
    pub fn vkDestroyFence(device: Device, fence: Fence, alloc: Alloc);
    pub fn vkWaitForFences(device: Device, count: u32, fences: *const Fence, wait_all: u32, timeout: u64) -> Result;
    pub fn vkResetFences(device: Device, count: u32, fences: *const Fence) -> Result;
}
