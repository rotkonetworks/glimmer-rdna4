//! Safe Rust FFI wrappers for ROCm HIP (`libamdhip64.so`), HIP Graph capture,
//! and the RDNA 4 kernel archive. Compiles cleanly without `--features hip`.
#![allow(dead_code)]

use std::error::Error;
use std::ffi::c_void;
use std::fmt;
use std::marker::PhantomData;
use std::mem::size_of;
use std::ptr;

pub const HIP_SUCCESS: i32 = 0;
pub const HIP_ERROR_INVALID_VALUE: i32 = 1;
pub const HIP_ERROR_NOT_SUPPORTED: i32 = 801;
pub const HIP_STREAM_CAPTURE_MODE_GLOBAL: i32 = 0;
pub const HIP_AVAILABLE: bool = cfg!(all(feature = "hip", has_hip_kernels));

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HipError(pub i32);

impl HipError {
    pub fn check(code: i32) -> HipResult<()> {
        if code == HIP_SUCCESS { Ok(()) } else { Err(HipError(code)) }
    }
}

impl fmt::Display for HipError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        {
            let raw = unsafe { ffi::hipGetErrorString(self.0) };
            if !raw.is_null() {
                let s = unsafe { std::ffi::CStr::from_ptr(raw) }.to_string_lossy();
                return write!(f, "HIP error {} ({})", self.0, s);
            }
        }
        write!(f, "HIP error {}", self.0)
    }
}
impl Error for HipError {}
pub type HipResult<T> = Result<T, HipError>;

#[cfg(all(feature = "hip", has_hip_kernels))]
pub(crate) mod ffi {
    use std::ffi::{c_char, c_void};
    pub const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
    pub const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;

    #[link(name = "amdhip64")]
    extern "C" {
        pub fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
        pub fn hipFree(ptr: *mut c_void) -> i32;
        pub fn hipMemcpy(dst: *mut c_void, src: *const c_void, size: usize, kind: i32) -> i32;
        pub fn hipStreamCreate(stream: *mut *mut c_void) -> i32;
        pub fn hipStreamDestroy(stream: *mut c_void) -> i32;
        pub fn hipStreamSynchronize(stream: *mut c_void) -> i32;
        pub fn hipDeviceSynchronize() -> i32;
        pub fn hipGraphCreate(graph: *mut *mut c_void, flags: u32) -> i32;
        pub fn hipGraphDestroy(graph: *mut c_void) -> i32;
        pub fn hipStreamBeginCapture(stream: *mut c_void, mode: i32) -> i32;
        pub fn hipStreamEndCapture(stream: *mut c_void, graph: *mut *mut c_void) -> i32;
        pub fn hipGraphInstantiate(
            exec: *mut *mut c_void, graph: *mut c_void,
            err_node: *mut *mut c_void, log: *mut c_char, buf_sz: usize,
        ) -> i32;
        pub fn hipGraphLaunch(exec: *mut c_void, stream: *mut c_void) -> i32;
        pub fn hipGraphExecDestroy(exec: *mut c_void) -> i32;
        pub fn hipGetErrorString(error: i32) -> *const c_char;
    }

    extern "C" {
        pub fn rdna4_q4k_gemv_f16(
            w_qs: *const u8, w_scales_f16: *const u16, w_mins_f16: *const u16,
            x_f16: *const u16, y_f32: *mut f32, m: i32, n: i32, k: i32, stream: *mut c_void,
        ) -> i32;
        pub fn rdna4_iq4_gemv_f16(
            w_qs: *const u8, w_scales_f16: *const u16, lut16: *const f32,
            x_f16: *const u16, y_f32: *mut f32, m: i32, n: i32, k: i32, stream: *mut c_void,
        ) -> i32;
        pub fn rdna4_q8_kv_flash_decode_f16(
            q_f16: *const u16, k_q8: *const i8, k_scale_f16: *const u16,
            v_q8: *const i8, v_scale_f16: *const u16, out_f32: *mut f32,
            q_len: i32, kv_len: i32, num_q_heads: i32, num_kv_heads: i32,
            head_dim: i32, sliding_window: i32, sm_scale: f32, stream: *mut c_void,
        ) -> i32;
        pub fn rdna4_q4_kv_flash_decode_f16(
            q_f16: *const u16, k_q4: *const u8, k_scale_f16: *const u16, k_min_f16: *const u16,
            v_q4: *const u8, v_scale_f16: *const u16, v_min_f16: *const u16, out_f32: *mut f32,
            q_len: i32, kv_len: i32, num_q_heads: i32, num_kv_heads: i32,
            head_dim: i32, sliding_window: i32, sm_scale: f32, stream: *mut c_void,
        ) -> i32;
        pub fn rdna4_deltanet_step_f32(
            state: *mut f32, q: *const f32, k: *const f32, v: *const f32,
            gate: *const f32, beta: *const f32, out: *mut f32,
            num_heads: i32, head_dim: i32, stream: *mut c_void,
        ) -> i32;
        pub fn rdna4_deltanet_chunk_f32(
            state: *mut f32, q: *const f32, k: *const f32, v: *const f32,
            gate: *const f32, beta: *const f32, out: *mut f32,
            chunk_len: i32, num_heads: i32, head_dim: i32, stream: *mut c_void,
        ) -> i32;
        pub fn rdna4_lm_head_q8_topk(
            w_q8: *const i8, w_scale_f16: *const u16, x_f16: *const u16,
            out_ids: *mut i32, out_logits: *mut f32,
            vocab_size: i32, hidden_dim: i32, top_k: i32, stream: *mut c_void,
        ) -> i32;
        pub fn rdna4_dflash2_verify_tree(
            draft_tokens: *const i32, parent_idx: *const i32, target_argmax: *const i32,
            target_probs: *const f32, draft_probs: *const f32, rand_u: *const f32,
            out_accepted_tokens: *mut i32, out_accepted_len: *mut i32,
            num_nodes: i32, greedy: i32, stream: *mut c_void,
        ) -> i32;
        pub fn rdna4_rope_fp64(
            qk: *mut f32, positions: *const i32, num_tokens: i32, num_heads: i32,
            head_dim: i32, rope_theta: f64, freq_scale: f64, stream: *mut c_void,
        ) -> i32;
    }
}

pub fn device_synchronize() -> HipResult<()> {
    #[cfg(all(feature = "hip", has_hip_kernels))]
    { HipError::check(unsafe { ffi::hipDeviceSynchronize() }) }
    #[cfg(not(all(feature = "hip", has_hip_kernels)))]
    { Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
}

pub struct DeviceBuffer<T> { ptr: *mut T, len: usize, _marker: PhantomData<T> }
unsafe impl<T: Send> Send for DeviceBuffer<T> {}

impl<T> DeviceBuffer<T> {
    pub fn alloc(len: usize) -> HipResult<Self> {
        if len == 0 { return Ok(Self { ptr: ptr::null_mut(), len: 0, _marker: PhantomData }); }
        let bytes = len.checked_mul(size_of::<T>()).ok_or(HipError(HIP_ERROR_INVALID_VALUE))?;
        #[cfg(all(feature = "hip", has_hip_kernels))]
        {
            let mut raw: *mut c_void = ptr::null_mut();
            HipError::check(unsafe { ffi::hipMalloc(&mut raw, bytes) })?;
            Ok(Self { ptr: raw.cast::<T>(), len, _marker: PhantomData })
        }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { let _ = bytes; Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }

    pub fn from_host(data: &[T]) -> HipResult<Self> where T: Copy {
        let mut buf = Self::alloc(data.len())?;
        buf.copy_from_host(data)?;
        Ok(buf)
    }

    pub fn copy_from_host(&mut self, data: &[T]) -> HipResult<()> where T: Copy {
        if data.len() != self.len { return Err(HipError(HIP_ERROR_INVALID_VALUE)); }
        if self.len == 0 { return Ok(()); }
        let bytes = self.len.checked_mul(size_of::<T>()).ok_or(HipError(HIP_ERROR_INVALID_VALUE))?;
        #[cfg(all(feature = "hip", has_hip_kernels))]
        {
            HipError::check(unsafe {
                ffi::hipMemcpy(self.ptr.cast(), data.as_ptr().cast(), bytes, ffi::HIP_MEMCPY_HOST_TO_DEVICE)
            })
        }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { let _ = bytes; Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }

    pub fn copy_to_host(&self, dst: &mut [T]) -> HipResult<()> where T: Copy {
        if dst.len() != self.len { return Err(HipError(HIP_ERROR_INVALID_VALUE)); }
        if self.len == 0 { return Ok(()); }
        let bytes = self.len.checked_mul(size_of::<T>()).ok_or(HipError(HIP_ERROR_INVALID_VALUE))?;
        #[cfg(all(feature = "hip", has_hip_kernels))]
        {
            HipError::check(unsafe {
                ffi::hipMemcpy(dst.as_mut_ptr().cast(), self.ptr.cast(), bytes, ffi::HIP_MEMCPY_DEVICE_TO_HOST)
            })
        }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { let _ = bytes; Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }

    pub fn as_ptr(&self) -> *const T { self.ptr }
    pub fn as_mut_ptr(&mut self) -> *mut T { self.ptr }
    pub fn len(&self) -> usize { self.len }
    pub fn is_empty(&self) -> bool { self.len == 0 }
}

impl<T> Drop for DeviceBuffer<T> {
    fn drop(&mut self) {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        if !self.ptr.is_null() { unsafe { let _ = ffi::hipFree(self.ptr.cast()); } }
    }
}

pub struct HipStream { raw: *mut c_void, owned: bool }

impl HipStream {
    pub fn create() -> HipResult<Self> {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        {
            let mut raw: *mut c_void = ptr::null_mut();
            HipError::check(unsafe { ffi::hipStreamCreate(&mut raw) })?;
            Ok(Self { raw, owned: true })
        }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }

    pub fn default_null() -> Self { Self { raw: ptr::null_mut(), owned: false } }
    pub fn as_raw(&self) -> *mut c_void { self.raw }

    pub fn synchronize(&self) -> HipResult<()> {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        { HipError::check(unsafe { ffi::hipStreamSynchronize(self.raw) }) }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }

    pub fn begin_capture(&self, mode: i32) -> HipResult<()> {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        { HipError::check(unsafe { ffi::hipStreamBeginCapture(self.raw, mode) }) }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { let _ = mode; Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }

    pub fn end_capture(&self) -> HipResult<HipGraph> {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        {
            let mut graph: *mut c_void = ptr::null_mut();
            HipError::check(unsafe { ffi::hipStreamEndCapture(self.raw, &mut graph) })?;
            Ok(HipGraph { raw: graph })
        }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }

    pub fn capture_step<F: FnOnce(&HipStream) -> HipResult<()>>(&self, f: F) -> HipResult<HipGraphExec> {
        self.begin_capture(HIP_STREAM_CAPTURE_MODE_GLOBAL)?;
        let res = f(self);
        let graph = self.end_capture()?;
        res?;
        graph.instantiate()
    }
}

impl Drop for HipStream {
    fn drop(&mut self) {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        if self.owned && !self.raw.is_null() { unsafe { let _ = ffi::hipStreamDestroy(self.raw); } }
        let _ = self.owned;
    }
}

pub struct HipGraph { raw: *mut c_void }

impl HipGraph {
    pub fn create() -> HipResult<Self> {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        {
            let mut raw: *mut c_void = ptr::null_mut();
            HipError::check(unsafe { ffi::hipGraphCreate(&mut raw, 0) })?;
            Ok(Self { raw })
        }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }

    pub fn instantiate(&self) -> HipResult<HipGraphExec> {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        {
            let mut exec: *mut c_void = ptr::null_mut();
            HipError::check(unsafe {
                ffi::hipGraphInstantiate(&mut exec, self.raw, ptr::null_mut(), ptr::null_mut(), 0)
            })?;
            Ok(HipGraphExec { raw: exec })
        }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }
}

impl Drop for HipGraph {
    fn drop(&mut self) {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        if !self.raw.is_null() { unsafe { let _ = ffi::hipGraphDestroy(self.raw); } }
    }
}

pub struct HipGraphExec { raw: *mut c_void }

impl HipGraphExec {
    pub fn launch(&self, stream: &HipStream) -> HipResult<()> {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        { HipError::check(unsafe { ffi::hipGraphLaunch(self.raw, stream.as_raw()) }) }
        #[cfg(not(all(feature = "hip", has_hip_kernels)))]
        { let _ = stream; Err(HipError(HIP_ERROR_NOT_SUPPORTED)) }
    }
}

impl Drop for HipGraphExec {
    fn drop(&mut self) {
        #[cfg(all(feature = "hip", has_hip_kernels))]
        if !self.raw.is_null() { unsafe { let _ = ffi::hipGraphExecDestroy(self.raw); } }
    }
}
