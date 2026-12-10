//! Safe wrapper over the C++ TensorRT shim (shim/trt_shim.cpp). Only built with `--features trt` (on the Jetson).
use std::ffi::CString;
use std::os::raw::{c_char, c_int, c_void};

unsafe extern "C" {
    fn vp_create(engine_path: *const c_char) -> *mut c_void;
    fn vp_dims(h: *mut c_void, binding: c_int, dims: *mut c_int) -> c_int;
    fn vp_host_alloc(n: usize) -> *mut f32;
    fn vp_host_free(p: *mut f32);
    fn vp_infer(h: *mut c_void, input: *const f32, output: *mut f32) -> c_int;
    fn vp_destroy(h: *mut c_void);
    fn vp_frame_alloc(h: *mut c_void, nbytes: usize) -> *mut u8;
    fn vp_infer_frame(h: *mut c_void, frame: *const u8, src_w: c_int, src_h: c_int, sw: c_int, sh: c_int,
                         w: c_int, h2: c_int, left: c_int, top: c_int, swap_rb: c_int, out: *mut f32) -> c_int;
}

/// A loaded TensorRT engine with pinned host input/output buffers.
pub struct Engine {
    h: *mut c_void,
    pub in_dims: [i32; 4],
    pub out_dims: [i32; 4],
    in_buf: *mut f32,
    in_len: usize,
    out_buf: *mut f32,
    out_len: usize,
    frame_buf: *mut u8,
    frame_len: usize,
}

impl Engine {
    pub fn load(path: &str) -> Result<Engine, String> {
        let c = CString::new(path).map_err(|e| e.to_string())?;
        let h = unsafe { vp_create(c.as_ptr()) };
        if h.is_null() {
            return Err(format!("could not load engine {path}"));
        }
        let (mut i, mut o) = ([0i32; 4], [0i32; 4]);
        unsafe {
            vp_dims(h, 0, i.as_mut_ptr());
            vp_dims(h, 1, o.as_mut_ptr());
        }
        let in_len: usize = i.iter().map(|&v| v as usize).product();
        let out_len: usize = o.iter().map(|&v| v as usize).product();
        let in_buf = unsafe { vp_host_alloc(in_len) };
        let out_buf = unsafe { vp_host_alloc(out_len) };
        if in_buf.is_null() || out_buf.is_null() {
            return Err("pinned host allocation failed".into());
        }
        Ok(Engine { h, in_dims: i, out_dims: o, in_buf, in_len, out_buf, out_len, frame_buf: std::ptr::null_mut(), frame_len: 0 })
    }

    /// The input tensor (1, 3, H, W) as a flat CHW buffer to fill before `infer`.
    pub fn input_mut(&mut self) -> &mut [f32] {
        unsafe { std::slice::from_raw_parts_mut(self.in_buf, self.in_len) }
    }

    /// Pinned host buffer for one source frame (BGR, interleaved). Use with `infer_frame` (GPU preprocessing).
    pub fn frame_mut(&mut self, nbytes: usize) -> Result<&mut [u8], String> {
        if self.frame_buf.is_null() {
            let p = unsafe { vp_frame_alloc(self.h, nbytes) };
            if p.is_null() { return Err("frame allocation failed".into()); }
            self.frame_buf = p;
            self.frame_len = nbytes;
        }
        assert_eq!(self.frame_len, nbytes);
        Ok(unsafe { std::slice::from_raw_parts_mut(self.frame_buf, self.frame_len) })
    }

    /// Upload the frame in `frame_mut`, letterbox/normalise it on the GPU, run the engine, return the raw output.
    pub fn infer_frame(&mut self, lb: &crate::Letterbox, bgr_to_rgb: bool) -> Result<&[f32], i32> {
        let rc = unsafe {
            vp_infer_frame(self.h, self.frame_buf, lb.src_w as c_int, lb.src_h as c_int, lb.sw as c_int, lb.sh as c_int,
                              lb.w as c_int, lb.h as c_int, lb.left as c_int, lb.top as c_int, bgr_to_rgb as c_int, self.out_buf)
        };
        if rc != 0 { return Err(rc); }
        Ok(unsafe { std::slice::from_raw_parts(self.out_buf, self.out_len) })
    }

    /// Run the engine; returns the raw output (1, 5, N) as a flat slice.
    pub fn infer(&mut self) -> Result<&[f32], i32> {
        let rc = unsafe { vp_infer(self.h, self.in_buf, self.out_buf) };
        if rc != 0 {
            return Err(rc);
        }
        Ok(unsafe { std::slice::from_raw_parts(self.out_buf, self.out_len) })
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe {
            vp_host_free(self.in_buf);
            vp_host_free(self.out_buf);
            vp_destroy(self.h);
        }
    }
}
