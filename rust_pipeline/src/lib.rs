//! Hardware-independent parts of the Aerial person detector pipeline.
//! Mirrors jetson_bench/video_bench.py: letterbox + normalise -> (engine) -> decode -> NMS -> map back.
//! Raw model output is (1, 5, N): cx, cy, w, h, person score, in model-input pixels.

#[cfg(feature = "trt")]
pub mod trt;

/// Letterbox geometry: the frame is resized to (sw, sh) and centred on a (w, h) canvas.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Letterbox {
    pub src_w: usize,
    pub src_h: usize,
    pub sw: usize,
    pub sh: usize,
    pub w: usize,
    pub h: usize,
    pub left: usize,
    pub top: usize,
}

impl Letterbox {
    pub fn new(src_w: usize, src_h: usize, sw: usize, sh: usize, w: usize, h: usize) -> Self {
        assert!(sw <= w && sh <= h, "resized frame must fit in the model input");
        Letterbox { src_w, src_h, sw, sh, w, h, left: (w - sw) / 2, top: (h - sh) / 2 }
    }

    /// Map a box (x1, y1, x2, y2) in model-input pixels back to source-frame pixels, clipped to the frame.
    pub fn unmap(&self, b: [f32; 4]) -> [f32; 4] {
        let sx = self.sw as f32 / self.src_w as f32;
        let sy = self.sh as f32 / self.src_h as f32;
        let cl = |v: f32, hi: usize| v.max(0.0).min(hi as f32);
        [
            cl((b[0] - self.left as f32) / sx, self.src_w),
            cl((b[1] - self.top as f32) / sy, self.src_h),
            cl((b[2] - self.left as f32) / sx, self.src_w),
            cl((b[3] - self.top as f32) / sy, self.src_h),
        ]
    }
}

/// Bilinear resize (half-pixel centres, same convention as OpenCV INTER_LINEAR) of an interleaved
/// 3-channel u8 image, written straight into a planar CHW float buffer with letterbox padding.
/// `bgr_to_rgb` swaps channel order while writing. Output values are in 0..1; padding is 114/255.
pub fn letterbox_chw(src: &[u8], lb: &Letterbox, bgr_to_rgb: bool, out: &mut [f32]) {
    assert_eq!(src.len(), lb.src_w * lb.src_h * 3);
    assert_eq!(out.len(), 3 * lb.w * lb.h);
    out.iter_mut().for_each(|v| *v = 114.0 / 255.0);
    let plane = lb.w * lb.h;
    let (fx, fy) = (lb.src_w as f32 / lb.sw as f32, lb.src_h as f32 / lb.sh as f32);
    for y in 0..lb.sh {
        let sy = ((y as f32 + 0.5) * fy - 0.5).max(0.0);
        let y0 = (sy.floor() as usize).min(lb.src_h - 1);
        let y1 = (y0 + 1).min(lb.src_h - 1);
        let wy = sy - y0 as f32;
        for x in 0..lb.sw {
            let sx = ((x as f32 + 0.5) * fx - 0.5).max(0.0);
            let x0 = (sx.floor() as usize).min(lb.src_w - 1);
            let x1 = (x0 + 1).min(lb.src_w - 1);
            let wx = sx - x0 as f32;
            let o = (y + lb.top) * lb.w + (x + lb.left);
            for c in 0..3 {
                let at = |yy: usize, xx: usize| src[(yy * lb.src_w + xx) * 3 + c] as f32;
                let v = at(y0, x0) * (1.0 - wx) * (1.0 - wy)
                    + at(y0, x1) * wx * (1.0 - wy)
                    + at(y1, x0) * (1.0 - wx) * wy
                    + at(y1, x1) * wx * wy;
                let ch = if bgr_to_rgb { 2 - c } else { c };
                out[ch * plane + o] = v / 255.0;
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Detection {
    /// x1, y1, x2, y2
    pub bbox: [f32; 4],
    pub score: f32,
}

/// Decode the raw (1, 5, n) output (laid out as 5 rows of n values) and drop scores below `conf`.
pub fn decode(raw: &[f32], n: usize, conf: f32) -> Vec<Detection> {
    assert_eq!(raw.len(), 5 * n);
    let (cx, cy, w, h, s) = (&raw[0..n], &raw[n..2 * n], &raw[2 * n..3 * n], &raw[3 * n..4 * n], &raw[4 * n..5 * n]);
    (0..n)
        .filter(|&i| s[i] >= conf)
        .map(|i| Detection { bbox: [cx[i] - w[i] / 2.0, cy[i] - h[i] / 2.0, cx[i] + w[i] / 2.0, cy[i] + h[i] / 2.0], score: s[i] })
        .collect()
}

pub fn iou(a: &[f32; 4], b: &[f32; 4]) -> f32 {
    let (ix1, iy1, ix2, iy2) = (a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3]));
    let inter = (ix2 - ix1).max(0.0) * (iy2 - iy1).max(0.0);
    let union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if union > 0.0 { inter / union } else { 0.0 }
}

/// Greedy non-maximum suppression, highest score first (same behaviour as OpenCV NMSBoxes with eta = 1).
pub fn nms(mut dets: Vec<Detection>, iou_thr: f32) -> Vec<Detection> {
    dets.sort_by(|a, b| b.score.partial_cmp(&a.score).unwrap_or(std::cmp::Ordering::Equal));
    let mut keep: Vec<Detection> = Vec::with_capacity(dets.len());
    for d in dets {
        if keep.iter().all(|k| iou(&k.bbox, &d.bbox) <= iou_thr) {
            keep.push(d);
        }
    }
    keep
}

/// decode + NMS + map back to the source frame.
pub fn postprocess(raw: &[f32], n: usize, conf: f32, iou_thr: f32, lb: &Letterbox) -> Vec<Detection> {
    nms(decode(raw, n, conf), iou_thr)
        .into_iter()
        .map(|d| Detection { bbox: lb.unmap(d.bbox), score: d.score })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lb720() -> Letterbox {
        Letterbox::new(720, 1280, 720, 1280, 736, 1280)
    }

    #[test]
    fn letterbox_geometry_matches_python_pipeline() {
        let lb = lb720();
        assert_eq!((lb.left, lb.top), (8, 0));
        assert_eq!(lb.unmap([8.0, 0.0, 728.0, 1280.0]), [0.0, 0.0, 720.0, 1280.0]);
        let lb640 = Letterbox::new(720, 1280, 360, 640, 384, 640);
        assert_eq!((lb640.left, lb640.top), (12, 0));
        assert_eq!(lb640.unmap([12.0 + 180.0, 320.0, 12.0 + 190.0, 330.0]), [360.0, 640.0, 380.0, 660.0]);
    }

    #[test]
    fn padding_and_channel_order() {
        let lb = Letterbox::new(2, 2, 2, 2, 4, 2);
        // four BGR pixels: (10,20,30) everywhere
        let src: Vec<u8> = (0..4).flat_map(|_| [10u8, 20, 30]).collect();
        let mut out = vec![0.0f32; 3 * 4 * 2];
        letterbox_chw(&src, &lb, true, &mut out);
        let plane = 8;
        assert!((out[0] - 114.0 / 255.0).abs() < 1e-6); // padding, R plane
        let i = 1; // first image column (left = 1)
        assert!((out[i] - 30.0 / 255.0).abs() < 1e-6); // R plane holds source channel 2
        assert!((out[plane + i] - 20.0 / 255.0).abs() < 1e-6);
        assert!((out[2 * plane + i] - 10.0 / 255.0).abs() < 1e-6);
    }

    #[test]
    fn bilinear_downscale_is_average_of_2x2() {
        let lb = Letterbox::new(2, 2, 1, 1, 1, 1);
        let src: Vec<u8> = vec![0, 0, 0, 100, 100, 100, 100, 100, 100, 200, 200, 200];
        let mut out = vec![0.0f32; 3];
        letterbox_chw(&src, &lb, false, &mut out);
        assert!((out[0] - 100.0 / 255.0).abs() < 1e-5);
    }

    #[test]
    fn decode_and_nms() {
        // three candidates: two heavily overlapping (scores .9/.6) and one separate (.5); one below threshold (.1)
        let n = 4;
        let mut raw = vec![0.0f32; 5 * n];
        let c = [(100.0, 100.0, 20.0, 20.0, 0.9), (102.0, 100.0, 20.0, 20.0, 0.6), (300.0, 300.0, 20.0, 20.0, 0.5), (500.0, 500.0, 20.0, 20.0, 0.1)];
        for (i, v) in c.iter().enumerate() {
            raw[i] = v.0; raw[n + i] = v.1; raw[2 * n + i] = v.2; raw[3 * n + i] = v.3; raw[4 * n + i] = v.4;
        }
        let lb = lb720();
        let out = postprocess(&raw, n, 0.30, 0.7, &lb);
        assert_eq!(out.len(), 2);
        assert!((out[0].score - 0.9).abs() < 1e-6);
        // box 1: centre (100,100) size 20 -> (90,90,110,110) minus left pad 8
        assert_eq!(out[0].bbox, [82.0, 90.0, 102.0, 110.0]);
    }

    #[test]
    fn iou_basics() {
        assert!((iou(&[0.0, 0.0, 10.0, 10.0], &[0.0, 0.0, 10.0, 10.0]) - 1.0).abs() < 1e-6);
        assert_eq!(iou(&[0.0, 0.0, 10.0, 10.0], &[20.0, 20.0, 30.0, 30.0]), 0.0);
    }
}
