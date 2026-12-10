// Small CLI used to validate the Rust preprocessing against OpenCV and to time it.
// usage: vision_pipe <raw_bgr_frame> <src_w> <src_h> <sw> <sh> <model_w> <model_h> <out_f32> [repeat]
use vision_pipe::{letterbox_chw, Letterbox};
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 9 {
        eprintln!("usage: vision_pipe <raw_bgr_frame> <src_w> <src_h> <sw> <sh> <model_w> <model_h> <out_f32> [repeat]");
        std::process::exit(2);
    }
    let n = |i: usize| a[i].parse::<usize>().expect("number");
    let (src_w, src_h, sw, sh, w, h) = (n(2), n(3), n(4), n(5), n(6), n(7));
    let src = std::fs::read(&a[1]).expect("read frame");
    let lb = Letterbox::new(src_w, src_h, sw, sh, w, h);
    let mut out = vec![0.0f32; 3 * w * h];
    letterbox_chw(&src, &lb, true, &mut out);
    let bytes: Vec<u8> = out.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&a[8], bytes).expect("write out");
    let repeat = if a.len() > 9 { a[9].parse::<usize>().unwrap_or(50) } else { 50 };
    let t = Instant::now();
    for _ in 0..repeat {
        letterbox_chw(&src, &lb, true, &mut out);
    }
    println!("rust letterbox+normalise: {:.2} ms/frame (single thread, {} runs)", t.elapsed().as_secs_f64() * 1000.0 / repeat as f64, repeat);
}
