// Rust equivalent of jetson_bench/video_bench.py (no Python, no OpenCV).
// usage: jetson_bench <engine> <video> <scale_w> <scale_h> <conf> [src_w src_h]
// Decode = `ffmpeg` piping raw BGR frames. Preprocess + postprocess = this crate. Inference = TensorRT via the C++ shim.
// Set VP_OUT=<file.mp4> to also write an annotated H.264 video (boxes drawn on the frame; slows the run, so time without it).
// Set VP_DUMP=<file> to write "frame,x1,y1,x2,y2,score" rows for comparing with the Python output.
use vision_pipe::{Letterbox, letterbox_chw, postprocess, trt::Engine};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

/// Draw a rectangle outline (thickness px) into an interleaved BGR frame.
fn draw_box(buf: &mut [u8], w: usize, h: usize, b: [f32; 4], bgr: [u8; 3], t: usize) {
    let (x1, y1) = (b[0].max(0.0) as usize, b[1].max(0.0) as usize);
    let (x2, y2) = ((b[2] as usize).min(w - 1), (b[3] as usize).min(h - 1));
    if x2 <= x1 || y2 <= y1 { return; }
    let mut put = |x: usize, y: usize| { let i = (y * w + x) * 3; buf[i..i + 3].copy_from_slice(&bgr); };
    for k in 0..t {
        for x in x1..=x2 { put(x, (y1 + k).min(h - 1)); put(x, y2.saturating_sub(k)); }
        for y in y1..=y2 { put((x1 + k).min(w - 1), y); put(x2.saturating_sub(k), y); }
    }
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    if a.len() < 6 {
        eprintln!("usage: jetson_bench <engine> <video> <scale_w> <scale_h> <conf> [src_w src_h]");
        std::process::exit(2);
    }
    let (sw, sh): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    let conf: f32 = a[5].parse().unwrap();
    let (src_w, src_h): (usize, usize) = if a.len() >= 8 { (a[6].parse().unwrap(), a[7].parse().unwrap()) } else { (720, 1280) };
    const IOU: f32 = 0.7;

    let mut eng = Engine::load(&a[1]).expect("engine");
    let (h, w) = (eng.in_dims[2] as usize, eng.in_dims[3] as usize);
    let n = eng.out_dims[2] as usize;
    let lb = Letterbox::new(src_w, src_h, sw, sh, w, h);
    println!("engine {} input {:?} output {:?} frame resized to {sw}x{sh} conf {conf}", a[1], &eng.in_dims, &eng.out_dims);

    let mut child = Command::new("ffmpeg")
        .args(["-v", "error", "-i", &a[2], "-f", "rawvideo", "-pix_fmt", "bgr24", "-"])
        .stdout(Stdio::piped()).stderr(Stdio::null()).spawn().expect("ffmpeg");
    let mut pipe = child.stdout.take().unwrap();
    let nbytes = src_w * src_h * 3;
    let gpu = std::env::var("VP_PRE").map(|v| v != "cpu").unwrap_or(true); // GPU preprocessing unless VP_PRE=cpu
    let mut frame = vec![0u8; nbytes];
    if gpu { eng.frame_mut(nbytes).expect("pinned frame"); }
    println!("preprocessing on {}", if gpu { "GPU (CUDA kernel)" } else { "CPU (Rust)" });
    let mut enc = std::env::var("VP_OUT").ok().map(|p| {
        Command::new("ffmpeg").args(["-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", &format!("{src_w}x{src_h}"), "-r", "25", "-i", "-",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p", &p]).stdin(Stdio::piped()).spawn().expect("ffmpeg encoder")
    });
    let mut dump = std::env::var("VP_DUMP").ok().map(|p| std::io::BufWriter::new(std::fs::File::create(p).unwrap()));

    // warm-up on the first frame (not counted in the timings)
    let mut first = true;
    let (mut t_dec, mut t_pre, mut t_inf, mut t_post) = (0f64, 0f64, 0f64, 0f64);
    let mut counts: Vec<usize> = Vec::new();
    let cand_debug = std::env::var("VP_CAND").is_ok();
    let mut cand_total = 0usize;
    let mut wall0 = Instant::now();
    loop {
        let t0 = Instant::now();
        let read = if gpu { pipe.read_exact(eng.frame_mut(nbytes).unwrap()) } else { pipe.read_exact(&mut frame) };
        if read.is_err() { break; }
        let t1 = Instant::now();
        if first {
            for _ in 0..10 {
                let raw = if gpu { eng.infer_frame(&lb, true).expect("infer") } else { letterbox_chw(&frame, &lb, true, eng.input_mut()); eng.infer().expect("infer") };
                let _ = postprocess(raw, n, conf, IOU, &lb);
            }
            first = false;
            wall0 = Instant::now();
            continue; // restart timing; the warm-up frame is not counted
        }
        // GPU path: upload + CUDA preprocess + TensorRT + download run as one pipeline, so they are timed together.
        let mut pre = 0f64;
        let raw = if gpu {
            eng.infer_frame(&lb, true).expect("infer")
        } else {
            letterbox_chw(&frame, &lb, true, eng.input_mut());
            pre = t1.elapsed().as_secs_f64();
            eng.infer().expect("infer")
        };
        let t3 = Instant::now();
        let dets = postprocess(raw, n, conf, IOU, &lb);
        let t4 = Instant::now();
        if cand_debug { cand_total += vision_pipe::decode(raw, n, conf).len(); }
        if let Some(d) = dump.as_mut() {
            for k in &dets { writeln!(d, "{},{:.1},{:.1},{:.1},{:.1},{:.3}", counts.len(), k.bbox[0], k.bbox[1], k.bbox[2], k.bbox[3], k.score).unwrap(); }
        }
        if let Some(e) = enc.as_mut() {
            let buf: &mut [u8] = if gpu { eng.frame_mut(nbytes).unwrap() } else { &mut frame };
            for k in &dets { draw_box(buf, src_w, src_h, k.bbox, [255, 80, 0], 2); }
            e.stdin.as_mut().unwrap().write_all(buf).unwrap();
        }
        counts.push(dets.len());
        let s = |x: Instant, y: Instant| y.duration_since(x).as_secs_f64();
        t_dec += s(t0, t1); t_pre += pre; t_inf += s(t1, t3) - pre; t_post += s(t3, t4);
    }
    let wall = wall0.elapsed().as_secs_f64();
    let nf = counts.len() as f64;
    let ms = |t: f64| 1000.0 * t / nf;
    println!("frames {} | decode(pipe read) {:.1} ms | CPU preprocess {:.1} ms | upload+[GPU preprocess]+TensorRT+download {:.1} ms | postprocess {:.1} ms",
        counts.len(), ms(t_dec), ms(t_pre), ms(t_inf), ms(t_post));
    println!("END-TO-END {:.1} ms/frame = {:.1} FPS (wall)  |  model-only {:.1} FPS  |  detections/frame {:.1} (min {} max {})",
        1000.0 * wall / nf, nf / wall, 1000.0 / ms(t_inf),
        counts.iter().sum::<usize>() as f64 / nf, counts.iter().min().unwrap_or(&0), counts.iter().max().unwrap_or(&0));
    if cand_debug { println!("candidates >= conf before NMS: {:.1}/frame", cand_total as f64 / nf); }
    let _ = child.kill();
    if let Some(mut e) = enc { drop(e.stdin.take()); let _ = e.wait(); }
}
