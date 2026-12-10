import numpy as np, subprocess, sys
R = r".\rust_pipeline"
for tag, (sw, sh, W, H) in {"720p": (720, 1280, 736, 1280), "640p": (360, 640, 384, 640), "1080p": (1080, 1920, 1088, 1920)}.items():
    o = subprocess.run([R + r"\target\release\vision_pipe.exe", R + r"\ref\frame150.bgr", "720", "1280", str(sw), str(sh), str(W), str(H), R + rf"\ref\rust_{tag}.f32", "30"], capture_output=True, text=True).stdout.strip()
    a = np.fromfile(R + rf"\ref\rust_{tag}.f32", dtype=np.float32); b = np.fromfile(R + rf"\ref\ref_{tag}.f32", dtype=np.float32)
    d = np.abs(a - b) * 255
    print(tag, "| max diff %.2f /255 | mean diff %.4f /255 | pixels differing by >2/255: %.3f%% |" % (d.max(), d.mean(), 100 * (d > 2).mean()), o)
