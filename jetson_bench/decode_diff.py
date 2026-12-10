# Compare frame N as decoded by OpenCV vs by ffmpeg (raw bgr24 pipe), to find input-pixel differences.
import subprocess, sys
import numpy as np, cv2
video = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 5
cap = cv2.VideoCapture(video)
for _ in range(N + 1):
    ok, a = cap.read()
H, W = a.shape[:2]
extra = sys.argv[3:]  # extra ffmpeg filter/flags to test, e.g. -vf scale=out_color_matrix=bt709
p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", video] + extra + ["-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
for _ in range(N + 1):
    b = np.frombuffer(p.stdout.read(W * H * 3), dtype=np.uint8).reshape(H, W, 3)
p.kill()
d = a.astype(np.int32) - b.astype(np.int32)
print("frame", N, "shape", a.shape, "| mean signed diff per channel (cv2 - ffmpeg) B,G,R:", d.reshape(-1, 3).mean(0).round(3))
print("mean |diff| %.3f  max |diff| %d  pixels differing by >2: %.1f%%" % (np.abs(d).mean(), np.abs(d).max(), 100.0 * (np.abs(d) > 2).mean()))
print("mean brightness cv2 %.2f ffmpeg %.2f" % (a.mean(), b.mean()))
