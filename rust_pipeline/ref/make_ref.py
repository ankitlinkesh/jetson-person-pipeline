import cv2, numpy as np, sys
c = cv2.VideoCapture(r"data\droneshot.mp4"); c.set(1, 150); ok, f = c.read()
f.tofile(r".\rust_pipeline\ref\frame150.bgr")
for tag, (sw, sh, W, H) in {"720p": (720, 1280, 736, 1280), "640p": (360, 640, 384, 640), "1080p": (1080, 1920, 1088, 1920)}.items():
    img = cv2.resize(f, (sw, sh), interpolation=cv2.INTER_LINEAR) if (sw, sh) != (f.shape[1], f.shape[0]) else f
    top = (H - sh) // 2; left = (W - sw) // 2
    canvas = np.full((H, W, 3), 114, dtype=np.uint8); canvas[top:top + sh, left:left + sw] = img
    blob = cv2.dnn.blobFromImage(canvas, 1 / 255.0, (W, H), swapRB=True).astype(np.float32); blob.tofile(rf".\rust_pipeline\ref\ref_{tag}.f32")
print("ref ok", f.shape)
