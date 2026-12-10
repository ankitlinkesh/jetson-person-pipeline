#!/usr/bin/env python3
# Real-video TensorRT benchmark for the Jetson Nano (Python 3.6, TensorRT 8.2, OpenCV 4.1, numpy 1.13, no PyCUDA).
# usage: python3 video_bench.py <engine> <video> <scale_w> <scale_h> <conf> [annotated_out.avi]
#   scale_w/scale_h = size the frame is resized to before letterbox padding (e.g. 720 1280 / 1080 1920 / 360 640)
import sys, time, ctypes, glob
import numpy as np
import cv2
import tensorrt as trt

engine_path, video, sw, sh, conf = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
out_path = sys.argv[6] if len(sys.argv) > 6 else None
IOU = 0.7

cudart = ctypes.CDLL((glob.glob("/usr/local/cuda/lib64/libcudart.so*") or ["libcudart.so"])[0])
cudart.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
cudart.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]


def check(code):
    if code != 0:
        raise RuntimeError("CUDA error %d" % code)


logger = trt.Logger(trt.Logger.WARNING)
with open(engine_path, "rb") as f, trt.Runtime(logger) as rt:
    engine = rt.deserialize_cuda_engine(f.read())
ctx = engine.create_execution_context()
in_shape = tuple(engine.get_binding_shape(0)); out_shape = tuple(engine.get_binding_shape(1))
H, W = in_shape[2], in_shape[3]
in_bytes = int(np.prod(in_shape)) * 4; out_bytes = int(np.prod(out_shape)) * 4
d_in = ctypes.c_void_p(); d_out = ctypes.c_void_p()
check(cudart.cudaMalloc(ctypes.byref(d_in), in_bytes)); check(cudart.cudaMalloc(ctypes.byref(d_out), out_bytes))
h_out = np.empty(out_shape, dtype=np.float32)
bindings = [int(d_in.value), int(d_out.value)]
print("engine", engine_path, "input", in_shape, "output", out_shape, "frame resized to %dx%d" % (sw, sh), "conf", conf, flush=True)


def prep(frame):
    img = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_LINEAR) if (frame.shape[1], frame.shape[0]) != (sw, sh) else frame
    top = (H - sh) // 2; left = (W - sw) // 2
    canvas = np.full((H, W, 3), 114, dtype=np.uint8)
    canvas[top:top + sh, left:left + sw] = img
    return np.ascontiguousarray(cv2.dnn.blobFromImage(canvas, 1 / 255.0, (W, H), swapRB=True)), left, top


def post(pred):
    p = pred[0].T  # (N, 5): cx, cy, w, h, score
    m = p[:, 4] >= conf
    p = p[m]
    if len(p) == 0:
        return []
    boxes = [[float(x - w / 2), float(y - h / 2), float(w), float(h)] for x, y, w, h in p[:, :4]]
    idx = cv2.dnn.NMSBoxes(boxes, [float(s) for s in p[:, 4]], conf, IOU)
    idx = np.array(idx).reshape(-1)
    return [(boxes[i], float(p[i, 4])) for i in idx]


def infer(blob):
    check(cudart.cudaMemcpy(d_in, blob.ctypes.data_as(ctypes.c_void_p), in_bytes, 1))
    if not ctx.execute_v2(bindings):
        raise RuntimeError("execute_v2 failed")
    check(cudart.cudaMemcpy(h_out.ctypes.data_as(ctypes.c_void_p), d_out, out_bytes, 2))
    return h_out


cap = cv2.VideoCapture(video)
if not cap.isOpened():
    sys.exit("cannot open video")
for _ in range(10):  # warm-up on the first frame
    ok, fr = cap.read()
    if ok:
        blob, _, _ = prep(fr); post(infer(blob))
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
writer = None
t_dec = t_pre = t_inf = t_post = 0.0; dets = []; n = 0; t_all0 = time.time()
while True:
    a = time.time(); ok, fr = cap.read(); b = time.time()
    if not ok:
        break
    blob, left, top = prep(fr); c = time.time()
    out = infer(blob); d = time.time()
    res = post(out); dets.append(len(res)); e = time.time()
    if out_path:  # drawing is outside the timed stages
        fh, fw = fr.shape[:2]; sx = sw / float(fw); sy = sh / float(fh)
        for (x, y, w, h), sc in res:
            x1 = int((x - left) / sx); y1 = int((y - top) / sy); x2 = int((x + w - left) / sx); y2 = int((y + h - top) / sy)
            cv2.rectangle(fr, (x1, y1), (x2, y2), (255, 80, 0), 2)
            cv2.putText(fr, "%.2f" % sc, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        if writer is None:
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"MJPG"), 25, (fw, fh))
        writer.write(fr)
    t_dec += b - a; t_pre += c - b; t_inf += d - c; t_post += e - d; n += 1
wall = time.time() - t_all0
if writer is not None:
    writer.release()
ms = lambda t: 1000.0 * t / n
print("frames %d | decode %.1f ms | resize+preprocess %.1f ms | TensorRT infer (H2D+GPU+D2H) %.1f ms | postprocess %.1f ms" % (n, ms(t_dec), ms(t_pre), ms(t_inf), ms(t_post)))
print("END-TO-END %.1f ms/frame = %.1f FPS (wall)  |  model-only %.1f FPS  |  detections/frame %.1f (min %d max %d)" % (
    1000.0 * wall / n, n / wall, 1000.0 / ms(t_inf), float(np.mean(dets)), min(dets), max(dets)), flush=True)
