import shutil, sys
from ultralytics import YOLO
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
W = r".\jetson_bench\night_n.pt"
if __name__ == "__main__":
    for tag, sz in (("1080p_1920x1088", (1920, 1088)), ("640p_640x384", (640, 384))):
        p = YOLO(W).export(format="onnx", imgsz=sz, opset=12, simplify=False, dynamic=False)
        shutil.copy(p, rf".\jetson_bench\night_n_{tag}.onnx"); print("ok", tag, flush=True)
