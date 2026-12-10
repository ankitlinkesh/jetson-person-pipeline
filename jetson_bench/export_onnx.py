import sys, shutil, onnx
from ultralytics import YOLO
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
W = r".\jetson_bench\night_n.pt"
if __name__ == "__main__":
    for tag, sz in (("640", 640), ("1280", 1280), ("1280x736", (1280, 736))):
        m = YOLO(W)
        p = m.export(format="onnx", imgsz=sz, opset=12, simplify=False, dynamic=False, half=False, end2end=False)
        dst = rf".\jetson_bench\night_n_{tag}.onnx"; shutil.copy(p, dst)
        mod = onnx.load(dst); ops = sorted({n.op_type for n in mod.graph.node})
        print(tag, [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in mod.graph.output], "ops:", ops, flush=True)
