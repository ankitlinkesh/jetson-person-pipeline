# Compare per-frame detections of the Python (py_dump.csv) and Rust (rust_*.csv) pipelines.
# usage: python3 compare_dumps.py py_dump.csv rust.csv [rust_frame_offset=1]
import sys, collections
import numpy as np

def load(p, off=0):
    d = collections.defaultdict(list)
    for line in open(p):
        f, x1, y1, x2, y2, s = line.strip().split(",")
        d[int(f) + off].append((float(x1), float(y1), float(x2), float(y2), float(s)))
    return d

def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i / u if u > 0 else 0.0

py = load(sys.argv[1]); off = int(sys.argv[3]) if len(sys.argv) > 3 else 1
ru = load(sys.argv[2], off)
frames = sorted(set(ru))
tp = only_py = only_ru = 0; miss_scores = []; extra_scores = []; sdiff = []
for f in frames:
    a, b = py.get(f, []), ru.get(f, [])
    used = set()
    for p in a:
        best, bj = 0.0, -1
        for j, r in enumerate(b):
            if j in used: continue
            v = iou(p, r)
            if v > best: best, bj = v, j
        if best >= 0.5:
            used.add(bj); tp += 1; sdiff.append(abs(p[4] - b[bj][4]))
        else:
            only_py += 1; miss_scores.append(p[4])
    for j, r in enumerate(b):
        if j not in used:
            only_ru += 1; extra_scores.append(r[4])
print("frames compared", len(frames))
print("matched (IoU>=0.5): %d | only Python: %d | only Rust: %d" % (tp, only_py, only_ru))
if sdiff: print("matched score |diff|: mean %.4f max %.4f" % (np.mean(sdiff), np.max(sdiff)))
if miss_scores: print("Python-only scores: mean %.3f (min %.3f max %.3f)" % (np.mean(miss_scores), min(miss_scores), max(miss_scores)))
if extra_scores: print("Rust-only scores: mean %.3f" % np.mean(extra_scores))

# Are the Python-only detections near-duplicates of boxes Rust kept (NMS difference) or genuinely different objects?
dup = 0; far = 0; ious = []
for f in frames:
    a, b = py.get(f, []), ru.get(f, [])
    for p in a:
        m = max([iou(p, r) for r in b] or [0.0])
        if max([iou(p, r) for r in b if abs(r[4]-p[4]) < 1e-9] or [0.0]) >= 0.5:
            continue
        # counted as unmatched above only if no free Rust box; report overlap with ANY Rust box
        if m >= 0.5 and max([r[4] for r in b if iou(p, r) >= 0.5] or [0]) >= p[4] - 0.3:
            pass
    # recompute simply: unmatched = Python boxes not 1:1 matched
used = set()
dup = far = 0
for f in frames:
    a, b = py.get(f, []), ru.get(f, [])
    taken = set()
    for p in a:
        best, bj = 0.0, -1
        for j, r in enumerate(b):
            if j in taken: continue
            v = iou(p, r)
            if v > best: best, bj = v, j
        if best >= 0.5:
            taken.add(bj)
        else:
            anyiou = max([iou(p, r) for r in b] or [0.0])
            if anyiou >= 0.5: dup += 1
            else: far += 1
print("Python-only boxes that overlap (IoU>=0.5) a box Rust KEPT (duplicates): %d | overlap nothing Rust kept: %d" % (dup, far))
