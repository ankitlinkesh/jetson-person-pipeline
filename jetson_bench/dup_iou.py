import sys, collections
import numpy as np
def load(p, off=0):
    d = collections.defaultdict(list)
    for l in open(p):
        f, x1, y1, x2, y2, s = l.strip().split(","); d[int(f) + off].append((float(x1), float(y1), float(x2), float(y2), float(s)))
    return d
def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1])); i = ix*iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i
    return i/u if u > 0 else 0.0
py, ru = load(sys.argv[1]), load(sys.argv[2], 1)
# within the PYTHON output alone: pairs of kept boxes whose IoU exceeds 0.7 (should be impossible for a correct NMS)
pairs = tot = 0; vals = []
for f, a in py.items():
    for i in range(len(a)):
        for j in range(i+1, len(a)):
            v = iou(a[i], a[j]); tot += 1
            if v > 0.7: pairs += 1; vals.append(v)
print("Python output: kept pairs with IoU > 0.7 : %d  (max IoU %.3f, mean %.3f)" % (pairs, max(vals or [0]), np.mean(vals or [0])))
pairs = 0; vals = []
for f, a in ru.items():
    for i in range(len(a)):
        for j in range(i+1, len(a)):
            v = iou(a[i], a[j])
            if v > 0.7: pairs += 1; vals.append(v)
print("Rust   output: kept pairs with IoU > 0.7 : %d" % pairs)
