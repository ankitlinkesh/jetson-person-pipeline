import cv2, numpy as np
rng = np.random.RandomState(0)
def iou(a, b):  # boxes x,y,w,h (float)
    ix = max(0.0, min(a[0]+a[2], b[0]+b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[1]+a[3], b[1]+b[3]) - max(a[1], b[1])); i = ix*iy
    u = a[2]*a[3] + b[2]*b[3] - i
    return i / u if u > 0 else 0.0
def nms_float(boxes, scores, thr):  # same algorithm as the Rust nms()
    order = sorted(range(len(boxes)), key=lambda i: -scores[i]); keep = []
    for i in order:
        if all(iou(boxes[k], boxes[i]) <= thr for k in keep): keep.append(i)
    return keep
tot_cv = tot_fl = diff_sets = 0
for t in range(2000):
    base = [rng.uniform(0, 600), rng.uniform(0, 600)]; sz = rng.uniform(10, 24)
    n = rng.randint(2, 6)
    boxes = [[base[0] + rng.uniform(-4, 4), base[1] + rng.uniform(-4, 4), sz + rng.uniform(-2, 2), sz + rng.uniform(-2, 2)] for _ in range(n)]
    scores = list(rng.uniform(0.31, 0.9, n))
    cv = sorted(np.array(cv2.dnn.NMSBoxes(boxes, [float(s) for s in scores], 0.3, 0.7)).reshape(-1).tolist())
    fl = sorted(nms_float(boxes, scores, 0.7))
    tot_cv += len(cv); tot_fl += len(fl); diff_sets += (cv != fl)
print("clusters 2000 | kept by OpenCV NMSBoxes: %d | kept by exact float NMS: %d | clusters where the sets differ: %d" % (tot_cv, tot_fl, diff_sets))
