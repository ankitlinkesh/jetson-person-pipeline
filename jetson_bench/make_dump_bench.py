# Creates video_bench_dump.py from video_bench.py: same pipeline, plus a CSV of every detection
# (frame,x1,y1,x2,y2,score in source-frame pixels) and the mean number of pre-NMS candidates per frame,
# so it can be compared with the Rust output.
s = open("video_bench.py").read()
old = "res = post(out); dets.append(len(res))"
assert old in s
hook = (
    old + "; CAND.append(int((out[0][4] >= conf).sum()))\n"
    "    for (bx, by, bw, bh), sc in res:\n"
    "        kx = sw / float(fr.shape[1]); ky = sh / float(fr.shape[0])\n"
    "        DUMP.write('%d,%.1f,%.1f,%.1f,%.1f,%.3f\\n' % (n, (bx - left) / kx, (by - top) / ky, (bx + bw - left) / kx, (by + bh - top) / ky, sc))"
)
s = s.replace(old, hook)
s = s.replace("IOU = 0.7", "IOU = 0.7\nDUMP = open('py_dump.csv', 'w'); CAND = []")
s += "print('candidates >= conf before NMS: %.1f/frame' % np.mean(CAND))\n"
open("video_bench_dump.py", "w").write(s)
