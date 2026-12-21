import glob, sys, numpy as np
from PIL import Image

n = 0
for f in glob.glob(sys.argv[1] + "/**/*visual_map*.png", recursive=True):
    a = np.array(Image.open(f).convert("L"))
    if np.median(a) >= 128:
        continue
    out = 255 - a
    out[::96, :] = out[:, ::96] = 178
    Image.fromarray(out).save(f)
    n += 1
print("whitened", n)
