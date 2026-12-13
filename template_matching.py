"""Find every copy of one example object with template matching (no detector, no training).

Usage:
    python template_matching.py photo.jpg --box 190 600 480 628
--box is y0 y1 x0 x1: the rows and columns of ONE example object, cut out of the photo.
"""
import argparse
import cv2
import numpy as np

THRESH = 0.88   # accept a match when 1 - TM_SQDIFF_NORMED >= THRESH
SEP = 0.9       # minimum spacing between matches, as a fraction of the template size

ap = argparse.ArgumentParser()
ap.add_argument("image")
ap.add_argument("--box", type=int, nargs=4, default=[190, 600, 480, 628], metavar=("Y0", "Y1", "X0", "X1"))
ap.add_argument("--thresh", type=float, default=THRESH)
ap.add_argument("--out", default="result.jpg")
a = ap.parse_args()

full = cv2.imread(a.image)
if full is None:
    raise SystemExit(f"Cannot read {a.image}")
y0, y1, x0, x1 = a.box
face = full[y0:y1, x0:x1]                       # the template: one example object
height, width = face.shape[:2]

res = cv2.matchTemplate(full, face, cv2.TM_SQDIFF_NORMED)
score = 1 - res                                  # 1 = perfect match

ys, xs = np.where(score >= a.thresh)
order = np.argsort(score[ys, xs])[::-1]          # best score first

sep_x, sep_y = SEP * width, SEP * height
picked = []
for i in order:
    x, y = int(xs[i]), int(ys[i])
    # accept only if far enough from every match already accepted
    if all(abs(x - px) >= sep_x or abs(y - py) >= sep_y for px, py, _ in picked):
        picked.append((x, y, float(score[y, x])))

out = full.copy()
for n, (x, y, s) in enumerate(picked, 1):
    cv2.rectangle(out, (x, y), (x + width, y + height), (255, 0, 0), 6)
    cv2.putText(out, f"{n}", (x + 5, y + 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 0, 0), 4)
    print(f"match {n}: x={x}, y={y}, score={s:.3f}")
print("Total matches:", len(picked))
cv2.imwrite(a.out, out)
