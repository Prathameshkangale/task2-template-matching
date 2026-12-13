# Task 2: Find the objects without an object detector (template matching)

Guardex AI Computer Vision & AI assignment, Task 2.

## The task
A new product appears on the line tomorrow. There is no labelled data and no time to train, but every instance must still be found on camera. Find and label every instance in one photo, **without YOLO or any pre-trained detector** (SSD, Faster R-CNN, DETR, SAM, Grounding DINO, OWL-ViT, VLMs). The method must be classical computer vision and light enough for an edge device.

## My approach
Because the product is new, I use **one example of it as a template** and search the photo for copies of it. Nothing is trained.

1. Take the photo and cut one example object out of it with array slicing (`face = full[y0:y1, x0:x1]`). This is the template.
2. Slide the template over the whole photo with `cv2.matchTemplate`. I compared all 6 OpenCV methods (`TM_CCOEFF`, `TM_CCORR`, `TM_SQDIFF` and their `_NORMED` versions) and chose `TM_SQDIFF_NORMED`, which gave the best result on my photo.
3. Convert the result to a score, `score = 1 - result`, so 1 means a perfect match.
4. Keep every position with `score >= 0.88`.
5. Pick matches best-first and accept one only if it is at least 0.9 template-widths (or heights) away from every match already accepted. This stops the same object being reported several times (a neighbourhood of pixels around a true match all score high).
6. Draw a numbered box on each accepted match.

Light for an edge device: one OpenCV call, no model, no training data.

## Run
```
pip install -r requirements.txt
python template_matching.py samples/photo.jpg --box 190 600 480 628
```
`--box` is `y0 y1 x0 x1`, the rows and columns of one example object. `--thresh` changes the threshold (default 0.88): lower it if objects are missed, raise it if extra boxes appear. The notebook `template_matching.ipynb` contains my original experiments, including the comparison of all 6 methods.

## Result
Test photo: 4 identical Pond's powder bottles on a wooden table, taken with a phone (the photo is `samples/photo.jpg`).

Found **4 of 4** bottles, 0 false detections. Scores:

| Match | Score |
|---|---|
| 1 (the template bottle itself) | 1.000 |
| 2 | 0.912 |
| 3 | 0.892 |
| 4 | 0.885 |

The first score is 1.000 because the template was cut from that bottle. The other three, which were not used to make the template, scored 0.885-0.912, close to the 0.88 threshold, so the threshold had to be tuned on this photo. The annotated output is `results/result.jpg` (and the notebook figure `results/result_notebook.png`).

## Constraints and limits
- The template is compared pixel by pixel, so it works only when the other objects look the same: same size, same orientation and similar lighting. It has no scale or rotation invariance.
- It was tested on one photo of identical bottles, not on a mix of apples and oranges. Objects of different appearance need a separate template each.
- The threshold (0.88) and the spacing (0.9) were chosen by trial on this photo.
- Objects partly hidden behind others will score lower and may be missed.

## Demo
Add `demo/task2_demo.mp4` here, or link the video.
