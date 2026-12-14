# Real-room evaluation

The evaluation used six 4032 × 3024 photographs. In each view, we fit the floor homography to markers A–D and measured Euclidean reprojection error on the four held-out markers E–H. The mean across all 24 held-out points was **4.35 pixels**. The largest error was **8.56 pixels**, in view 4. [Per-view numbers](summary.txt)

## Visual comparison

The rows show views 1–6 in order. Each row uses the same table cutout and floor anchor at `(1.0, 1.8)` meters. The left panel uses a fixed height of 504 pixels in all six photos. The middle panel estimates height from the room’s measured reference. The right panel adds Leo’s edge feathering and contact shadow to that same placement. [Comparison sheet](summary.jpg)

The reference-based table is smaller in all six views, with the largest visible changes in views 1 and 5. The shadow makes the table look more grounded in views 2 and 4. The table keeps the cutout’s original viewing angle, so its edges can disagree with the room’s perspective. The real-room panels exercise feathering and shadows. Mask-based occlusion is tested with the synthetic scenes, which have foreground masks.

The pixel errors measure the floor projection at the held-out markers. Furniture size and perspective were assessed visually using the comparison sheet.

## Reproduce

```sh
python tools/evaluate.py --real-only --output examples/real_room_evaluation
```
