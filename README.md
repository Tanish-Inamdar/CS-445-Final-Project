# AR Furniture Placement

Ready-to-use original synthetic development data for the CS 445 proposal. **No real photographs are included.** Five synthetic views are camera variations of one constructed floor scene, not five real rooms. These assets support implementation and ideal geometry tests; they cannot establish real-world performance or photorealism.

## Run the placement demo

From the repository root, install the shared dependencies and render the geometry and baseline comparisons.

```sh
python -m pip install -r requirements.txt
python tools/place_furniture.py --all
```

[Placement guide](docs/furniture_placement.md) · [Synthetic comparison sheet](examples/furniture_placement/batch/comparison_sheet.jpg)

## Included

- `synthetic/room01.png` through `room05.png`: 960 × 720 room-like renders, each with matching JSON.
- Each JSON: four calibration correspondences (A–D), four held-out correspondences (E–H), a physically consistent 1 m vertical reference, a placement target, and exact camera/floor matrices.
- `furniture/`: transparent chair, sofa, and table PNGs plus dimensions and anchors in `metadata.json`. These are stylized original renders with assumed physical dimensions.
- `masks/`: binary visible-floor and foreground-object masks for each scene. White means member of the mask; black means background. The foreground pedestal is an occlusion exercise.
- `previews/`: illustrative upright chair placements with foreground compositing, plus a contact sheet. These are demos, not independent ground-truth composite targets.
- `real/calibration/`: calibration annotations for six room views. Each JSON names its corresponding photo under `real/rooms/`.
- `ar_furniture/`: reusable furniture placement, resizing, rotation, and baseline code.
- `tools/`: placement demo and deterministic dataset generation and validation scripts.

## Coordinate and annotation conventions

World units are meters: X and Y span the floor; Z is vertical. Pixel coordinates are floating-point `(u, v)` from the image's upper-left, right and down. `H @ [X,Y,1]` maps floor coordinates to homogeneous image coordinates; divide by the third coordinate. The camera matrix similarly maps `[X,Y,Z,1]`.

Fit the homography with `calibration` ONLY. Evaluate Euclidean pixel errors on `test`; report mean and maximum across scenes. The exact matrices in `ground_truth` are for debugging, not inputs to the fitted method. Synthetic ideal errors near zero confirm consistency, not robustness. Add annotation noise separately to test sensitivity and keep exact labels unchanged.

Furniture dimensions are assumed design values, not product measurements. `anchor_pixel` is the projected footprint center on the floor; it need not equal the bottom center of the visible silhouette. `height_pixels` measures the projected vertical segment from that anchor to `height_top_pixel`. Asset images use a fixed viewpoint. Image rotation is not a physically correct change of furniture yaw. Upright 2D cutouts remain an approximation when the camera view differs.

Height-reference top and base pixels come from the same pinhole camera as the floor. For development, the full camera allows an exact height check. For real photographs, transferring height to other locations requires additional geometric assumptions or a vertical vanishing point; a constant pixels-per-meter ratio across the image is only an approximation.

## Run the dataset tools

Install Python dependencies from `requirements.txt`, then:

```sh
python tools/generate.py
python tools/validate.py
```

Run from this dataset directory (the scripts also resolve paths correctly from elsewhere). Validation checks held-out projection errors, height references, image bounds, transparency, anchors, and binary masks. Results are saved to `validation_report.json`.

Example loading code:

```python
import json, cv2, numpy as np
from pathlib import Path
root = Path('.')  # dataset directory
ann = json.loads((root / 'synthetic/room01.json').read_text())
c = ann['calibration']
H, _ = cv2.findHomography(np.array(c['world_points']),
                          np.array(c['image_points']), method=0)
room = cv2.imread(str(root / ann['image']))
furniture = cv2.imread(str(root / 'furniture/chair.png'), cv2.IMREAD_UNCHANGED)
```

## Collect the final real dataset

1. Photograph at least five room views with visible floor markers and a vertical height reference. Use different rooms if following the attached collection notes; the proposal itself asks for at least five images from different angles.
2. Lay out a measured 2 × 2 m rectangle: A=(0,0), B=(2,0), C=(2,2), D=(0,2). Suggested held-out markers: E=(1,1), F=(1.5,0.5), G=(0.4,1.4), H=(1.6,1.6). Measure actual positions; replace suggested coordinates if different.
3. Stand a measured 1 m stick vertically with its base location measured relative to the rectangle. Keep all markers visible; avoid wide-angle distortion or undistort consistently before annotation.
4. Save photos as `real/rooms/room01.jpg` through `room05.jpg`. Fill each matching JSON's image size, clicked marker pixels, measured world coordinates, height, and stick base/top pixels. Never fill missing values with invented measurements.
5. Keep E–H out of calibration. Compare the same furniture and placement requests with your resize-and-paste baseline. Keep synthetic and real results separate.

## Provenance and reuse

All supplied images and numeric annotations are created procedurally by `tools/generate.py`, without downloaded photos or third-party furniture images. Generated assets and annotations are dedicated under CC0-1.0. The scripts are provided under the MIT license in `LICENSE`. Regeneration replaces generated files and resets the unfilled real calibration templates; back up completed annotations first.
