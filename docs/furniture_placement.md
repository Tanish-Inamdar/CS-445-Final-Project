# Furniture placement

Member 3’s contribution covers placement, resizing, and rotation of transparent furniture cutouts, along with a fixed-height resize-and-paste baseline. The demo uses the shared room images, annotations, and furniture assets at the repository root.

## Run from the repository root

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python tools/place_furniture.py --all
python -m unittest discover -s tests -v
```

The demo writes to `output/furniture_placement/` by default. Use `--output PATH` to keep runs with different settings in their own directories. Each placement saves a geometry PNG, a baseline PNG, a transparent BGRA layer, and a side-by-side JPEG. Each run saves a `placements.json` log. Runs with chairs also save a comparison sheet.

```sh
python tools/place_furniture.py --scene synthetic/room02.json --furniture sofa --world 1.2 0.8
python tools/place_furniture.py --furniture chair --world 1 1 --angle 15
python tools/place_furniture.py --interactive
```

- `--world X Y` sets the floor anchor in meters. With `--interactive`, click the desired pixel and press Enter. Esc or closing the window cancels. The window requires desktop OpenCV.
- `--height-px` accepts Member 2’s predicted height for that furniture item and location. With `--all`, a supplied value applies to every placement.
- `--baseline-height` sets the fixed height from the anchor to the top. The default is 120 pixels.
- `--angle` rotates the cutout counterclockwise on screen. The default is zero so the furniture stays upright.
- `--dataset PATH` points to another directory with the same dataset layout. `--scene` selects a JSON annotation relative to that directory. `--all` runs the synthetic batch.

### Real-room annotations

The repository has six calibration JSON files under `real/calibration/`. Each JSON names its photo under `real/rooms/`, and the demo checks that the photo dimensions match the annotation. Once the matching photo is available, choose a floor location explicitly because these JSON files omit a default placement.

```sh
python tools/place_furniture.py --scene real/calibration/room01.json --furniture chair --world 1 1
```

## How placement works

1. Multiply `[X, Y, 1]` by the floor homography and divide by the third coordinate to get the pixel anchor.
2. Divide the requested pixel height by the cutout’s annotated anchor-to-top height to get a uniform scale.
3. Build the rotation-and-scale matrix from sine and cosine. Image coordinates increase downwards, which determines the signs in the matrix.
4. Compute translation as `target - rotation_scale @ source_anchor` so the cutout’s anchor stays at the target.
5. Use OpenCV’s affine interpolation to render a transparent layer at room size. The interpolation uses premultiplied alpha to avoid dark fringes and converts back to straight alpha for compositing.

The homography acts on the floor anchor. The furniture itself uses a 2D affine transform, so its aspect ratio is preserved and screen rotation tilts the cutout. Turning furniture in 3D would require a different asset view or model.

## Integration with the group

Member 1 provides a selected floor position in meters. Member 2 provides the world-to-image floor homography and the predicted pixel height at that location. Height is measured from the unrotated floor anchor to the top. Read room images as uint8 BGR and transparent assets as uint8 BGRA using `cv2.IMREAD_UNCHANGED` for assets.

```python
from ar_furniture.placement import (
    alpha_composite,
    baseline_resize_and_paste,
    place_furniture,
)

geometry = place_furniture(
    room.shape, furniture, metadata, H, world_xy,
    target_height_px=predicted_height_px,
)
baseline = baseline_resize_and_paste(
    room.shape, furniture, metadata, geometry.anchor_pixel,
    fixed_height_px=120,
)
preview = alpha_composite(room, geometry)
```

Member 4 can use `geometry.layer` for compositing and `geometry.source_to_image` for the 2 × 3 affine transform. For a quick occlusion preview, the basic compositor accepts a room-size uint8 grayscale foreground mask. White preserves the room, and black allows furniture to show.

Both sides of the comparison use the same anchor, rotation, and simple compositing. The difference is object size. The demo fits the homography using the calibration points only. With no supplied height, it uses the vertical reference and the ratio of floor homography denominators to approximate scale. Member 2’s calibrated height is the input for the final experiment. The held-out points remain available for the group’s separate placement-error evaluation.

## Saved examples

- [Batch comparison sheet](../examples/furniture_placement/batch/comparison_sheet.jpg) and [placement log](../examples/furniture_placement/batch/placements.json) for five synthetic views and three furniture assets.
- [25° rotation example](../examples/furniture_placement/rotation/room01_chair_comparison.jpg).
- [Supplied-height example](../examples/furniture_placement/supplied_height/room02_sofa_comparison.jpg) with 135 pixels as a demo input.
- [Verification report](../examples/furniture_placement/verification_report.json) records the execution commands, test results, and output checks.

The examples use the shared synthetic dataset. Real-room verification needs the matching photographs and the group’s final calibration inputs.

## Generative-AI assistance

OpenAI Codex helped draft and revise the placement code, tests, and documentation, including the affine transform, alpha interpolation, and resize-and-paste comparison. Codex also helped create the synthetic dataset and generator and ran the checks that reproduce the saved examples. It reorganized the placement code into the shared project layout and updated the run instructions.
