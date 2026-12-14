import argparse
import json
from pathlib import Path
import sys
import cv2
import numpy as np

DEFAULT_DATASET = Path(__file__).resolve().parents[1]
if not __package__:
    # A direct script run starts with only tools/ on the import path.
    sys.path.insert(0, str(DEFAULT_DATASET))

from ar_furniture import compositing, placement
from tools.place_furniture import (
    DEFAULT_BASELINE_HEIGHT,
    approximate_height,
    fit_floor_homography,
    read_foreground_mask,
    read_image,
    save_image,
)

DEFAULT_OUTPUT = DEFAULT_DATASET / 'output' / 'evaluation'
POSITIONS = {'near': [1.0, 0.2], 'far': [1.0, 1.8]}
# The default baseline height was chosen for 720-pixel-tall synthetic images.
BASELINE_FRACTION = DEFAULT_BASELINE_HEIGHT / 720
PANEL_WIDTH = 960

def placement_errors(H, test):
    world_points = np.asarray(test['world_points'], dtype=float)
    image_points = np.asarray(test['image_points'], dtype=float)
    if (world_points.ndim != 2 or world_points.shape[1] != 2 or
            len(world_points) == 0 or image_points.shape != world_points.shape or
            not np.isfinite(world_points).all() or not np.isfinite(image_points).all()):
        raise ValueError('Held-out points must be filled in as matching pairs')
    errors = []
    for world_xy, image_xy in zip(world_points, image_points):
        predicted = placement.project_floor(H, world_xy)
        errors.append(float(np.linalg.norm(predicted - image_xy)))
    return errors

def true_height_px(camera, world_xy, height_m):
    base = camera @ [world_xy[0], world_xy[1], 0.0, 1.0]
    top = camera @ [world_xy[0], world_xy[1], height_m, 1.0]
    return float(base[1] / base[2] - top[1] / top[2])

def make_panel(image, text):
    scale = PANEL_WIDTH / image.shape[1]
    panel = cv2.resize(image, (PANEL_WIDTH, round(image.shape[0] * scale)),
                       interpolation=cv2.INTER_AREA)
    cv2.putText(panel, text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    return panel

def comparison_row(room, furniture, metadata, H, world_xy, height_px, foreground_mask):
    geometry = placement.place_furniture(room.shape, furniture, metadata, H, world_xy, height_px)
    baseline = placement.baseline_resize_and_paste(
        room.shape, furniture, metadata, geometry.anchor_pixel,
        BASELINE_FRACTION * room.shape[0]
    )
    return np.hstack([
        make_panel(placement.alpha_composite(room, baseline), 'BASELINE'),
        make_panel(placement.alpha_composite(room, geometry), 'GEOMETRY'),
        make_panel(compositing.composite(room, geometry, foreground_mask), 'BLENDED'),
    ])

def run(args):
    root = args.dataset.resolve()
    output_dir = args.output.resolve()
    assets = json.loads((root / 'furniture/metadata.json').read_text())
    table = next(metadata for metadata in assets if metadata['id'] == 'table')
    real_scenes = sorted((root / 'real/calibration').glob('*.json'))
    if args.real_only:
        if not real_scenes:
            raise ValueError('No real-room annotations found')
        scene_files = real_scenes
    else:
        scene_files = sorted((root / 'synthetic').glob('*.json')) + real_scenes

    error_lines = []
    all_errors = []
    height_errors = {'geometry': [], 'baseline': []}
    summary_rows = []

    for scene_file in scene_files:
        annotation = json.loads(scene_file.read_text())
        H = fit_floor_homography(annotation['calibration'])
        baseline_height = BASELINE_FRACTION * annotation['image_height']
        errors = placement_errors(H, annotation['test'])
        all_errors.extend(errors)
        error_lines.append(f"  {annotation['id']:<12} mean {np.mean(errors):5.2f}, "
                           f"max {np.max(errors):5.2f}")
        # Only synthetic scenes have the true camera, so only they get a height error.
        if 'ground_truth' in annotation:
            camera = np.asarray(annotation['ground_truth']['camera_projection_3x4'])
            for metadata in assets:
                for world_xy in POSITIONS.values():
                    true_height = true_height_px(camera, world_xy, metadata['height_m'])
                    geometry_height = approximate_height(
                        H, annotation['height_reference'], world_xy, metadata['height_m']
                    )
                    for method, height in (('geometry', geometry_height),
                                           ('baseline', baseline_height)):
                        height_errors[method].append(
                            100 * abs(height - true_height) / true_height
                        )

        room_path = root / annotation['image']
        if not room_path.is_file():
            if args.real_only:
                raise FileNotFoundError(f'Room image is missing: {room_path}')
            continue
        room = read_image(room_path)
        if room.shape[:2] != (annotation['image_height'], annotation['image_width']):
            raise ValueError(f'Image size does not match annotations: {scene_file}')
        foreground_mask = read_foreground_mask(root, annotation)

        # A far table shows the baseline's size error most clearly.
        furniture = read_image(root / table['image'], cv2.IMREAD_UNCHANGED)
        far = POSITIONS['far']
        height_px = approximate_height(H, annotation['height_reference'], far, table['height_m'])
        summary_rows.append(comparison_row(
            room, furniture, table, H, far, height_px, foreground_mask
        ))

    lines = ['Placement error on held-out points E-H (pixels)'] + error_lines
    if args.real_only:
        lines.append(f'  Overall ({len(all_errors)} points across {len(summary_rows)} views) '
                     f'mean {np.mean(all_errors):.2f}, max {np.max(all_errors):.2f}')
    if height_errors['geometry']:
        lines.extend(['', 'Height error vs. ground truth, synthetic rooms (percent)'])
        for method, values in height_errors.items():
            lines.append(f'  {method:<12} mean {np.mean(values):5.1f}, max {np.max(values):5.1f}')
    summary = '\n'.join(lines)

    if not summary_rows:
        raise ValueError('No room photos found for the comparison sheet')
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / 'summary.txt').write_text(summary + '\n')
    save_image(output_dir / 'summary.jpg', np.vstack(summary_rows))
    print(f'{summary}\n\nSaved summary.txt and summary.jpg to {output_dir}')


def main():
    parser = argparse.ArgumentParser(
        description='Measure placement and height error and render a comparison summary.'
    )
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--real-only', action='store_true',
                        help='Evaluate only real-room annotations and require their photos')
    args = parser.parse_args()

    try:
        run(args)
    except (ValueError, OSError, KeyError, TypeError, StopIteration, cv2.error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
