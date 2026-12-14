"""Render furniture placements and fixed-height baselines for the AR dataset."""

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
from tools import room_selection_tool

DEFAULT_OUTPUT = DEFAULT_DATASET / 'output' / 'furniture_placement'
DEFAULT_BASELINE_HEIGHT = 120.0


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imread(str(path), flags)
    if image is None:
        raise ValueError(f'Cannot read image: {path}')
    return image


def save_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f'Could not save image: {path}')


def read_foreground_mask(root, annotation):
    mask_path = annotation.get('occlusion_mask')
    if mask_path:
        return read_image(root / mask_path, cv2.IMREAD_GRAYSCALE)
    return None


def fit_floor_homography(calibration):
    """Demo setup only; Member 2 can supply the fitted H in the final system."""
    world_points = np.asarray(calibration['world_points'], dtype=np.float64)
    image_points = np.asarray(calibration['image_points'], dtype=np.float64)

    if (world_points.ndim != 2 or world_points.shape[1] != 2 or
            len(world_points) < 4 or image_points.shape != world_points.shape):
        raise ValueError('Calibration needs at least four matching 2D point pairs')
    if not np.isfinite(world_points).all() or not np.isfinite(image_points).all():
        raise ValueError('Calibration points must be filled in and finite')

    H, _ = cv2.findHomography(world_points, image_points, method=0)
    if H is None:
        raise ValueError('Calibration could not produce a homography')
    placement.project_floor(H, world_points[0])  # Also checks that H is usable.
    return H


def approximate_height(H, reference, world_xy, furniture_height_m):
    """Development estimate, not an exact calibrated height-transfer method."""
    H = placement.finite_array(H, (3, 3), 'homography')
    world_xy = placement.finite_array(world_xy, (2,), 'world_xy')
    reference_xy = placement.finite_array(reference['world_base'], (2,), 'reference world_base')
    base_pixel = placement.finite_array(reference['base_pixel'], (2,), 'reference base_pixel')
    top_pixel = placement.finite_array(reference['top_pixel'], (2,), 'reference top_pixel')
    reference_height_m = placement.positive_float(reference['height_meters'], 'reference height_meters')
    furniture_height_m = placement.positive_float(furniture_height_m, 'furniture height_m')
    reference_height_px = placement.positive_float(base_pixel[1] - top_pixel[1], 'reference pixel height')

    placement.project_floor(H, reference_xy)
    placement.project_floor(H, world_xy)
    H = H / np.max(np.abs(H))
    reference_point = np.array([reference_xy[0], reference_xy[1], 1.0])
    target_point = np.array([world_xy[0], world_xy[1], 1.0])
    reference_depth = H[2] @ reference_point
    target_depth = H[2] @ target_point
    depth_ratio = reference_depth / target_depth
    if depth_ratio <= 0:
        raise ValueError('Target is beyond the floor horizon relative to the reference')

    # Floor denominators approximate relative camera distance. Vertical height
    # changes that distance too, so this is only an approximation for tall objects.
    pixels_per_meter = reference_height_px / reference_height_m
    target_height_px = pixels_per_meter * furniture_height_m * depth_ratio
    return placement.positive_float(target_height_px, 'estimated height')


def select_pixel(room):
    points = room_selection_tool.select_points(room, ('placement',), 'Furniture placement')
    if points is None:
        return None
    return np.asarray(points['placement'], dtype=np.float64)


def comparison_panel(image, label):
    height, width = image.shape[:2]
    if width > 960:
        panel_height = max(1, round(height * 960 / width))
        panel = cv2.resize(image, (960, panel_height), interpolation=cv2.INTER_AREA)
    else:
        panel = image.copy()
    cv2.putText(panel, label, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    return panel


def run(args):
    root = args.dataset.resolve()
    output_dir = args.output.resolve()
    use_compositing = args.blend or args.interactive
    assets = json.loads((root / 'furniture/metadata.json').read_text())
    if args.all:
        scene_files = sorted((root / 'synthetic').glob('*.json'))
    else:
        scene_files = [root / args.scene]
        selected_assets = []
        for metadata in assets:
            if metadata['id'] == args.furniture:
                selected_assets.append(metadata)
        assets = selected_assets
    if not scene_files:
        raise ValueError('No synthetic scene annotations found')
    if not assets:
        raise ValueError(f'No furniture found for selection: {args.furniture}')

    records = []
    thumbnails = []

    for scene_file in scene_files:
        annotation = json.loads(scene_file.read_text())
        room_path = root / annotation['image']
        if not room_path.is_file():
            raise FileNotFoundError(f'Room image is missing: {room_path}')
        room = read_image(room_path)
        if room.shape[:2] != (annotation['image_height'], annotation['image_width']):
            raise ValueError(f'Image size does not match annotations: {scene_file}')
        H = fit_floor_homography(annotation['calibration'])
        if args.interactive:
            clicked_pixel = select_pixel(room)
            if clicked_pixel is None:
                print('Placement cancelled.')
                return
            world_xy = placement.project_floor(np.linalg.inv(H), clicked_pixel)
        elif args.world is not None:
            world_xy = args.world
        else:
            default_placement = annotation.get('placement')
            if default_placement is None:
                raise ValueError(f'{scene_file.name} has no default placement. '
                                 'Use --world X Y or --interactive.')
            world_xy = default_placement['world_base']
        world_xy = placement.finite_array(world_xy, (2,), 'world_xy')
        foreground_mask = read_foreground_mask(root, annotation) if use_compositing else None

        for metadata in assets:
            furniture = read_image(root / metadata['image'], cv2.IMREAD_UNCHANGED)
            if args.height_px is None:
                target_height_px = approximate_height(
                    H, annotation['height_reference'], world_xy, metadata['height_m']
                )
                height_method = 'approximate_reference_height'
                geometry_label = 'GEOMETRY (approx. height)'
            else:
                target_height_px = placement.positive_float(args.height_px, 'height_px')
                height_method = 'supplied_pixel_height'
                geometry_label = 'GEOMETRY (supplied height)'

            geometry = placement.place_furniture(
                room.shape, furniture, metadata, H, world_xy,
                target_height_px, args.angle
            )
            baseline = placement.baseline_resize_and_paste(
                room.shape, furniture, metadata, geometry.anchor_pixel,
                args.baseline_height, args.angle
            )
            geometry_image = placement.alpha_composite(room, geometry)
            baseline_image = placement.alpha_composite(room, baseline)
            name = f"{annotation['id']}_{metadata['id']}"

            files = {
                'geometry': f'{name}_geometry.png',
                'baseline': f'{name}_baseline.png',
                'layer': f'{name}_layer.png',
                'comparison': f'{name}_comparison.jpg',
            }
            output_dir.mkdir(parents=True, exist_ok=True)
            save_image(output_dir / files['geometry'], geometry_image)
            save_image(output_dir / files['baseline'], baseline_image)
            save_image(output_dir / files['layer'], geometry.layer)

            panels = [
                comparison_panel(geometry_image, geometry_label),
                comparison_panel(baseline_image, 'BASELINE (fixed screen height)'),
            ]
            if use_compositing:
                blended = compositing.composite(room, geometry, foreground_mask)
                files['blended'] = f'{name}_blended.png'
                save_image(output_dir / files['blended'], blended)
                panels.append(comparison_panel(blended, 'GEOMETRY + BLENDING'))

            comparison = np.hstack(panels)
            save_image(output_dir / files['comparison'], comparison)
            if metadata['id'] == 'chair':
                thumbnail_height = max(1, round(comparison.shape[0] * 960 / comparison.shape[1]))
                thumbnails.append(cv2.resize(comparison, (960, thumbnail_height)))

            record = {
                'scene': annotation['id'],
                'furniture': metadata['id'],
                'world_xy': world_xy.tolist(),
                'anchor_pixel': geometry.anchor_pixel.tolist(),
                'angle_deg': geometry.angle_deg,
                'target_height_px': target_height_px,
                'baseline_height_px': float(args.baseline_height),
                'height_method': height_method,
                'comparison_label': geometry_label,
                'floor_homography': H.tolist(),
                'source_to_image': geometry.source_to_image.tolist(),
                'files': files,
            }
            records.append(record)

    (output_dir / 'placements.json').write_text(json.dumps(records, indent=2) + '\n')
    if thumbnails:
        comparison_sheet = np.vstack(thumbnails)
        save_image(output_dir / 'comparison_sheet.jpg', comparison_sheet)
    print(f'Saved {len(records)} placements and paired baselines to {output_dir}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, default=DEFAULT_DATASET)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--scene', default='synthetic/room01.json',
                        help='Scene annotation JSON relative to the dataset root')
    parser.add_argument('--furniture', choices=['chair', 'sofa', 'table'], default='chair')
    parser.add_argument('--world', nargs=2, type=float, metavar=('X', 'Y'))
    parser.add_argument('--height-px', type=float, help='Pixel height supplied by Member 2')
    parser.add_argument('--baseline-height', type=float, default=DEFAULT_BASELINE_HEIGHT)
    parser.add_argument('--angle', type=float, default=0.0)
    parser.add_argument('--all', action='store_true', help='Render every synthetic scene and asset')
    parser.add_argument('--interactive', action='store_true',
                        help='Pick the placement point and save a blended preview')
    parser.add_argument('--blend', action='store_true',
                        help='Save the blended preview for a scripted placement')
    args = parser.parse_args()

    if args.interactive and args.all:
        parser.error('--interactive and --all cannot be combined')
    try:
        run(args)
    except (ValueError, OSError, KeyError, TypeError, cv2.error) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
