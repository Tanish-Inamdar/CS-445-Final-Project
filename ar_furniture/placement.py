"""Member 3: place and resize transparent 2D furniture images."""

import math

import cv2
import numpy as np


class Placement:
    """Placement results, including a transparent layer for Member 4."""

    def __init__(self, layer, anchor_pixel, source_to_image, scale, angle_deg):
        self.layer = layer
        self.anchor_pixel = anchor_pixel
        self.source_to_image = source_to_image
        self.scale = scale
        self.angle_deg = angle_deg


def finite_array(value, shape, name):
    try:
        result = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must contain numbers') from error

    if result.shape != shape or not np.isfinite(result).all():
        raise ValueError(f'{name} must be finite with shape {shape}')
    return result


def positive_float(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f'{name} must be a positive number') from error

    if not math.isfinite(result) or result <= 0:
        raise ValueError(f'{name} must be a positive finite number')
    return result


def project_floor(homography, world_xy):
    """Map floor meters to image pixels using a world-to-image homography."""
    H = finite_array(homography, (3, 3), 'homography')
    world_xy = finite_array(world_xy, (2,), 'world_xy')

    # H and any nonzero multiple of H represent the same mapping.
    largest_value = np.max(np.abs(H))
    if largest_value == 0:
        raise ValueError('homography must be nonsingular')
    H = H / largest_value
    if np.linalg.matrix_rank(H) < 3:
        raise ValueError('homography must be nonsingular')

    world_point = np.array([world_xy[0], world_xy[1], 1.0])
    image_point = H @ world_point
    if abs(image_point[2]) < 1e-10:
        raise ValueError('placement projects to the horizon')

    pixel_x = image_point[0] / image_point[2]
    pixel_y = image_point[1] / image_point[2]
    return np.array([pixel_x, pixel_y])


def transform_furniture(furniture, room_shape, anchor_pixel, target_pixel,
                        scale=1.0, angle_deg=0.0):
    """Scale and rotate a cutout while keeping its floor anchor at the target.

    Positive angles turn counterclockwise on screen. This is image rotation,
    not a 3D change in the direction the furniture faces.
    """
    if (not isinstance(furniture, np.ndarray) or
            furniture.dtype != np.uint8 or furniture.ndim != 3 or
            furniture.shape[2] != 4 or furniture.size == 0):
        raise ValueError('furniture must be a nonempty uint8 BGRA image')

    anchor = finite_array(anchor_pixel, (2,), 'anchor_pixel')
    target = finite_array(target_pixel, (2,), 'target_pixel')
    source_height, source_width = furniture.shape[:2]
    if not (0 <= anchor[0] < source_width and 0 <= anchor[1] < source_height):
        raise ValueError('anchor_pixel must lie inside the furniture image')

    scale = positive_float(scale, 'scale')
    try:
        angle_deg = float(angle_deg)
    except (TypeError, ValueError) as error:
        raise ValueError('angle_deg must be a finite number') from error
    if not math.isfinite(angle_deg):
        raise ValueError('angle_deg must be a finite number')

    if len(room_shape) < 2:
        raise ValueError('room_shape must include height and width')
    height, width = room_shape[:2]
    for dimension in (height, width):
        if not isinstance(dimension, (int, np.integer)) or dimension <= 0:
            raise ValueError('room dimensions must be positive integers')

    angle_rad = math.radians(angle_deg)
    cos_angle = math.cos(angle_rad)
    sin_angle = math.sin(angle_rad)

    # Image y increases downwards, so these signs give counterclockwise motion.
    rotation_scale = np.array([
        [scale * cos_angle, scale * sin_angle],
        [-scale * sin_angle, scale * cos_angle]
    ])
    translation = target - rotation_scale @ anchor
    transform = np.zeros((2, 3), dtype=np.float64)
    transform[:, :2] = rotation_scale
    transform[:, 2] = translation

    # Premultiplying color by alpha prevents dark fringes during interpolation.
    source = furniture.astype(np.float32) / 255.0
    source_alpha = source[:, :, 3]
    for channel in range(3):
        source[:, :, channel] *= source_alpha

    warped = cv2.warpAffine(
        source, transform, (width, height), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0)
    )

    # Member 4 expects ordinary BGRA, so undo premultiplication where visible.
    warped_alpha = warped[:, :, 3]
    visible = warped_alpha > 0
    for channel in range(3):
        color = warped[:, :, channel]
        color[visible] = color[visible] / warped_alpha[visible]
        color[~visible] = 0

    layer = np.clip(warped, 0, 1)
    layer = np.rint(layer * 255).astype(np.uint8)
    return Placement(layer, target, transform, scale, angle_deg)


def place_furniture(room_shape, furniture, metadata, homography, world_xy,
                    target_height_px, angle_deg=0.0):
    """Use Member 2's floor homography and predicted pixel height.

    Heights measure the unrotated floor-anchor-to-top vertical segment,
    rather than the PNG bounding box. Only the anchor uses the homography.
    """
    source_height_px = positive_float(metadata['height_pixels'], 'height_pixels')
    target_height_px = positive_float(target_height_px, 'target_height_px')
    scale = target_height_px / source_height_px
    target_pixel = project_floor(homography, world_xy)

    return transform_furniture(
        furniture, room_shape, metadata['anchor_pixel'], target_pixel,
        scale, angle_deg
    )


def baseline_resize_and_paste(room_shape, furniture, metadata, target_pixel,
                              fixed_height_px=120.0, angle_deg=0.0):
    """Use the same target anchor with a fixed screen height, ignoring depth."""
    source_height_px = positive_float(metadata['height_pixels'], 'height_pixels')
    fixed_height_px = positive_float(fixed_height_px, 'fixed_height_px')
    scale = fixed_height_px / source_height_px

    return transform_furniture(
        furniture, room_shape, metadata['anchor_pixel'], target_pixel,
        scale, angle_deg
    )


def alpha_composite(room, placement, foreground_mask=None):
    """Basic preview blending; white mask pixels preserve the original room."""
    layer = placement.layer
    if (not isinstance(room, np.ndarray) or room.dtype != np.uint8 or
            room.ndim != 3 or room.shape[2] != 3 or
            room.shape[:2] != layer.shape[:2]):
        raise ValueError('room must be uint8 BGR and match layer dimensions')

    alpha = layer[:, :, 3].astype(np.float32) / 255.0
    if foreground_mask is not None:
        if (not isinstance(foreground_mask, np.ndarray) or
                foreground_mask.shape != room.shape[:2] or
                foreground_mask.dtype != np.uint8):
            raise ValueError('foreground_mask must be matching uint8 grayscale')
        foreground_alpha = foreground_mask.astype(np.float32) / 255.0
        alpha = alpha * (1 - foreground_alpha)

    result = np.zeros_like(room)
    for channel in range(3):
        furniture_color = layer[:, :, channel].astype(np.float32)
        room_color = room[:, :, channel].astype(np.float32)
        blended_color = furniture_color * alpha + room_color * (1 - alpha)
        result[:, :, channel] = np.rint(blended_color).astype(np.uint8)
    return result
