import math
import cv2
import numpy as np
from ar_furniture.placement import finite_array, positive_float

def feather_alpha(alpha, radius=2):
    alpha = alpha.astype(np.float32)
    if radius <= 0:
        return alpha

    kernel_size = 2 * int(radius) + 1
    blurred = cv2.GaussianBlur(alpha, (kernel_size, kernel_size), 0)
    # Taking the minimum keeps the softening inside the silhouette, so no dark halo.
    return np.minimum(alpha, blurred)

def contact_shadow(room_shape, anchor_pixel, furniture_alpha,
                   width_ratio=0.45, flatten=0.3, blur_ratio=0.25):
    anchor = finite_array(anchor_pixel, (2,), 'anchor_pixel')
    width_ratio = positive_float(width_ratio, 'width_ratio')
    flatten = positive_float(flatten, 'flatten')
    blur_ratio = positive_float(blur_ratio, 'blur_ratio')

    height, width = room_shape[:2]
    shadow = np.zeros((height, width), dtype=np.float32)

    visible_columns = np.where(furniture_alpha.max(axis=0) > 0)[0]
    if visible_columns.size == 0:
        return shadow
    furniture_width = visible_columns[-1] - visible_columns[0] + 1

    # Flatten the ellipse vertically so it looks like it lies on the floor.
    # OpenCV needs plain ints, and NumPy 1.x round() returns floats.
    axis_x = max(1, int(round(furniture_width * width_ratio)))
    axis_y = max(1, int(round(axis_x * flatten)))
    center = (int(round(anchor[0])), int(round(anchor[1])))
    cv2.ellipse(shadow, center, (axis_x, axis_y), 0, 0, 360, 1.0, -1)

    kernel_size = 2 * max(1, int(axis_x * blur_ratio)) + 1
    return cv2.GaussianBlur(shadow, (kernel_size, kernel_size), 0)

def objects_in_front(foreground_mask, anchor_pixel):
    anchor = finite_array(anchor_pixel, (2,), 'anchor_pixel')
    count, labels, stats, _ = cv2.connectedComponentsWithStats(
        (foreground_mask > 127).astype(np.uint8)
    )

    # An object whose floor contact is lower in the image is closer to the camera.
    in_front = np.zeros_like(foreground_mask)
    for label in range(1, count):
        bottom = stats[label, cv2.CC_STAT_TOP] + stats[label, cv2.CC_STAT_HEIGHT] - 1
        if bottom > anchor[1]:
            in_front[labels == label] = foreground_mask[labels == label]
    return in_front

def composite(room, placement, foreground_mask=None, shadow=True,
              shadow_strength=0.5, feather_radius=2):
    layer = placement.layer
    if (not isinstance(room, np.ndarray) or room.dtype != np.uint8 or
            room.ndim != 3 or room.shape[2] != 3 or
            room.shape[:2] != layer.shape[:2]):
        raise ValueError('room must be uint8 BGR and match layer dimensions')

    try:
        shadow_strength = float(shadow_strength)
    except (TypeError, ValueError) as error:
        raise ValueError('shadow_strength must be between 0 and 1') from error
    if not math.isfinite(shadow_strength) or not 0 <= shadow_strength <= 1:
        raise ValueError('shadow_strength must be between 0 and 1')

    # White mask pixels are objects in front of the furniture.
    visible = np.ones(room.shape[:2], dtype=np.float32)
    if foreground_mask is not None:
        if (not isinstance(foreground_mask, np.ndarray) or
                foreground_mask.shape != room.shape[:2] or
                foreground_mask.dtype != np.uint8):
            raise ValueError('foreground_mask must be matching uint8 grayscale')
        in_front = objects_in_front(foreground_mask, placement.anchor_pixel)
        visible = 1 - in_front.astype(np.float32) / 255.0

    furniture_alpha = layer[:, :, 3].astype(np.float32) / 255.0
    darken = np.ones(room.shape[:2], dtype=np.float32)
    if shadow:
        shadow_map = contact_shadow(room.shape, placement.anchor_pixel, furniture_alpha)
        darken = 1 - shadow_strength * shadow_map * visible

    alpha = feather_alpha(furniture_alpha, feather_radius) * visible

    result = np.zeros_like(room)
    for channel in range(3):
        furniture_color = layer[:, :, channel].astype(np.float32)
        room_color = room[:, :, channel].astype(np.float32) * darken
        blended_color = furniture_color * alpha + room_color * (1 - alpha)
        result[:, :, channel] = np.rint(blended_color).astype(np.uint8)
    return result