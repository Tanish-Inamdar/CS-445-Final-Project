import unittest

import numpy as np

from ar_furniture.placement import (
    alpha_composite,
    baseline_resize_and_paste,
    place_furniture,
    project_floor,
    transform_furniture,
)


class PlacementTests(unittest.TestCase):
    def setUp(self):
        self.furniture = np.zeros((11, 11, 4), dtype=np.uint8)
        self.furniture[2:9, 2:9] = [40, 100, 220, 255]
        self.metadata = {'anchor_pixel': [5, 8], 'height_pixels': 6.0}

    def test_anchor_survives_scale_and_rotation(self):
        for angle in [-90, -25, 0, 47, 180]:
            placed = transform_furniture(
                self.furniture, (80, 100, 3), [5, 8], [60.25, 41.5], 2.3, angle
            )
            anchor = np.array([5, 8, 1])
            mapped_anchor = placed.source_to_image @ anchor
            np.testing.assert_allclose(mapped_anchor, [60.25, 41.5])

    def test_positive_rotation_moves_right_point_up(self):
        furniture = np.zeros((7, 7, 4), dtype=np.uint8)
        furniture[3, 5] = [0, 0, 255, 255]
        placed = transform_furniture(furniture, (20, 20, 3), [3, 3], [10, 10], 1, 90)
        np.testing.assert_array_equal(placed.layer[8, 10], [0, 0, 255, 255])
        self.assertEqual(np.count_nonzero(placed.layer[:, :, 3]), 1)

    def test_scaled_height_matches_requested_height(self):
        placed = place_furniture(
            (100, 100, 3), self.furniture, self.metadata, np.eye(3), [50, 70], 18
        )
        source_top = np.array([5, 2, 1])
        mapped_top = placed.source_to_image @ source_top
        np.testing.assert_allclose(mapped_top, [50, 52])

    def test_partial_clipping_keeps_visible_pixels(self):
        room = np.full((20, 20, 3), 120, dtype=np.uint8)
        placed = transform_furniture(self.furniture, room.shape, [5, 8], [0, 0])
        result = alpha_composite(room, placed)
        self.assertEqual(result.shape, room.shape)
        np.testing.assert_array_equal(result[0, 0], [40, 100, 220])
        np.testing.assert_array_equal(result[19, 19], room[19, 19])

    def test_completely_offscreen_preserves_room(self):
        room = np.full((20, 20, 3), 120, dtype=np.uint8)
        for target in [[-100, -100], [100, 100]]:
            placed = transform_furniture(self.furniture, room.shape, [5, 8], target)
            result = alpha_composite(room, placed)
            np.testing.assert_array_equal(result, room)

    def test_alpha_blending_and_foreground_preservation(self):
        furniture = np.array([[[200, 100, 0, 128]]], dtype=np.uint8)
        placed = transform_furniture(furniture, (1, 1, 3), [0, 0], [0, 0])
        room = np.full((1, 1, 3), 100, dtype=np.uint8)
        np.testing.assert_allclose(alpha_composite(room, placed)[0, 0], [150, 100, 50], atol=1)
        foreground = np.array([[255]], dtype=np.uint8)
        np.testing.assert_array_equal(alpha_composite(room, placed, foreground), room)
        background = np.array([[0]], dtype=np.uint8)
        np.testing.assert_array_equal(
            alpha_composite(room, placed, background), alpha_composite(room, placed)
        )

    def test_interpolated_edges_keep_original_color(self):
        placed = transform_furniture(
            self.furniture, (60, 60, 3), [5, 8], [30.3, 30.7], 2.1, 23
        )
        visible = placed.layer[:, :, 3] > 0
        colors = placed.layer[:, :, :3][visible]
        expected = np.tile([40, 100, 220], (len(colors), 1))
        np.testing.assert_allclose(colors, expected, atol=1)

    def test_fully_transparent_color_is_invisible(self):
        furniture = np.full((3, 3, 4), 255, dtype=np.uint8)
        furniture[:, :, 3] = 0
        placed = transform_furniture(furniture, (10, 10, 3), [1, 1], [5, 5])
        self.assertEqual(np.count_nonzero(placed.layer), 0)

    def test_project_floor_has_expected_coordinates(self):
        H = np.array([[20, 0, 10], [0, -15, 50], [0, 0.1, 1.0]])
        pixel = project_floor(H, [1, 1])
        np.testing.assert_allclose(pixel, [30 / 1.1, 35 / 1.1])

    def test_homography_scale_does_not_change_projection(self):
        H = np.array([[20, 0, 10], [0, -15, 50], [0, 0.1, 1.0]])
        expected = project_floor(H, [1, 1])
        for multiplier in [1e-15, -1e-15, 1e15, -1e15]:
            np.testing.assert_allclose(project_floor(H * multiplier, [1, 1]), expected)

    def test_geometry_and_baseline_share_anchor(self):
        H = np.array([[20, 0, 10], [0, -15, 50], [0, 0.1, 1.0]])
        geometry = place_furniture(
            (100, 100, 3), self.furniture, self.metadata, H, [1, 1], 18
        )
        baseline = baseline_resize_and_paste(
            (100, 100, 3), self.furniture, self.metadata, geometry.anchor_pixel, 12
        )
        np.testing.assert_allclose(geometry.anchor_pixel, baseline.anchor_pixel)
        self.assertEqual(geometry.scale, 3)
        self.assertEqual(baseline.scale, 2)

    def test_invalid_homographies_and_horizon_are_rejected(self):
        invalid_matrices = [np.zeros((3, 3)), np.eye(2), np.full((3, 3), np.nan)]
        for H in invalid_matrices:
            with self.assertRaises(ValueError):
                project_floor(H, [0, 0])
        H = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 1]])
        with self.assertRaises(ValueError):
            project_floor(H, [0, -1])

    def test_invalid_sizes_and_coordinates_are_rejected(self):
        for height in [0, -2, np.nan, None, 'unknown']:
            with self.assertRaises(ValueError):
                place_furniture(
                    (20, 20, 3), self.furniture, self.metadata, np.eye(3), [0, 0], height
                )
        with self.assertRaises(ValueError):
            transform_furniture(self.furniture, (20, 20, 3), [5, 8], [0, 0], -1)
        with self.assertRaises(ValueError):
            transform_furniture(self.furniture, (20, 20, 3), [5, 8], [np.nan, 0])
        with self.assertRaises(ValueError):
            transform_furniture(self.furniture, (20, 20, 3), [50, 8], [0, 0])

    def test_invalid_images_and_masks_are_rejected(self):
        for furniture in [None, np.zeros((5, 5, 3), dtype=np.uint8)]:
            with self.assertRaises(ValueError):
                transform_furniture(furniture, (20, 20, 3), [0, 0], [0, 0])
        placed = transform_furniture(self.furniture, (20, 20, 3), [5, 8], [10, 10])
        room = np.zeros((20, 20, 3), dtype=np.uint8)
        with self.assertRaises(ValueError):
            alpha_composite(room, placed, np.zeros((10, 10), dtype=np.uint8))
        with self.assertRaises(ValueError):
            alpha_composite(None, placed)


if __name__ == '__main__':
    unittest.main()
