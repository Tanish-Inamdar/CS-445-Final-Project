import unittest
import numpy as np
from ar_furniture.compositing import (
    composite,
    contact_shadow,
    feather_alpha,
    objects_in_front,
)
from ar_furniture.placement import alpha_composite, transform_furniture

class CompositingTests(unittest.TestCase):
    def setUp(self):
        self.room = np.full((60, 80, 3), 200, dtype=np.uint8)
        self.furniture = np.zeros((11, 11, 4), dtype=np.uint8)
        self.furniture[2:9, 2:9] = [40, 100, 220, 255]
        self.placed = transform_furniture(
            self.furniture, self.room.shape, [5, 8], [40, 40], 2.0
        )

    def test_without_shadow_or_feather_matches_basic_composite(self):
        result = composite(self.room, self.placed, shadow=False, feather_radius=0)
        np.testing.assert_array_equal(result, alpha_composite(self.room, self.placed))

    def test_output_keeps_room_shape_and_type(self):
        result = composite(self.room, self.placed)
        self.assertEqual(result.shape, self.room.shape)
        self.assertEqual(result.dtype, np.uint8)

    def test_white_mask_preserves_room(self):
        mask = np.full(self.room.shape[:2], 255, dtype=np.uint8)
        result = composite(self.room, self.placed, foreground_mask=mask)
        np.testing.assert_array_equal(result, self.room)

    def test_only_objects_in_front_hide_furniture(self):
        in_front = np.zeros(self.room.shape[:2], dtype=np.uint8)
        in_front[30:50, 35:45] = 255
        behind = np.zeros(self.room.shape[:2], dtype=np.uint8)
        behind[20:35, 35:45] = 255

        np.testing.assert_array_equal(objects_in_front(in_front, [40, 40]), in_front)
        np.testing.assert_array_equal(objects_in_front(behind, [40, 40]), 0)
        np.testing.assert_array_equal(
            composite(self.room, self.placed, foreground_mask=behind),
            composite(self.room, self.placed),
        )

    def test_black_mask_changes_nothing(self):
        mask = np.zeros(self.room.shape[:2], dtype=np.uint8)
        np.testing.assert_array_equal(
            composite(self.room, self.placed, foreground_mask=mask),
            composite(self.room, self.placed),
        )

    def test_invisible_furniture_has_no_shadow(self):
        empty = transform_furniture(
            np.zeros((5, 5, 4), dtype=np.uint8), self.room.shape, [2, 2], [40, 40]
        )
        np.testing.assert_array_equal(composite(self.room, empty), self.room)

    def test_shadow_only_darkens_the_floor(self):
        result = composite(self.room, self.placed, feather_radius=0)
        outside = self.placed.layer[:, :, 3] == 0
        self.assertTrue(np.all(result[outside] <= self.room[outside]))
        self.assertTrue(np.any(result[outside] < self.room[outside]))

    def test_shadow_is_centered_on_anchor(self):
        shadow = contact_shadow(self.room.shape, [40, 40], self.placed.layer[:, :, 3])
        self.assertGreaterEqual(shadow.min(), 0)
        self.assertLessEqual(shadow.max(), 1)

        rows, columns = np.indices(shadow.shape)
        self.assertAlmostEqual((rows * shadow).sum() / shadow.sum(), 40, delta=1)
        self.assertAlmostEqual((columns * shadow).sum() / shadow.sum(), 40, delta=1)

    def test_feather_softens_edges_without_growing_alpha(self):
        alpha = self.placed.layer[:, :, 3].astype(np.float32)
        feathered = feather_alpha(alpha, 2)
        self.assertTrue(np.all(feathered <= alpha))
        self.assertEqual(feathered[34, 40], 255)
        self.assertLess(feathered[alpha > 0].min(), 255)

    def test_invalid_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            composite(self.room, self.placed, foreground_mask=np.zeros((5, 5), np.uint8))
        with self.assertRaises(ValueError):
            composite(self.room, self.placed, shadow_strength=1.5)
        with self.assertRaises(ValueError):
            composite(self.room[:, :, 0], self.placed)

if __name__ == '__main__':
    unittest.main()