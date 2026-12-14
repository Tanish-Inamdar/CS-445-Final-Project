import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ar_furniture.placement import project_floor
from tools import place_furniture as demo
from tools.place_furniture import approximate_height, fit_floor_homography, save_image, select_pixel


class DemoTests(unittest.TestCase):
    def setUp(self):
        self.reference = {
            'height_meters': 1.0,
            'world_base': [0, 0],
            'base_pixel': [20, 100],
            'top_pixel': [20, 0],
        }

    def test_height_uses_physical_size_and_floor_depth(self):
        H = np.array([[20, 0, 10], [0, -15, 100], [0, 0.1, 1.0]])
        height = approximate_height(H, self.reference, [0, 10], 0.8)
        self.assertAlmostEqual(height, 40)
        self.assertAlmostEqual(approximate_height(H * 1e-15, self.reference, [0, 10], 0.8), 40)

    def test_incomplete_reference_is_rejected(self):
        self.reference['base_pixel'] = [None, None]
        with self.assertRaises(ValueError):
            approximate_height(np.eye(3), self.reference, [0, 0], 0.8)

    def test_target_on_other_side_of_horizon_is_rejected(self):
        H = np.array([[1, 0, 0], [0, 1, 0], [0, 1, 1]])
        with self.assertRaises(ValueError):
            approximate_height(H, self.reference, [0, -2], 0.8)

    def test_calibration_maps_a_separate_test_point(self):
        calibration = {
            'world_points': [[0, 0], [2, 0], [2, 2], [0, 2]],
            'image_points': [[10, 20], [30, 20], [30, 40], [10, 40]],
        }
        H = fit_floor_homography(calibration)
        np.testing.assert_allclose(project_floor(H, [1, 0.5]), [20, 25])

    def test_missing_or_degenerate_calibration_is_rejected(self):
        invalid_points = [
            [[0, 0], [1, 0], [2, 0]],
            [[0, 0], [1, 0], [2, 0], [3, 0]],
            [[None, None], [1, 0], [2, 2], [0, 2]],
        ]
        for points in invalid_points:
            with self.assertRaises(ValueError):
                fit_floor_homography({'world_points': points, 'image_points': points})

    def test_save_failure_is_reported(self):
        with patch.object(demo.cv2, 'imwrite', return_value=False):
            with self.assertRaises(OSError):
                save_image(Path('unsaved.png'), np.zeros((5, 5, 3), dtype=np.uint8))

    def test_closing_selection_window_cancels_and_cleans_up(self):
        room = np.zeros((20, 20, 3), dtype=np.uint8)
        with patch.object(demo.cv2, 'namedWindow'), patch.object(demo.cv2, 'resizeWindow'), \
                patch.object(demo.cv2, 'setMouseCallback'), patch.object(demo.cv2, 'setWindowTitle'), \
                patch.object(demo.cv2, 'imshow'), patch.object(demo.cv2, 'waitKey', return_value=-1), \
                patch.object(demo.cv2, 'getWindowProperty', return_value=0), \
                patch.object(demo.cv2, 'destroyAllWindows') as destroy:
            self.assertIsNone(select_pixel(room))
            destroy.assert_called_once()

    def test_scene_without_default_placement_accepts_world_coordinates(self):
        dataset = demo.DEFAULT_DATASET
        annotation = json.loads((dataset / 'synthetic/room01.json').read_text())
        del annotation['placement']

        with TemporaryDirectory() as folder:
            scene = Path(folder) / 'scene.json'
            scene.write_text(json.dumps(annotation))
            args = Namespace(
                dataset=dataset, output=Path(folder) / 'output', scene=scene,
                all=False, interactive=False, blend=False, world=None, furniture='sofa',
                height_px=135, baseline_height=120, angle=0,
            )
            with self.assertRaisesRegex(ValueError, 'Use --world'):
                demo.run(args)

            args.world = [1.0, 0.5]
            demo.run(args)
            records = json.loads((args.output / 'placements.json').read_text())
            self.assertEqual(len(records), 1)
            self.assertEqual(records[0]['world_xy'], args.world)
            self.assertEqual(records[0]['target_height_px'], 135)
            self.assertTrue((args.output / records[0]['files']['comparison']).is_file())

    def test_interactive_click_saves_a_blended_placement_with_the_scene_mask(self):
        dataset = demo.DEFAULT_DATASET
        click = [480, 460]
        with TemporaryDirectory() as folder:
            args = Namespace(
                dataset=dataset, output=Path(folder), scene='synthetic/room01.json',
                all=False, interactive=True, blend=False, world=None, furniture='sofa',
                height_px=135, baseline_height=120, angle=0,
            )
            with patch.object(demo.room_selection_tool, 'select_points',
                              return_value={'placement': click}) as picker, \
                    patch.object(demo.compositing, 'composite',
                                 wraps=demo.compositing.composite) as composite:
                demo.run(args)

            picker.assert_called_once()
            composite.assert_called_once()
            mask = composite.call_args.args[2]
            expected_mask = demo.read_image(dataset / 'masks/room01_occlusion.png',
                                            demo.cv2.IMREAD_GRAYSCALE)
            np.testing.assert_array_equal(mask, expected_mask)
            records = json.loads((args.output / 'placements.json').read_text())
            np.testing.assert_allclose(records[0]['anchor_pixel'], click)
            self.assertTrue((args.output / records[0]['files']['blended']).is_file())


if __name__ == '__main__':
    unittest.main()
