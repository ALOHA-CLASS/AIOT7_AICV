import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np


CAMERA_DIR = (
    Path(__file__).resolve().parent.parent / "CHAPTER03" / "07.실시간 웹캠 보정"
)
sys.path.insert(0, str(CAMERA_DIR))
spec = importlib.util.spec_from_file_location(
    "beauty_camera_tasks", CAMERA_DIR / "08.실시간 뷰티 카메라.py"
)
beauty = importlib.util.module_from_spec(spec)
spec.loader.exec_module(beauty)


def face_fixture():
    points = np.full((468, 2), (80.0, 80.0))

    def ellipse(indices, center, radii):
        angles = np.arange(len(indices)) * 2 * np.pi / len(indices)
        points[indices] = np.column_stack((
            center[0] + radii[0] * np.cos(angles),
            center[1] + radii[1] * np.sin(angles),
        ))

    ellipse(beauty.FACE_OVAL, (80, 80), (70, 70))
    ellipse(beauty.LEFT_EYE_CONTOUR, (50, 65), (10, 5))
    ellipse(beauty.RIGHT_EYE_CONTOUR, (110, 65), (10, 5))
    ellipse(beauty.LIPS, (80, 110), (18, 7))
    points[78] = (80, 110)
    points[beauty.LEFT_CHEEK] = [(39, 84), (41, 81), (44, 84), (42, 87), (39, 86)]
    points[beauty.RIGHT_CHEEK] = [(112, 90), (114, 87), (117, 90), (115, 93), (112, 92)]
    return [SimpleNamespace(x=x / 160, y=y / 160) for x, y in points]


class SkinSmoothingTests(unittest.TestCase):
    def setUp(self):
        noise = np.random.default_rng(42).integers(-20, 21, (160, 160, 3))
        self.frame = np.clip(np.array([85, 130, 180]) + noise, 0, 255).astype(np.uint8)
        self.face = face_fixture()

    def test_stronger_setting_smooths_more_than_100(self):
        outputs = [beauty.smooth_skin(self.frame, self.face, value) for value in (0, 100, 300)]
        np.testing.assert_array_equal(outputs[0], self.frame)
        deviations = [output[30:45, 70:90].std(axis=(0, 1)).mean() for output in outputs]
        self.assertLess(deviations[1], deviations[0])
        self.assertLess(deviations[2], deviations[1] * 0.8)

    def test_eyes_lips_and_background_are_preserved(self):
        output = beauty.smooth_skin(self.frame, self.face, 300)
        for x, y in ((50, 65), (110, 65), (80, 110), (0, 0)):
            np.testing.assert_array_equal(output[y, x], self.frame[y, x])

    def test_non_skin_pixels_are_not_smoothed(self):
        self.frame[25:45, 70:90] = (255, 0, 0)
        self.frame[25:45, 70:90, 0] = np.random.default_rng(10).integers(
            200, 256, (20, 20), dtype=np.uint8
        )
        output = beauty.smooth_skin(self.frame, self.face, 300)
        np.testing.assert_array_equal(output[30:40, 75:85], self.frame[30:40, 75:85])

    def test_pipeline_uses_landmarks_and_full_slider_value(self):
        camera = beauty.BeautyCamera.__new__(beauty.BeautyCamera)
        camera.face_landmarker = Mock(detect=Mock(return_value=SimpleNamespace(
            face_landmarks=[self.face]
        )))
        values = {
            "skin": 300, "brightness": 0, "saturation": 100, "warmth": 0,
            "makeup_strength": 0, "face_height": 0, "face": 0,
            "eye": 0, "nose": 0, "mouth": 0, "brow": 0,
        }
        camera.settings = {key: Mock(get=Mock(return_value=value)) for key, value in values.items()}
        camera.makeup_mode = Mock(get=Mock(return_value="None"))
        with patch.object(beauty, "smooth_skin", wraps=beauty.smooth_skin) as smooth:
            camera.process_frame(self.frame)
        self.assertIs(smooth.call_args.args[1], self.face)
        self.assertEqual(smooth.call_args.args[2], 300)


class BlushTests(unittest.TestCase):
    def test_round_translucent_blush_follows_each_cheek(self):
        frame = np.full((160, 160, 3), (85, 130, 180), np.uint8)
        original_face = face_fixture()
        for angle in (0, 30, -30):
            with self.subTest(angle=angle):
                radians = np.radians(angle)
                rotation = np.array([
                    [np.cos(radians), -np.sin(radians)],
                    [np.sin(radians), np.cos(radians)],
                ])
                points = np.array([(p.x * 160, p.y * 160) for p in original_face])
                points = (points - 80) @ rotation.T + 80
                face = [SimpleNamespace(x=x / 160, y=y / 160) for x, y in points]
                with patch.object(
                    beauty, "blend_makeup_color", wraps=beauty.blend_makeup_color
                ) as blend:
                    output = beauty.apply_makeup(frame, face, 160, 160, "Glam", 100)

                masks = [call.args[1] for call in blend.call_args_list[2:4]]
                for indices, mask in zip((beauty.LEFT_CHEEK, beauty.RIGHT_CHEEK), masks):
                    center = beauty.point_center(beauty.landmark_points(face, indices, 160, 160))
                    x, y = center
                    self.assertGreater(int(mask[y, x]), 150)
                    self.assertLessEqual(abs(int(mask[y, x + 5]) - int(mask[y + 5, x])), 2)
                    self.assertGreater(int(mask[y, x]), int(mask[y, x + 12]))
                    self.assertFalse(np.array_equal(output[y, x], frame[y, x]))
                    self.assertFalse(np.array_equal(output[y, x], [105, 125, 195]))
                self.assertEqual(int(masks[0][80, 80]), 0)
                self.assertEqual(int(masks[1][80, 80]), 0)

    def test_makeup_disabled_is_unchanged(self):
        frame = np.full((160, 160, 3), (85, 130, 180), np.uint8)
        for mode, strength in (("None", 100), ("Glam", 0)):
            np.testing.assert_array_equal(
                beauty.apply_makeup(frame, face_fixture(), 160, 160, mode, strength),
                frame,
            )


class PreviewTests(unittest.TestCase):
    def make_camera(self):
        camera = beauty.BeautyCamera.__new__(beauty.BeautyCamera)
        camera.running = True
        frame = np.full((48, 64, 3), (20, 40, 60), np.uint8)
        camera.cap = Mock(read=Mock(return_value=(True, frame)))
        camera.process_frame = Mock(side_effect=lambda image: image.copy())
        camera.root = Mock()
        camera.original_label = Mock()
        camera.video_label = Mock()
        camera.original_window = Mock()
        camera.result_window = Mock()
        camera.original_button = Mock()
        camera.result_button = Mock()
        camera.fps_button = Mock()
        camera.original_visible = True
        camera.result_visible = True
        camera.show_fps = True
        camera.previous_time = 0
        camera.fps = 0
        return camera, frame

    def test_toggles_are_independent_and_windows_can_reopen(self):
        camera, _ = self.make_camera()
        camera.toggle_original()
        camera.toggle_fps()
        self.assertFalse(camera.original_visible)
        self.assertFalse(camera.show_fps)
        self.assertTrue(camera.result_visible)
        camera.original_window.withdraw.assert_called_once()
        camera.toggle_original()
        camera.original_window.deiconify.assert_called_once()
        camera.toggle_result()
        camera.result_window.withdraw.assert_called_once()
        camera.toggle_result()
        camera.result_window.deiconify.assert_called_once()
        self.assertTrue(camera.original_visible)
        self.assertTrue(camera.result_visible)
        self.assertFalse(camera.show_fps)

    def test_frame_previews_and_saved_frame_respect_visibility(self):
        camera, frame = self.make_camera()
        with (
            patch.object(beauty.ImageTk, "PhotoImage", side_effect=lambda image: image),
            patch.object(beauty.cv2, "putText", wraps=beauty.cv2.putText) as put_text,
        ):
            camera.update_frame()
            put_text.assert_called_once()
            np.testing.assert_array_equal(camera.last_frame, frame)
            original_rgb = np.asarray(camera.original_label.configure.call_args.kwargs["image"])
            np.testing.assert_array_equal(original_rgb, frame[:, :, ::-1])
            camera.toggle_fps()
            camera.toggle_original()
            camera.original_label.reset_mock()
            put_text.reset_mock()
            camera.update_frame()
            put_text.assert_not_called()
            camera.original_label.configure.assert_not_called()
            np.testing.assert_array_equal(camera.last_frame, frame)
            self.assertEqual(camera.video_label.configure.call_count, 2)


if __name__ == "__main__":
    unittest.main()
