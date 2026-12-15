import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

import test6 as beauty


def face_fixture(angle=0, offset=(0, 0)):
    points = np.full((468, 2), (160.0, 160.0))

    def ellipse(indices, center, radii, start):
        angles = start + np.arange(len(indices)) * 2 * np.pi / len(indices)
        points[indices] = np.column_stack((
            center[0] + radii[0] * np.cos(angles),
            center[1] + radii[1] * np.sin(angles)
        ))

    ellipse(beauty.FACE_OVAL, (160, 160), (85, 110), -np.pi / 2)
    ellipse(beauty.LEFT_EYE_CONTOUR, (120, 139), (20, 8), np.pi)
    ellipse(beauty.RIGHT_EYE_CONTOUR, (200, 139), (20, 8), np.pi)
    points[beauty.LEFT_BROW] = [
        (99, 120), (109, 115), (120, 113), (131, 115), (141, 120)
    ]
    points[beauty.RIGHT_BROW] = [
        (179, 120), (189, 115), (200, 113), (211, 115), (221, 120)
    ]
    ellipse(beauty.OUTER_LIPS, (160, 221), (35, 13), np.pi)
    ellipse(beauty.INNER_LIPS, (160, 221), (22, 6), np.pi)
    ellipse(beauty.LEFT_CHEEK, (110, 185), (19, 14), 0)
    ellipse(beauty.RIGHT_CHEEK, (210, 185), (19, 14), 0)
    points[[98, 97, 2, 326, 327]] = [
        (150, 190), (154, 193), (160, 195), (166, 193), (170, 190)
    ]
    radians = np.radians(angle)
    rotation = np.array([
        [np.cos(radians), -np.sin(radians)],
        [np.sin(radians), np.cos(radians)]
    ])
    points = (points - 160) @ rotation.T + 160 + np.array(offset)
    return SimpleNamespace(landmark=[
        SimpleNamespace(x=x / 320, y=y / 320) for x, y in points
    ])


class SkinCorrectionTests(unittest.TestCase):
    def setUp(self):
        self.face = face_fixture()
        self.frame = np.full((320, 320, 3), (85, 130, 180), np.uint8)

    def test_forehead_and_multiple_skin_tones_are_corrected(self):
        for color in ((45, 65, 90), (85, 130, 180), (180, 205, 230)):
            with self.subTest(color=color):
                frame = np.full_like(self.frame, color)
                mask = beauty.build_skin_mask(frame, self.face)
                output = beauty.smooth_skin(frame, mask, 80)
                self.assertGreater(mask[38, 160], 0.6)
                before = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                after = cv2.cvtColor(output, cv2.COLOR_BGR2LAB)
                self.assertGreater(int(after[38, 160, 0]), int(before[38, 160, 0]))
                np.testing.assert_array_equal(output[0, 0], frame[0, 0])

    def test_facial_features_and_background_stay_unchanged(self):
        noise = np.random.default_rng(42).integers(-12, 13, self.frame.shape)
        frame = np.clip(self.frame.astype(int) + noise, 0, 255).astype(np.uint8)
        mask = beauty.build_skin_mask(frame, self.face)
        output = beauty.smooth_skin(frame, mask, 100)
        for x, y in ((120, 139), (200, 139), (120, 115), (160, 221), (160, 193)):
            self.assertEqual(mask[y, x], 0)
            np.testing.assert_array_equal(output[y, x], frame[y, x])
        np.testing.assert_array_equal(output[mask == 0], frame[mask == 0])
        self.assertLess(
            output[65:100, 140:180].astype(float).std(axis=(0, 1)).mean(),
            frame[65:100, 140:180].astype(float).std(axis=(0, 1)).mean() * 0.8
        )

    def test_local_dark_patch_is_more_even_without_brightening_hair(self):
        self.frame[75:105, 145:175] -= 18
        self.frame[20:35, 130:190] = 8
        mask = beauty.build_skin_mask(self.frame, self.face)
        output = beauty.smooth_skin(self.frame, mask, 100)
        before = cv2.cvtColor(self.frame, cv2.COLOR_BGR2LAB)[:, :, 0]
        after = cv2.cvtColor(output, cv2.COLOR_BGR2LAB)[:, :, 0]
        before_gap = float(before[85:95, 125:135].mean() - before[85:95, 155:165].mean())
        after_gap = float(after[85:95, 125:135].mean() - after[85:95, 155:165].mean())
        self.assertLess(after_gap, before_gap)
        np.testing.assert_array_equal(output[25, 160], self.frame[25, 160])

    def test_rotated_and_partially_offscreen_faces(self):
        for angle, offset in ((30, (0, 0)), (-25, (-120, -40))):
            with self.subTest(angle=angle, offset=offset):
                face = face_fixture(angle, offset)
                mask = beauty.build_skin_mask(self.frame, face)
                output = beauty.smooth_skin(self.frame, mask, 70)
                self.assertTrue(np.isfinite(mask).all())
                self.assertGreater(np.count_nonzero(mask > 0.5), 500)
                np.testing.assert_array_equal(output[mask == 0], self.frame[mask == 0])
                direction = np.array([0, -122]) @ np.array([
                    [np.cos(np.radians(angle)), np.sin(np.radians(angle))],
                    [-np.sin(np.radians(angle)), np.cos(np.radians(angle))]
                ])
                x, y = np.rint(direction + 160 + offset).astype(int)
                if 0 <= x < 320 and 0 <= y < 320:
                    self.assertGreater(mask[y, x], 0.5)

    def test_zero_strength_and_invisible_face_are_noops(self):
        mask = beauty.build_skin_mask(self.frame, self.face)
        np.testing.assert_array_equal(
            beauty.smooth_skin(self.frame, mask, 0), self.frame
        )
        outside = beauty.build_skin_mask(
            self.frame, face_fixture(offset=(1000, 1000))
        )
        self.assertFalse(outside.any())
        np.testing.assert_array_equal(
            beauty.smooth_skin(self.frame, outside, 100), self.frame
        )


class MakeupTests(unittest.TestCase):
    def setUp(self):
        self.face = face_fixture()
        self.frame = np.full((320, 320, 3), (85, 130, 180), np.uint8)
        self.mask = beauty.build_skin_mask(self.frame, self.face)

    def test_off_and_zero_strength_preserve_image(self):
        for mode, amount in (("끄기", 100), ("내추럴", 0), ("글램", 0)):
            np.testing.assert_array_equal(
                beauty.apply_makeup(self.frame, self.face, self.mask, mode, amount),
                self.frame
            )
        with self.assertRaises(ValueError):
            beauty.apply_makeup(self.frame, self.face, self.mask, "invalid", 50)

    def test_makeup_colors_lips_cheeks_lids_not_teeth_or_eyes(self):
        for mode in ("내추럴", "글램"):
            with self.subTest(mode=mode):
                output = beauty.apply_makeup(
                    self.frame, self.face, self.mask, mode, 100
                )
                for x, y in ((160, 210), (110, 185), (120, 123)):
                    self.assertGreater(
                        np.abs(output[y, x].astype(int) - self.frame[y, x]).sum(), 3
                    )
                for x, y in ((160, 221), (120, 139), (200, 139), (0, 0)):
                    np.testing.assert_array_equal(output[y, x], self.frame[y, x])

    def test_strength_increases_makeup_effect(self):
        outputs = [
            beauty.apply_makeup(self.frame, self.face, self.mask, "글램", strength)
            for strength in (20, 80)
        ]
        changes = [
            np.abs(output.astype(float) - self.frame).sum() for output in outputs
        ]
        self.assertGreater(changes[1], changes[0] * 2)


class PipelineTests(unittest.TestCase):
    def make_camera(self, landmarks):
        camera = beauty.BeautyCamera.__new__(beauty.BeautyCamera)
        camera.settings = {
            key: Mock(get=Mock(return_value=value))
            for key, value in {
                "skin": 80, "brightness": 0, "saturation": 100, "warmth": 0,
                "face": 0, "eye": 0, "nose": 0, "mouth": 0, "brow": 0,
                "makeup": 80
            }.items()
        }
        camera.makeup_mode = Mock(get=Mock(return_value="글램"))
        camera.face_mesh = Mock(process=Mock(return_value=SimpleNamespace(
            multi_face_landmarks=landmarks
        )))
        return camera

    def test_no_face_keeps_original_and_makeup_precedes_warp(self):
        frame = np.full((320, 320, 3), (85, 130, 180), np.uint8)
        original = frame.copy()
        camera = self.make_camera(None)
        np.testing.assert_array_equal(camera.process_frame(frame), original)
        camera = self.make_camera([face_fixture()])
        camera.settings["face"].get.return_value = 8
        stages = []
        original_makeup = beauty.apply_makeup

        def capture_makeup(image, *args):
            stages.append("makeup")
            return original_makeup(image, *args)

        def capture_warp(image, *args):
            stages.append("warp")
            self.assertFalse(np.array_equal(image[210, 160], original[210, 160]))
            return image

        with (
            patch.object(beauty, "apply_makeup", side_effect=capture_makeup),
            patch.object(beauty, "warp_face_width", side_effect=capture_warp)
        ):
            camera.process_frame(frame)
        self.assertEqual(stages, ["makeup", "warp"])
        np.testing.assert_array_equal(frame, original)

    def test_frame_update_does_not_draw_fps_or_overwrite_status(self):
        frame = np.full((32, 32, 3), (85, 130, 180), np.uint8)
        camera = self.make_camera(None)
        camera.running = True
        camera.cap = Mock(read=Mock(return_value=(True, frame)))
        camera.root = Mock()
        camera.video_label = Mock()
        camera.status_label = Mock()
        with (
            patch.object(beauty.cv2, "putText") as put_text,
            patch.object(beauty.ImageTk, "PhotoImage")
        ):
            camera.update_frame()
        put_text.assert_not_called()
        camera.status_label.configure.assert_not_called()
        np.testing.assert_array_equal(camera.last_frame, frame)
        camera.root.after.assert_called_once_with(15, camera.update_frame)

    def test_reset_disables_makeup(self):
        camera = self.make_camera(None)
        camera.reset_settings()
        camera.makeup_mode.set.assert_called_once_with("끄기")
        camera.settings["makeup"].set.assert_called_once_with(50)


if __name__ == "__main__":
    unittest.main()
