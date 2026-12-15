import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


HELPER_PATH = (
    Path(__file__).resolve().parent.parent
    / "CHAPTER03"
    / "07.실시간 웹캠 보정"
    / "mediapipe_tasks_helper.py"
)
spec = importlib.util.spec_from_file_location("mediapipe_tasks_helper", HELPER_PATH)
helper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(helper)


class FaceLandmarkerTests(unittest.TestCase):
    def test_default_model_is_loaded_from_helper_directory(self):
        with (
            patch.object(Path, "read_bytes", autospec=True, return_value=b"model") as read_bytes,
            patch.object(helper.mp.tasks.vision.FaceLandmarker, "create_from_options") as create,
        ):
            helper.create_face_landmarker()

        self.assertEqual(
            read_bytes.call_args.args[0],
            HELPER_PATH.parent / "models" / "face_landmarker.task",
        )
        self.assertEqual(create.call_args.args[0].base_options.model_asset_buffer, b"model")

    def test_explicit_unicode_model_path_is_read_and_missing_file_raises(self):
        with tempfile.TemporaryDirectory() as directory:
            model = Path(directory) / "한글 모델.task"
            model.write_bytes(b"custom model")
            with patch.object(helper.mp.tasks.vision.FaceLandmarker, "create_from_options") as create:
                helper.create_face_landmarker(model)
            self.assertEqual(
                create.call_args.args[0].base_options.model_asset_buffer, b"custom model"
            )
            with self.assertRaises(FileNotFoundError):
                helper.create_face_landmarker(Path(directory) / "missing.task")


if __name__ == "__main__":
    unittest.main()
