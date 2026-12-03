import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import main


class ConfirmationGateTests(unittest.TestCase):
    def test_cancel_does_not_create_requested_directory(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_plan = {
                "summary": "创建 reports 目录",
                "operations": [{"action": "mkdir", "path": "reports"}],
            }
            with patch.object(
                main.OllamaClient, "generate_plan", return_value=raw_plan
            ), patch(
                "builtins.input",
                side_effect=["创建 reports", "取消任务", "exit"],
            ):
                with patch("builtins.print"):
                    self.assertEqual(main.main(["--root", str(root)]), 0)
            self.assertFalse((root / "reports").exists())

    def test_explicit_confirmation_executes_requested_operation(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            raw_plan = {
                "summary": "创建 reports 目录",
                "operations": [{"action": "mkdir", "path": "reports"}],
            }
            with patch.object(
                main.OllamaClient, "generate_plan", return_value=raw_plan
            ), patch(
                "builtins.input",
                side_effect=["创建 reports", "确认执行", "exit"],
            ):
                with patch("builtins.print"):
                    self.assertEqual(main.main(["--root", str(root)]), 0)
            self.assertTrue((root / "reports").is_dir())


if __name__ == "__main__":
    unittest.main()
