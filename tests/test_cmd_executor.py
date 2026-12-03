import tempfile
import unittest
from pathlib import Path

from cmd_executor import (
    PlanValidationError,
    Operation,
    command_preview,
    execute_operation,
    risk_for,
    validate_plan,
    validate_plan_paths,
)


class PlanValidationTests(unittest.TestCase):
    def test_valid_plan_is_converted_to_typed_operations(self):
        plan = validate_plan(
            {
                "summary": "创建一个目录",
                "operations": [{"action": "mkdir", "path": "reports"}],
            }
        )
        self.assertEqual(plan.operations[0].action, "mkdir")
        self.assertEqual(plan.operations[0].path, "reports")

    def test_arbitrary_shell_command_is_rejected(self):
        with self.assertRaises(PlanValidationError):
            validate_plan(
                {
                    "summary": "bad",
                    "operations": [{"action": "shell", "command": "echo unsafe"}],
                }
            )

    def test_extra_command_field_is_rejected(self):
        with self.assertRaises(PlanValidationError):
            validate_plan(
                {
                    "summary": "bad",
                    "operations": [
                        {
                            "action": "list_dir",
                            "path": ".",
                            "command": "format c:",
                        }
                    ],
                }
            )

    def test_empty_plan_is_a_non_executable_refusal(self):
        plan = validate_plan({"summary": "需求不明确", "operations": []})
        self.assertEqual(plan.operations, ())

    def test_invalid_summary_uses_safe_display_fallback(self):
        plan = validate_plan(
            {
                "summary": "",
                "operations": [
                    {"action": "delete", "path": "reports", "recursive": True}
                ],
            }
        )
        self.assertIn("核对", plan.summary)
        self.assertEqual(plan.operations[0].action, "delete")
        self.assertTrue(plan.operations[0].recursive)


class SafeExecutionTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name).resolve()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_delete_is_marked_high_risk_and_removes_only_after_execution(self):
        target = self.root / "sample.txt"
        target.write_text("data", encoding="utf-8")
        operation = Operation(action="delete", path="sample.txt")
        self.assertEqual(risk_for(operation), "高风险：删除操作")
        result = execute_operation(1, operation, self.root)
        self.assertEqual(result.return_code, 0)
        self.assertFalse(target.exists())

    def test_outside_root_path_is_rejected_before_execution(self):
        outside = self.root.parent / "outside.txt"
        plan = validate_plan(
            {
                "summary": "删除文件",
                "operations": [{"action": "delete", "path": str(outside)}],
            }
        )
        with self.assertRaises(PlanValidationError):
            validate_plan_paths(plan, self.root)

    def test_existing_copy_target_is_not_overwritten_without_authorization(self):
        (self.root / "source.txt").write_text("new", encoding="utf-8")
        destination = self.root / "destination.txt"
        destination.write_text("old", encoding="utf-8")
        result = execute_operation(
            1,
            Operation(
                action="copy",
                source="source.txt",
                destination="destination.txt",
            ),
            self.root,
        )
        self.assertEqual(result.return_code, 1)
        self.assertEqual(destination.read_text(encoding="utf-8"), "old")

    def test_copy_overwrite_requires_explicit_flag_and_is_high_risk(self):
        (self.root / "source.txt").write_text("new", encoding="utf-8")
        (self.root / "destination.txt").write_text("old", encoding="utf-8")
        operation = Operation(
            action="copy",
            source="source.txt",
            destination="destination.txt",
            overwrite=True,
        )
        self.assertEqual(risk_for(operation), "高风险：覆盖已有文件")
        result = execute_operation(1, operation, self.root)
        self.assertEqual(result.return_code, 0)
        self.assertEqual(
            (self.root / "destination.txt").read_text(encoding="utf-8"), "new"
        )

    def test_delete_cannot_remove_work_root(self):
        result = execute_operation(
            1, Operation(action="delete", path="."), self.root
        )
        self.assertEqual(result.return_code, 1)
        self.assertTrue(self.root.is_dir())

    def test_preview_is_quoted_and_not_executed(self):
        name = "a file.txt"
        operation = Operation(action="delete", path=name)
        preview = command_preview(operation, self.root)
        self.assertIn("a file.txt", preview)
        self.assertFalse((self.root / name).exists())


if __name__ == "__main__":
    unittest.main()
