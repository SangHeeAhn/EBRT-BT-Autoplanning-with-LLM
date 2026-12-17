"""Code version record (ebrtbt/version.py)."""
import shutil
import tempfile
import unittest
from pathlib import Path

from ebrtbt import version


class CodeVersionTest(unittest.TestCase):
    def test_fields(self):
        v = version.code_version()
        self.assertEqual(set(v), {"commit", "commit_date", "dirty", "source_hash", "text"})
        self.assertRegex(v["source_hash"], r"^[0-9a-f]{12}$")
        self.assertIn(v["source_hash"], v["text"])
        if v["commit"] is None:                       # git is missing or outside a repository
            self.assertIsNone(v["dirty"])
        else:
            self.assertRegex(v["commit"], r"^[0-9a-f]{12}$")
            self.assertIsInstance(v["dirty"], bool)

    def test_source_hash_follows_content_not_line_endings(self):
        tmp = Path(tempfile.mkdtemp())
        try:
            (tmp / "ebrtbt").mkdir()
            f = tmp / "ebrtbt" / "a.py"
            f.write_bytes(b"x = 1\ny = 2\n")
            h = version.source_hash(tmp)
            f.write_bytes(b"x = 1\r\ny = 2\r\n")
            self.assertEqual(version.source_hash(tmp), h)      # same if only the line endings differ
            f.write_bytes(b"x = 1\ny = 3\n")
            self.assertNotEqual(version.source_hash(tmp), h)   # different if the content differs
        finally:
            shutil.rmtree(tmp)

    def test_plan_json_carries_code_version(self):
        import inspect
        from ebrtbt.agent import orchestrator
        self.assertIn('"code": code_version()', inspect.getsource(orchestrator))


if __name__ == "__main__":
    unittest.main()
