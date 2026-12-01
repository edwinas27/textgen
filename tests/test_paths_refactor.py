import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from modules import paths


class ResolveUserDataDirBehaviorTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # Layout: <root>/<install>/<project>/modules/paths.py
        self.root = Path(temp.name).resolve()
        self.install = self.root / "install"
        self.project = self.install / "project"
        (self.project / "modules").mkdir(parents=True)
        self.fake_file = str(self.project / "modules" / "paths.py")

    def resolve(self, *argv):
        with patch.object(paths.sys, "argv", ["server.py", *argv]), \
             patch.object(paths, "__file__", self.fake_file):
            return paths.resolve_user_data_dir()

    def test_defaults_to_relative_user_data(self):
        self.assertEqual(self.resolve(), Path("user_data"))

    def test_flag_with_separate_value(self):
        self.assertEqual(self.resolve("--user-data-dir", "/data/a"), Path("/data/a"))

    def test_flag_with_equals_value(self):
        self.assertEqual(self.resolve("--user-data-dir=/data/b"), Path("/data/b"))

    def test_value_may_contain_equals_sign(self):
        self.assertEqual(self.resolve("--user-data-dir=/data/x=y"), Path("/data/x=y"))

    def test_flag_without_value_is_ignored(self):
        self.assertEqual(self.resolve("--user-data-dir"), Path("user_data"))

    def test_first_flag_wins(self):
        result = self.resolve("--user-data-dir=/first", "--user-data-dir", "/second")
        self.assertEqual(result, Path("/first"))

    def test_flag_wins_over_portable(self):
        (self.install / "user_data").mkdir()
        self.assertEqual(self.resolve("--portable", "--user-data-dir", "/data/c"), Path("/data/c"))

    def test_portable_uses_parent_user_data(self):
        (self.install / "user_data").mkdir()
        self.assertEqual(self.resolve("--portable"), self.install / "user_data")

    def test_portable_without_existing_dirs_falls_back_to_default(self):
        self.assertEqual(self.resolve("--portable"), Path("user_data"))

    def test_electron_build_prefers_grandparent_user_data(self):
        (self.install / "app").mkdir()
        (self.root / "user_data").mkdir()
        (self.install / "user_data").mkdir()
        self.assertEqual(self.resolve("--portable"), self.root / "user_data")

    def test_electron_build_falls_back_to_parent_user_data(self):
        (self.install / "app").mkdir()
        (self.install / "user_data").mkdir()
        self.assertEqual(self.resolve("--portable"), self.install / "user_data")

    def test_electron_build_without_user_data_uses_default(self):
        (self.install / "app").mkdir()
        self.assertEqual(self.resolve("--portable"), Path("user_data"))

    def test_existing_dirs_are_ignored_without_portable(self):
        (self.install / "app").mkdir()
        (self.root / "user_data").mkdir()
        (self.install / "user_data").mkdir()
        self.assertEqual(self.resolve(), Path("user_data"))


if __name__ == "__main__":
    unittest.main()
