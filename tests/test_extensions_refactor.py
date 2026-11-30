import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from modules import extensions


class LoadExtensionsBehaviorTests(unittest.TestCase):
    def setUp(self):
        extensions.state = {}
        extensions.available_extensions[:] = ["sample"]
        extensions.setup_called.clear()
        self.args = SimpleNamespace(extensions=["sample"])

    def make_extension(self):
        extension = ModuleType("sample_extension")
        extension.setup = Mock()
        return extension

    def tearDown(self):
        extensions.state = {}
        extensions.setup_called.clear()
        sys.modules.pop("user_ext_sample", None)

    def test_loads_and_initializes_an_available_extension(self):
        extension = self.make_extension()
        with patch.object(extensions.shared, "args", self.args), \
             patch.object(extensions.shared, "user_data_dir", Path("/tmp")), \
             patch.object(extensions.importlib, "import_module", return_value=extension), \
             patch.object(extensions, "apply_settings") as apply_settings:
            extensions.load_extensions()

        self.assertEqual(extensions.state["sample"], [True, 0, extension])
        apply_settings.assert_called_once_with(extension, "sample")
        extension.setup.assert_called_once_with()

    def test_setup_runs_only_once_for_the_same_module(self):
        extension = self.make_extension()
        with patch.object(extensions.shared, "args", self.args), \
             patch.object(extensions.shared, "user_data_dir", Path("/tmp")), \
             patch.object(extensions.importlib, "import_module", return_value=extension), \
             patch.object(extensions, "apply_settings"):
            extensions.load_extensions()
            extensions.load_extensions()

        extension.setup.assert_called_once_with()

    def test_skips_extensions_not_in_the_available_list(self):
        self.args.extensions = ["unknown"]
        with patch.object(extensions.shared, "args", self.args), \
             patch.object(extensions.shared, "user_data_dir", Path("/tmp")), \
             patch.object(extensions.importlib, "import_module") as load_extension:
            extensions.load_extensions()

        load_extension.assert_not_called()
        self.assertEqual(extensions.state, {})


    def test_prefers_a_user_extension_script(self):
        with tempfile.TemporaryDirectory() as directory:
            script_path = Path(directory) / "extensions" / "sample" / "script.py"
            script_path.parent.mkdir(parents=True)
            script_path.write_text("def setup():\n    global setup_ran\n    setup_ran = True\n")
            with patch.object(extensions.shared, "args", self.args), \
                 patch.object(extensions.shared, "user_data_dir", Path(directory)), \
                 patch.object(extensions.importlib, "import_module") as import_module:
                extensions.load_extensions()

        extension = extensions.state["sample"][2]
        self.assertTrue(extension.setup_ran)
        import_module.assert_not_called()

    def test_reraises_missing_dependencies_after_logging_install_help(self):
        with patch.object(extensions.shared, "args", self.args), \
             patch.object(extensions.shared, "user_data_dir", Path("/tmp")), \
             patch.object(extensions.importlib, "import_module", side_effect=ModuleNotFoundError), \
             patch.object(extensions.logger, "error") as log_error:
            with self.assertRaises(ModuleNotFoundError):
                extensions.load_extensions()

        log_error.assert_called_once()

    def test_logs_other_extension_errors_and_continues(self):
        with patch.object(extensions.shared, "args", self.args), \
             patch.object(extensions.shared, "user_data_dir", Path("/tmp")), \
             patch.object(extensions.importlib, "import_module", side_effect=RuntimeError("broken extension")), \
             patch.object(extensions.logger, "exception") as log_exception:
            extensions.load_extensions()

        log_exception.assert_called_once()
        self.assertEqual(extensions.state, {})


if __name__ == "__main__":
    unittest.main()
