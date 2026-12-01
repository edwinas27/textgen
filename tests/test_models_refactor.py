import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch


def _import_models():
    try:
        from modules import models
        return models
    except ImportError:
        # Lightweight stand-ins for environments without the full dependency set.
        shared = ModuleType("modules.shared")
        shared.args = SimpleNamespace()
        shared.settings = {}
        shared.model = shared.tokenizer = shared.model_name = None
        logging_colors = ModuleType("modules.logging_colors")
        logging_colors.logger = Mock()
        models_settings = ModuleType("modules.models_settings")
        models_settings.get_model_metadata = Mock()
        utils = ModuleType("modules.utils")
        utils.resolve_model_path = Mock()
        sys.modules.update({
            "modules.shared": shared,
            "modules.logging_colors": logging_colors,
            "modules.models_settings": models_settings,
            "modules.utils": utils,
        })
        import modules
        modules.shared = shared
        from modules import models
        return models


models = _import_models()


class FakeModel:
    def __init__(self, n_ctx=None, multimodal=None):
        if n_ctx is not None:
            self.n_ctx = n_ctx
        if multimodal is not None:
            self.is_multimodal = lambda: multimodal


class LoadModelBehaviorTests(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(loader=None, ctx_size=0, idle_timeout=0)
        self.settings = {"truncation_length": 2048, "temperature": 1.0}
        self.metadata = {"loader": "llama.cpp", "temperature": 0.6, "not_a_setting": 1}
        self.patches = [
            patch.object(models.shared, "args", self.args, create=True),
            patch.object(models.shared, "settings", self.settings, create=True),
            patch.object(models.shared, "model_name", None, create=True),
            patch.object(models.shared, "is_multimodal", None, create=True),
            patch.object(models.shared, "is_seq2seq", None, create=True),
            patch.object(models, "get_model_metadata", side_effect=lambda name: dict(self.metadata)),
            patch.object(models, "logger"),
        ]
        for p in self.patches:
            p.start()
        sys.modules.setdefault("sampler_hijack", ModuleType("sampler_hijack"))

    def tearDown(self):
        for p in reversed(self.patches):
            p.stop()

    def test_uses_metadata_loader_and_applies_settings(self):
        model = FakeModel(n_ctx=4096, multimodal=True)
        with patch.object(models, "llama_cpp_server_loader", return_value=(model, "tok")):
            result = models.load_model("m")

        self.assertEqual(result, (model, "tok"))
        self.assertEqual(models.shared.model_name, "m")
        self.assertEqual(self.args.loader, "llama.cpp")
        self.assertEqual(self.settings["temperature"], 0.6)
        self.assertNotIn("not_a_setting", self.settings)
        self.assertEqual(self.settings["truncation_length"], 4096)
        self.assertTrue(models.shared.is_multimodal)
        self.assertFalse(models.shared.is_seq2seq)

    def test_explicit_loader_wins_over_args_and_metadata(self):
        self.args.loader = "Transformers"
        model = FakeModel()
        with patch.object(models, "ExLlamav3_loader", return_value=(model, "tok")) as loader:
            models.load_model("m", loader="ExLlamav3")

        loader.assert_called_once_with("m")
        self.assertEqual(self.args.loader, "ExLlamav3")

    def test_args_loader_wins_over_metadata(self):
        self.args.loader = "ExLlamav3"
        with patch.object(models, "ExLlamav3_loader", return_value=(FakeModel(), "tok")) as loader:
            models.load_model("m")

        loader.assert_called_once_with("m")

    def test_missing_model_path_raises(self):
        self.metadata["loader"] = None
        with self.assertRaises(ValueError):
            models.load_model("missing")

    def test_non_llama_loader_sets_default_context_and_truncation(self):
        self.args.loader = "ExLlamav3"
        with patch.object(models, "ExLlamav3_loader", return_value=(FakeModel(multimodal=False), "tok")):
            models.load_model("m")

        self.assertEqual(self.args.ctx_size, 8192)
        self.assertEqual(self.settings["truncation_length"], 8192)
        self.assertFalse(models.shared.is_multimodal)

    def test_explicit_ctx_size_is_used_for_llama_cpp(self):
        self.args.ctx_size = 1024
        with patch.object(models, "llama_cpp_server_loader", return_value=(FakeModel(n_ctx=4096), "tok")):
            models.load_model("m")

        self.assertEqual(self.settings["truncation_length"], 1024)

    def test_transformers_truncation_is_not_overridden(self):
        self.args.loader = "Transformers"
        model = FakeModel(multimodal=True)
        with patch.object(models, "transformers_loader", return_value=model), \
             patch.dict(sys.modules, {"modules.transformers_loader": SimpleNamespace(load_tokenizer=lambda name: "tok")}):
            result = models.load_model("m")

        self.assertEqual(result, (model, "tok"))
        self.assertEqual(self.settings["truncation_length"], 2048)
        self.assertFalse(models.shared.is_multimodal)

    def test_failed_load_returns_none_pair_without_applying_settings(self):
        with patch.object(models, "llama_cpp_server_loader", return_value=(None, None)):
            result = models.load_model("broken")

        self.assertEqual(result, (None, None))
        self.assertEqual(self.settings["temperature"], 1.0)

    def test_failed_single_value_loader_returns_none_pair(self):
        self.args.loader = "Transformers"
        with patch.object(models, "transformers_loader", return_value=None):
            result = models.load_model("broken")

        self.assertEqual(result, (None, None))


if __name__ == "__main__":
    unittest.main()
