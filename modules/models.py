import sys
import threading
import time

import modules.shared as shared
from modules.logging_colors import logger
from modules.models_settings import get_model_metadata
from modules.utils import resolve_model_path

last_generation_time = time.time()
active_generation_count = 0
_generation_count_lock = threading.Lock()


def load_model_if_idle_unloaded():
    global last_generation_time
    if shared.args.idle_timeout > 0 and shared.model is None and shared.model_name not in [None, 'None']:
        shared.model, shared.tokenizer = load_model(shared.model_name)
        last_generation_time = time.time()


DEFAULT_CTX_SIZE = 8192
BACKEND_CONTEXT_PREFIXES = ('exllama', 'tensorrt')
MULTIMODAL_LOADERS = ('exllamav3', 'llama.cpp')


def load_model(model_name, loader=None):
    logger.info(f"Loading \"{model_name}\"")
    t0 = time.time()

    shared.is_seq2seq = False
    shared.model_name = model_name
    metadata = get_model_metadata(model_name)
    loader = _resolve_loader(loader, metadata)
    _prepare_backend(loader)

    model, tokenizer = _with_tokenizer(loader, model_name)
    if model is None:
        return None, None

    _apply_model_settings(model, loader, metadata)

    logger.info(f"Loaded \"{model_name}\" in {(time.time()-t0):.2f} seconds.")
    logger.info(f"LOADER: \"{loader}\"")
    logger.info(f"CONTEXT LENGTH: {shared.settings['truncation_length']}")
    return model, tokenizer


def _resolve_loader(loader, metadata):
    """Priority: explicit argument, then --loader, then model metadata."""
    if loader is not None:
        return loader
    if shared.args.loader is not None:
        return shared.args.loader
    if metadata['loader'] is None:
        logger.error('The path to the model does not exist. Exiting.')
        raise ValueError
    return metadata['loader']


def _prepare_backend(loader):
    if loader != 'llama.cpp' and 'sampler_hijack' not in sys.modules:
        from modules import sampler_hijack
        sampler_hijack.hijack_samplers()

    shared.args.loader = loader
    if loader != 'llama.cpp' and shared.args.ctx_size == 0:
        shared.args.ctx_size = DEFAULT_CTX_SIZE


def _with_tokenizer(loader, model_name):
    """Some loaders return (model, tokenizer), others only the model."""
    load_func_map = {
        'llama.cpp': llama_cpp_server_loader,
        'Transformers': transformers_loader,
        'ExLlamav3_HF': ExLlamav3_HF_loader,
        'ExLlamav3': ExLlamav3_loader,
        'TensorRT-LLM': TensorRT_LLM_loader,
    }
    output = load_func_map[loader](model_name)
    if isinstance(output, tuple):
        return output
    if output is None:
        return None, None

    from modules.transformers_loader import load_tokenizer
    return output, load_tokenizer(model_name)


def _apply_model_settings(model, loader, metadata):
    shared.settings.update({k: v for k, v in metadata.items() if k in shared.settings})
    _apply_truncation_length(model, loader)
    shared.is_multimodal = _detect_multimodal(model, loader)


def _apply_truncation_length(model, loader):
    if not (loader.lower().startswith(BACKEND_CONTEXT_PREFIXES) or loader == 'llama.cpp'):
        return

    if shared.args.ctx_size > 0:
        shared.settings['truncation_length'] = shared.args.ctx_size
    elif loader == 'llama.cpp' and getattr(model, 'n_ctx', None):
        shared.settings['truncation_length'] = model.n_ctx


def _detect_multimodal(model, loader):
    if loader.lower() in MULTIMODAL_LOADERS and hasattr(model, 'is_multimodal'):
        return model.is_multimodal()
    return False


def llama_cpp_server_loader(model_name):
    from modules.llama_cpp_server import LlamaServer

    path = resolve_model_path(model_name)

    if path.is_file():
        model_file = path
    else:
        gguf_files = sorted(path.glob('*.gguf'))
        if not gguf_files:
            logger.error(f"No .gguf models found in the directory: {path}")
            return None, None

        model_file = gguf_files[0]

    try:
        model = LlamaServer(model_file)
        return model, model
    except Exception as e:
        logger.error(f"Error loading the model with llama.cpp: {str(e)}")
        return None, None


def transformers_loader(model_name):
    from modules.transformers_loader import load_model_HF
    return load_model_HF(model_name)


def ExLlamav3_HF_loader(model_name):
    from modules.exllamav3_hf import Exllamav3HF

    return Exllamav3HF.from_pretrained(model_name)


def ExLlamav3_loader(model_name):
    from modules.exllamav3 import Exllamav3Model

    model, tokenizer = Exllamav3Model.from_pretrained(model_name)
    return model, tokenizer


def TensorRT_LLM_loader(model_name):
    try:
        from modules.tensorrt_llm import TensorRTLLMModel
    except ModuleNotFoundError:
        raise ModuleNotFoundError("Failed to import 'tensorrt_llm'. Please install it manually following the instructions in the TensorRT-LLM GitHub repository.")

    model = TensorRTLLMModel.from_pretrained(model_name)
    return model, model.tokenizer


def unload_model(keep_model_name=False):
    if shared.model is None:
        return

    model_class_name = shared.model.__class__.__name__
    is_llamacpp = (model_class_name == 'LlamaServer')

    if model_class_name in ['Exllamav3Model', 'Exllamav3HF', 'TensorRTLLMModel']:
        shared.model.unload()
    elif model_class_name == 'LlamaServer':
        shared.model.stop()

    shared.model = shared.tokenizer = None
    shared.lora_names = []
    shared.model_dirty_from_training = False

    if not is_llamacpp:
        from modules.torch_utils import clear_torch_cache
        clear_torch_cache()

    if not keep_model_name:
        shared.model_name = 'None'


def reload_model():
    unload_model()
    shared.model, shared.tokenizer = load_model(shared.model_name)


def unload_model_if_idle():
    global last_generation_time

    logger.info(f"Setting a timeout of {shared.args.idle_timeout} minutes to unload the model in case of inactivity.")

    while True:
        shared.generation_lock.acquire()
        try:
            with _generation_count_lock:
                is_active = active_generation_count > 0

            if not is_active and time.time() - last_generation_time > shared.args.idle_timeout * 60:
                if shared.model is not None:
                    logger.info("Unloading the model for inactivity.")
                    unload_model(keep_model_name=True)
        finally:
            shared.generation_lock.release()

        time.sleep(60)
