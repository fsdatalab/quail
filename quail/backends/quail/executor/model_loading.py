import json
from pathlib import Path

from quail.backends.quail.executor.models.lfm3 import is_lfm3, load_lfm3
from quail.backends.quail.executor.moe_configs import write_configs
from quail.specs.files import resolve_model_path


def is_decision2(path) -> bool:
    config = Path(path) / "config.json"
    return (config.is_file()
            and json.loads(config.read_text()).get("model_type") == "decision2")


def is_qwen4(path) -> bool:
    config = Path(path) / "config.json"
    return (config.is_file()
            and json.loads(config.read_text()).get("model_type") == "qwen4_moe")


def engine_args(path, architecture: str = "") -> dict:
    if is_decision2(path):
        from quail.backends.quail.executor.models.decision2 import (
            BACKBONE_ARCHITECTURE,
        )

        return {"model": str(Path(path) / "backbone"),
                "tokenizer": str(path), "dtype": "bfloat16",
                "hf_overrides": {"architectures": [
                    architecture or BACKBONE_ARCHITECTURE]}}
    settings = {"model": str(path)}
    compat_tokenizer = Path(path) / "tokenizer-compat"
    if (not (Path(path) / "tokenizer.json").is_file()
            and (compat_tokenizer / "tokenizer.json").is_file()):
        settings["tokenizer"] = str(compat_tokenizer)
    config = Path(path) / "config.json"
    if not config.is_file():
        return settings
    fields = json.loads(config.read_text())
    text_dtype = fields.get("text_config", {}).get("dtype")
    if text_dtype and fields.get("dtype", text_dtype) != text_dtype:
        settings["dtype"] = text_dtype
    return settings


class _SingleRank:
    world_size = 1
    rank = 0
    rank_in_group = 0
    local_rank = 0
    ranks = [0]
    first_rank = 0
    last_rank = 0
    device_index = 0
    cpu_group = None
    device_group = None
    device_communicator = None
    unique_name = "single"
    torch_distributed_backend = None

    def __init__(self, torch):
        self.device = torch.device("cuda:0")
        self.device_group = self

    def size(self):
        return self.world_size

    @property
    def is_first_rank(self):
        return True

    @property
    def is_last_rank(self):
        return True

    def all_reduce(self, x):
        return x

    def all_gather(self, x, dim=-1):
        return x

    def reduce_scatter(self, x, dim=-1):
        return x

    def gather(self, x, dst=0, dim=-1):
        return x

    def broadcast(self, x, src=0):
        return x

    def broadcast_object(self, obj=None, src=0):
        return obj

    def destroy(self):
        return None

    def prepare_communication_buffer_for_model(self, model):
        return None

    def graph_capture(self, graph_capture_context=None):
        from contextlib import nullcontext
        return nullcontext(graph_capture_context)


def _install_single_rank_groups(torch):
    from vllm.distributed import parallel_state as ps
    if ps._TP is not None:
        return
    group = _SingleRank(torch)
    ps._WORLD = group
    ps._INNER_DP_WORLD = group
    ps._TP = group
    ps._PP = group
    ps._DP = group
    ps._EP = group
    ps._PCP = group
    ps._DCP = group
    ps._NODE_COUNT = 1


def retain_answer_head(torch, model, token_ids, head=None):
    allowed = tuple(sorted(set(token_ids)))
    if not allowed:
        raise ValueError("TRUE/FALSE token ids must not be empty")
    if hasattr(model, "quail_answer_token_ids"):
        answer_weights(model, allowed)
        return
    owner = model if hasattr(model, "lm_head") else model.language_model
    weight = owner.lm_head.weight if head is None else head
    indices = torch.tensor(allowed, device=weight.device, dtype=torch.long)
    weights = weight.detach().index_select(0, indices).to(dtype=torch.bfloat16)
    model.register_buffer("quail_answer_weights", weights, persistent=False)
    model.quail_answer_token_ids = allowed
    model.quail_full_head = weight.detach().to(dtype=torch.bfloat16)
    owner.lm_head = None


E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
               -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)
NVFP4_GROUP = 16


def dequantize_nvfp4(torch, packed, scale, global_scale, rows_per_step=8192):
    rows = packed.shape[0]
    columns = 2 * packed.shape[1]
    values = torch.tensor(E2M1_VALUES, dtype=torch.float32, device=packed.device)
    weights = torch.empty(rows, columns, dtype=torch.bfloat16, device=packed.device)
    global_scale = global_scale.to(device=packed.device, dtype=torch.float32)
    for start in range(0, rows, rows_per_step):
        block = packed[start:start + rows_per_step]
        codes = torch.stack((block & 0xF, block >> 4), dim=-1).reshape(len(block), -1)
        scales = scale[start:start + rows_per_step].float() * global_scale
        weights[start:start + len(block)] = (
            values[codes.long()].view(len(block), -1, NVFP4_GROUP)
            * scales.unsqueeze(-1)).view(len(block), columns)
    return weights


def nvfp4_output_head(torch, model_path, device="cuda"):
    from safetensors import safe_open

    model_path = Path(model_path)
    config = json.loads((model_path / "config.json").read_text())
    layers = (config.get("quantization_config") or {}).get("quantized_layers", {})
    if layers.get("lm_head", {}).get("quant_algo", "").upper() != "NVFP4":
        return None
    index = model_path / "model.safetensors.index.json"
    files = json.loads(index.read_text())["weight_map"] if index.is_file() else {}
    tensors = []
    for name in ("lm_head.weight", "lm_head.weight_scale", "lm_head.weight_scale_2"):
        file = model_path / files.get(name, "model.safetensors")
        with safe_open(file, framework="pt", device=device) as checkpoint:
            tensors.append(checkpoint.get_tensor(name))
    return dequantize_nvfp4(torch, *tensors)


def full_output_head(model):
    head = getattr(model, "quail_full_head", None)
    if head is None:
        raise ValueError("this model's full output head was not kept")
    return head


def answer_weights(model, token_ids):
    if tuple(token_ids) != model.quail_answer_token_ids:
        raise ValueError("Query answer token ids differ from the loaded "
                         "model's retained rows")
    return model.quail_answer_weights


def keep_layers(torch, model, num_layers: int):
    text = getattr(model, "language_model", model)
    layers = text.model.layers
    if len(layers) < num_layers:
        raise ValueError(
            f"the checkpoint has {len(layers)} layers; cannot keep "
            f"{num_layers}")
    if len(layers) == num_layers:
        return
    text.model.layers = layers[:num_layers]
    torch.cuda.empty_cache()


def load_model(model_name: str, revision: str | None = None, *,
               answer_token_ids, max_batched_tokens=None,
               moe_backend=None, text_only=False, images=False,
               num_layers=None, quantize_fp8=False):
    import os
    import tempfile

    import torch
    import vllm

    if "VLLM_TUNED_CONFIG_FOLDER" not in os.environ:
        base = Path(vllm.__file__).parent / "model_executor/layers/fused_moe/configs"
        folder = write_configs(
            Path(tempfile.gettempdir()) / "quail-moe-configs", base)
        os.environ["VLLM_TUNED_CONFIG_FOLDER"] = str(folder)
    model_path = resolve_model_path(model_name, revision)
    if is_lfm3(model_path):
        model = load_lfm3(model_path, quantize_fp8=quantize_fp8)
    else:
        model = _load_vllm_model(model_path, max_batched_tokens, moe_backend,
                                 text_only, images)
    if num_layers is not None:
        keep_layers(torch, model, num_layers)
    retain_answer_head(torch, model, answer_token_ids,
                       head=nvfp4_output_head(torch, model_path))
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    return model


def _load_vllm_model(model_path, max_batched_tokens, moe_backend, text_only,
                     images=False):
    import torch
    from vllm.config import set_current_vllm_config
    from vllm.engine.arg_utils import EngineArgs
    from vllm.model_executor.model_loader import get_model

    if is_decision2(model_path):
        from quail.backends.quail.executor.models.decision2 import (
            register_backbone,
        )

        register_backbone()
    if is_qwen4(model_path):
        from quail.backends.quail.executor.models.vendor_qwen4 import (
            register_qwen4,
        )

        register_qwen4()
    args = {"dtype": "auto", "enforce_eager": True} | engine_args(model_path)
    if max_batched_tokens is not None:
        args["max_num_batched_tokens"] = int(max_batched_tokens)
    if moe_backend is not None:
        args["moe_backend"] = moe_backend
    if text_only:
        args["limit_mm_per_prompt"] = {"image": int(images), "video": 0}
    config = EngineArgs(**args).create_engine_config()
    _install_single_rank_groups(torch)
    with set_current_vllm_config(config):
        model = get_model(vllm_config=config)
    model.quail_vllm_config = config
    return model
