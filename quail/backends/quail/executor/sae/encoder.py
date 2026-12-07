import numpy as np

from quail.backends.quail.executor.readout import _HostReadout

ENCODE_BLOCK_BYTES = 256 * 2**20


class SaeEncoder:
    def __init__(self, torch, F, weight, bias, keep: int):
        self.torch = torch
        self.F = F
        self.weight = weight
        self.bias = bias
        self.keep = keep
        self.num_features = weight.shape[0]

    @classmethod
    def load(cls, torch, F, spec):
        sae = spec.sae
        if sae is None:
            raise ValueError(f"{spec.name!r} names no SAE checkpoint")
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(sae.hf_name, sae.file,
                               revision=sae.revision or None)
        tensors = torch.load(path, map_location="cpu", weights_only=True)
        weight = tensors["W_enc"]
        bias = tensors["b_enc"]
        if tuple(weight.shape) != (sae.num_features, spec.hidden):
            raise ValueError(
                f"{sae.file} W_enc is {tuple(weight.shape)}, expected "
                f"({sae.num_features}, {spec.hidden})")
        return cls(torch, F, weight.to(device="cuda", dtype=torch.bfloat16),
                   bias.to(device="cuda", dtype=torch.float32), sae.keep)

    def top_features(self, rows):
        torch = self.torch
        indices, strengths = [], []
        block = max(1, ENCODE_BLOCK_BYTES // (4 * self.num_features))
        for start in range(0, rows.shape[0], block):
            pre = self.F.linear(rows[start:start + block].to(torch.bfloat16),
                                self.weight) + self.bias
            values, index = torch.topk(pre, self.keep, dim=1)
            indices.append(index.to(torch.int32))
            strengths.append(values.clamp_(min=0.0))
        return torch.cat(indices), torch.cat(strengths)

    def packed_top_features(self, rows):
        indices, strengths = self.top_features(rows)
        return self.torch.cat([indices.float(), strengths], dim=1)


class SaeFeaturesReadout(_HostReadout):
    trailing_rows = 1

    def __init__(self, torch, encoder: SaeEncoder):
        super().__init__(torch)
        self.encoder = encoder
        self.dtype = np.dtype((np.float32, 2 * encoder.keep))

    def submit(self, stream):
        return self._copy(self.encoder.packed_top_features(stream))


def feature_lists_of_rows(packed, keep: int) -> tuple:
    packed = np.asarray(packed, dtype=np.float32).reshape(-1, 2 * keep)
    indices = packed[:, :keep]
    strengths = packed[:, keep:]
    row_ids, columns = np.nonzero(strengths > 0.0)
    lengths = np.bincount(row_ids, minlength=packed.shape[0])
    return (lengths, indices[row_ids, columns].astype(np.int32),
            strengths[row_ids, columns])


def sae_encoder(state) -> SaeEncoder:
    loaded = state.loaded_model
    if getattr(loaded, "sae", None) is None:
        import torch.nn.functional as F

        loaded.sae = SaeEncoder.load(state.torch, F, loaded.model_spec)
    return loaded.sae
