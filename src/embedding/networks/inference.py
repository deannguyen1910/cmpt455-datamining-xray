from pathlib import Path

import numpy as np
import torch
from PIL import Image

from embedding.networks.network import XRayViTEncoder


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_encoder(checkpoint: str | Path | None = None, device: torch.device | None = None, **model_kwargs) -> XRayViTEncoder:
    device = device or get_device()
    if checkpoint is None:
        model = XRayViTEncoder(**model_kwargs)
    else:
        state = torch.load(checkpoint, map_location="cpu")
        kwargs = {**state.get("model_kwargs", {}), **model_kwargs, "pretrained": False}
        model = XRayViTEncoder(**kwargs)
        model.load_state_dict(state.get("model", state))
    return model.to(device).eval()


def load_xray(path: str | Path, img_size: int) -> torch.Tensor:
    img = Image.open(path).convert("L").resize((img_size, img_size), Image.BILINEAR)
    return torch.from_numpy(np.asarray(img, dtype=np.float32) / 255.0).unsqueeze(0)


@torch.no_grad()
def encode_images(
    model: XRayViTEncoder,
    paths: list[str | Path],
    batch_size: int = 32,
    normalize: bool = True,
) -> np.ndarray:
    """Return an (N, embed_dim) array of embeddings, one row per image in `paths`."""
    device = next(model.parameters()).device
    out = []
    for i in range(0, len(paths), batch_size):
        batch = torch.stack([load_xray(p, model.img_size) for p in paths[i : i + batch_size]]).to(device)
        # INFERENCE: images -> backbone output, 384 numbers each (the projection head is not used)
        out.append(model.encode(batch, normalize=normalize).cpu())
    return torch.cat(out).numpy() if out else np.empty((0, model.embed_dim), dtype=np.float32)
