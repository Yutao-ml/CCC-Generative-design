"""Inference with the paper-selected epoch-270 generator."""
from pathlib import Path
import hashlib
import io
import json
import numpy as np
import torch
from PIL import Image
from .generator import Generator
from .checkpoint import read_checkpoint_parts


def load_generator(root, device="cpu"):
    root = Path(root)
    config = json.loads((root / "configs/inference.json").read_text("utf-8"))
    metadata = json.loads((root / "data/metadata.json").read_text("utf-8"))
    if metadata["checkpoint"]["selected_epoch"] != config["selected_epoch"]:
        raise ValueError("Inference epoch and checkpoint metadata disagree")
    payload = read_checkpoint_parts(root / "data/checkpoint", metadata["checkpoint"]["sha256"])
    generator = Generator(**config["generator"])
    state = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    generator.load_state_dict(state, strict=True)
    generator.to(device).eval()
    return generator, config


def sample(root, out, count=20, device="cpu", seed=1729):
    if not 1 <= count <= 100:
        raise ValueError("This example supports 1 to 100 fields per run")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Use an empty output directory")
    generator, config = load_generator(root, device)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    state = {"cpu": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
    fields, latents, noise_states = [], [], []
    with torch.no_grad():
        for _ in range(count):
            z = torch.randn(1, config["generator"]["latent_dim"], device=device) * config["latent_scale"]
            latents.append(z.cpu().numpy().copy())
            # Noise injection remains stochastic in eval mode. Capture the
            # device state after drawing z and immediately before the forward pass.
            rng = torch.cuda.get_rng_state(z.device) if z.is_cuda else torch.get_rng_state()
            noise_states.append(rng.cpu().numpy().copy())
            fields.append(((generator(z) + 1) * 0.5).clamp(0, 1).cpu().numpy())
    arrays = np.concatenate(fields).astype(np.float32)
    if not np.isfinite(arrays).all() or arrays.shape != (count, 1, 512, 512):
        raise ValueError("Invalid generated field")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "fields_float32.npz", fields=arrays)
    latent_array = np.concatenate(latents).astype("<f4")
    np.save(out / "latent_vectors.npy", latent_array, allow_pickle=False)
    np.save(out / "noise_rng_states.npy", np.stack(noise_states), allow_pickle=False)
    torch.save(state, out / "rng_state.pt")
    links = []
    for index, field in enumerate(arrays[:, 0], 1):
        Image.fromarray(np.rint(field * 255).astype(np.uint8)).save(out / f"new_{index:02d}.png")
        png = out / f"new_{index:02d}.png"
        links.append(dict(row=index-1, file=png.name,
                          noise_state_sha256=hashlib.sha256(noise_states[index-1].tobytes()).hexdigest(),
                          latent_sha256=hashlib.sha256(latent_array[index-1].tobytes()).hexdigest(),
                          array_sha256=hashlib.sha256(field.astype("<f4").tobytes()).hexdigest(),
                          png_sha256=hashlib.sha256(png.read_bytes()).hexdigest()))
    root = Path(root)
    metadata = json.loads((root / "data/metadata.json").read_text("utf-8"))
    provenance = dict(device_type=z.device.type, torch_version=str(torch.__version__),
                      checkpoint_sha256=metadata["checkpoint"]["sha256"],
                      selected_epoch=config["selected_epoch"],
                      inference_config_sha256=hashlib.sha256((root / "configs/inference.json").read_bytes()).hexdigest(),
                      rows=links)
    (out / "sample_index.json").write_text(json.dumps(provenance, indent=2) + "\n",
                                            encoding="utf-8", newline="\n")
    record = dict(count=count, device=str(device), seed=seed, selected_epoch=config["selected_epoch"],
                  sample_index="sample_index.json", checkpoint_sha256=provenance["checkpoint_sha256"],
                  tensor_order="N,C,H,W", intensity_range=[0, 1],
                  torch_version=str(torch.__version__), scope="New inference examples; separate from retained study data")
    (out / "sampling.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8", newline="\n")
    return record


def replay_sample(root, out, row=0, device="cpu"):
    """Replay one zero-indexed sample on the same backend without consuming caller RNG state."""
    root, out = Path(root), Path(out)
    device = torch.device(device)
    index = json.loads((out / "sample_index.json").read_text("utf-8"))
    metadata = json.loads((root / "data/metadata.json").read_text("utf-8"))["checkpoint"]
    if index["device_type"] != device.type or device.type not in ("cpu", "cuda"):
        raise ValueError("Replay requires the original CPU or CUDA backend")
    if (metadata["sha256"] != index["checkpoint_sha256"]
            or metadata["selected_epoch"] != index["selected_epoch"]
            or hashlib.sha256((root / "configs/inference.json").read_bytes()).hexdigest()
            != index["inference_config_sha256"]):
        raise ValueError("Checkpoint or inference configuration mismatch")
    if not 0 <= row < len(index["rows"]) or index["rows"][row]["row"] != row:
        raise ValueError("Invalid sample row")
    latent = np.load(out / "latent_vectors.npy", allow_pickle=False)[row:row+1]
    noise = np.load(out / "noise_rng_states.npy", allow_pickle=False)[row]
    entry = index["rows"][row]
    if (hashlib.sha256(latent.tobytes()).hexdigest() != entry["latent_sha256"]
            or hashlib.sha256(noise.tobytes()).hexdigest() != entry["noise_state_sha256"]):
        raise ValueError("Saved latent or noise state checksum mismatch")
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices), torch.no_grad():
        generator, _ = load_generator(root, device)
        if device.type == "cuda":
            torch.cuda.set_rng_state(torch.from_numpy(noise), device)
        else:
            torch.set_rng_state(torch.from_numpy(noise))
        z = torch.from_numpy(latent).to(device)
        return ((generator(z) + 1) * 0.5).clamp(0, 1).cpu().numpy()
