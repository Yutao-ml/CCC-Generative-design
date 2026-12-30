"""Paired endpoint experiment starting at epoch 270. Use a fresh output directory."""
from pathlib import Path
import argparse
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import io
import json
import hashlib
import numpy as np
import torch
from train_agent import ROOT, make_args, agent_training
from dmegan_examples.inference import load_generator
from dmegan_examples.registered import encode

DATA = ROOT / 'data/paired'
ARMS = {'B': None, 'Z': 0., 'F': 0.08, 'A': None, 'D': None}
SEEDS = (6101, 6102, 6103)
DRAWS = 16


def critic(path):
    meta = json.loads((path / 'index.json').read_text('utf8'))
    buffer = bytearray()
    for row in meta['parts']:
        part = (path / row['file']).read_bytes()
        if len(part) != row['bytes'] or hashlib.sha256(part).hexdigest() != row['sha256']:
            raise ValueError('Invalid critic part')
        buffer.extend(part)
    if (hashlib.sha256(buffer).hexdigest() != meta['sha256']
            or meta['sha256'] != '4cd585522c926d5300c3f00d291ad1090c0f68b2ba58fdb28ea09dbcbbc3625f'):
        raise ValueError('Invalid critic checkpoint')
    return torch.load(io.BytesIO(buffer), map_location='cpu', weights_only=True)


def branch(out, key, seed, weights, settings, device, smoke, fork_last=False):
    args = make_args(ROOT / 'configs/agent_training.json', out, device, False)
    args.seed, args.ensemble_seed = seed, 1729 + 917
    args.physics_feedback_min_epoch = 271
    args.initialize_feedback_gain = True
    args.aligned_area = True
    args.constant_weight = ARMS[key]
    args.decay_only = key == 'D'
    args.fork_last_gain = fork_last
    args.continuation = weights
    args.epochs = 272 if smoke else 286
    args.control_batches = 1 if smoke else 4
    if not smoke:
        args.physics_feedback_database = DATA / 'development.csv'
        args.physics_rff_gamma = settings['gamma']
        args.physics_ridge = settings['ridge']
    result = agent_training.train(args)
    return result if fork_last else result['final_generator']


@torch.no_grad()
def draw(model, seed, device, n):
    # Per-layer noise uses the global generator even in evaluation mode.
    agent_training.seed_everything(seed + 3000)
    rng = torch.Generator(device=device).manual_seed(seed + 2000)
    model.to(device).eval()
    fields = []
    for _ in range(n):
        z = torch.randn((4, 128), generator=rng, device=device)
        images = ((model(z) + 1.) / 2.).clamp(0, 1)[:, 0].cpu().numpy()
        fields.append(np.rint(255 * images).astype(np.uint8))
    return np.stack(fields)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--critic', type=Path, help='Local directory containing an indexed critic state for continuation')
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--smoke', action='store_true')
    p.add_argument('--arms', default='BZFA',
                   help='B initial, Z zero, F fixed, A adaptive. Add D for decay only.')
    args = p.parse_args()
    if not args.arms or set(args.arms) - set(ARMS) or len(set(args.arms)) != len(args.arms):
        p.error('Select a nonempty string of distinct letters from BZFAD')
    if args.out.resolve().is_relative_to((ROOT / 'data').resolve()) or (
            args.out.exists() and (not args.out.is_dir() or any(args.out.iterdir()))):
        p.error('Use a new or empty output directory outside data/')
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.arms != 'B' and not args.critic:
        p.error('A local critic is required for continuation. Use --arms B for inference alone.')
    source, _ = load_generator(ROOT, 'cpu')
    weights = (source.state_dict(), critic(args.critic)) if args.arms != 'B' else None
    settings = {} if args.smoke or args.arms == 'B' else json.loads((DATA / 'parameters.json').read_text())
    for rep, seed in enumerate(SEEDS[:1] if args.smoke else SEEDS, 1):
        for key in args.arms:
            label = key + str(rep)
            print('Running', label, flush=True)
            model = (load_generator(ROOT, 'cpu')[0] if key == 'B' else
                     branch(args.out / label, key, seed, weights, settings, args.device, args.smoke))
            raw = draw(model, seed, args.device, 1 if args.smoke else DRAWS)
            np.save(args.out / (label + '_sections.npy'), raw)
            np.save(args.out / (label + '.npy'), encode(raw))
            del model


if __name__ == '__main__':
    main()
