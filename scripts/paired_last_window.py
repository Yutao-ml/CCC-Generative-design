"""Repeat seed 6103 and branch from one shared state before the last window."""
from paired_training import ROOT, DATA, DRAWS, branch, draw, critic, encode, load_generator
from pathlib import Path
import json
import argparse
import hashlib
import torch
import numpy as np


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--critic', type=Path, required=True)
    options = cli.parse_args()
    out = options.out.resolve()
    if out.is_relative_to((ROOT / 'data').resolve()):
        cli.error('Use a new directory outside data/')
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True, warn_only=True)
    weights = (load_generator(ROOT, 'cpu')[0].state_dict(), critic(options.critic))
    settings = json.loads((DATA / 'parameters.json').read_text())
    result = branch(out / 'A3', 'A', 6103, weights, settings, 'cuda', False, fork_last=True)
    gains = result['applied']
    metadata = dict(seed=6103, shared_windows=list(range(271,286)), shared_weights=gains[:-2],
                    final_weight_A=gains[-2], final_weight_D=gains[-1],
                    device=torch.cuda.get_device_name(), torch_version=torch.__version__)
    metadata.update(latent_seed=8103, layer_noise_seed=9103, draws=DRAWS,
                    shared_generator_steps=60, final_steps_per_arm=4, fields_sha256={})
    for arm in 'AD':
        raw = draw(result[arm], 6103, 'cuda', DRAWS)
        np.save(out / (arm + '3_sections.npy'), raw)
        fields = encode(raw)
        np.save(out / (arm + '3.npy'), fields)
        metadata['fields_sha256'][arm+'3'] = hashlib.sha256(fields.tobytes()).hexdigest()
    (out / 'paired.json').write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    print(metadata, flush=True)
    record = ROOT / 'data/decay/paired.json'
    if record.is_file() and metadata['fields_sha256'] != json.loads(record.read_text())['fields_sha256']:
        raise ValueError('Grid digests differ. Recompute FE responses for the new fields.')


if __name__ == '__main__':
    main()
