"""
Build augmented datasets by concatenating base data with Steiner points.

For each Steiner configuration (km-5, km-10, ..., mp-50), this script:
1. Generates the Steiner points
2. Concatenates them after the base data
3. Writes the augmented dataset as .fbin

The baseline (no Steiner) is just a copy of the base data.

Convention: In the augmented dataset, indices [0, n_base) are real base points
and indices [n_base, n_total) are Steiner points. The recall computation must
filter out Steiner indices.
"""

import argparse
import numpy as np
import os
import sys
import json

sys.path.insert(0, os.path.dirname(__file__))
from fbin_utils import read_fbin, write_fbin
from steiner_points import STEINER_CONFIGS, generate_steiner


def build_augmented_dataset(base: np.ndarray, steiner: np.ndarray) -> np.ndarray:
    """Concatenate base data with Steiner points.

    Args:
        base: (n_base, d) original data
        steiner: (n_steiner, d) Steiner points

    Returns:
        (n_base + n_steiner, d) augmented dataset
    """
    return np.vstack([base, steiner]).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(
        description='Build augmented datasets with Steiner points')
    parser.add_argument('--base', type=str, required=True,
                        help='Path to base.fbin')
    parser.add_argument('--out_dir', type=str, required=True,
                        help='Output directory for augmented .fbin files')
    parser.add_argument('--configs', type=str, nargs='*', default=None,
                        help='Specific configs to build (default: all)')
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print(f"Loading base data from {args.base}...")
    base = read_fbin(args.base)
    n_base, d = base.shape
    print(f"  Base: {n_base} points, {d} dimensions")

    # Write baseline (just a symlink or copy of base)
    baseline_path = os.path.join(args.out_dir, 'baseline.fbin')
    write_fbin(baseline_path, base)

    # Track metadata for all configs
    metadata = {
        'n_base': int(n_base),
        'd': int(d),
        'configs': {
            'baseline': {
                'steiner_method': 'none',
                'num_steiner': 0,
                'n_total': int(n_base),
                'file': 'baseline.fbin'
            }
        }
    }

    configs_to_build = args.configs if args.configs else list(STEINER_CONFIGS.keys())
    # Filter out 'baseline' since it's already handled above
    configs_to_build = [c for c in configs_to_build if c != 'baseline']

    for config_name in configs_to_build:
        if config_name not in STEINER_CONFIGS:
            print(f"  WARNING: Unknown config '{config_name}', skipping")
            continue

        method, ratio = STEINER_CONFIGS[config_name]
        num_steiner = int(n_base * ratio)

        print(f"\n=== Config: {config_name} ({method}, {ratio*100:.0f}%, "
              f"{num_steiner} Steiner points) ===")

        steiner = generate_steiner(base, method, num_steiner)
        augmented = build_augmented_dataset(base, steiner)

        out_path = os.path.join(args.out_dir, f'{config_name}.fbin')
        write_fbin(out_path, augmented)

        metadata['configs'][config_name] = {
            'steiner_method': method,
            'num_steiner': int(num_steiner),
            'n_total': int(len(augmented)),
            'file': f'{config_name}.fbin'
        }

    # Save metadata
    meta_path = os.path.join(args.out_dir, 'metadata.json')
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"\nMetadata saved to {meta_path}")

    # Summary
    print("\n=== Summary ===")
    for name, info in metadata['configs'].items():
        print(f"  {name:12s}: {info['n_total']:6d} total points "
              f"({info['num_steiner']:5d} Steiner, method={info['steiner_method']})")


if __name__ == '__main__':
    main()
