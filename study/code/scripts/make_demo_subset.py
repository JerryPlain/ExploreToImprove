"""A small set of demonstrations: every n-th one in index order, as a mask in the dataset file.

    python scripts/make_demo_subset.py --dataset datasets/square/ph/low_dim_v141.hdf5 --key core_20 --interval 10

SOE starts from 20 demonstrations. Its paper says that they are sampled at random; its public code
takes every 10th one and names the mask ``core_20``. This does the same, so that the base policies start
from the same demonstrations as SOE's. Run it before scripts/make_dataset.py, which carries the masks
over to the files it writes. An existing mask of the same name must contain the same demonstrations.
"""

import argparse

import h5py
import numpy as np
from robomimic.utils.file_utils import create_hdf5_filter_key


def every_nth(dataset_path, interval):
    with h5py.File(dataset_path, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k[5:]))
    return demos[::interval]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--key", required=True, help="mask name, e.g. core_20")
    ap.add_argument("--interval", type=int, required=True, help="keep every n-th demonstration")
    args = ap.parse_args()

    demos = every_nth(args.dataset, args.interval)
    with h5py.File(args.dataset, "r") as f:
        if args.key in f["mask"]:
            old = [d.decode() for d in f["mask"][args.key][()]]
            if old != demos:
                raise SystemExit(f"mask {args.key} exists with other demonstrations: {old}")
            print(f"{args.key} already there: {len(old)} demonstrations")
            return
    lengths = create_hdf5_filter_key(hdf5_path=args.dataset, demo_keys=demos, key_name=args.key)
    print(f"{args.key}: {len(demos)} demonstrations {demos[0]} ... {demos[-1]}, {int(np.sum(lengths))} steps")


if __name__ == "__main__":
    main()
