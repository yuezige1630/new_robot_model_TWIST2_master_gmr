#!/usr/bin/env python3
"""Minimal live-data test for deploy_gensong/io/unreal_streamer.py.

This script avoids importing the deploy_gensong.io package to prevent
unrelated optional dependencies from affecting the check.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path


def _load_unreal_streamer_module():
    root = Path(__file__).resolve().parent
    module_path = root / "deploy_gensong" / "io" / "unreal_streamer.py"
    if not module_path.exists():
        raise FileNotFoundError(f"unreal_streamer.py not found: {module_path}")

    spec = importlib.util.spec_from_file_location("unreal_streamer_mod", str(module_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for: {module_path}")

    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_test(duration_s: float, sleep_s: float, min_valid: int, verbose: bool) -> int:
    mod = _load_unreal_streamer_module()

    start = time.time()
    valid_frames = 0
    empty_frames = 0
    first_valid_after_s = None
    last_pelvis = None
    streamer = None

    try:
        streamer = mod.unrealRobotStreamer()
        print("init_ok=1")
    except Exception as exc:
        print("init_ok=0")
        print(f"init_err={exc!r}")
        return 2

    try:
        while (time.time() - start) < duration_s:
            body_data, _, _, _, _ = streamer.get_current_frame()
            if body_data is None:
                empty_frames += 1
            else:
                valid_frames += 1
                if first_valid_after_s is None:
                    first_valid_after_s = time.time() - start
                last_pelvis = body_data.get("Pelvis")

                if verbose and (valid_frames % 50 == 0):
                    print(f"valid_progress={valid_frames}")

            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        try:
            if streamer is not None:
                streamer.close()
        except Exception:
            pass

    elapsed_s = time.time() - start
    print(f"elapsed_s={elapsed_s:.3f}")
    print(f"valid_frames={valid_frames}")
    print(f"empty_frames={empty_frames}")
    print(f"first_valid_after_s={first_valid_after_s if first_valid_after_s is not None else 'None'}")
    print(f"last_pelvis={last_pelvis}")

    if valid_frames >= min_valid:
        print("result=PASS")
        return 0

    print("result=FAIL")
    return 1


def parse_args():
    parser = argparse.ArgumentParser(description="Check whether unreal_streamer is receiving live data.")
    parser.add_argument("--duration", type=float, default=5.0, help="Test duration in seconds.")
    parser.add_argument("--sleep", type=float, default=0.01, help="Sleep between polls in seconds.")
    parser.add_argument("--min_valid", type=int, default=1, help="Minimum valid frames required to pass.")
    parser.add_argument("--verbose", action="store_true", help="Print periodic progress.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    return run_test(
        duration_s=max(0.1, float(args.duration)),
        sleep_s=max(0.0, float(args.sleep)),
        min_valid=max(0, int(args.min_valid)),
        verbose=bool(args.verbose),
    )


if __name__ == "__main__":
    sys.exit(main())
