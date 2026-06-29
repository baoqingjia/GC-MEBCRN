#!/usr/bin/env python3
# Command-line entry point for physics-guided GC-MEBCRN training.
# Keeps the project root importable before forwarding to train.physics_guided.

import os
import sys


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from train.physics_guided import run, parse_args


def main():
    args = parse_args()
    run(args)


if __name__ == "__main__":
    main()
