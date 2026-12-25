import argparse

from track3 import config as cfg
from track3.inputs import load_inputs
from track3.simulation import run_all


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", default=str(cfg.DERIVED_DIR / "inputs.json"))
    parser.add_argument("--out", default=str(cfg.RESULTS_DIR))
    parser.add_argument("--draws", type=int, default=cfg.DEFAULT_DRAWS)
    parser.add_argument("--seed", type=int, default=cfg.DEFAULT_SEED)
    args = parser.parse_args()
    run_all(load_inputs(args.inputs), args.out, args.draws, args.seed)


if __name__ == "__main__":
    main()
