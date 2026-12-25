import argparse

from track3 import config as cfg
from track3 import validation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default=str(cfg.RESULTS_DIR))
    parser.add_argument("--out", default=str(cfg.FIGURES_DIR))
    parser.add_argument("--draws", type=int, default=validation.DRAWS)
    args = parser.parse_args()
    table = validation.validate(args.draws)
    results = cfg.Path(args.results)
    results.mkdir(parents=True, exist_ok=True)
    table.round(6).to_csv(results / "gate_validation.csv", index=False)
    validation.plot(table, cfg.Path(args.out))
    gaps = {k: float((table[f"{k}_closed"] - table[f"{k}_simulated"]).abs().max()) for k in ("attempts", "escalation", "false_accept")}
    print(gaps)


if __name__ == "__main__":
    main()
