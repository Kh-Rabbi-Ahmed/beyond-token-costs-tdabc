import argparse

from track3 import config as cfg
from track3 import figures_log, figures_results
from track3.inputs import load_inputs
from track3.logdata import load_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(cfg.DATA_DIR / "raw" / "bpi_2017_cleaned.csv"))
    parser.add_argument("--results", default=str(cfg.RESULTS_DIR))
    parser.add_argument("--derived", default=str(cfg.DERIVED_DIR))
    parser.add_argument("--out", default=str(cfg.FIGURES_DIR))
    parser.add_argument("--skip-log", action="store_true")
    args = parser.parse_args()
    results, derived, out = cfg.Path(args.results), cfg.Path(args.derived), cfg.Path(args.out)
    figures_results.build_all(results, derived, out)
    if not args.skip_log:
        log, months = load_log(args.log)
        figures_log.build_all(log, months, load_inputs(derived / "inputs.json"), out, results)


if __name__ == "__main__":
    main()
