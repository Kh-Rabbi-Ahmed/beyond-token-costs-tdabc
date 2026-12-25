import argparse
import json

from track3 import config as cfg
from track3 import sensitivity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(cfg.DATA_DIR / "raw" / "bpi_2017_cleaned.csv"))
    parser.add_argument("--inputs", default=str(cfg.DERIVED_DIR / "inputs.json"))
    parser.add_argument("--out", default=str(cfg.RESULTS_DIR))
    parser.add_argument("--caps", type=float, nargs="+", default=[15.0, 30.0, 60.0])
    parser.add_argument("--draws", type=int, default=cfg.DEFAULT_DRAWS)
    parser.add_argument("--skip-caps", action="store_true")
    args = parser.parse_args()
    out = cfg.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    payload = json.loads(cfg.Path(args.inputs).read_text())
    sensitivity.scaling_sensitivity(payload, n=args.draws).round(4).to_csv(out / "minute_scaling_sensitivity.csv", index=False)
    if not args.skip_caps:
        sensitivity.cap_sensitivity(args.log, tuple(args.caps), n=args.draws).round(4).to_csv(out / "minute_cap_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
