import argparse

from track3 import config as cfg
from track3.inputs import build_inputs, save_inputs
from track3.logdata import build_activity_profile, credit_anchor_from_log, load_log


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", default=str(cfg.DATA_DIR / "raw" / "bpi_2017_cleaned.csv"))
    parser.add_argument("--out", default=str(cfg.DERIVED_DIR))
    args = parser.parse_args()
    log, months = load_log(args.log)
    profile, lifecycle, reconciliation = build_activity_profile(log, months)
    anchor = credit_anchor_from_log(log)
    out = cfg.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    profile.round(4).to_csv(out / "activity_profile.csv")
    lifecycle.to_csv(out / "activity_lifecycle_counts.csv")
    save_inputs(build_inputs(profile, lifecycle, anchor, months), out / "inputs.json")
    print(reconciliation)
    print(anchor)


if __name__ == "__main__":
    main()
