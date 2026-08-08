import argparse
from pathlib import Path

import pandas as pd


MASK_TEXT = {
    "subtype_template": "The subtype information is masked.",
    "age_template": "The age information is masked.",
    "sex_template": "The sex information is masked.",
    "tumorstage_template": "The tumor stage information is masked.",
    "stageedition_template": "The stage edition information is masked.",
    "race_template": "The race metadata is masked.",
}

ABLATIONS = {
    "no_subtype": ["subtype_template"],
    "no_age": ["age_template"],
    "no_sex": ["sex_template"],
    "no_stage": ["tumorstage_template"],
    "no_stageedition": ["stageedition_template"],
    "no_race": ["race_template"],
}


def main():
    parser = argparse.ArgumentParser(description="Generate leave-one-clinical-token-out prompt CSVs.")
    parser.add_argument("--prompt_csv", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--ablations", nargs="+", default=list(ABLATIONS), choices=sorted(ABLATIONS))
    args = parser.parse_args()

    prompt_df = pd.read_csv(args.prompt_csv)
    required_columns = {"patient_id"}.union(MASK_TEXT)
    missing = required_columns.difference(prompt_df.columns)
    if missing:
        raise ValueError("Missing required columns: {}".format(sorted(missing)))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.prompt_csv).stem
    for ablation in args.ablations:
        ablated = prompt_df.copy()
        for column in ABLATIONS[ablation]:
            ablated[column] = MASK_TEXT[column]
        out_path = out_dir / "{}_{}.csv".format(stem, ablation)
        ablated.to_csv(out_path, index=False)
        print("Wrote {}: {}".format(ablation, out_path))


if __name__ == "__main__":
    main()
