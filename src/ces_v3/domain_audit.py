"""Inspect CES dictionaries and participant-level OS values; never picks a domain."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "CES_DATASET"
OUT = ROOT / "results" / "ces_v3" / "domain_options.json"
DOMAIN_PATTERN = re.compile(r"(?:^|[_\s-])(cohort|term|wave|year)(?:$|[_\s-])", re.I)


def audit_domain_options(data_dir: Path = DATA) -> dict:
    dictionary_files = sorted(data_dir.rglob("*Dictionary*.csv"))
    matches = []
    for path in dictionary_files:
        frame = pd.read_csv(path)
        if "Variable" not in frame:
            continue
        for variable in frame["Variable"].dropna().astype(str):
            if DOMAIN_PATTERN.search(variable.strip()):
                matches.append({"dictionary": str(path.relative_to(data_dir)), "field": variable})

    daily = pd.read_csv(data_dir / "Sensing" / "sensing.csv", usecols=["uid", "day", "is_ios"])
    daily["day"] = pd.to_numeric(daily["day"], errors="coerce")
    daily = daily.sort_values(["uid", "day"], kind="stable")
    by_uid = daily.groupby("uid")["is_ios"].agg(lambda x: tuple(sorted(set(pd.to_numeric(x, errors="coerce").dropna().astype(int)))))
    first_os = daily.drop_duplicates("uid", keep="first").set_index("uid")["is_ios"]
    labels = pd.read_csv(data_dir / "EMA" / "general_ema.csv", usecols=["uid", "phq4_score"])
    labeled_ids = set(labels.loc[labels["phq4_score"].notna(), "uid"].unique())

    def platform_counts(ids: set[str]) -> dict:
        subset = by_uid.loc[by_uid.index.intersection(ids)]
        return {
            "participants": int(len(subset)),
            "ios_only": int(subset.map(lambda values: values == (1,)).sum()),
            "android_only": int(subset.map(lambda values: values == (0,)).sum()),
            "mixed_ios_and_android": int(subset.map(lambda values: values == (0, 1)).sum()),
            "ever_is_ios_0_android": int(subset.map(lambda values: 0 in values).sum()),
            "ever_is_ios_1_ios": int(subset.map(lambda values: 1 in values).sum()),
        }

    def first_os_counts(ids: set[str]) -> dict:
        subset = first_os.loc[first_os.index.intersection(ids)]
        return {"participants": int(len(subset)), "iOS_first_observed": int(subset.eq(1).sum()),
                "Android_first_observed": int(subset.eq(0).sum())}

    result = {
        "domain_selection": "pending project-owner approval; no domain chosen",
        "dictionary_search": {
            "files_scanned": [str(p.relative_to(data_dir)) for p in dictionary_files],
            "explicit_cohort_term_wave_or_year_fields": matches,
            "result": "no explicit field found" if not matches else "candidate fields found",
            "readme_context": "Dataset README describes a four-year longitudinal study; this is study context, not a participant-level cohort/year variable in the data dictionary.",
        },
        "fallback_os_domain_option": {
            "field": "is_ios",
            "definition": "CES Daily Data Dictionary defines is_ios as a Boolean: 1=iOS, 0=Android.",
            "all_sensing_participants": platform_counts(set(by_uid.index)),
            "participants_with_phq4_labels": platform_counts(labeled_ids),
            "first_observed_os": {"all_sensing_participants": first_os_counts(set(first_os.index)),
                                  "participants_with_phq4_labels": first_os_counts(labeled_ids),
                                  "explanation": "The 188 iOS + 32 Android first-observed counts use all 220 sensing participants. Two have no PHQ-4 label, so the labeled cohort is 187 + 31 = 218. Mixed ever-platform counts overlap and must not be summed as unique participants."},
            "caveat": "The observed value changes within 14 participants, so a single participant-level OS domain requires a rule (exclude mixed, use a documented reference device, or another choice). No rule is selected here.",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    phase0_path = OUT.parent / "phase0_audit.json"
    if phase0_path.exists():
        phase0 = json.loads(phase0_path.read_text(encoding="utf-8"))
        phase0["participant_os_counts"] = result["fallback_os_domain_option"]
        phase0["domain_dictionary_audit"] = result["dictionary_search"]
        phase0_path.write_text(json.dumps(phase0, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    print(json.dumps(audit_domain_options(), indent=2))
