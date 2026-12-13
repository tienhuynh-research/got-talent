"""Dataset availability checker and preparation guide for TFCdetector benchmarks."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.dataset_adapter import DATASET_METADATA

REQUIRED_FILES: dict[str, list[str]] = {
    "MIX": ["train_test_mix.csv", "labels_mix.csv"],
    "MSL": ["MSL/MSL_train.npy", "MSL/MSL_test.npy", "MSL/MSL_test_label.npy"],
    "PSM": ["PSM/train.csv", "PSM/test.csv", "PSM/test_label.csv"],
    "SMD": ["SMD/SMD_train.npy", "SMD/SMD_test.npy", "SMD/SMD_test_label.npy"],
    "SMAP": ["SMAP/SMAP_train.npy", "SMAP/SMAP_test.npy", "SMAP/SMAP_test_label.npy"],
    "SWaT": ["SWaT/SWaT_train.npy", "SWaT/SWaT_test.npy", "SWaT/SWaT_test_label.npy"],
    "NIPS_TS_Swan": [
        "NIPS_TS_Swan/NIPS_TS_Swan_train.npy",
        "NIPS_TS_Swan/NIPS_TS_Swan_test.npy",
        "NIPS_TS_Swan/NIPS_TS_Swan_test_label.npy",
    ],
    "NIPS_TS_Water": [
        "NIPS_TS_Water/NIPS_TS_Water_train.npy",
        "NIPS_TS_Water/NIPS_TS_Water_test.npy",
        "NIPS_TS_Water/NIPS_TS_Water_test_label.npy",
    ],
    "NIPS_TS_Creditcard": [
        "NIPS_TS_Creditcard/NIPS_TS_Creditcard_train.npy",
        "NIPS_TS_Creditcard/NIPS_TS_Creditcard_test.npy",
        "NIPS_TS_Creditcard/NIPS_TS_Creditcard_test_label.npy",
    ],
}


def check_datasets(data_root: Path) -> list[tuple[str, str, list[str]]]:
    """Return list of `(dataset_name, status, missing_files)`."""
    report: list[tuple[str, str, list[str]]] = [
        ("SYNTHETIC", "READY (offline generator)", []),
    ]
    for name in sorted(k for k in DATASET_METADATA if k != "SYNTHETIC"):
        req = REQUIRED_FILES.get(name, [])
        missing = [rel for rel in req if not (data_root / rel).exists()]
        if not missing:
            status = "READY"
        elif len(missing) < len(req):
            status = "PARTIAL (missing train/test arrays)"
        else:
            status = "MISSING"
        report.append((name, status, missing))
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate TSAD dataset availability.")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Check available datasets under data_root and print preparation instructions.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path("external/TFCdetector/data"),
        help="Root directory containing vendored/downloaded TSAD datasets.",
    )
    args = parser.parse_args()

    if not args.check:
        parser.print_help()
        return 0

    print(f"Checking TSAD datasets under: {args.data_root.resolve()}")
    print("-" * 72)
    for name, status, missing in check_datasets(args.data_root):
        enc_in = DATASET_METADATA[name]["enc_in"]
        ratio = DATASET_METADATA[name]["anormly_ratio"]
        print(f"{name:<20} | ch={enc_in:<3} | ratio={ratio:<4} | {status}")
        if missing:
            print(f"    missing: {', '.join(missing)}")

    print("-" * 72)
    print(
        "Instructions for full benchmark datasets (MSL, PSM, SMD, SMAP, SWaT, NIPS_TS_*):\n"
        "  1. Obtain the standard benchmark files from the Anomaly-Transformer / TFCdetector\n"
        "     dataset releases (or your local dataset mirror).\n"
        "  2. Place the `.npy` / `.csv` splits into `external/TFCdetector/data/<DATASET>/`\n"
        "     matching the missing paths listed above.\n"
        "  3. SYNTHETIC and MIX are ready out-of-the-box for offline testing and fast demos."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
