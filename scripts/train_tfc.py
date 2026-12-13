"""CLI entrypoint for two-phase training of AcceleratedTFCdetector."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.trainer import TrainerConfig, TwoPhaseTFCTrainer


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Two-phase training + TACO compression + Early-Exit calibration for AcceleratedTFCdetector"
    )
    parser.add_argument("--dataset", type=str, default="SYNTHETIC")
    parser.add_argument("--data-root", type=str, default="external/TFCdetector/data")
    parser.add_argument("--win-size", type=int, default=96)
    parser.add_argument("--step", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--phase1-epochs", type=int, default=1)
    parser.add_argument("--phase2-epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--n-heads", type=int, default=8)
    parser.add_argument("--e-layers", type=int, default=3)
    parser.add_argument("--d-ff", type=int, default=512)
    parser.add_argument("--n-memory", type=int, default=10)
    parser.add_argument("--n-compressed-memory", type=int, default=6)
    parser.add_argument("--attn-mode", type=str, default="linear", choices=["linear", "softmax"])
    parser.add_argument("--save-dir", type=str, default="checkpoints")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run 1 tiny synthetic step across Phase 1, KMeans, Phase 2, TACO, and Early-Exit calibration.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        cfg = TrainerConfig(
            dataset="SYNTHETIC",
            data_root=args.data_root,
            win_size=32,
            step=32,
            batch_size=8,
            phase1_epochs=1,
            phase2_epochs=1,
            lr=args.lr,
            d_model=32,
            n_heads=4,
            e_layers=1,
            d_ff=64,
            n_memory=6,
            n_compressed_memory=4,
            attn_mode=args.attn_mode,
            max_steps_per_epoch=1,
            save_dir=args.save_dir,
            seed=args.seed,
        )
    else:
        cfg = TrainerConfig(
            dataset=args.dataset,
            data_root=args.data_root,
            win_size=args.win_size,
            step=args.step,
            batch_size=args.batch_size,
            phase1_epochs=args.phase1_epochs,
            phase2_epochs=args.phase2_epochs,
            lr=args.lr,
            d_model=args.d_model,
            n_heads=args.n_heads,
            e_layers=args.e_layers,
            d_ff=args.d_ff,
            n_memory=args.n_memory,
            n_compressed_memory=args.n_compressed_memory,
            attn_mode=args.attn_mode,
            save_dir=args.save_dir,
            seed=args.seed,
        )

    trainer = TwoPhaseTFCTrainer(cfg)
    result = trainer.run()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
