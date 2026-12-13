"""Device-agnostic two-phase trainer for Accelerated TFCdetector."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from src.dataset_adapter import load_tsad_splits
from src.tfc_accelerated import AcceleratedTFCConfig, AcceleratedTFCdetector
from src.upstream_compat import k_means_clustering, residual_loss_fn


@dataclass
class TrainerConfig:
    """Configuration for two-phase TFC training, TACO compression, and Early-Exit calibration."""

    dataset: str = "SYNTHETIC"
    data_root: str = "external/TFCdetector/data"
    win_size: int = 96
    step: int = 96
    batch_size: int = 64
    phase1_epochs: int = 1
    phase2_epochs: int = 1
    lr: float = 1e-4
    lambd: float = 0.01
    temperature: float = 0.1
    d_model: int = 512
    n_heads: int = 8
    e_layers: int = 3
    d_ff: int = 512
    n_memory: int = 10
    n_compressed_memory: int = 6
    dropout: float = 0.1
    attn_mode: str = "linear"
    use_batched_tfab: bool = True
    use_taco_memory: bool = True
    use_early_exit: bool = True
    use_amp: bool = True
    max_chunk_size: int = 64
    max_steps_per_epoch: int | None = None
    save_dir: str = "checkpoints"
    device: str | None = None
    seed: int = 42


def _entropy_loss(attn: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    loss = -1.0 * attn * torch.log(attn.clamp_min(eps))
    return loss.sum(dim=-1).mean()


class TwoPhaseTFCTrainer:
    """Two-phase trainer:
    Phase 1 -> KMeans memory initialization -> Phase 2 -> TACO compression -> Early-Exit calibration.
    """

    def __init__(self, config: TrainerConfig) -> None:
        self.config = config
        torch.manual_seed(config.seed)
        np.random.seed(config.seed)

        self.device = torch.device(
            config.device if config.device else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.bundle = load_tsad_splits(
            name=config.dataset,
            win_size=config.win_size,
            step=config.step,
            batch_size=config.batch_size,
            data_root=config.data_root,
            seed=config.seed,
        )

        model_cfg = AcceleratedTFCConfig(
            win_size=config.win_size,
            enc_in=self.bundle.n_channels,
            c_out=self.bundle.n_channels,
            n_memory=config.n_memory,
            n_compressed_memory=config.n_compressed_memory,
            d_model=config.d_model,
            n_heads=config.n_heads,
            e_layers=config.e_layers,
            d_ff=config.d_ff,
            dropout=config.dropout,
            attn_mode=config.attn_mode,
            use_batched_tfab=config.use_batched_tfab,
            use_taco_memory=config.use_taco_memory,
            use_early_exit=config.use_early_exit,
            use_amp=config.use_amp,
            max_chunk_size=config.max_chunk_size,
            temperature=config.temperature,
        )
        self.model = AcceleratedTFCdetector(model_cfg).to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=config.lr)
        self.criterion = nn.L1Loss()

    def _compute_loss(self, x: torch.Tensor, out_dict: dict[str, torch.Tensor]) -> torch.Tensor:
        rec_loss = self.criterion(out_dict["out"], x)
        ent_loss = _entropy_loss(out_dict["attn"])
        res_loss = residual_loss_fn(
            out_dict["new_series"] - x, lambda_mse=0.0, lambda_acf=1.0, acf_cutoff=2
        )
        de_loss = out_dict["de_loss"]
        return 0.6 * rec_loss + self.config.lambd * ent_loss + 1.0 * res_loss + 0.8 * de_loss

    def _train_phase(self, epochs: int, phase_type: str) -> float:
        self.model.train()
        if hasattr(self.model.mem_module, "phase_type"):
            self.model.mem_module.phase_type = phase_type

        amp_enabled = bool(self.config.use_amp and self.device.type == "cuda")
        scaler = torch.amp.GradScaler(device=self.device.type, enabled=amp_enabled)
        last_loss = 0.0

        for _ in range(max(1, epochs)):
            epoch_losses: list[float] = []
            for step_idx, (input_data, _) in enumerate(self.bundle.train_loader):
                if (
                    self.config.max_steps_per_epoch is not None
                    and step_idx >= self.config.max_steps_per_epoch
                ):
                    break
                x = input_data.float().to(self.device)
                self.optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=self.device.type, enabled=amp_enabled):
                    out_dict = self.model(x)
                    loss = self._compute_loss(x, out_dict)

                scaler.scale(loss).backward()
                scaler.step(self.optimizer)
                scaler.update()
                epoch_losses.append(float(loss.detach().cpu().item()))

            if epoch_losses:
                last_loss = float(np.mean(epoch_losses))

        return last_loss

    @torch.no_grad()
    def _init_kmeans_memory(self) -> None:
        self.model.eval()
        queries_list: list[torch.Tensor] = []
        max_batches = self.config.max_steps_per_epoch or 4
        for step_idx, (input_data, _) in enumerate(self.bundle.train_loader):
            if step_idx >= max_batches:
                break
            x = input_data.float().to(self.device)
            out_dict = self.model(x)
            queries_list.append(out_dict["queries"].detach().cpu())

        if not queries_list:
            return

        all_queries = torch.cat(queries_list, dim=0)
        centers = k_means_clustering(
            all_queries,
            n_mem=self.config.n_memory,
            d_model=self.config.d_model,
            seed=self.config.seed,
        )
        self.model.mem_module.mem.copy_(
            centers.to(device=self.device, dtype=self.model.mem_module.mem.dtype)
        )

    def run(self) -> dict[str, Any]:
        """Execute full two-phase training + TACO compression + Early-Exit calibration."""
        phase1_loss = self._train_phase(self.config.phase1_epochs, phase_type="first_train")
        self._init_kmeans_memory()
        phase2_loss = self._train_phase(self.config.phase2_epochs, phase_type="second_train")

        self.model.eval()
        if hasattr(self.model.mem_module, "phase_type"):
            self.model.mem_module.phase_type = "test"

        cold_compress_ms = 0.0
        if hasattr(self.model.mem_module, "compress_and_cache"):
            cold_compress_ms = float(self.model.mem_module.compress_and_cache())

        calib_res = self.model.calibrate_early_exit_threshold(
            val_loader=self.bundle.val_loader,
            val_labels=None,
        )

        save_dir = Path(self.config.save_dir)
        os.makedirs(save_dir, exist_ok=True)
        ckpt_path = save_dir / f"{self.config.dataset}_accelerated.pt"
        torch.save(
            {
                "config": self.model.config,
                "state_dict": self.model.state_dict(),
            },
            ckpt_path,
        )

        return {
            "dataset": self.config.dataset,
            "device": str(self.device),
            "phase1_loss": phase1_loss,
            "phase2_loss": phase2_loss,
            "cold_compress_ms": cold_compress_ms,
            "calibrated_thresh": calib_res["energy_thresh"],
            "exit_rate": calib_res["exit_rate"],
            "checkpoint_path": str(ckpt_path),
        }
