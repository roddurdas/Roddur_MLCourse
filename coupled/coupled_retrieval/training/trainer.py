"""Deterministic CPU/GPU training loop for the proof-of-concept MDN."""

from __future__ import annotations

import copy
import json
import logging
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset

from coupled_retrieval.data.preprocessing import DatasetPreprocessor, PreprocessedBatch
from coupled_retrieval.models.mdn import MixtureDensityNetwork
from coupled_retrieval.reproducibility import seed_everything

LOGGER = logging.getLogger(__name__)


class ObservationDataset(Dataset[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]):
    """Torch view of an immutable preprocessed simulation split."""

    def __init__(self, batch: PreprocessedBatch) -> None:
        self.scalars = torch.as_tensor(batch.scalar_features, dtype=torch.float32)
        self.spectra = torch.as_tensor(batch.spectrum_channels, dtype=torch.float32)
        self.targets = torch.as_tensor(batch.targets, dtype=torch.float32)
        if not (
            self.scalars.shape[0] == self.spectra.shape[0] == self.targets.shape[0]
        ):
            raise ValueError("Preprocessed arrays have inconsistent row counts.")
        if self.scalars.shape[0] == 0:
            raise ValueError("Training/evaluation split must not be empty.")

    def __len__(self) -> int:
        return int(self.targets.shape[0])

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.scalars[index], self.spectra[index], self.targets[index]


@dataclass(frozen=True)
class TrainingSettings:
    """Optimizer and early-stopping controls."""

    batch_size: int = 256
    max_epochs: int = 120
    learning_rate: float = 3e-4
    weight_decay: float = 1e-4
    patience: int = 18
    gradient_clip_norm: float = 5.0
    num_workers: int = 0
    minimum_learning_rate: float = 1e-6
    checkpoint_every: int = 10

    def validate(self) -> None:
        """Reject settings that can silently disable or destabilize training."""

        if self.batch_size <= 0 or self.max_epochs <= 0 or self.patience <= 0:
            raise ValueError("batch_size, max_epochs, and patience must be positive.")
        if self.learning_rate <= 0 or self.weight_decay < 0:
            raise ValueError(
                "learning_rate must be positive; weight_decay non-negative."
            )
        if self.gradient_clip_norm <= 0 or self.minimum_learning_rate <= 0:
            raise ValueError(
                "Gradient clip and minimum learning rate must be positive."
            )
        if self.num_workers < 0 or self.checkpoint_every < 0:
            raise ValueError("num_workers and checkpoint_every must be non-negative.")

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> TrainingSettings:
        """Construct settings from the YAML ``training`` section."""

        return cls(
            batch_size=int(values.get("batch_size", cls.batch_size)),
            max_epochs=int(values.get("max_epochs", cls.max_epochs)),
            learning_rate=float(values.get("learning_rate", cls.learning_rate)),
            weight_decay=float(values.get("weight_decay", cls.weight_decay)),
            patience=int(values.get("patience", cls.patience)),
            gradient_clip_norm=float(
                values.get("gradient_clip_norm", cls.gradient_clip_norm)
            ),
            num_workers=int(values.get("num_workers", cls.num_workers)),
            minimum_learning_rate=float(
                values.get("minimum_learning_rate", cls.minimum_learning_rate)
            ),
            checkpoint_every=int(values.get("checkpoint_every", cls.checkpoint_every)),
        )


@dataclass(frozen=True)
class EpochMetrics:
    """Aggregated likelihood/optimizer diagnostics for one epoch."""

    epoch: int
    train_nll: float
    validation_nll: float
    learning_rate: float
    mean_gradient_norm: float
    elapsed_seconds: float


@dataclass(frozen=True)
class TrainingResult:
    """Early-stopped training output."""

    history: tuple[EpochMetrics, ...]
    best_epoch: int
    best_validation_nll: float
    stopped_early: bool
    device: str


def _device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    selected = torch.device(requested)
    if selected.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false.")
    return selected


def _mean_nll(
    model: MixtureDensityNetwork,
    loader: DataLoader,
    device: torch.device,
) -> float:
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for scalars, spectra, targets in loader:
            scalars = scalars.to(device)
            spectra = spectra.to(device)
            targets = targets.to(device)
            log_probability = model.log_prob(targets, scalars, spectra)
            if not torch.isfinite(log_probability).all():
                raise FloatingPointError(
                    "Validation log probability became non-finite."
                )
            total += float((-log_probability).sum().cpu())
            count += targets.shape[0]
    return total / count


def _save_state_dict_atomic(state_dict: dict[str, torch.Tensor], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(state_dict, temporary)
    os.replace(temporary, path)


def train_mdn(
    model: MixtureDensityNetwork,
    train_batch: PreprocessedBatch,
    validation_batch: PreprocessedBatch,
    settings: TrainingSettings,
    *,
    seed: int = 42,
    device: str = "auto",
    checkpoint_directory: str | Path | None = None,
) -> TrainingResult:
    """Optimize conditional log likelihood with early stopping.

    Args:
        model: MDN to optimize in-place.
        train_batch: Train-only preprocessed simulations.
        validation_batch: Held-out validation simulations.
        settings: Optimizer, scheduler, and stopping configuration.
        seed: Random seed for initialization/batch order. Model initialization
            should occur after seeding in the caller for exact reproducibility.
        device: ``auto``, ``cpu``, or an available Torch device string.
        checkpoint_directory: Optional directory for periodic weight snapshots.

    Returns:
        Immutable history and best-epoch metadata. The returned ``model`` object
        is restored to its best validation weights.
    """

    settings.validate()
    seed_everything(seed)
    selected_device = _device(device)
    model.to(selected_device)
    train_data = ObservationDataset(train_batch)
    validation_data = ObservationDataset(validation_batch)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_data,
        batch_size=settings.batch_size,
        shuffle=True,
        generator=generator,
        num_workers=settings.num_workers,
        pin_memory=selected_device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=max(settings.batch_size, 512),
        shuffle=False,
        num_workers=settings.num_workers,
        pin_memory=selected_device.type == "cuda",
    )
    optimizer = AdamW(
        model.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
        betas=(0.9, 0.999),
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=settings.max_epochs,
        eta_min=settings.minimum_learning_rate,
    )

    best_validation_nll = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_without_improvement = 0
    history: list[EpochMetrics] = []
    stopped_early = False
    start_time = time.monotonic()

    for epoch in range(1, settings.max_epochs + 1):
        model.train()
        total_train_nll = 0.0
        train_count = 0
        gradient_norm_sum = 0.0
        gradient_steps = 0
        for scalars, spectra, targets in train_loader:
            scalars = scalars.to(selected_device, non_blocking=True)
            spectra = spectra.to(selected_device, non_blocking=True)
            targets = targets.to(selected_device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            log_probability = model.log_prob(targets, scalars, spectra)
            if not torch.isfinite(log_probability).all():
                raise FloatingPointError(
                    f"Non-finite training density at epoch {epoch}; aborting."
                )
            loss = -log_probability.mean()
            loss.backward()
            gradient_norm = clip_grad_norm_(
                model.parameters(), settings.gradient_clip_norm
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError(
                    f"Non-finite gradient norm at epoch {epoch}; aborting."
                )
            optimizer.step()
            total_train_nll += float((-log_probability.detach()).sum().cpu())
            train_count += targets.shape[0]
            gradient_norm_sum += float(gradient_norm.cpu())
            gradient_steps += 1

        validation_nll = _mean_nll(model, validation_loader, selected_device)
        train_nll = total_train_nll / train_count
        current_lr = float(optimizer.param_groups[0]["lr"])
        metrics = EpochMetrics(
            epoch=epoch,
            train_nll=train_nll,
            validation_nll=validation_nll,
            learning_rate=current_lr,
            mean_gradient_norm=gradient_norm_sum / max(gradient_steps, 1),
            elapsed_seconds=time.monotonic() - start_time,
        )
        history.append(metrics)
        LOGGER.info(
            "epoch=%d train_nll=%.5f val_nll=%.5f lr=%.3g grad=%.3f",
            epoch,
            train_nll,
            validation_nll,
            current_lr,
            metrics.mean_gradient_norm,
        )

        if validation_nll < best_validation_nll - 1e-6:
            best_validation_nll = validation_nll
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if (
            checkpoint_directory is not None
            and settings.checkpoint_every > 0
            and epoch % settings.checkpoint_every == 0
        ):
            _save_state_dict_atomic(
                model.state_dict(),
                Path(checkpoint_directory) / f"checkpoint_{epoch:04d}.pt",
            )
        scheduler.step()
        if epochs_without_improvement >= settings.patience:
            stopped_early = True
            LOGGER.info("Early stopping at epoch %d; best epoch %d.", epoch, best_epoch)
            break

    if best_state is None:
        raise RuntimeError("Training completed without a finite validation checkpoint.")
    model.load_state_dict(best_state)
    model.to(selected_device)
    return TrainingResult(
        history=tuple(history),
        best_epoch=best_epoch,
        best_validation_nll=best_validation_nll,
        stopped_early=stopped_early,
        device=str(selected_device),
    )


def save_training_checkpoint(
    path: str | Path,
    model: MixtureDensityNetwork,
    preprocessor: DatasetPreprocessor,
    result: TrainingResult,
    *,
    model_config: dict[str, Any],
    training_config: dict[str, Any],
    dataset_sha256: str,
    git_commit: str,
) -> Path:
    """Save weights, transforms, configs, and provenance as one atomic checkpoint."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    payload = {
        "schema_version": 1,
        "model_state_dict": {
            key: value.detach().cpu() for key, value in model.state_dict().items()
        },
        "model_config_json": json.dumps(model_config, sort_keys=True),
        "training_config_json": json.dumps(training_config, sort_keys=True),
        "preprocessor_json": json.dumps(preprocessor.to_dict(), sort_keys=True),
        "history_json": json.dumps(
            [asdict(epoch) for epoch in result.history], sort_keys=True
        ),
        "best_epoch": result.best_epoch,
        "best_validation_nll": result.best_validation_nll,
        "dataset_sha256": dataset_sha256,
        "git_commit": git_commit,
    }
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return destination


def load_training_checkpoint(
    path: str | Path, *, map_location: str | torch.device = "cpu"
) -> tuple[MixtureDensityNetwork, DatasetPreprocessor, dict[str, Any]]:
    """Restore an MDN and preprocessing state from a trusted local checkpoint."""

    payload = torch.load(path, map_location=map_location, weights_only=True)
    model_config = json.loads(payload["model_config_json"])
    model = MixtureDensityNetwork(**model_config)
    model.load_state_dict(payload["model_state_dict"])
    model.to(map_location)
    model.eval()
    preprocessor = DatasetPreprocessor.from_dict(
        json.loads(payload["preprocessor_json"])
    )
    metadata = {
        "schema_version": int(payload["schema_version"]),
        "training_config": json.loads(payload["training_config_json"]),
        "history": json.loads(payload["history_json"]),
        "best_epoch": int(payload["best_epoch"]),
        "best_validation_nll": float(payload["best_validation_nll"]),
        "dataset_sha256": str(payload["dataset_sha256"]),
        "git_commit": str(payload["git_commit"]),
    }
    return model, preprocessor, metadata
