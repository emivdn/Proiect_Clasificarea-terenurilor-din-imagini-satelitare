from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.eurosat_data import create_eurosat_dataloaders
from models.eurosat_cnn import EuroSATCNN
from training.engine import (
    evaluate,
    load_best_weights,
    load_checkpoint,
    save_checkpoint,
    seed_everything,
    train_one_epoch,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and evaluate the EuroSAT three-block CNN")
    parser.add_argument("--data-dir", default=str(PROJECT_ROOT / "datasets/eurosat/2750"))
    parser.add_argument(
        "--split-file", default=str(PROJECT_ROOT / "artifacts/splits/eurosat_split_70_15_15_seed42.json")
    )
    parser.add_argument("--epochs", type=int, default=20, help="Total target epochs, including resumed epochs")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    parser.add_argument("--output-dir", default=str(PROJECT_ROOT / "artifacts/training"))
    parser.add_argument("--resume", action="store_true", help="Resume from checkpoint-last.pt")
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(requested)
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if requested == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is not available")
    return device


def save_training_plots(history: dict, class_names: list[str], test_metrics: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    axes[0].plot(epochs, history["train_loss"], label="Train")
    axes[0].plot(epochs, history["val_loss"], label="Validation")
    axes[0].set(title="Loss", xlabel="Epoch", ylabel="Cross-entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["train_accuracy"], label="Train")
    axes[1].plot(epochs, history["val_accuracy"], label="Validation")
    axes[1].set(title="Accuracy", xlabel="Epoch", ylabel="Accuracy", ylim=(0, 1))
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(figure)

    confusion = test_metrics["confusion_matrix"]
    figure, axis = plt.subplots(figsize=(8, 7))
    image = axis.imshow(confusion, cmap="Blues")
    figure.colorbar(image, ax=axis)
    axis.set(
        xticks=range(len(class_names)),
        yticks=range(len(class_names)),
        xticklabels=class_names,
        yticklabels=class_names,
        xlabel="Predicted label",
        ylabel="True label",
        title="Test confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    figure.tight_layout()
    figure.savefig(output_dir / "test_confusion_matrix.png", dpi=150)
    plt.close(figure)


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")

    device = choose_device(args.device)
    seed_everything(args.seed)
    output_dir = Path(args.output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    plots_dir = output_dir / "plots"
    latest_checkpoint = checkpoint_dir / "checkpoint-last.pt"
    best_checkpoint = checkpoint_dir / "checkpoint-best.pt"

    pin_memory = device.type == "cuda"
    data = create_eurosat_dataloaders(
        dataset_root=args.data_dir,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        split_file=args.split_file,
        pin_memory=pin_memory,
    )

    model = EuroSATCNN(num_classes=len(data.class_names)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    history = {
        "train_loss": [],
        "val_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
    }
    start_epoch = 0
    best_val_accuracy = -1.0
    if args.resume:
        if not latest_checkpoint.exists():
            raise FileNotFoundError(f"Nu exista checkpoint pentru reluare: {latest_checkpoint}")
        start_epoch, history, best_val_accuracy, saved_seed = load_checkpoint(
            latest_checkpoint, model, optimizer, scheduler, device
        )
        args.seed = saved_seed
        print(f"Reluare de la epoca {start_epoch + 1}; seed={args.seed} restaurat din checkpoint.")

    print(f"Dispozitiv: {device}; clase: {len(data.class_names)}; train/val/test: "
          f"{len(data.train_loader.dataset)}/{len(data.val_loader.dataset)}/{len(data.test_loader.dataset)}")

    for epoch in range(start_epoch, args.epochs):
        train_metrics = train_one_epoch(model, data.train_loader, criterion, optimizer, device)
        val_metrics = evaluate(model, data.val_loader, criterion, device, len(data.class_names))
        scheduler.step(val_metrics["loss"])

        history["train_loss"].append(float(train_metrics["loss"]))
        history["val_loss"].append(float(val_metrics["loss"]))
        history["train_accuracy"].append(float(train_metrics["accuracy"]))
        history["val_accuracy"].append(float(val_metrics["accuracy"]))

        if float(val_metrics["accuracy"]) > best_val_accuracy:
            best_val_accuracy = float(val_metrics["accuracy"])
            save_checkpoint(
                best_checkpoint, model, optimizer, scheduler, epoch, history,
                args.seed, best_val_accuracy,
            )

        save_checkpoint(
            latest_checkpoint, model, optimizer, scheduler, epoch, history,
            args.seed, best_val_accuracy,
        )
        current_lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch + 1}/{args.epochs} | "
            f"train loss={train_metrics['loss']:.4f}, acc={train_metrics['accuracy']:.4f} | "
            f"val loss={val_metrics['loss']:.4f}, acc={val_metrics['accuracy']:.4f} | "
            f"lr={current_lr:.2e}"
        )

    if not best_checkpoint.exists():
        raise RuntimeError("Nu exista checkpoint best; nu s-a executat nicio epoca de antrenare.")

    load_best_weights(best_checkpoint, model, device)
    test_metrics = evaluate(model, data.test_loader, criterion, device, len(data.class_names))
    results = {
        "class_names": data.class_names,
        "test_accuracy": test_metrics["accuracy"],
        "test_f1_macro": test_metrics["f1_macro"],
        "test_loss": test_metrics["loss"],
        "test_confusion_matrix": test_metrics["confusion_matrix"],
        "best_validation_accuracy": best_val_accuracy,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.json").open("w", encoding="utf-8") as results_file:
        json.dump(results, results_file, indent=2)
    save_training_plots(history, data.class_names, test_metrics, plots_dir)

    print(
        f"Test: accuracy={test_metrics['accuracy']:.4f}, "
        f"F1-macro={test_metrics['f1_macro']:.4f}, loss={test_metrics['loss']:.4f}"
    )
    print(f"Rezultate si grafice salvate in: {output_dir}")


if __name__ == "__main__":
    main()