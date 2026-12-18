"""Train a single-class volleyball detection model."""

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent

os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".yolo"))
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))

Path(os.environ["YOLO_CONFIG_DIR"]).mkdir(parents=True, exist_ok=True)
Path(os.environ["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)


PRESETS = {
    "v0": dict(epochs=1, imgsz=640, scale=0.5, mosaic=1.0, degrees=0.0),
    "v1": dict(epochs=10, imgsz=640, scale=0.5, mosaic=1.0, degrees=0.0),
    "v2": dict(epochs=30, imgsz=640, scale=0.5, mosaic=1.0, degrees=0.0),
    "v3": dict(epochs=20, imgsz=768, scale=0.4, mosaic=0.7, degrees=5.0),
}


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument(
        "--preset",
        choices=PRESETS.keys(),
        default="v0"
    )

    parser.add_argument("--epochs", type=int, default=None)

    parser.add_argument(
        "--device",
        default="cpu",
        choices=["cpu", "mps"]
    )

    parser.add_argument("--dry-run", action="store_true")

    args = parser.parse_args()

    config = PRESETS[args.preset].copy()

    if args.epochs is not None:
        config["epochs"] = args.epochs

    if config["epochs"] < 1:
        parser.error("--epochs must be positive")

    run_name = (
        f"volleyball-repro-{args.preset}"
        f"-e{config['epochs']}-{config['imgsz']}"
    )

    print("VOLLEYBALL TRAINING ONLY")
    print("Preset:", args.preset)
    print("Configuration:", config)
    print("Device:", args.device)
    print("Output:", run_name)

    if args.dry_run:
        raise SystemExit(0)

    import torch
    from ultralytics import YOLO
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils.torch_utils import strip_optimizer
    from types import SimpleNamespace

    torch.set_num_threads(min(4, os.cpu_count() or 1))

    class TrainOnlyTrainer(DetectionTrainer):

        """Disable training-time and final automatic validation."""

        def get_dataloader(
            self, dataset_path, batch_size=16, rank=0, mode="train"
        ):
            if mode == "val":
                return None

            return super().get_dataloader(
                dataset_path, batch_size, rank, mode
            )

        def get_validator(self):
            self.loss_names = "box_loss", "cls_loss", "dfl_loss"

            return SimpleNamespace(
                metrics=SimpleNamespace(keys=[])
            )

        def label_loss_items(self, loss_items=None, prefix="train"):
            if prefix == "val":
                return [] if loss_items is None else {}

            return super().label_loss_items(loss_items, prefix)

        def validate(self):
            return {}, 0.0

        def final_eval(self):
            if self.last.exists():
                strip_optimizer(self.last)

            self.best.unlink(missing_ok=True)
            self.metrics = {}

    data_cfg = ROOT / "data/volleyball-training/data.yaml"

    model = YOLO(str(ROOT / "models/yolo11n.pt"))

    model.train(
        trainer=TrainOnlyTrainer,
        data=str(data_cfg),
        **config,
        batch=4,
        device=args.device,
        workers=0,
        project=str(ROOT / "outputs"),
        name=run_name,
        exist_ok=False,
        plots=False,
        amp=False,
        deterministic=True,
        seed=0,
        cache=False,
        val=False,
        patience=0,
    )