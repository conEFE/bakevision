"""Entrena YOLOv11n sobre el dataset de defectos de pan (BakeVision MVP)."""
from pathlib import Path

import yaml
from ultralytics import YOLO

DATA = Path("data/bread").resolve()


def dataset_yaml():
    """Reescribe las rutas del data.yaml de Roboflow para que apunten a data/bread."""
    cfg = yaml.safe_load((DATA / "data.yaml").read_text(encoding="utf-8"))
    cfg.update(path=str(DATA).replace("\\", "/"), train="train/images", val="valid/images", test="test/images")
    out = DATA / "data_local.yaml"
    out.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
    return out


if __name__ == "__main__":
    data = dataset_yaml()
    model = YOLO("yolo11n.pt")  # pesos preentrenados en COCO (transfer learning)
    model.train(
        data=str(data),
        epochs=80,
        imgsz=640,
        batch=8,          # cabe en 4 GB de VRAM
        workers=2,
        patience=20,
        project="runs",
        name="bakevision",
        exist_ok=True,
    )
    metrics = model.val(data=str(data), split="test")
    print(f"mAP50={metrics.box.map50:.3f}  P={metrics.box.mp:.3f}  R={metrics.box.mr:.3f}")
