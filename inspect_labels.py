import cv2
import random
import math
import json
from pathlib import Path

# 1. Define paths
root = Path(__file__).resolve().parent
dataset_dir = root / "data/volleyball-training"
output_dir = root / "outputs/label-check-10"

output_dir.mkdir(parents=True, exist_ok=True)

random.seed(42)

errors = []
report = {}
train_samples = []

# 2. Check training and validation datasets
for split in ["train", "valid"]:

    images_dir = dataset_dir / split / "images"
    labels_dir = dataset_dir / split / "labels"

    if not images_dir.is_dir() or not labels_dir.is_dir():
        errors.append(f"{split}: Missing dataset directory")
        continue

    images = sorted(
        p for p in images_dir.iterdir()
        if p.suffix.lower() in [".jpg", ".jpeg", ".png"]
    )

    labels = sorted(labels_dir.glob("*.txt"))

    box_count = 0
    empty_count = 0
    valid_count = 0

    print(f"\nChecking {split} dataset")
    print("Total images:", len(images))
    print("Total labels:", len(labels))

    # 3. Check image-label matching
    image_names = {p.stem for p in images}

    for label_path in labels:
        if label_path.stem not in image_names:
            errors.append(f"Unmatched label: {label_path}")

    for image_path in images:

        label_path = labels_dir / (image_path.stem + ".txt")

        if not label_path.exists():
            errors.append(f"Missing label: {image_path}")
            continue

        # 4. Read image
        image = cv2.imread(str(image_path))

        if image is None:
            errors.append(f"Unreadable image: {image_path}")
            continue

        # 5. Read label file
        try:
            content = label_path.read_text().strip()
        except (OSError, UnicodeError):
            errors.append(f"Unreadable label: {label_path}")
            continue

        lines = content.splitlines()
        boxes = []
        valid = True

        if not content:
            empty_count += 1

        # 6. Check every bounding box
        for line in lines:

            values = line.split()

            if not values:
                continue

            if len(values) != 5:
                errors.append(f"Invalid format: {label_path}")
                valid = False
                continue

            try:
                class_id = int(values[0])
                x, y, w, h = map(float, values[1:])
            except ValueError:
                errors.append(f"Invalid numbers: {label_path}")
                valid = False
                continue

            # Check class ID
            if class_id != 0:
                errors.append(f"Invalid class ID: {label_path}")
                valid = False
                continue

            # Check normalized coordinates
            if not all(
                math.isfinite(v) and 0 <= v <= 1
                for v in [x, y, w, h]
            ) or w <= 0 or h <= 0:
                errors.append(f"Invalid coordinates: {label_path}")
                valid = False
                continue

            # Check bounding box boundaries
            tolerance = 0.000001

            if (
                x - w / 2 < -tolerance
                or y - h / 2 < -tolerance
                or x + w / 2 > 1 + tolerance
                or y + h / 2 > 1 + tolerance
            ):
                errors.append(f"Box outside image: {label_path}")
                valid = False
                continue

            boxes.append((x, y, w, h))

        box_count += len(boxes)

        if valid:
            valid_count += 1

            if split == "train":
                train_samples.append((image_path, boxes))

    # 7. Record dataset statistics
    report[split] = {
        "images": len(images),
        "labels": len(labels),
        "valid_pairs": valid_count,
        "bounding_boxes": box_count,
        "empty_labels": empty_count
    }

# 8. Randomly select 10 training images
sample_images = random.sample(
    train_samples,
    min(10, len(train_samples))
)

saved_count = 0

for image_path, boxes in sample_images:

    image = cv2.imread(str(image_path))

    if image is None:
        errors.append(f"Unreadable sample: {image_path}")
        continue

    H, W = image.shape[:2]

    for x, y, w, h in boxes:

        # Convert normalized coordinates to pixels
        cx = x * W
        cy = y * H
        bw = w * W
        bh = h * H

        x1 = int(round(cx - bw / 2))
        y1 = int(round(cy - bh / 2))
        x2 = int(round(cx + bw / 2))
        y2 = int(round(cy + bh / 2))

        # Draw ground-truth bounding box
        cv2.rectangle(
            image,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            1
        )

        # Draw auxiliary localization circle
        cv2.circle(
            image,
            (int(cx), int(cy)),
            20,
            (0, 0, 255),
            1
        )

    # Save annotated image
    output_path = output_dir / image_path.name

    if cv2.imwrite(str(output_path), image):
        saved_count += 1
    else:
        errors.append(f"Failed to save: {output_path}")

# 9. Generate inspection report
report["sample_images_saved"] = saved_count
report["random_seed"] = 42
report["error_count"] = len(errors)
report["errors"] = errors
report["manual_review"] = "Pending"
report["video_overlap_check"] = "Pending"

report_path = output_dir / "inspection_report.json"

report_path.write_text(
    json.dumps(report, indent=4),
    encoding="utf-8"
)

# 10. Print final results
print("\n" + "=" * 45)
print("DATASET INSPECTION REPORT")
print("=" * 45)

print(json.dumps(report, indent=4))

print("\nReport saved:", report_path)
print("Sample images saved:", saved_count)

if not errors:
    print("PASS: Automated checks completed.")
else:
    print("WARNING: Dataset issues detected.")
