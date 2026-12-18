"""Independent car and volleyball video validation."""

import argparse
import json
from pathlib import Path
import cv2
import yaml

from detect import main as detect, ROOT


def prepare_video():
    """Prepare the original car validation video."""

    source = ROOT / "data/validation/traffic.mp4"
    target = source.with_name("traffic-720p.mp4")

    if target.is_file():
        return target

    if not source.is_file():
        raise RuntimeError("Car validation video not found.")

    cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Cannot open validation video.")

    fps = cap.get(cv2.CAP_PROP_FPS)

    writer = cv2.VideoWriter(
        str(target),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (1280, 720)
    )

    if not writer.isOpened():
        cap.release()
        writer.release()
        raise RuntimeError("MP4 writer unavailable.")

    n = 0

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            writer.write(cv2.resize(frame, (1280, 720)))
            n += 1

    finally:
        cap.release()
        writer.release()

    if n != 538:
        target.unlink(missing_ok=True)
        raise RuntimeError(
            f"Incomplete car video: decoded {n} of 538 frames."
        )

    return target


def video_metadata(source):
    """Read video metadata and count decodable frames."""

    cap = cv2.VideoCapture(str(source))

    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot decode the selected video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    count = 0

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                break

            count += 1

    finally:
        cap.release()

    if count == 0 or fps <= 0:
        raise ValueError("Invalid or empty video.")

    return count, fps, width, height


def get_training_data(model):
    """Read actual training data from the model's configuration."""

    config = Path(model).parent.parent / "args.yaml"

    if config.is_file():
        settings = yaml.safe_load(
            config.read_text(encoding="utf-8")
        ) or {}

        return settings.get("data")

    return None


def run_validation(
    model,
    output,
    source=None,
    conf=0.25,
    frame_callback=None,
    status_callback=None,
    target="car",
    imgsz=640
):

    # Select validation video
    if source is None:

        if target == "volleyball":
            source = ROOT / "data/validation/volleyball/volleyball-720p.mp4"
        else:
            source = prepare_video()

    source = Path(source).expanduser().resolve()

    if not source.is_file() or source.suffix.lower() not in {
        ".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"
    }:
        raise ValueError("Select an existing video file.")

    # Read actual video metadata
    expected, source_fps, width, height = video_metadata(source)

    if status_callback:
        status_callback(
            f"Processing {expected} video frames..."
        )

    # Run detection
    output = detect(
        [
            "--source", str(source),
            "--model", str(model),
            "--output", str(output),
            "--conf", str(conf),
            "--target", target,
            "--imgsz", str(imgsz)
        ],
        frame_callback=frame_callback
    )

    if status_callback:
        status_callback(
            "Saving annotated MP4 and checking exported frames..."
        )

    # Locate exported detection video
    video_files = [
        p for p in output.iterdir()
        if p.suffix.lower() in {".avi", ".mp4", ".mov"}
    ]

    if not video_files:
        raise RuntimeError("No annotated video was exported.")

    exported_video = sorted(video_files)[0]

    cap = cv2.VideoCapture(str(exported_video))

    output_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    output_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Preserve different filenames for car and volleyball
    video_name = (
        "validated-volleyball.mp4"
        if target == "volleyball"
        else "validated-traffic.mp4"
    )

    mp4 = output / video_name

    writer = cv2.VideoWriter(
        str(mp4),
        cv2.VideoWriter_fourcc(*"mp4v"),
        source_fps,
        (output_width, output_height)
    )

    if not cap.isOpened() or not writer.isOpened():
        cap.release()
        writer.release()

        raise RuntimeError("Cannot create annotated MP4.")

    # Save screenshots at approximately 0, 5 and 10 seconds
    screenshot_frames = {
        round(seconds * source_fps)
        for seconds in [0, 5, 10]
    }

    n = 0

    try:
        while True:

            ok, frame = cap.read()

            if not ok:
                break

            if n in screenshot_frames:

                cv2.imwrite(
                    str(output / f"frame-{n:04}.jpg"),
                    frame
                )

            writer.write(frame)
            n += 1

    finally:
        cap.release()
        writer.release()

    # Verify the final MP4
    decoded_frames, output_fps, _, _ = video_metadata(mp4)

    summary = json.loads(
        (output / "summary.json").read_text(encoding="utf-8")
    )

    if decoded_frames != summary["frames_or_images"]:
        raise RuntimeError(
            "Exported video frame count does not match detection records."
        )

    completed = decoded_frames == expected

    # Record actual data sources
    volleyball_source = (
        ROOT / "data/validation/volleyball/volleyball-720p.mp4"
    )

    traffic_sources = {
        ROOT / "data/validation/traffic.mp4",
        ROOT / "data/validation/traffic-720p.mp4"
    }

    if source == volleyball_source:

        source_documentation = (
            "https://commons.wikimedia.org/wiki/"
            "File:Paris_Volley_-_Chaumont,_18_February_2014_-_26.webm"
        )

    elif source in traffic_sources:

        source_documentation = (
            "https://supervision.roboflow.com/assets/"
        )

    else:
        source_documentation = None

    # Generate validation report
    summary.update({
        "target": target,
        "validation_type": "Visual video validation",
        "training_data": get_training_data(model),
        "validation_data": str(source),
        "source_documentation": source_documentation,
        "expected_frames": expected,
        "decoded_output_frames": decoded_frames,
        "source_fps": source_fps,
        "source_width": width,
        "source_height": height,
        "completed": completed,
        "duration_seconds": decoded_frames / output_fps,
        "annotated_mp4": str(mp4),
        "accuracy_note": "This video has no verified ground-truth annotations."
    })

    (output / "validation-report.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8"
    )

    print(
        f"Video validation "
        f"{'complete' if completed else 'incomplete'}: {mp4}"
    )

    return output


if __name__ == "__main__":

    parser = argparse.ArgumentParser(description=__doc__)

    parser.add_argument("--model", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--imgsz", type=int, default=640)

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25
    )

    parser.add_argument(
        "--target",
        choices=["car", "volleyball"],
        default="car"
    )

    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening the desktop interface."
    )

    args = parser.parse_args()

    if not 0 < args.conf <= 1:
        parser.error("--conf must be in (0, 1].")

    if args.model is None:

        if args.target == "volleyball":
            args.model = str(
                ROOT / "submission/v1/weights/last.pt"
            )
        else:
            args.model = str(ROOT / "models/yolo11n.pt")

    if args.output is None:

        args.output = str(
            ROOT / "outputs" / f"{args.target}-validation"
        )

    if args.source is None and args.target == "volleyball":

        args.source = str(
            ROOT / "data/validation/volleyball/volleyball-720p.mp4"
        )

    if args.headless:

        run_validation(
            args.model,
            args.output,
            args.source,
            args.conf,
            target=args.target,
            imgsz=args.imgsz
        )

    else:

        from validation_ui import launch

        launch(args)