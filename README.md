# YOLO11 Volleyball Detection

|                               |          |
| ----------------------------- | -------- |
| PolyU FENG AI & Robotics Club | AI Track |

A custom volleyball detection system built with YOLO11n, OpenCV, and Tkinter, extending the club's guided car detection tutorial.

## Features

- Custom single-class volleyball detection
- Configurable model, confidence threshold, and inference resolution
- Side-by-side original and annotated video previews
- Start, pause, resume, stop, and export controls
- CSV, JSONL, and JSON prediction records
- Annotated MP4 video export

## Demo

![Detection Interface](submission/v1/video/gui-demo.png)

[Download the annotated volleyball video](submission/v1/video/validated-volleyball.mp4)

| 0 seconds | 5 seconds | 10 seconds |
| --------- | --------- | ---------- |
|           |           |            |

## Dataset

The training dataset is primaryws's Volleyball Ball Object Detection Dataset, Version 1 (RGB).

The published dataset contains 521 training images and 27 validation images, with one target class: volleyball.

- Source: [Roboflow Universe](https://universe.roboflow.com/primaryws/volleyball_ball_object_detection_dataset/dataset/1)
- License: CC BY 4.0
- Dataset configuration and split manifest: `submission/dataset/`

No frames extracted from the official validation video were intentionally added to training. A visual review of twelve representative training images found no matching recording. The four training clip groups appear to show the same Germany-Japan match in Fukuoka, indicating limited scene diversity. The review is documented in [the provenance comparison](submission/dataset/provenance-review.jpg). This sampled review cannot conclusively establish recording-level independence.

## Experiments

| Model | Epochs | Training Image Size | Scale | Mosaic | Degrees |
| ----- | -----: | ------------------: | ----: | -----: | ------: |
| V0    |      1 |                 640 |   0.5 |    1.0 |       0 |
| V1    |     10 |                 640 |   0.5 |    1.0 |       0 |
| V2    |     30 |                 640 |   0.5 |    1.0 |       0 |
| V3    |     20 |                 768 |   0.4 |    0.7 |       5 |

V0 verified the training pipeline. V1 established a baseline.  
V2 investigated longer training, while V3 explored a combined  
resolution and data augmentation strategy.

## Validation Results

Evaluation was conducted on the 27 labeled validation images.

| Model | Inference Size | Precision | Recall | mAP50 | mAP50-95 |
| ----- | -------------: | --------: | -----: | ----: | -------: |
| V1    |            640 |     0.998 |  0.963 | 0.965 |    0.511 |
| V1    |            768 |     0.998 |  0.963 | 0.980 |    0.555 |
| V2    |            640 |     0.998 |  0.963 | 0.983 |    0.606 |
| V2    |            768 |     0.997 |  0.963 | 0.965 |    0.617 |
| V3    |            640 |     0.997 |  0.963 | 0.965 |    0.594 |
| V3    |            768 |     0.996 |  0.963 | 0.965 |    0.649 |

V3 achieved the highest mAP50-95 on the provided validation split.  
However, stronger validation performance did not consistently translate  
into better real-match video detection.

## Final Model Selection

The submitted checkpoint is V1, trained for 10 epochs and evaluated  
at an inference resolution of 640 with a confidence threshold of 0.25.

V1 was preferred in a qualitative comparison of the match video.  
It produced fewer apparent false detections, although missed  
detections remained a limitation.

The video was used for visual comparison, so it should not be  
interpreted as an untouched independent test after model selection.

## Error Analysis

The main observed limitations were:

- Missed small and partially occluded volleyballs.
- False detections of spectators and other rounded objects.
- Detection instability in complex match scenes.
- Limited generalization to different camera angles and backgrounds.

The provided video has no verified ground-truth bounding boxes.  
Prediction counts and confidence scores therefore do not represent accuracy.

Future work could investigate more diverse training data,  
hard negative samples, and temporal tracking.

## Run the Application

Follow the original tutorial's environment setup instructions.

Place the supplied volleyball evaluation video at:

`data/validation/volleyball/volleyball-720p.mp4`

Run:

```bash
python validate_video.py \
  --target volleyball \
  --model submission/v1/weights/last.pt \
  --source data/validation/volleyball/volleyball-720p.mp4 \
  --output outputs/volleyball-demo \
  --imgsz 640 \
  --conf 0.25
```

## Attribution and Learning Process

Starter project: [PolyU FENG AI & Robotics Club](https://github.com/PolyU-FENG-AI-Robotics-Club/yolo-car-volleyball-tutorial).

Evaluation video: Shev123, [Wikimedia Commons](https://commons.wikimedia.org/wiki/File:Paris_Volley_-_Chaumont,_18_February_2014_-_26.webm), CC0 1.0.

ChatGPT assisted with code development, debugging, experiment analysis,  
and documentation. Training and video evaluation were conducted locally.

## Reproduce Training

Download the specified Roboflow dataset into
`data/volleyball-training/`, then copy the provided configuration:

```bash
cp submission/dataset/data.yaml data/volleyball-training/data.yaml
```

Reproduce the selected baseline configuration:

```bash
python train_volleyball.py --preset v1 --device mps
```

Presets `v0`, `v1`, `v2`, and `v3` are available.
Use `--device cpu` on computers without Apple MPS.

Experiments were conducted with Python 3.10.22,
PyTorch 2.6.0 and Ultralytics 8.4.123.
Results may vary across hardware and software versions.
