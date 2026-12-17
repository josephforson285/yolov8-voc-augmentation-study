# Does augmentation matter? YOLOv8 on Pascal VOC 2012

A **computer vision** project on **object detection**: finding each object in an image, drawing a box around it and naming its class.

Two YOLOv8m object detectors trained on the same five classes of Pascal VOC 2012 (cat, horse, car, dog, bird), one with data augmentation and one without, to measure what augmentation contributes.

**Result:** turning on mosaic, colour jitter and horizontal flip raised mAP@50 from 0.758 to 0.801 and mAP@50:95 from 0.556 to 0.609 after 20 epochs.

| | | | |
|---|---|---|---|
| ![Car detections](figures/pred_car.png) | ![Dog detection](figures/pred_dog.png) | ![Cat detection](figures/pred_cat.png) | ![Bird detection](figures/pred_bird.jpg) |

Group project for *Introduction to Neural Networks* at AIMS Rwanda, March 2026. Read the [report](docs/report.pdf) (3 pages), the [slides](docs/presentation.pdf) or the [notebook](notebooks/yolov8_voc_augmentation.ipynb).

**Computer vision topics covered:** image dataset preparation, transfer learning from COCO weights, image augmentation, and detection metrics (mAP, precision–recall curves, confusion matrix).

## Experiment

Both models start from COCO-pretrained `yolov8m.pt` and train for 20 epochs at 640×640 with batch size 16. Only these settings differ:

| Setting | Model A | Model B |
|---|---:|---:|
| Mosaic | 1.0 | 0.0 |
| HSV hue / saturation / brightness | 0.015 / 0.7 / 0.4 | 0 / 0 / 0 |
| Horizontal flip | 0.5 | 0.0 |

Other Ultralytics augmentation defaults, such as random scaling and translation, were not changed. Model B is therefore "without these three augmentations" rather than strictly augmentation-free.

### Data

Images with none of the five classes were removed, leaving 3,948 for training and 1,020 for validation.

| Class | Training objects | Share |
|---|---:|---:|
| car | 1,988 | 33.6% |
| dog | 1,234 | 20.8% |
| bird | 1,056 | 17.8% |
| cat | 1,034 | 17.5% |
| horse | 611 | 10.3% |
| **Total** | **5,923** | |

Most validation objects are large: 78.8% large, 18.3% medium and 2.8% small, using COCO size thresholds at 640×640.

## Results

Validation set, 1,020 images and 1,517 objects:

| Metric | Model A (augmented) | Model B | Difference |
|---|---:|---:|---:|
| mAP@50 | **0.8010** | 0.7582 | +0.0428 |
| mAP@50:95 | **0.6087** | 0.5560 | +0.0527 |
| Precision | **0.8149** | 0.7743 | +0.0406 |
| Recall | **0.7211** | 0.6862 | +0.0349 |

Values vary slightly in the third or fourth decimal place between the notebook, report and slides because evaluation was run on more than one machine.

Model A, AP@50 by class:

| cat | dog | horse | car | bird |
|---:|---:|---:|---:|---:|
| 0.869 | 0.816 | 0.810 | 0.796 | 0.713 |

Having more training examples did not guarantee a better score: car has the most objects but ranks fourth.

| Confusion matrix (Model A) | Precision–recall (Model A) |
|---|---|
| ![Confusion matrix](figures/confusion_matrix.png) | ![Precision-recall curve](figures/pr_curve.png) |

## Known issues

- **The results by object size are not valid.** The notebook, report and slides show F1 near zero for every size, including large objects, which contradicts the 0.80 mAP. The cause is a coordinate mismatch in `eval_by_size`: ground-truth boxes are scaled to 640×640, while `box.xywh` returns predictions in original image pixels (typically 500×375), so the boxes do not line up. Using `box.xywhn` multiplied by `IMG_SIZE` puts both in the same space. This has not been re-run, so ignore the size table and the conclusions drawn from it. The overall and per-class results come from Ultralytics' own validator and are not affected.
- **The report's class table has the wrong total and percentages.** The object counts are right; the table above has the corrected figures.
- **Model C has no results.** Section I of the notebook defines a YOLOv8 variant without the small-object head, following Rasheed and Zarkoosh, but contains no training output. Statements about its speed and accuracy are expectations, not measurements.
- **One run per model.** With a single training run each, the differences have no error bars.

## Running the notebook

A CUDA GPU is needed for training; the original runs used a Tesla T4 on Google Colab.

```bash
git clone https://github.com/josephforson285/yolov8-voc-augmentation-study.git
cd yolov8-voc-augmentation-study
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
mkdir -p notebooks/content
jupyter notebook notebooks/yolov8_voc_augmentation.ipynb
```

Before running:

1. Export Pascal VOC 2012 from [Roboflow Public Datasets](https://public.roboflow.com/object-detection/pascal-voc-2012) in YOLOv8 format and replace `YOUR_ROBOFLOW_DOWNLOAD_URL` in section B with your download link.
2. Check the paths. The notebook was moved between Colab and local machines, so it mixes `content/...` and `/content/...`. The evaluation cells expect weights in `content/runs/detect/`, while Ultralytics may save them elsewhere.

The dataset and trained weights are not included. The notebook keeps its saved outputs, so you can read it without running it.

## Repository

```
├── notebooks/yolov8_voc_augmentation.ipynb   data preparation, training, evaluation
├── docs/report.pdf                           written report
├── docs/presentation.pdf                     slides
├── figures/                                  images used in this README
└── requirements.txt
```

## Authors

Group 10: Peter Kayode, Kenny Lalatiana, Joseph Forson and Patrick John.

## References

- A. F. Rasheed and M. Zarkoosh, "Optimized YOLOv8 for multi-scale object detection," *Journal of Real-Time Image Processing*, 22(1), 2025.
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)
- [The PASCAL Visual Object Classes Challenge 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/)
