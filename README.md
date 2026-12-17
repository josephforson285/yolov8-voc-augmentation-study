# Does augmentation matter? YOLOv8 on Pascal VOC 2012

Two YOLOv8m object detectors trained on the same five classes of Pascal VOC 2012 (cat, horse, car, dog, bird), one with data augmentation and one without, to measure what augmentation contributes.

**Result:** turning on mosaic, colour jitter and horizontal flip raised mAP@50 from 0.758 to 0.801 and mAP@50:95 from 0.556 to 0.609 after 20 epochs.

| | | | |
|---|---|---|---|
| ![Car detections](figures/pred_car.png) | ![Dog detection](figures/pred_dog.png) | ![Cat detection](figures/pred_cat.png) | ![Bird detection](figures/pred_bird.jpg) |

Group project for *Introduction to Neural Networks* at AIMS Rwanda, March 2026. Read the [report](docs/report.pdf) (3 pages), the [slides](docs/presentation.pdf) or the [notebook](notebooks/yolov8_voc_augmentation.ipynb).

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

## Authors

Group 10: Peter Kayode, Kenny Lalatiana, Joseph Forson and Patrick John.

## References

- A. F. Rasheed and M. Zarkoosh, "Optimized YOLOv8 for multi-scale object detection," *Journal of Real-Time Image Processing*, 22(1), 2025.
- [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)
- [The PASCAL Visual Object Classes Challenge 2012](http://host.robots.ox.ac.uk/pascal/VOC/voc2012/)
