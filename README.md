# YOLOv8 Quality Inspector: Steel Surface Defect Detection

**Problem:** checking steel surfaces by eye is slow, tiring and inconsistent, and a missed defect is expensive once the steel has been shipped.

Upload an image of hot-rolled steel. A YOLOv8 model marks each defect, counts them by type and returns PASS or FAIL at a confidence threshold you choose. Use it as a web app or through an API. Every inspection is logged.

**Live demo:** https://huggingface.co/spaces/asadehsan/yolov8-quality-inspector

**Result:** mAP@50 of **0.736** on 179 test images, with no known overlap between test and training steel. It is strong on patches and weak on crazing: see [Results](#results).

## Business Value

Surface inspection decides whether steel is shipped, reworked or scrapped. A model like this could screen images first, so that inspectors spend their time on the doubtful ones, and the log gives a record of what was found and when. The adjustable threshold matters because a missed defect and a false alarm rarely cost the same. No savings are claimed: nothing has been measured on a production line.

## Architecture

```mermaid
flowchart TD
    subgraph Training
        N[NEU-DET archive] --> O[Overlap scan: finds images of the same steel]
        O --> P[Prepare: VOC to YOLO labels, 80/10/10 split by group]
        P --> C[Colab GPU: YOLOv8n, 50 epochs]
        C <--> G[(Google Drive: checkpoints and metrics)]
        C --> B[best.pt]
    end
    subgraph Inspection
        U[Browser] --> A[Gradio app]
        X[Other software] --> F[FastAPI: /inspect, /health]
        A --> S[Service: checks the image, times and logs]
        F --> S
        S --> D[Detector: CPU or ZeroGPU]
        D --> V{Defect at or above the threshold?}
        V -->|yes| FAIL
        V -->|no| PASS
        S --> L[(SQLite log)]
        L --> H[History tab: own inspections only]
    end
    B -.-> D
```

1. The **service** accepts JPG, PNG, BMP and WebP up to 10 MB and 25 megapixels, whatever the file is called.
2. The **detector** runs on a CPU. On a Hugging Face ZeroGPU Space it asks for the shared GPU, and uses the CPU if the visitor's GPU quota is used up.
3. One defect at or above the threshold is enough for **FAIL**.
4. Each inspection is **logged**: time, file name, defects with their confidence, threshold and verdict. Images are not stored in the log.
5. Without a trained model, the app and API say so. They never return a made-up result.

## Dataset: the same steel appears in many images

NEU-DET has 1,800 grayscale images of 200 x 200 pixels, 300 for each of six defects: crazing, inclusion, patches, pitted surface, rolled-in scale and scratches.

It has no official split, and a plain random split is misleading. Many of the images are **overlapping crops of the same piece of steel**, some of them rotated, so a model could be tested on steel it was trained on. `scripts/find_overlaps.py` compares the surface texture of all image pairs at every shift, rotation and mirror image:

| Check | Result |
|---|---|
| Identical images | 1 (`patches_105` is a copy of `patches_101`), removed |
| Related pairs (at least 20% shared area) | 2,228 |
| Images with at least one relative | 1,332 of 1,799 |
| Pairs that link two different classes | 0 |
| Related pairs separated by the final split | 0 |

The limit is deliberately cautious. In samples checked by eye, the stronger matches were the same steel, while the weaker ones also included look-alikes such as straight scratches. Related images always go into the same split:

| Split | Images | Labelled defects |
|---|---|---|
| Train | 1,440 | 3,378 |
| Validation | 180 | 402 |
| Test | 179 | 403 |

Every split has the same number of images per class, give or take one. Because of this stricter split, results here should not be compared directly with papers that split NEU-DET at random.

## Results

YOLOv8n, 50 epochs at 640 pixels on a Colab Tesla T4, trained on 26 December 2026. Measured on the test set, which was not used for training or for choosing the best epoch. Running the same weights again on a laptop CPU gave the same scores.

| Measure (test set: 179 images, 403 defects) | Result |
|---|---|
| mAP@50 | **0.736** |
| mAP@50-95 | 0.414 |
| Precision | 0.678 |
| Recall | 0.702 |

| Class | Test defects | Precision | Recall | mAP@50 |
|---|---|---|---|---|
| patches | 73 | 0.744 | 0.945 | 0.934 |
| scratches | 63 | 0.740 | 0.814 | 0.857 |
| inclusion | 74 | 0.701 | 0.797 | 0.777 |
| pitted_surface | 53 | 0.766 | 0.617 | 0.726 |
| rolled-in_scale | 68 | 0.528 | 0.577 | 0.639 |
| crazing | 72 | 0.591 | 0.463 | 0.482 |

Precision and recall are given at the confidence where their balance (F1) is best, which is how Ultralytics reports them.

**What the app does at its default threshold of 0.25:**

- **Images:** 172 of 179 defective images get a FAIL. 7 are wrongly passed: 4 with crazing and 3 with rolled-in scale. This is easier than finding every defect, because one box is enough to fail an image.
- **Defects:** 280 of 403 labelled defects are found (69%), 122 are missed and 1 gets the wrong type.
- **False alarms:** 126 of the 407 boxes drawn do not match a labelled defect.

![Confusion matrix at a confidence of 0.25](reports/charts/confusion_matrix.svg)

The model rarely confuses one defect type with another. Its errors are missed defects and extra boxes, mostly for crazing and rolled-in scale, which are faint and have no clear edges.

More: [precision-recall curve](reports/charts/pr_curve.svg), [F1 curve](reports/charts/f1_curve.svg), [normalised confusion matrix](reports/charts/confusion_matrix_normalized.svg), [all metrics](reports/metrics.json), [training log](reports/training_log.csv).

The automated tests use a stand-in for the model. They check the code (verdicts, logging, validation, label conversion, splits), not how well defects are found.

## Limitations

- **Crazing is unreliable.** Fewer than half of the crazing defects are found at the default threshold (32 of 72), so the model should not be used alone where crazing matters.
- **PASS is not validated.** Every NEU-DET image has a defect, so false alarms on good steel cannot be measured. A PASS means "no known defect above the threshold", not "good steel".
- Only six defect types of hot-rolled steel are known to the model. It will miss others, and photos of anything else give meaningless results.
- The images are small lab-style crops. Real lines have other cameras, lighting, speeds and scales, so it would need testing and retraining on local images.
- The validation and test sets have about 30 images per class, so per-class results are uncertain. The model was trained once, with one split and one random seed.
- The overlap scan covers shared areas of 20% or more. Smaller overlaps, or images of the same plate that do not overlap, cannot be ruled out.
- Grouping has a price: one group of 205 linked scratch images sits entirely in the training set, so scratches in the test set come from the other 95.
- Labels are used as published. Only repeated boxes were removed.
- The default threshold of 0.25 is the YOLO default and is not tuned to any cost of errors.
- History is tied to one browser, not a login. The app owner can read the whole log, and on free hosting it is lost at each restart.
- The API has no login or rate limit. Add both before exposing it to a network.

## Run locally

Needs Python 3.12.

```bash
git clone https://github.com/asadehsan11/yolov8-quality-inspector.git
cd yolov8-quality-inspector
py -3.12 -m venv venv
venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

Copy your trained `best.pt` into `models/`. Weights are not part of this repository. Then start the app:

```bash
python app.py
```

Or the API, with interactive documentation at http://127.0.0.1:8000/docs:

```bash
uvicorn api:app
curl -F "file=@plate.jpg" -F "confidence=0.4" http://127.0.0.1:8000/inspect
```

Run the tests (no model, dataset or GPU needed):

```bash
pip install -r requirements-dev.txt
pytest
```

`requirements.txt` is a full lock file. To change a dependency, edit `requirements.in` and run the command at the top of that file.

## Train the model

1. Download NEU-DET from the link on the [official page](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm) and save it as `data/raw/NEU-DET.zip`.
2. Run `python scripts/prepare_dataset.py data/raw/NEU-DET.zip`. It writes `data/neu-det-yolo.zip`. The slow overlap scan is already done: its result is in `data/overlap_pairs.csv`.
3. Open `notebooks/train_colab.ipynb` in Google Colab with a T4 GPU, choose **Run all** and upload the zip when asked. Checkpoints go to your Google Drive, and running it again after a disconnect continues the training.
4. Copy `best.pt` into `models/`, and the contents of `results_for_repo.zip` into `reports/`.

## Deploy on Hugging Face Spaces (ZeroGPU)

1. Create a Gradio Space with **ZeroGPU** hardware.
2. Upload `app.py`, `requirements.txt`, `src/`, `assets/`, your `models/best.pt`, and `huggingface/README.md` as the Space's `README.md`.

The versions are chosen for ZeroGPU: Python 3.12.12 and PyTorch 2.13.0 are on its [supported list](https://huggingface.co/docs/hub/spaces-zerogpu) (checked on 26 December 2026).

## Dataset credit

NEU surface defect database by Kechen Song and Yunhui Yan, Northeastern University, Shenyang, China ([official page](https://faculty.neu.edu.cn/songkc/en/zdylm/263265/list/index.htm)). The authors ask users to cite:

- K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for hot-rolled steel strip surface defects," *Applied Surface Science*, vol. 285, pp. 858-864, 2013.
- Y. He, K. Song, Q. Meng and Y. Yan, "An End-to-end Steel Surface Defect Detection Approach via Fusing Multiple Hierarchical Features," *IEEE Transactions on Instrumentation and Measurement*, vol. 69, no. 4, pp. 1493-1504, 2020.
- Y. Bao, K. Song, J. Liu, Y. Wang, Y. Yan, H. Yu and X. Li, "Triplet-Graph Reasoning Network for Few-shot Metal Generic Surface Defect Segmentation," *IEEE Transactions on Instrumentation and Measurement*, vol. 70, 2021.

The official page states **no licence**. This repository therefore contains no NEU-DET images or labels, only a list of file names that overlap. Ask the authors before any commercial use.

## Licence

This project is licensed under [AGPL-3.0](LICENSE), because it is built on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is AGPL-3.0. If you offer a modified version over a network, you must share its source code. Closed-source commercial use needs an [Ultralytics Enterprise licence](https://www.ultralytics.com/license).

## Tech stack

Python, Ultralytics YOLOv8, PyTorch, Gradio, FastAPI, Pydantic, SQLite, Google Colab, Hugging Face ZeroGPU.

---
Built by [Asad Ehsan](https://github.com/asadehsan11)
