---
title: YOLOv8 Quality Inspector
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
license: agpl-3.0
short_description: Finds surface defects on steel images
---

# YOLOv8 Quality Inspector

Upload a close-up of hot-rolled steel. The model marks the defects it finds and gives a PASS or FAIL.

A demo, not a certified inspection system. The training data has no defect-free images, so a PASS only means that no known defect was found above the threshold.

Source code, results and limitations: [GitHub](https://github.com/asadehsan11/yolov8-quality-inspector). Built by [Asad Ehsan](https://github.com/asadehsan11). Trained on the NEU surface defect database by Kechen Song and Yunhui Yan, Northeastern University (China). Uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) under AGPL-3.0.
