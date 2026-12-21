# Third-party components

PickPerfect uses the following components. Their licences allow commercial use;
the notices below must ship with the app.

| Component | Use | Licence |
|---|---|---|
| OpenCV (opencv-python-headless) | image processing | Apache 2.0 |
| LibRaw via rawpy | reading RAW files | LibRaw: LGPL 2.1 / CDDL 1.0; rawpy: MIT |
| NumPy | numerics | BSD 3-Clause |
| Pillow | JPEG/TIFF/PNG reading | MIT-CMU (HPND) |
| ExifRead | capture times | BSD 3-Clause |
| ONNX Runtime (+ DirectML) | running AI models | MIT |
| MediaPipe + Face Landmarker model | blink, smile, eye landmarks | Apache 2.0 |
| YuNet face detector (OpenCV Zoo) | finding faces | MIT |
| DINOv2-small (Meta), ONNX export by onnx-community | duplicates and bursts | Apache 2.0 |
| SigLIP 2 base (Google), ONNX export by onnx-community | learning your style | Apache 2.0 |
| SigLIP 2 base text encoder and tokenizer (Google), ONNX export by onnx-community | understanding your reasons in words | Apache 2.0 |
| Hugging Face Tokenizers | reading your reasons | Apache 2.0 |
| SFace face recognition (OpenCV Zoo) | grouping photos by person when arranging | Apache 2.0 |
| RetinaFace ResNet-50 (biubug6/Pytorch_Retinaface), ONNX export | small faces | MIT |
| RF-DETR base (Roboflow), ONNX export by onnx-community | main subject when there is no face | Apache 2.0 |
| pi-heif (decode only, no encoder) | reading HEIC / HEIF / HIF photos | BSD 3-Clause |
| libheif, libde265 (inside pi-heif) | HEIC / HEIF decoding | LGPL 3.0 (dynamically linked DLLs, replaceable) |
| PySide6 / Qt 6 | app window | LGPL 3.0 (dynamically linked) |

Full licence texts are installed with the app, in the `_internal\licenses` folder of the install folder.
