<div align="center">

# WildTrack AI

### Wildlife Classification & Image Processing Workspace

A web application for exploring animal recognition across images, uploaded videos and live streams, with adjustable filters and interactive analytics.

[![English](https://img.shields.io/badge/Language-English-2563eb?style=for-the-badge)](README.md)
[![Vietnamese](https://img.shields.io/badge/Ngôn_ngữ-Tiếng_Việt-245c48?style=for-the-badge)](README.vi.md)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![ECharts](https://img.shields.io/badge/ECharts-AA344D?logo=apacheecharts&logoColor=white)

**University of Science, VNU-HCM · Digital Image and Video Processing · Lab 03**

[Overview](#overview) · [Features](#features) · [Gallery](#gallery) · [Architecture](#architecture) · [Quick Start](#quick-start) · [Evaluation](#evaluation) · [Documentation](#documentation)

</div>

---

## Overview

WildTrack combines image processing, animal region detection and species classification in one browser workspace. Users can compare original and filtered images, inspect sampled video frames, connect to wildlife cameras and export results for analysis.

The application serves one active model, **WildTrack Vision**. MegaDetector proposes animal regions and ConvNeXt Tiny classifies each crop. For a scene with multiple animals, the highest-confidence accepted region supplies the image label.

## Features

| Workspace | Capabilities |
| --- | --- |
| **Image Lab** | JPG and PNG input, filters, bounding boxes, original and filtered predictions, downloadable images and JSON |
| **Video Lab** | Continuous MP4 playback, one sampled frame per second, immediate frame previews, queued classification and manual classification after filtering |
| **Live Stream** | Public YouTube, HTTP, HTTPS and RTSP sources, recent classified frames, snapshots and frame adjustments |
| **Analytics** | Backend observations, run and branch filters, probability charts, timelines, confusion matrix, PNG and SVG charts, CSV and JSON exports |

The demo library contains 16 images, 8 short videos and 9 stream presets. Source and license information for bundled samples is stored in [the sample manifest](web/samples/manifest.json). Stream availability changes over time.

## Gallery

### Image classification

Focused captures of classification output and animal regions, rather than full-page screenshots. These captures were taken from the app using the bundled tiger sample.

<table>
<tr><th width="50%">Prediction results</th><th width="50%">Original and processed images</th></tr>
<tr>
<td><a href="docs/images/image-results.png"><img src="docs/images/image-results.png" width="440" alt="Tiger prediction results"></a></td>
<td><a href="docs/images/image-compare.png"><img src="docs/images/image-compare.png" width="440" alt="Tiger images with animal bounding boxes"></a></td>
</tr>
</table>

### Video and livestream demos

Animated previews open the MP4 recordings when clicked. The livestream recording was supplied by the project author and shows the Tembe wildlife camera with animal detections. The video recording shows playback and sampled frames in the application.

<table>
<tr><th width="50%">Video Lab</th><th width="50%">Live Stream</th></tr>
<tr>
<td><a href="docs/images/video-demo.mp4"><img src="docs/images/video-demo.gif" width="440" alt="Video playback and frame classification demonstration"></a></td>
<td><a href="docs/images/livestream-user.mp4"><img src="docs/images/livestream-user.gif" width="440" alt="Tembe wildlife livestream with detection boxes"></a></td>
</tr>
<tr><td><a href="docs/images/video-demo.mp4">Watch video demo</a></td><td><a href="docs/images/livestream-user.mp4">Watch livestream demo</a></td></tr>
</table>

### Model evaluation charts

<table>
<tr><th width="50%">Precision, recall and F1</th><th width="50%">Confusion matrix</th></tr>
<tr>
<td><a href="docs/images/chart-quality.png"><img src="docs/images/chart-quality.png" width="440" alt="Per-class validation metrics"></a></td>
<td><a href="docs/images/chart-confusion.png"><img src="docs/images/chart-confusion.png" width="440" alt="Validation confusion matrix"></a></td>
</tr>
</table>

Click a still image to view its full resolution. Confidence values in the demos are model predictions and do not measure accuracy on new inputs.

## Architecture

```mermaid
flowchart LR
    A[Image or sampled frame] --> B[Filters and preprocessing]
    B --> C[MegaDetector animal proposals]
    C --> D[Animal crops]
    C --> E[No detection]
    D --> F[ConvNeXt Tiny]
    F --> G[Species or Unknown]
    G --> H[Highest-confidence image label]
    H --> I[FastAPI and SQLite]
    E --> I
    I --> J[Browser and interactive charts]
```

**Backend** uses FastAPI, PyTorch, torchvision, Ultralytics, OpenCV and Pillow. **Frontend** uses HTML, CSS, JavaScript and Apache ECharts. FastAPI serves both the UI and REST endpoints on the same origin.

The current classifier uses a frozen ImageNet ConvNeXt Tiny backbone with a trained 19-output head. Its Unknown logit was calibrated on validation data. Crops use 224 × 224 letterbox preprocessing and ImageNet normalization.

**Target classes:** `antelope`, `camel`, `cheetah`, `crocodile`, `deer`, `dolphin`, `elephant`, `giraffe`, `leopard`, `lion`, `lizard`, `monkey`, `penguin`, `rabbit`, `snake`, `squirrel`, `tiger`, `whale`.

`Unknown` is a rejection label. A scene without suitable detector proposals returns a separate no-detection result.

## Quick Start

### 1. Install dependencies

Run these commands in PowerShell from the project root. Python and an internet connection are required. Some YouTube sources also require Node.js for yt-dlp JavaScript processing.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\run.ps1 setup
```

For GPU execution, install a PyTorch build compatible with the machine's CUDA environment.

### 2. Add local model weights

Model weights are excluded from the current repository. Copy the project's accepted weights from the team's separate backup into these paths.

```text
models/
├── wildtrack-vision.pt
└── detection/
    └── MDV6-yolov10-e-1280.pt
```

[scene_selection.json](models/scene_selection.json) contains the expected paths and SHA256 values. [acceptance.json](models/acceptance.json) contains the model acceptance record. The app verifies these weights during loading. Without weights, image filtering remains available but inference cannot run.

### 3. Start the server

```powershell
.\run.ps1
```

Open **http://127.0.0.1:8502**. Stop the server with `Ctrl + C`. If the port is occupied, run `.\run.ps1 app --port 8503` and open port 8503 instead.

Development reload restarts the backend when Python files change and refreshes the page when UI assets change. Active video and live sessions may end during reload.

## Evaluation

| Metric | Result | Scope |
| --- | --- | --- |
| Accuracy | 96.7% | 329 validation crops |
| Macro F1 | 0.968 | 18 target classes on validation |
| Correct localization and classification | 54 / 72 | Full-scene validation images |

These values come from [the stored model report](models/model_report.json). Validation was reused for model selection and calibration, so these are not independent test results. Wildlife streams, distant animals, unfamiliar species and complex scenes can perform differently.

Video frames are captured once per second of playback. Inference may be slower and continue after playback ends. Live streams sample frames according to available processing capacity. Overlays are displayed only when the prediction remains close enough to playback time.

## Project Structure

```text
src/wildtrack/       API, analytics, classification, processing and dataset tools
web/                Browser UI, charts and bundled sample media
models/             Model metadata and local weights
configs/            Dataset configuration
kaggle_job/         Training and evaluation experiments
notebooks/          Dataset preparation notebook
tests/              Python tests and browser checks
tools/              Sample preparation utilities
docs/               Architecture notes and demo assets
run.ps1             Setup, server and test commands
```

`app/` contains an earlier Streamlit prototype. The current web application is served from `web/` by FastAPI.

## Testing

```powershell
.\run.ps1 test
```

The browser sampling check requires Playwright, Chrome and the server on port 8502.

```powershell
.\.venv\Scripts\python.exe tests/browser_video_sampling.py
```

## Documentation

- [Vietnamese README](README.vi.md)
- [Application architecture](docs/README.md)
- [Sample media sources](web/samples/manifest.json)
- [Model report](models/model_report.json)
- [Model selection](models/scene_selection.json)

Local analysis history is stored in `data/analytics/wildtrack.sqlite3`. Datasets, generated results and model weights are ignored by Git. The `plan`, `download`, `review`, `finalize`, `train` and `evaluate` tasks require their corresponding local datasets and metadata. Kaggle experiments do not automatically replace the app's selected model.
