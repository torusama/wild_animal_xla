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
    A[Image / video frame / livestream] --> B[RGB input]
    B --> C[Original branch]
    B --> D[Color / geometry / smoothing]
    C --> E[MegaDetector animal regions]
    D --> F[Processed branch]
    F --> E
    E --> G[Animal crops]
    E --> H[No detection]
    G --> I[ConvNeXt Tiny: 18 species + Unknown]
    I --> J[Highest-confidence accepted region]
    J --> K[FastAPI: predictions and timing]
    H --> K
    K --> L[Browser: side-by-side images and probability charts]
    K --> M[SQLite analytics / image, video and data export]
```

**Backend** uses FastAPI, PyTorch, torchvision, Ultralytics, OpenCV and Pillow. **Frontend** uses HTML, CSS, JavaScript and Apache ECharts. FastAPI serves both the UI and REST endpoints on the same origin.

The current classifier uses a frozen ImageNet ConvNeXt Tiny backbone with a trained 19-output head. Its Unknown logit was calibrated on validation data. Crops use 224 × 224 letterbox preprocessing and ImageNet normalization.

**Target classes:** `antelope`, `camel`, `cheetah`, `crocodile`, `deer`, `dolphin`, `elephant`, `giraffe`, `leopard`, `lion`, `lizard`, `monkey`, `penguin`, `rabbit`, `snake`, `squirrel`, `tiger`, `whale`.

`Unknown` is a rejection label. A scene without suitable detector proposals returns a separate no-detection result.

Image processing and AI prediction can run independently or as a combined comparison. For color and smoothing edits, the comparison may reuse original-image boxes and reclassify the edited pixels. Geometry edits rerun detection. Brightness, contrast, logarithm and grayscale CDF equalization use the Lab01 formulas; signed brightness arithmetic supports darkening. Geometry and smoothing use OpenCV.

## Quick Start

Requires Python 3.11+ on Windows and internet access for the first run. From the repository root:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

The launcher creates `.venv` if needed and checks installed packages offline with pip, including versions and transitive dependencies from [requirements.txt](requirements.txt). It skips installation when everything is satisfied; otherwise pip installs missing or incompatible packages and reuses compatible ones. No previous installation stamp is required. Server startup restores missing or incorrect weights and demo media from public Kaggle datasets, verifying SHA256 before use:

| Asset | Source | Pinned version |
| --- | --- | --- |
| ConvNeXt classifier and MegaDetector, about 228 MiB | [Model weights](https://www.kaggle.com/datasets/vtan2405/wildtrack-ai-lab03-model-weights) | 1 |
| 16 images, 8 videos and 8 posters, about 8.7 MiB | [Demo media](https://www.kaggle.com/datasets/vtan2405/wildtrack-ai-lab03-demo-media) | 2 |

Kaggle login is not required for these public assets. Valid local files are reused on later starts. The training dataset is not downloaded when the web starts. YouTube livestream URLs remain in `web/samples.js` and connect directly to their sources.

Wait for **Application startup complete**, then open **http://127.0.0.1:8502**. Installing PyTorch and other dependencies on the first run can take several minutes. `Installing collected packages` means installation is still running; `Using cached` reuses a download but still needs to unpack/install it. If interrupted, rerun the same command to install remaining packages. A new clone or extracted source directory needs its own initial installation because `.venv` is excluded from Git. Packages installed in another Python environment are separate.

Stop with `Ctrl + C`. Use `.\run.ps1 app --port 8503` to select another port. Some YouTube sources need a separately installed Node.js runtime. GPU execution requires a compatible PyTorch/CUDA installation.

Manual dependency installation uses the same file:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### PowerShell blocks `run.ps1` (unsigned script)

If `.\run.ps1` reports `cannot be loaded`, `is not digitally signed`, `running scripts is disabled`, or `PSSecurityException` / `UnauthorizedAccess`, PowerShell's execution policy has blocked the launcher before the application starts.

Open PowerShell in the folder containing `run.ps1` (the repository root, or `source` in the submitted archive). For a trusted downloaded copy, remove the file's download block and retry:

```powershell
Unblock-File -Path .\run.ps1
.\run.ps1
```

`Unblock-File` helps when `RemoteSigned` blocks a downloaded file; it does not change the execution policy. If the script is still blocked, use the Quick Start command to allow it for that PowerShell process:

```powershell
powershell -ExecutionPolicy Bypass -File .\run.ps1
```

To run other `.\run.ps1` commands directly in the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\run.ps1 app --port 8503
```

These process settings expire when the respective PowerShell process closes and do not require administrator access. If school-managed policy still blocks execution, run `Get-ExecutionPolicy -List` and ask the administrator about `MachinePolicy` / `UserPolicy`, which take precedence. See Microsoft's [execution policy documentation](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.core/about/about_execution_policies/) and [Unblock-File reference](https://learn.microsoft.com/en-us/powershell/module/microsoft.powershell.utility/unblock-file/).

## Training and Dataset

The current model was trained in the public [WildTrack ConvNeXt Open Pilot notebook on Kaggle](https://www.kaggle.com/code/vtan2405/wildtrack-convnext-open-pilot). The local training source is [train_convnext_probe.py](kaggle_job/train_convnext_probe.py); [calibrate_convnext_unknown.py](kaggle_job/calibrate_convnext_unknown.py) applies the subsequent Unknown-bias calibration.

The training pipeline uses reviewed Open Images data for 18 target classes, paired tight/context views, actual detector crops and reviewed Unknown examples:

| Dataset | Purpose |
| --- | --- |
| [Paired Context](https://www.kaggle.com/datasets/vtan2405/wild-animals-18-context-20261126) | 1,150 training source images and 329 validation source images |
| [Detector Crops](https://www.kaggle.com/datasets/vtan2405/wildtrack-detector-crops-20261126) | Accepted detector crops and source exclusions |
| [Reviewed Unknown](https://www.kaggle.com/datasets/vtan2405/wildtrack-reviewed-unknown-20261126) | Outside-species and background samples |
| [Diverse Unknown](https://www.kaggle.com/datasets/vtan2405/wildtrack-diverse-unknown-20261126) | Additional outside-species samples |

The training datasets retain their existing access permissions. [training_provenance.json](configs/training_provenance.json) records the model hash, training sources, notebook version and expected sample counts. Training runs in Kaggle; a local notebook is not required. There is no separate Kaggle notebook for downloading the selected dataset: [openimages_18_animals.py](src/wildtrack/openimages_18_animals.py) downloads the original candidates, [prepare_openimages_candidate.py](src/wildtrack/prepare_openimages_candidate.py) prepares them for review, and [prepare_context_pilot.py](kaggle_job/prepare_context_pilot.py) builds reviewed tight/context views. The backup command below restores the exact selected data without repeating candidate selection or automatically accepting labels.

The Python dataset command restores the accepted backup, verifies image hashes and split integrity, and exports the training-view manifest and counts:

```powershell
.\run.ps1 dataset --backup ..\submission\24127318_dataset_backup.zip
```

For data already restored, use `.\run.ps1 dataset`. Outputs are written to `results/dataset_current/`. The command preserves the original labels and split assignments. Seven source exclusions leave 1,143 tight and 1,143 context training views; the dataset also includes 68 training/22 validation detector crops and 283 training/126 validation Unknown examples. Multiple views of one source are not independent images.

Optional local retraining requires a GPU and restored training data:

```powershell
.\run.ps1 train --input-root data --output results/convnext_retrain
.\run.ps1 calibrate results/convnext_retrain/best.pt --output results/convnext_recalibration
```

Retraining does not automatically replace the selected web model.

## Evaluation

| Metric | Result | Scope |
| --- | --- | --- |
| Accuracy | 96.7% | 329 validation crops |
| Macro F1 | 0.968 | 18 target classes on validation |
| Correct localization and classification | 54 / 72 | Full-scene validation images |

Source: [stored model report](models/model_report.json). Validation was reused for model selection and calibration, so these are not independent test results. Confidence on a newly uploaded image is not an accuracy measurement. Distant animals, unfamiliar species and difficult scenes may perform differently.

Video playback captures one frame per second for queued inference. MP4 export processes every frame, optionally samples AI every 15 frames, and summarizes predictions in five-second windows. Exported MP4 files omit audio. Live preview and inference run at different rates; overlays are shown only while temporally aligned.

## Project Structure

```text
src/wildtrack/       API, analytics, classifiers, filters and dataset validation
web/                Browser UI, charts and sample catalog
models/             Model metadata and downloaded weights
configs/            Asset downloads and training provenance
kaggle_job/         Training and evaluation scripts
tests/              Python tests and browser checks
tools/              Sample preparation and archive utilities
docs/               Model evidence, validation records and demo recordings
requirements.txt    Shared dependencies
run.ps1             Setup, server, dataset and training commands
```

Runtime data and analysis history are stored locally in `data/`. Generated reports are stored in `results/`; weights and demo binaries are downloaded when needed. These generated assets are excluded from Git.

## Testing

After setup:

```powershell
.\run.ps1 samples
.\run.ps1 test
```

Browser checks require Chrome and a server on port 8502:

```powershell
.\.venv\Scripts\python.exe tests/browser_video_sampling.py
.\.venv\Scripts\python.exe tests/browser_video_export.py
```

## Documentation

- [Vietnamese README](README.vi.md)
- [Training provenance](configs/training_provenance.json)
- [Kaggle training notebook](https://www.kaggle.com/code/vtan2405/wildtrack-convnext-open-pilot)
- [Training configuration](docs/training/convnext_training_config.json)
- [Unknown calibration](docs/training/unknown_calibration.json)
- [Sample sources and licenses](web/samples/manifest.json)
- [Model report](models/model_report.json)
- [Model selection](models/scene_selection.json)
