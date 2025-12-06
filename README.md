# HCI Project: EduPulse

**Author:** Wenxiao Xiong

This project provides scripts for detecting and visualizing face gaze and mobile phone usage in both single images and videos. It is built upon MediaPipe, YOLOv8, and SixDRepNet.

## Environment Setup

Requires Python 3.9+ (Python 3.10 is recommended).

```bash
conda create -n edupulse python=3.10
conda activate edupulse
```

First, install the PyTorch version that matches your CUDA version. For example, for CUDA 11.8:

```bash
pip install torch torchvision --index-url [https://download.pytorch.org/whl/cu118](https://download.pytorch.org/whl/cu118)
```

Then, install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## Model Files

- **YOLO:** `yolov8n.pt` is already provided.
- **SixDRepNet:** Download `6DRepNet_300W_LP_AFLW2000.pth` from the official [SixDRepNet repository](https://drive.google.com/drive/folders/1V1pCV0BEW3mD-B9MogGrz_P91UhTtuE_) (or source) and place it in `models/6DRepNet_300W_LP_AFLW2000.pth`.

## Directory Structure

- `edupulse_single_image.py`: Entry point for single image detection and visualization.
- `edupulse_video.py`: Entry point for video/webcam detection and visualization.
- `images/`, `videos/`: Example input directories.
- `viz_images/`, `viz_videos/`: Example output directories.

## Quick Start

### Single Image

```bash
python edupulse_single_image.py --img images/[input_name].jpg --output viz_images/[output_name].jpg
```

### Video

**Local Video:**

```bash
python edupulse_video.py --source videos/[input_name].mp4 --output viz_videos/[output_name].mp4 --sample-every 1 --phone-conf 0.25 --yolo-device cuda:0 --rotate 270
```

**Webcam (Default is 0):**

```bash
python edupulse_video.py --source 0
```

**Parameters:**

- `--sample-every`: Inference interval in frames (default: 2; higher is faster).
- `--phone-conf`: Confidence threshold for phone detection (default: 0.25).
- `--yolo-device`: Device selection, e.g., `cuda:0` or `cpu`.
- `--no-half`: Disable YOLO FP16 mode.
- `--rotate`: Rotate input video (options: 0, 90, 180, 270).

**Batch Video Processing**

```bash
python edupulse_video.py --source-dir videos --output-dir viz_videos
```

- `--source-dir`: Input directory containing videos.
- `--output-dir`: Output directory. If unspecified, results will be displayed but not saved.
- *Note:* Use `--output` for single video mode.

## Results

The output image/video will visualize: Face pose axes, Eye openness status, Bounding boxes for phones/hands, A composite Attention Bar (A)

Press `q` or `Esc` to exit the video window.

## GPU Usage Tips

1. Ensure you have installed PyTorch for your specific CUDA version *before* running `pip install -r requirements.txt`.
2. Set `--yolo-device` to `cuda:0` (or your specific GPU ID) when running.
3. **FP16:** YOLO FP16 is enabled by default. If you encounter compatibility issues with your GPU or driver, add the `--no-half` flag.
4. **Performance:** For faster performance, increase the `--sample-every` value to reduce the inference frequency.

## FAQ / Troubleshooting

**Headless Environment/Server:** If running without a display, the script will skip `cv2.imshow` and only save the output. Alternatively, view files via a notebook.

**Missing `yolov8n.pt` or `6DRepNet_300W_LP_AFLW2000.pth`:** Please refer to the Model Files section to download and place them in the correct locations.

**Low Performance:** Try using a lower input resolution or increase the `--sample-every` parameter.