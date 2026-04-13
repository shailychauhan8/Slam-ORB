# 🗺️ Visual SLAM — ORB Feature-Based Monocular SLAM

A complete, modular **Visual Simultaneous Localisation and Mapping (SLAM)** application built with Python, OpenCV ORB features, and real-time camera trajectory visualisation.

---

## 📸 What It Does

| Window | Description |
|--------|-------------|
| **Live View** | Real-time frame with ORB keypoints drawn and a HUD (FPS, matches, inliers, tracking status) |
| **Feature Matches** | Side-by-side view of matched ORB features between consecutive frames |
| **Camera Trajectory** | Live top-down 2-D map of estimated camera motion |

---

## 🗂️ Project Structure

```
Slam&ORB/
├── main.py              # Entry point + CLI argument parser
├── slam.py              # Pipeline orchestrator (main loop)
├── config.py            # ALL tunable parameters (one place)
├── detector.py          # ORB keypoint detection & descriptor extraction
├── matcher.py           # Feature matching (BFMatcher or FLANN)
├── motion_estimator.py  # Essential matrix / Homography pose estimation
├── trajectory.py        # Cumulative pose tracking + 2-D canvas render
├── video_source.py      # Unified webcam / video / image-sequence reader
└── requirements.txt     # Python dependencies
```

---

## ⚙️ Setup Instructions

### 1. Prerequisites

- **Python 3.10+** (3.11 recommended)
- A webcam **or** a video file / image sequence

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Important:** Install `opencv-contrib-python`, **not** plain `opencv-python`.  
> The contrib package is required for ORB features.

---

## 🚀 Running the Application

### Webcam (default)
```bash
python main.py
```

### Video file
```bash
python main.py --source path/to/video.mp4
```

### Image sequence (printf-style pattern)
```bash
python main.py --source frames/%04d.png
```

### Second webcam
```bash
python main.py --source 1
```

---

## 🎛️ CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--source` / `-s` | `0` (webcam) | Video source: device index, file, or pattern |
| `--method` / `-m` | `ESSENTIAL` | Motion method: `ESSENTIAL` or `HOMOGRAPHY` |
| `--matcher` | `BF` | Feature matcher: `BF` (Brute-Force) or `FLANN` |
| `--features` / `-f` | `3000` | Max ORB keypoints per frame |
| `--no-matches` | off | Hide the feature-match window |
| `--no-keypoints` | off | Hide keypoint circles on the live view |
| `--scale` | `1.0` | Scale factor for display windows (e.g. `0.75`) |

---

## ⌨️ Runtime Keyboard Shortcuts

| Key | Action |
|-----|--------|
| `q` or `ESC` | Quit |
| `r` | Reset trajectory |
| `s` | Save trajectory canvas to `trajectory_snapshot.png` |
| `p` | Pause / Resume |

---

## 🔬 Key Algorithm Steps

```
Frame k
   │
   ├─ Grayscale conversion
   │
   ├─ ORB Detection (keypoints + 256-bit binary descriptors)
   │
   ├─ Feature Matching  ── BFMatcher (Hamming) or FLANN + Lowe ratio test
   │
   ├─ Motion Estimation
   │     ├─ findEssentialMat (RANSAC) → recoverPose → R, t
   │     └─ (or) findHomography → decomposeHomographyMat → R, t
   │
   └─ Trajectory Update  ── cumulative 4×4 SE(3) pose composition
                          └─ top-down canvas render (x–z plane)
```

---

## 📐 Camera Calibration

The default intrinsics in `config.py` are approximate for a 640×480 webcam:

```python
FOCAL_LENGTH = 718.856   # pixels
PP_X  = 320.0            # principal point x
PP_Y  = 240.0            # principal point y
```

For higher accuracy, calibrate your camera with `cv2.calibrateCamera()` and replace these values.

---

## 🛠️ Tuning Tips

| Symptom | Fix |
|---------|-----|
| Trajectory drifts badly | Increase `ORB_N_FEATURES`, use `ESSENTIAL` method |
| Too slow on your machine | Reduce `ORB_N_FEATURES`, set `--scale 0.5` |
| No matches found | Lower `LOWE_RATIO` (e.g. 0.85), check lighting |
| Tracking lost frequently | Increase `MIN_GOOD_MATCHES` threshold |
| Planar scene (table/floor) | Switch to `--method HOMOGRAPHY` |

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `opencv-contrib-python` | ORB, matchers, image I/O, video capture |
| `numpy` | Matrix math for pose composition |
| `matplotlib` | (Optional) offline trajectory plots |

---

## 📄 License

MIT — free to use, modify, and distribute.
