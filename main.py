"""
main.py — Entry point for the Visual SLAM application.

Usage
-----
  python main.py                         # webcam (index 0)
  python main.py --source 1              # second webcam
  python main.py --source path/to/video.mp4
  python main.py --source frames/%04d.png   # image sequence
  python main.py --method ESSENTIAL      # override motion estimation method
  python main.py --matcher FLANN         # override feature matcher
  python main.py --features 2000         # override ORB feature count
"""

import argparse
import sys

import cv2

import config
from slam import SLAMPipeline


# ──────────────────────────────────────────────────────────────────────
# Check OpenCV build info
# ──────────────────────────────────────────────────────────────────────

def _check_dependencies() -> None:
    """Print version info and raise if critical components are missing."""
    print("=" * 52)
    print("  Visual SLAM — ORB Feature-Based Monocular SLAM")
    print("=" * 52)
    print(f"  OpenCV  : {cv2.__version__}")

    # ORB is in opencv-contrib; guard against bare opencv-python
    try:
        _ = cv2.ORB_create(10)
        print("  ORB     : available ✓")
    except AttributeError:
        print("[ERROR] cv2.ORB_create not found.\n"
              "Install: pip install opencv-contrib-python", file=sys.stderr)
        sys.exit(1)

    print("-" * 52)


# ──────────────────────────────────────────────────────────────────────
# CLI argument parser
# ──────────────────────────────────────────────────────────────────────

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="visual_slam",
        description="Monocular Visual SLAM using ORB features (OpenCV).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --source my_video.mp4
  python main.py --source frames/%04d.png --features 4000
  python main.py --method HOMOGRAPHY --matcher FLANN
        """,
    )

    p.add_argument(
        "--source", "-s",
        default=None,
        help="Video source: 0 (webcam), path/to/video.mp4, or frames/%%04d.png. "
             "Defaults to config.SOURCE.",
    )
    p.add_argument(
        "--method", "-m",
        choices=["ESSENTIAL", "HOMOGRAPHY"],
        default=None,
        help="Motion estimation method (default: ESSENTIAL).",
    )
    p.add_argument(
        "--matcher",
        choices=["BF", "FLANN"],
        default=None,
        help="Feature matcher backend (default: BF).",
    )
    p.add_argument(
        "--features", "-f",
        type=int,
        default=None,
        help="Max ORB keypoints per frame (default: 3000).",
    )
    p.add_argument(
        "--no-matches",
        action="store_true",
        help="Suppress the feature-match visualisation window.",
    )
    p.add_argument(
        "--no-keypoints",
        action="store_true",
        help="Suppress keypoint circles on the live view.",
    )
    p.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Display window scale factor (e.g. 0.5 for half size).",
    )
    return p


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main() -> None:
    _check_dependencies()

    parser = _build_parser()
    args   = parser.parse_args()

    # ── Apply CLI overrides to config (before modules are instantiated) ──
    source = args.source
    if source is not None:
        # Auto-convert integer strings to int (webcam index)
        try:
            source = int(source)
        except (ValueError, TypeError):
            pass  # keep as string (file / sequence path)

    if args.method:
        config.MOTION_METHOD = args.method

    if args.matcher:
        config.MATCHER = args.matcher

    if args.features:
        config.ORB_N_FEATURES = args.features

    if args.no_matches:
        config.SHOW_MATCHES = False

    if args.no_keypoints:
        config.SHOW_KEYPOINTS = False

    if args.scale is not None:
        config.WINDOW_SCALE = args.scale

    # ── Launch pipeline ──────────────────────────────────────────────
    pipeline = SLAMPipeline(source=source)
    pipeline.run()


if __name__ == "__main__":
    main()
