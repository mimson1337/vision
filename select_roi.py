#!/usr/bin/env python3
"""
Interactive ROI (Region of Interest) selector for video frames.
Allows visual selection of the region to process.

Usage:
    python select_roi.py --video <path_to_video> [--frame <frame_number>]

Instructions:
    1. Click and drag to draw a rectangle around the region you want to process
    2. Press ENTER to confirm
    3. Press ESC to cancel and try again
    4. Press Q to quit without saving

Output:
    Prints the ROI coordinates in format: --roi x1,y1,x2,y2
    Which you can copy directly to vision.py command
"""

import argparse
import cv2
import sys


def select_roi_from_video(video_path, frame_number=0):
    """
    Select ROI from a specific frame in a video.
    
    Args:
        video_path: Path to video file
        frame_number: Frame index to show (0-indexed)
    
    Returns:
        Tuple (x1, y1, x2, y2) or None if cancelled
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video '{video_path}'")
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_number >= total_frames:
        print(f"ERROR: Frame {frame_number} exceeds total frames ({total_frames})")
        return None
    
    # Seek to frame
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    ret, frame = cap.read()
    cap.release()
    
    if not ret:
        print(f"ERROR: Cannot read frame {frame_number}")
        return None
    
    height, width = frame.shape[:2]
    print(f"Frame {frame_number}: {width}x{height} pixels")
    print("Click and drag to select ROI region")
    print("Press ENTER to confirm, ESC to cancel, Q to quit")
    
    # Use OpenCV's built-in ROI selector
    roi = cv2.selectROI("Select ROI (drag rectangle)", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    
    # roi is (x, y, w, h) from cv2.selectROI
    if roi == (0, 0, 0, 0):
        print("ROI selection cancelled")
        return None
    
    x, y, w, h = roi
    x1, y1 = x, y
    x2, y2 = x + w, y + h
    
    return (x1, y1, x2, y2)


def main():
    parser = argparse.ArgumentParser(
        description='Interactively select Region of Interest (ROI) from video',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python select_roi.py --video brasil.mp4
    python select_roi.py --video 39211.avi --frame 100
    
Output can be directly used:
    python vision.py --video brasil.mp4 --roi 150,100,1200,700 --tracker deepsort
        """
    )
    parser.add_argument('--video', type=str, required=True, help='Path to input video')
    parser.add_argument('--frame', type=int, default=0, help='Frame number to display (0-indexed, default: 0)')
    args = parser.parse_args()
    
    roi = select_roi_from_video(args.video, args.frame)
    
    if roi is None:
        print("No ROI selected")
        sys.exit(1)
    
    x1, y1, x2, y2 = roi
    roi_str = f"{x1},{y1},{x2},{y2}"
    
    print("\n" + "="*60)
    print("✅ ROI Selected!")
    print("="*60)
    print(f"Coordinates: ({x1}, {y1}) to ({x2}, {y2})")
    print(f"Dimensions:  {x2-x1} x {y2-y1} pixels")
    print("\nUse this in vision.py:\n")
    print(f"  --roi {roi_str}")
    print("\nFull command example:\n")
    print(f"  python vision.py --video {args.video} \\")
    print(f"    --roi {roi_str} \\")
    print(f"    --tracker deepsort \\")
    print(f"    --conf-car 0.65 \\")
    print(f"    --ppm 15 \\")
    print(f"    --save_csv")
    print("="*60)


if __name__ == '__main__':
    main()
