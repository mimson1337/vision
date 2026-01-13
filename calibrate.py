"""
Interactive calibration tool to measure pixels-per-meter (PPM) from video.

Usage:
    python calibrate.py --video video.mp4 [--frame 100]

Instructions:
    1. Video will display on screen
    2. Click on first point on the road (e.g., start of lane marking)
    3. Click on second point (e.g., end of lane marking)
    4. Enter the real-world distance between these points in meters
    5. Program calculates and displays PPM value
"""

import argparse
import cv2
import numpy as np


class Calibrator:
    def __init__(self, video_path, start_frame=0):
        self.cap = cv2.VideoCapture(video_path)
        self.points = []
        self.frame = None
        self.frame_copy = None
        
        # Skip to start frame
        for _ in range(start_frame):
            self.cap.read()
        
        ret, self.frame = self.cap.read()
        if not ret:
            raise ValueError(f"Cannot read video from {video_path}")
        
        self.frame_copy = self.frame.copy()
        self.video_path = video_path
    
    def mouse_callback(self, event, x, y, flags, param):
        """Handle mouse clicks to select points."""
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            print(f"Point {len(self.points)}: ({x}, {y})")
            
            # Draw circle at click point
            cv2.circle(self.frame_copy, (x, y), 5, (0, 255, 0), -1)
            
            # If we have 2 points, draw line between them
            if len(self.points) == 2:
                cv2.line(self.frame_copy, self.points[0], self.points[1], (0, 255, 0), 2)
                pixel_distance = np.sqrt((self.points[1][0] - self.points[0][0])**2 + 
                                        (self.points[1][1] - self.points[0][1])**2)
                cv2.putText(self.frame_copy, f"{pixel_distance:.1f} px", 
                           (min(self.points[0][0], self.points[1][0]), 
                            min(self.points[0][1], self.points[1][1]) - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            cv2.imshow('Calibration', self.frame_copy)
    
    def run(self):
        """Run interactive calibration."""
        print("\n" + "="*60)
        print("CALIBRATION TOOL")
        print("="*60)
        print("\nInstructions:")
        print("1. Click on first point on the road (e.g., lane start)")
        print("2. Click on second point (e.g., lane end)")
        print("3. The program will calculate pixel distance")
        print("4. You enter the real-world distance in meters")
        print("\nPress ESC to cancel, any other key after 2 clicks to continue\n")
        
        cv2.namedWindow('Calibration')
        cv2.setMouseCallback('Calibration', self.mouse_callback)
        cv2.imshow('Calibration', self.frame_copy)
        
        while len(self.points) < 2:
            key = cv2.waitKey(0)
            if key == 27:  # ESC
                print("Calibration cancelled")
                cv2.destroyAllWindows()
                return None
        
        # Calculate pixel distance
        pixel_distance = np.sqrt((self.points[1][0] - self.points[0][0])**2 + 
                                (self.points[1][1] - self.points[0][1])**2)
        print(f"\nPixel distance: {pixel_distance:.2f} pixels")
        
        # Get real-world distance
        try:
            real_distance = float(input("Enter real-world distance between points (in meters): "))
            if real_distance <= 0:
                print("ERROR: Distance must be positive")
                cv2.destroyAllWindows()
                return None
        except ValueError:
            print("ERROR: Invalid number")
            cv2.destroyAllWindows()
            return None
        
        # Calculate PPM
        ppm = pixel_distance / real_distance
        print("\n" + "="*60)
        print(f"CALIBRATION RESULT")
        print("="*60)
        print(f"Pixel distance: {pixel_distance:.2f} px")
        print(f"Real distance: {real_distance:.2f} m")
        print(f"\nPPM (pixels per meter): {ppm:.2f}")
        print("\nUse this in your command:")
        print(f"  python vision.py --video {self.video_path} --ppm {ppm:.2f} --class car")
        print("="*60 + "\n")
        
        cv2.destroyAllWindows()
        return ppm


def parse_args():
    parser = argparse.ArgumentParser(description='Interactive PPM calibration tool')
    parser.add_argument('--video', type=str, required=True, help='Path to input video')
    parser.add_argument('--frame', type=int, default=0, help='Frame number to start calibration (0-indexed)')
    return parser.parse_args()


def main():
    args = parse_args()
    
    try:
        calibrator = Calibrator(args.video, start_frame=args.frame)
        ppm = calibrator.run()
        
        if ppm is not None:
            return 0
        else:
            return 1
    
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        return 1


if __name__ == '__main__':
    exit(main())
