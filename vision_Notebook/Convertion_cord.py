import numpy as np
import cv2

# Replace these with your actual recorded points!
# Format: [Pixel_X, Pixel_Y]
cam_points = np.array([
    [489, 1030], 
    [458, 231], 
    [1505, 179], 
    [1550, 976]
], dtype=np.float32)

# Format: [Robot_X, Robot_Y]
robot_points = np.array([
    [-171.98, -22.35], 
    [-361.85, -15.38], 
    [-361.85, 240.03], 
    [-164.94, 240.03]
], dtype=np.float32)

# Find the Homography (Perspective Transform)
# This handles rotation, scaling, and axis swapping perfectly
matrix, _ = cv2.findHomography(cam_points, robot_points)

def pixel_to_robot(u, v):
    # Convert single pixel point to robot coordinate
    point = np.array([[[u, v]]], dtype=np.float32)
    robot_coord = cv2.perspectiveTransform(point, matrix)
    return robot_coord[0][0][0], robot_coord[0][0][1]

# --- TEST IT ---
test_u, test_v = 989.0, 553  # Center of image
x, y = pixel_to_robot(test_u, test_v)
print(f"Pixel ({test_u}, {test_v}) -> Robot ({x:.2f}, {y:.2f})")