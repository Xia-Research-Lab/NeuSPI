import os
import numpy as np
import cv2
import re
from functools import partial

def load_gt_frames(path):
    """
    Loads ground truth frames from a directory.
    Supports .npy, .png, .jpg.
    Returns normalized frames (float32, [0, 1]) in shape (N, H, W).
    """
    print(f"Loading GT frames from {path}...")
    if not os.path.exists(path): raise FileNotFoundError(f"Path not found: {path}")
    frames = []
    sort_func = partial(sorted, key=lambda f: int(re.search(r'\d+', f.split('.')[0]).group()) if re.search(r'\d+', f.split('.')[0]) else 0)
    files = sort_func([f for f in os.listdir(path) if f.endswith(('.png','.jpg','.npy'))])
    for f in files:
        p = os.path.join(path, f)
        if f.endswith('.npy'): frames.append(np.load(p))
        else:
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is not None: frames.append(img)

    if len(frames) == 0: raise ValueError("No frames found in directory!")
    
    arr = np.array(frames)
    # Normalize to [0, 1] range representing light intensity ratio
    if arr.dtype == np.uint8: 
        arr = arr.astype(np.float32) / 255.0
    else: 
        # Min-max normalization for other types
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
        
    print(f"Loaded {len(arr)} frames. Shape: {arr[0].shape}, Range: [{arr.min():.2f}, {arr.max():.2f}]")
    return arr