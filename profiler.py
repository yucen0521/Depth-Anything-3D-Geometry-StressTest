import argparse
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def backproject_2d_to_3d(depth_map, fx, fy, cx, cy):
  """Vectorized 2D-to-3D Back-Projection using NumPy Meshgrid

  Transforms depth map pixels (u, v, Z) to 3D camera coordinates (X, Y, Z).
  """
  H, W = depth_map.shape
  u, v = np.meshgrid(np.arange(W), np.arange(H))

  # Vectorized pinhole inverse projection formula
  Z = depth_map.astype(np.float32)
  X = (u - cx) * Z / fx
  Y = (v - cy) * Z / fy

  # Stack to (H, W, 3) point cloud grid
  points_3d = np.stack((X, Y, Z), axis=-1)
  return points_3d


def run_profiler(
    image_path, fx=500.0, fy=500.0, cx=None, cy=None, slice_ratio=0.5
):
  """Loads image, simulates/infers depth, performs back-projection,

  and plots the 3-panel geometric stress-test diagnostic.
  """
  # 1. Load Image
  image_bgr = cv2.imread(image_path)
  if image_bgr is None:
    raise FileNotFoundError(f"Cannot open image: {image_path}")
  image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
  H, W, _ = image_rgb.shape

  if cx is None:
    cx = W / 2.0
  if cy is None:
    cy = H / 2.0

  print(f"[INFO] Loaded image shape: ({H}, {W})")
  print(f"[INFO] Camera Intrinsics: fx={fx}, fy={fy}, cx={cx}, cy={cy}")

  # 2. Estimate Depth (Using Transformers or Mock if offline)
  try:
    from transformers import pipeline

    print("[INFO] Running Depth Anything model inference...")
    pipe = pipeline(
        task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf"
    )
    pil_img = Image.fromarray(image_rgb)
    depth_res = pipe(pil_img)["depth"]
    depth_raw = np.array(depth_res).astype(np.float32)
    # Normalize & map to physical depth range [1.0m, 3.5m] for realistic metric scaling
    depth_metric = 3.5 - (depth_raw / 255.0) * 2.5
  except Exception as e:
    print(f"[WARNING] Using default depth mapping fallback ({e})")
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    depth_metric = 1.0 + (255.0 - gray) / 255.0 * 2.0

  # 3. Vectorized 3D Back-projection
  points_3d = backproject_2d_to_3d(depth_metric, fx, fy, cx, cy)

  # 4. Extract 2D Horizontal Slice Profile
  slice_y = int(H * slice_ratio)
  profile_X = points_3d[slice_y, :, 0]
  profile_Z = points_3d[slice_y, :, 2]

  # 5. Multi-Panel Diagnostic Visualization
  fig, axes = plt.subplots(1, 3, figsize=(18, 5))
  fig.suptitle(
      "Exposing Generalization Limitations of Depth Anything via 2D/3D"
      " Geometric Profile",
      fontsize=14,
      fontweight="bold",
  )

  # Panel 1: Original Image & Sampling Line
  img_annotated = image_rgb.copy()
  cv2.line(
      img_annotated,
      (0, slice_y),
      (W, slice_y),
      (255, 50, 50),
      max(2, int(H * 0.005)),
  )
  axes[0].imshow(img_annotated)
  axes[0].set_title("1. Original Image & Sampling Line")
  axes[0].axis("off")

  # Panel 2: Bird's-Eye View (Top-Down BEV from Ceiling)
  downsample = max(1, H // 120)
  bev_X = points_3d[::downsample, ::downsample, 0].flatten()
  bev_Z = points_3d[::downsample, ::downsample, 2].flatten()
  bev_C = image_rgb[::downsample, ::downsample, :].reshape(-1, 3) / 255.0

  axes[1].scatter(bev_X, bev_Z, c=bev_C, s=1, alpha=0.6)
  axes[1].set_title("2. Bird's-Eye View (Top-Down from Ceiling)")
  axes[1].set_xlabel("X (Left to Right)")
  axes[1].set_ylabel("Z (Depth / Distance from Camera)")
  axes[1].grid(True, linestyle="--", alpha=0.5)

  # Panel 3: 2D Depth Profile (Cross-Section Slice)
  axes[2].plot(
      profile_X,
      profile_Z,
      color="#e63946",
      linewidth=2.5,
      label="Reconstructed Profile",
  )
  axes[2].set_title("3. 2D Depth Profile (Cross-Section Slice)")
  axes[2].set_xlabel("X (Spatial Width)")
  axes[2].set_ylabel("Z (Reconstructed Depth [m])")
  axes[2].grid(True, linestyle="--", alpha=0.5)
  axes[2].legend()

  plt.tight_layout()
  output_path = "assets/diagnostic_result.png"
  plt.savefig(output_path, dpi=300)
  print(f"[SUCCESS] Diagnostic plot saved to: {output_path}")
  plt.show()


if __name__ == "__main__":
  parser = argparse.ArgumentParser(
      description="3D Geometric Limitation Profiler for Monocular Depth Models"
  )
  parser.add_argument(
      "--image",
      type=str,
      default="assets/mirror_test.jpg",
      help="Path to input image",
  )
  parser.add_argument(
      "--fx", type=float, default=500.0, help="Focal length fx"
  )
  parser.add_argument(
      "--fy", type=float, default=500.0, help="Focal length fy"
  )
  parser.add_argument(
      "--slice_ratio",
      type=float,
      default=0.45,
      help="Y-axis slice ratio (0.0 to 1.0)",
  )
  args = parser.parse_args()

  run_profiler(
      args.image, fx=args.fx, fy=args.fy, slice_ratio=args.slice_ratio
  )