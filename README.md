# 3D Geometric Limitation & Stress-Testing Pipeline for Monocular Depth Foundation Models

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized%20Pipeline-013243.svg)](https://numpy.org/)
[![3D Vision](https://img.shields.io/badge/3D%20Vision-Depth%20Anything%20Stress%20Test-brightgreen.svg)](https://github.com/)

An end-to-end 3D geometric profiling and stress-testing framework designed to evaluate the physical geometric consistency of SOTA 2D Monocular Depth Estimation (MDE) foundation models (e.g., *Depth Anything*, CVPR 2024).

---

## 📌 Motivation & Research Background

State-of-the-art MDE foundation models have demonstrated remarkable zero-shot generalization and sharp semantic boundary delineation on 2D images. However, official open-source implementations are largely restricted to 2D pseudo-color visualization (e.g., Inferno colormaps) without validating **3D metric geometric fidelity** in real-world physical space.

This project bridges the gap between 2D depth visualization and 3D metric reconstruction by:
1. Implementing a high-throughput, **vectorized 2D-to-3D back-projection pipeline** based on pinhole camera geometry.
2. Developing a **multi-dimensional geometric diagnostic tool** featuring Top-Down Bird's-Eye View (BEV) and 2D Depth Profile Slicing.
3. Conducting empirical **Stress Tests on non-Lambertian surfaces (mirrors and glass)** to expose fundamental physical limitations and semantic prior distortions in modern foundation models.

---

## 📐 Mathematical Formulation (Vectorized Back-Projection)

### 1. Pinhole Projection Geometry
Given a 3D point in camera optical coordinates $P = [X, Y, Z]^T$ and its projected 2D homogeneous pixel coordinate $p = [x, y, 1]^T$, the perspective transformation governed by the intrinsic calibration matrix $K$ is defined as:

$$\begin{bmatrix} x \\ y \\ 1 \end{bmatrix} \sim K \begin{bmatrix} X \\ Y \\ Z \end{bmatrix} = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix} \begin{bmatrix} X \\ Y \\ Z \end{bmatrix}$$

Expanding and eliminating homogeneous scaling yields:

$$x = f_x \frac{X}{Z} + c_x, \quad y = f_y \frac{Y}{Z} + c_y$$

### 2. Inverse Back-Projection Equations
By inverting the perspective projection equations, each pixel $(x, y)$ associated with metric depth $Z$ is mapped into 3D metric space:

$$X = \frac{x - c_x}{f_x} \cdot Z, \quad Y = \frac{y - c_y}{f_y} \cdot Z$$

### 3. Fully Vectorized Implementation
To eliminate latency bottlenecks from nested pixel loops, the pipeline constructs coordinate grid matrices $(u, v)$ via `np.meshgrid`, executing all coordinate unprojections in broadcasted matrix operations:

```python
# Fully vectorized back-projection in NumPy
u, v = np.meshgrid(np.arange(W), np.arange(H))
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
points_3d = np.stack((X, Y, Z), axis=-1)
