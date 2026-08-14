# 3D Geometric Limitation & Stress-Testing Pipeline for Monocular Depth Foundation Models

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-EE4C2C.svg)](https://pytorch.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Vectorized%20Pipeline-013243.svg)](https://numpy.org/)
[![Topic](https://img.shields.io/badge/3D%20Vision-Depth%20Anything%20Stress%20Test-brightgreen.svg)](https://github.com/)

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
By inverting the projection relations, each pixel $(x, y)$ associated with metric depth $Z$ is mapped into 3D metric space:

$$X = \frac{x - c_x}{f_x} \cdot Z, \quad Y = \frac{y - c_y}{f_y} \cdot Z$$

### 3. Fully Vectorized Implementation
To eliminate latency bottlenecks from nested pixel loops, the pipeline constructs coordinate grid matrices $(u, v)$ via `np.meshgrid`, executing all coordinate unprojections in broadcasted matrix operations:

```python
# Fully vectorized back-projection in NumPy
u, v = np.meshgrid(np.arange(W), np.arange(H))
X = (u - cx) * Z / fx
Y = (v - cy) * Z / fy
points_3d = np.stack((X, Y, Z), axis=-1)
```

---

## 🧪 Experiment 1 — Baseline Validation (Lambertian Lab Scene)

As a control baseline, a standard indoor lab scene (office chairs, partitions, corridor — all Lambertian, non-reflective surfaces) was used to validate the correctness of the hand-written back-projection algorithm.

### 2D Prediction
![Lab Scene — Original vs Depth Anything Prediction](assets/lab_2d_prediction.png)

### 3D Geometric Diagnostic (BEV + Depth Profile)
![Lab Scene — 3D Diagnostic: BEV and Depth Profile](assets/lab_3d_diagnostic.png)

**Observation:** As shown in Panel 3 (2D depth profile), when the cross-section sampling line cuts across the full image width, the back-projection algorithm reconstructs a highly accurate, physically plausible spatial layout — confirming the correctness of the vectorized pipeline itself.

---

## 🧪 Experiment 2 — Stress Test (Non-Lambertian Mirror Scene)

To expose the model's true geometric limitations, a real photo was captured of a mirror selfie in a restroom at NSYSU's EE building, containing a flat vertical marble wall, a large glass mirror surface, and the complex virtual image reflected in the mirror.

### 2D Prediction
![Mirror Scene — Original vs Depth Anything Prediction](assets/mirror_2d_prediction.png)

### 3D Geometric Diagnostic (BEV + Depth Profile)
![Mirror Scene — 3D Diagnostic: BEV and Depth Profile](assets/mirror_3d_diagnostic.png)

**Failure Mode A — Mirror-Space Collapse ("Tunnel Effect"):**
In physical reality, the marble wall and the mirror surface form one continuous, flat vertical plane. However, while the left/right real walls stabilize around Z ≈ 1.0 m, the reconstructed trajectory collapses catastrophically the moment it enters the mirror boundary — plunging to Z ≈ 2.25 m on the left virtual-image side and Z ≈ 2.95 m on the right, carving out a ~2.0 m deep 3D "tunnel" that does not exist in reality. This demonstrates that the model relies purely on 2D texture cues and is entirely blind to the presence of a non-Lambertian glass interface — it treats the reflected corridor as real, traversable space.

**Failure Mode B — Semantic-Prior-Induced Floating Subject:**
At the center of the collapsed tunnel (around the mirrored person/phone region), the depth trajectory suddenly snaps back up to Z ≈ 1.15 m, forming an isolated, steep geometric "plateau" with near-90° cliffs on both sides. This reveals the model's core blind spot: strong 2D semantic priors (from DINOv2-aligned features) correctly identify "person + phone" as a semantic foreground object, but in the absence of any 3D continuity constraint, this forces the mirror-reflected person — which is physically flat against the wall — to be reconstructed as a "ghost" floating in mid-air at the center of a 2-meter-deep canyon.

---

## 🔍 Key Findings

| Scene Type | Surface | 2D Semantic Quality | 3D Geometric Fidelity |
|---|---|---|---|
| Lab (baseline) | Lambertian | High | High — matches physical layout |
| Restroom mirror | Non-Lambertian (glass) | High (sharp edges) | **Fails catastrophically** — up to ~2 m false depth collapse |

**Conclusion:** Monocular depth foundation models trained purely on 2D semantic alignment cannot reliably recover true 3D structure. They are well-suited to scale-agnostic applications (bokeh, background matting, coarse AR occlusion), but are **unsafe for navigation-critical use cases** (drones, autonomous driving, robot vacuums) in environments containing mirrors, glass doors, or highly reflective flooring, where virtual images may be misidentified as real obstacles or false traversable paths. Robust deployment requires camera calibration plus fusion with active sensors (LiDAR, structured light) for true multi-modal geometric grounding.

---

## 📖 Reference

Yang, L., Kang, B., Huang, Z., Xu, X., Feng, J., & Zhao, H. (2024). *Depth Anything: Unleashing the Power of Large-Scale Unlabeled Data.* CVPR 2024.

Full analysis and derivations: see `report.pdf` in this repository.
