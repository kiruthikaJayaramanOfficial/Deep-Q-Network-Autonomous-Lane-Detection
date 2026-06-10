# 🚗 Deep Q-Network Based Autonomous Lane Detection
### Using a Statistical Reward Mechanism — A Comparative Analysis of Activation and Loss Functions

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)](https://opencv.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## 📄 Full Project Report

> 📥 **[Download Full Thesis PDF](./Thesis_DQN_Lane_Detection.pdf)** — Complete methodology, experiments, results, and analysis.

---

## 📌 Overview

This project presents an autonomous lane-keeping system that combines **classical computer vision** with **Deep Q-Network (DQN) reinforcement learning**. The agent learns to steer a vehicle within detected lane boundaries using a novel **statistical reward mechanism** based on trajectory stability rather than instantaneous positional error.

**Key focus areas:**
- A **variance-based statistical reward function** that encourages smooth, stable driving
- A **systematic comparison** of 6 DQN configurations across 4 activation functions and 3 loss functions
- Full pipeline from raw video frames → lane detection → learned steering decisions

---

## 🎯 Key Contributions

| Contribution | Description |
|---|---|
| **Statistical Reward Function** | Reward based on standard deviation of lateral deviation over a 10-frame sliding window — penalizes oscillation, promotes smooth trajectories |
| **Architectural Comparison** | Empirical evaluation of ReLU, LeakyReLU, ELU, and Tanh activations with MSE, Huber, and MAE loss functions across 6 full training runs |
| **Hybrid CV + RL Pipeline** | Classical vision (Canny + Hough Transform) for lane perception feeding a DQN control agent |
| **Prioritized Experience Replay (PER)** | Faster, more efficient learning by prioritizing high-error transitions |

---

## 🏗️ System Architecture

```
Raw Frame → Grayscale & Gaussian Blur → Canny Edge Detection
         → ROI Masking → Hough Transform → Lane Line Fitting
         → Lateral Deviation xₜ → State Stack (84×84×4)
         → Statistical Reward rₜ (σₜ-based)
         → DQN Agent → Action: {LEFT, STRAIGHT, RIGHT}
         → Prioritized Experience Replay → Network Update (Bellman)
```

### Pipeline Stages

| Stage | Description |
|---|---|
| **Image Pre-processing** | Grayscale conversion, Gaussian blur (5×5), Canny edge detection |
| **Lane Parameter Calculation** | ROI masking, Probabilistic Hough Transform, slope-based line classification, left/right averaging |
| **State Construction** | 4-frame stack (84×84×4), normalized lateral deviation |
| **Reward Computation** | Statistical reward via trajectory variance over sliding window |
| **DQN Decision** | CNN forward pass → 3 Q-values → greedy action selection |
| **Model Update** | Mini-batch PER sampling, Bellman target, backpropagation |

---

## 👁️ Lane Detection Vision Pipeline

The 6-step visual pipeline transforms raw camera frames into detected lane boundaries:

![Lane Detection Pipeline](./assets/lane_detection_pipeline.png)

| Step | Stage | Description |
|---|---|---|
| (a) | **Original Frame** | Raw highway footage from front-facing camera |
| (b) | **Grayscale** | Color removed — retains luminance contrast between lane markings and road |
| (c) | **Canny Edges** | High-gradient contours highlighted; detects lane edges plus background features |
| (d) | **ROI Mask** | Trapezoidal mask isolates the road area — removes sky, mountains, roadside |
| (e) | **Hough Lines** | Straight-line candidates detected (red); includes road seams and shadows |
| (f) | **Final Lanes** | Left/right lines averaged and classified by slope; green polygon overlaid on original |

---

## 📐 Statistical Reward Function

The reward discourages oscillatory control by measuring **trajectory smoothness** over time:

```
Deviation history:   Xₜ = {xₜ₋ₙ₊₁, ..., xₜ}    (window N = 10 frames)
Standard deviation:  σₜ = std(Xₜ)
Reward:              rₜ = 1 / (1 + k·σₜ)
```

- **Low σₜ** (smooth driving) → reward approaches **1.0**
- **High σₜ** (erratic/oscillatory steering) → reward is **penalized**
- Unlike instantaneous rewards, this incentivizes **anticipatory** rather than **reactive** control

---

## 🧠 DQN Network Architecture

| Layer | Configuration |
|---|---|
| Input | 84 × 84 × 4 stacked frames |
| Conv Layer 1 | 32 filters, 8×8 kernel, stride 4 + activation |
| Conv Layer 2 | 64 filters, 4×4 kernel, stride 2 + activation |
| Conv Layer 3 | 64 filters, 3×3 kernel, stride 1 + activation |
| Fully Connected | 512 units + activation |
| Output | 3 Q-values → {STEER LEFT, GO STRAIGHT, STEER RIGHT} |
| **Best Activation** | **Tanh** |
| **Best Loss** | **MSE** |

---

## ⚙️ Hyperparameters

| Parameter | Value |
|---|---|
| Training Steps | 3,000 |
| Batch Size | 32 |
| Learning Rate | 5 × 10⁻⁴ (Adam) |
| Discount Factor γ | 0.99 |
| Replay Buffer Size | 20,000 (FIFO) |
| Target Network Update | Every 200 steps |
| PER Priority Exponent α | 0.6 |
| PER Importance Sampling β | 0.4 → 1.0 (annealed) |
| State Frame Stack | 4 frames |
| Reward History Window N | 10 frames |

---

## 📊 Results — Architectural Comparison

![DQN Comparative Analysis](./assets/dqn_comparative_analysis.png)

| Agent | Activation | Loss | Final Loss ↓ | Loss Std Dev ↓ | Avg Q-Value | Conv. Step |
|---|---|---|---|---|---|---|
| **tanh_mse** ⭐ | **Tanh** | **MSE** | **0.00162** | **0.00105** | 15.317 | 219 |
| elu_huber | ELU | Huber | 0.00167 | 0.00106 | 15.509 | 100 |
| leakyrelu_huber | LeakyReLU | Huber | 0.00503 | 0.00786 | 15.628 | 14 |
| relu_huber | ReLU | Huber | 0.01174 | 0.01225 | 15.492 | 33 |
| relu_mse | ReLU | MSE | 0.03505 | 0.08681 | 15.509 | 44 |
| leakyrelu_mae | LeakyReLU | MAE | 0.05223 | 0.04696 | 15.811 | 203 |

### 🏆 Best Configuration: `Tanh + MSE`
- **95.4% lower final loss** vs ReLU-MSE (0.00162 vs 0.03505)
- **98.8% lower loss standard deviation** vs ReLU-MSE (0.00105 vs 0.08681)
- Tanh's bounded `[-1, 1]` output prevents extreme Q-values, neutralizing MSE's quadratic sensitivity to outliers
- Architecture choices produced **performance variations exceeding 95%**

---

## 📈 Individual Training Curves

![Individual Training Curves](./assets/individual_training_curves.png)

| Agent | Behavior |
|---|---|
| **relu_mse** | High volatility — raw loss spikes to 0.9; unbounded ReLU + quadratic MSE causes explosive gradients |
| **relu_huber** | Moderate stability — Huber loss dampens instability but residual variance remains |
| **leakyrelu_huber** | Similar to ELU-Huber with occasional spikes to 0.1 |
| **elu_huber** | Rapid decline in first 200 steps, then highly stable below 0.05 |
| **tanh_mse** | Exceptionally flat — smoothed curve near zero throughout all 3,000 steps ✅ |
| **leakyrelu_mae** | Persistent oscillation between 0.1–0.8 throughout; never converges ❌ |

---

## 🔬 Statistical Reward Mechanism — Frame-by-Frame Analysis

![Frame-by-Frame Analysis](./assets/frame_analysis_table.png)

Across consecutive frames, the lateral deviation `xₜ` varied by **43.1%** (0.0109 → 0.0156), while `σₜ` varied by only **14.3%** (0.0035 → 0.0040) — resulting in a reward variation of just **0.23%**. This demonstrates the reward's **insensitivity to instantaneous jitter** and its focus on **overall trajectory smoothness**.

| Category | Parameter | Frame 120 | Frame 121 | Frame 122 |
|---|---|---|---|---|
| Lane Detection | Left / Right Slope | -1.65 / 1.00 | -1.65 / 1.00 | -1.63 / 0.98 |
| Reward Calc | Deviation (xₜ) | 0.0156 | 0.0156 | 0.0109 |
| Reward Calc | Std Dev (σₜ) | 0.0038 | 0.0035 | 0.0040 |
| Reward Calc | Reward (rₜ) | 0.9812 | 0.9828 | 0.9805 |
| DQN Decision | Q(left/straight/right) | 14.99 / **15.04** / 14.99 | 15.05 / **15.07** / 15.01 | **15.05** / 15.04 / 14.98 |
| **Chosen Action** | | **GO STRAIGHT** | **GO STRAIGHT** | **STEER LEFT** |

At Frame 122, the agent chose `STEER LEFT` despite a *lower* deviation (0.0109 vs 0.0156), demonstrating **anticipatory control** rather than pure reactive positioning.

---

## 🔍 Key Findings

- **Tanh-MSE beats expectations** — MSE is often considered unsuitable for RL due to outlier sensitivity, but Tanh's bounded output constrains TD-errors, making the combination highly effective
- **ELU-Huber is a strong alternative** — only 3% worse final loss than Tanh-MSE with faster convergence (100 vs 219 steps)
- **Fast convergence ≠ better performance** — LeakyReLU-Huber converged in 14 steps but achieved 3× worse final loss than Tanh-MSE
- **LeakyReLU-MAE is a failure mode** — constant MAE gradient provides no adaptive signal; perpetual oscillation with no improvement after 3,000 steps
- **All agents learned** high Q-value states (15.3–15.8), confirming the statistical reward mechanism is robust across architectures

---

## 📦 Dataset & Environment

| Item | Details |
|---|---|
| Training Video | 2-minute highway driving video @ 30 FPS |
| Training Frames | 3,600 frames → ~3,500 replay buffer samples |
| Test Frames | 1,800 frames (separate held-out video) |
| Conditions | Good visibility, well-marked lanes, multi-lane highway |
| Platform | macOS (CPU for CV, GPU for DL — reproducible on standard hardware) |
| Frameworks | PyTorch · OpenCV · NumPy |

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Deep Learning | PyTorch |
| Computer Vision | OpenCV |
| Numerical Processing | NumPy |
| Language | Python 3 |

---

## 🚀 Getting Started

```bash
# Clone the repository
git clone https://github.com/kiruthikaJayaramanOfficial/Deep-Q-Network-Autonomous-Lane-Detection.git
cd Deep-Q-Network-Autonomous-Lane-Detection

# Install dependencies
pip install torch torchvision opencv-python numpy

# Run training
python train.py

# Run evaluation
python evaluate.py
```

> ⚠️ Specific script names — check repository files for exact entry points.

---

## 🔮 Future Work

- **Continuous action spaces** via DDPG / SAC for smoother, more precise steering control
- **End-to-end CNN perception** to replace classical CV pipeline for better robustness to weather/lighting
- **Multimodal sensor fusion** — LiDAR, radar, IMU integration
- **Multi-objective RL** for simultaneous optimization of safety, comfort, and efficiency
- **Sim-to-real transfer** validation using CARLA or AirSim simulators
- **Robustness techniques** — domain randomization, adversarial training, meta-learning

---

## 🔗 Related Projects

- [Target Brazil E-Commerce SQL Analytics](https://github.com/kiruthikaJayaramanOfficial/Target-Brazil-E-Commerce-SQL-Analytics.git)

---

## 📬 Contact

**Kiruthika J** · M.Sc. Data Science

[![GitHub](https://img.shields.io/badge/GitHub-kiruthikaJayaramanOfficial-black?logo=github)](https://github.com/kiruthikaJayaramanOfficial)

---

*M.Sc. Data Science Dissertation — November 2025*
