# State Estimation & Multi-Object Tracking Reading List

Interview prep for May Mobility Perception Engineer.

---

## Stage 1 — Foundations

| Resource | What you'll learn |
|---|---|
| [Object Tracking with EKF — junshengfu.github.io](https://junshengfu.github.io/tracking-with-Extended-Kalman-Filter/) | Step-by-step EKF for LiDAR + radar fusion; predict/update cycle with Jacobians; good starter project |
| [KF vs. EKF vs. UKF — conceptual summary](https://pmc.ncbi.nlm.nih.gov/articles/PMC12840057/) | When each filter breaks down; sigma points vs. Jacobian linearization; use-case comparison |

---

## Stage 2 — Multi-Object Tracking

| Resource | What you'll learn |
|---|---|
| [CLF-BEVSORT: Camera-LiDAR Fusion MOT — PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC11644892/) | SORT framework in BEV space; how camera + LiDAR tracks are associated; Hungarian algorithm |
| [UKF-MOT — CAAI Transactions (2024)](https://ietresearch.onlinelibrary.wiley.com/doi/10.1049/cit2.12315) | UKF for 3D MOT; Mahalanobis distance for affinity; benchmarked on KITTI, nuScenes, Waymo |
| [Improving KF-based MOT in Occlusion — CMU MSR Thesis (2024)](https://www.ri.cmu.edu/app/uploads/2024/03/MSR_thesis.pdf) | Real-world limitations of EKF/UKF for online tracking; occlusion handling strategies |

---

## Stage 3 — Advanced

| Resource | What you'll learn |
|---|---|
| [LUKF-Track: UKF on Lie Group Manifold — MDPI Entropy](https://www.mdpi.com/1099-4300/28/1/103) | State-of-the-art lightweight MOT; handles nonlinear motion and severe occlusions |
| [Convolutional UKF for MOT — arXiv 2406.01380](https://arxiv.org/pdf/2406.01380) | Combining convolutional features with UKF state prediction |

---

## Filter Comparison Cheat Sheet

| Filter | Handles nonlinearity? | How | Best for |
|---|---|---|---|
| KF | No | — | Linear motion, simple tracking |
| EKF | Yes | Jacobian linearization | Moderate curves, radar/LiDAR |
| UKF | Yes | Sigma point propagation | High nonlinearity, curved paths |
| IMM-UKF | Yes (multi-model) | Switches CV/CA/CTRV models | Abrupt motion changes |

---

## Key Concepts to Know Cold

- **Predict–update cycle**: predict state forward with motion model; update with sensor measurement
- **Why EKF over KF**: radar measurements (range, bearing) are nonlinear functions of state
- **Why UKF over EKF**: avoids linearization error; no Jacobian needed; better for tight turns
- **Hungarian algorithm**: optimal assignment of detections to tracks (data association)
- **Mahalanobis distance**: accounts for covariance when associating detections to predicted states

---

## Suggested Order

1. EKF tracking project (junshengfu) — implement predict/update with real sensor data
2. Filter comparison article — understand KF → EKF → UKF → IMM-UKF trade-offs
3. CLF-BEVSORT paper — see how tracking works end-to-end in BEV
4. CMU thesis — understand occlusion failure modes
5. UKF-MOT paper — study current best practice on KITTI/nuScenes
