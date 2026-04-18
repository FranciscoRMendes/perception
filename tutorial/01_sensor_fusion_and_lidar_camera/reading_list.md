# Sensor Fusion & LiDAR–Camera Reading List

Interview prep for May Mobility Perception Engineer.

---

## Stage 1 — Foundations (start here)

| Resource | What you'll learn |
|---|---|
| [LiDAR-Camera Fusion: A Beginner's Guide](https://medium.com/@shashankag14/lidar-camera-fusion-a-short-guide-34115a3055da) — Medium | Intrinsic/extrinsic calibration, projecting 3D points to 2D pixels — exactly what `projection.py` does |
| [ThinkAutonomous — LiDAR & Camera Fusion](https://www.thinkautonomous.ai/blog/lidar-and-camera-sensor-fusion-in-self-driving-cars/) | Camera vs. LiDAR vs. radar trade-offs, fusion in 2D and 3D |
| [KITTI Dataset docs](http://www.cvlibs.net/datasets/kitti/) | Understand the calibration files already in use (`P2`, `R0_rect`, `Tr_velo_to_cam`) |

---

## Stage 2 — Fusion Strategies

| Resource | What you'll learn |
|---|---|
| [Early vs. Mid vs. Late Fusion](https://www.thinkautonomous.ai/blog/early-fusion/) — ThinkAutonomous | When to fuse raw data vs. features vs. final detections; trade-offs of each |
| [LearnOpenCV — 3D LiDAR Object Detection](https://learnopencv.com/3d-lidar-object-detection/) | Hands-on code with KITTI, PointPillar encoder, BEV projections |

---

## Stage 3 — Papers (for interview depth)

| Resource | What you'll learn |
|---|---|
| [Real-time LiDAR-Camera Fusion — Nature](https://www.nature.com/articles/s41598-023-35170-z) | Siamese network fusion, depth image projection pipeline |
| [Attention-Based LiDAR–Camera 3D Detection — MDPI](https://www.mdpi.com/2032-6653/16/6/306) | Channel-wise attention for cross-modal feature fusion, BEV space |
| [Multi-Sensor Fusion Survey — MDPI Sensors](https://www.mdpi.com/1424-8220/25/19/6033) | Broad survey: architectures, BEV-centric fusion, cross-modal attention |

---

## Stage 4 — Code & Datasets to practice with

| Resource | Why |
|---|---|
| [Awesome Radar-Camera Fusion — GitHub](https://github.com/Radar-Camera-Fusion/Awesome-Radar-Camera-Fusion) | Curated papers + code repos, good for radar trade-off prep |
| **nuScenes dataset** | More comprehensive than KITTI; 6 cameras + LiDAR + radar, widely used in interviews |
| **`visualize3.py` in this repo** | Already working LiDAR→camera projection — extend it to colour each projected point by depth or semantic class |

---

## Suggested Order

1. Beginner's Guide (Medium) — solidify the projection math already in `projection.py`
2. ThinkAutonomous blogs — camera / LiDAR / radar trade-offs talking points
3. LearnOpenCV tutorial — hands-on BEV + object detection code
4. Skim the Nature/MDPI papers — vocabulary for deep learning fusion architectures
