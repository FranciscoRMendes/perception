# Computer Vision — Features, Transforms & RANSAC Reading List

Interview prep for May Mobility Perception Engineer.

---

## Stage 1 — Foundations

| Resource | What you'll learn |
|---|---|
| [SIFT Deep-Dive — Analytics Vidhya](https://www.analyticsvidhya.com/blog/2019/10/detailed-guide-powerful-sift-technique-image-matching-python/) | How SIFT detects keypoints using DoG, scale space, and orientation assignment; Python code included |
| [Hough Transform — GeeksforGeeks](https://www.geeksforgeeks.org/computer-vision/hough-transform-in-computer-vision/) | Line/circle detection in parameter space; Probabilistic Hough Transform for real-time use; lane detection application |
| [RANSAC for Autonomous Driving — ThinkAutonomous](https://www.thinkautonomous.ai/blog/ransac-algorithm/) | Iterative outlier rejection; how RANSAC handles noisy sensor data; variants (MSAC, PROSAC, LO-RANSAC) |

---

## Stage 2 — Putting It Together

| Resource | What you'll learn |
|---|---|
| [SIFT/SURF/ORB + RANSAC in OpenCV — GitHub](https://github.com/yashikajaincode/Computer-Vision) | Code: feature detection, matching, and robust homography estimation with RANSAC |
| [Computer Vision in Autonomous Vehicles — Rapid Innovation](https://www.rapidinnovation.io/post/computer-vision-in-autonomous-vehicles) | Where SIFT/HOG/RANSAC fit into a full AV perception pipeline |
| [Visual Odometry Methods Review — arXiv](https://ar5iv.labs.arxiv.org/html/2009.09193) | SURF/SIFT/BRISK for frame-to-frame feature matching; Structure from Motion with RANSAC |

---

## Stage 3 — Academic Reference

| Resource | What you'll learn |
|---|---|
| [CV for Autonomous Vehicles: Problems, Datasets & State of the Art — arXiv 1704.05519](https://arxiv.org/abs/1704.05519) | Authoritative survey; covers feature extraction → detection → segmentation pipeline |
| [Deep Learning for CV Course — IIT (GitHub)](https://github.com/gagan-iitb/DSL506) | Full curriculum: SIFT → SURF → HOG → CNNs → YOLO/Mask-RCNN; good for structured revision |

---

## Key Concepts to Know Cold

- **SIFT vs. SURF vs. HOG**: SIFT is most robust (scale + rotation invariant); SURF is faster (suitable for real-time); HOG captures gradient orientation histograms (pedestrian detection, not invariant to scale)
- **Hough Transform**: votes in parameter space — every edge point votes for all shapes consistent with it; peaks = detected shapes
- **RANSAC**: pick a minimal random sample → fit model → count inliers → repeat; the model with most inliers wins. Expected for a coding question.
- **RANSAC in stereo/SfM**: used with the Fundamental Matrix (8-point algorithm) to remove incorrect feature matches

---

## Suggested Order

1. Analytics Vidhya SIFT guide — understand DoG and keypoint descriptors
2. GeeksforGeeks Hough Transform — understand the voting scheme
3. ThinkAutonomous RANSAC — understand the iterative loop
4. GitHub code repo — implement SIFT + RANSAC in OpenCV yourself
5. arXiv VO review — see how these feed into Visual Odometry
