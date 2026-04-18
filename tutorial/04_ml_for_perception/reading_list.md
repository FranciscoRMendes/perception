# ML for Perception Reading List

Interview prep for May Mobility Perception Engineer.

---

## Stage 1 — Object Detection & Segmentation

| Resource | What you'll learn |
|---|---|
| [Deep Learning for AV Perception — NVIDIA PDF](https://www.nvidia.com/content/dam/en-zz/Solutions/deep-learning/deep-learning-education/Deep_Learning_for_Autonomous_Vehicles_Perception.pdf) | Full perception pipeline: detection → segmentation → lane detection → pedestrian recognition |
| [Real-time Semantic Segmentation Review — ScienceDirect (2024)](https://www.sciencedirect.com/science/article/pii/S131915782400315X) | CNNs vs. Transformers for segmentation; efficiency vs. accuracy trade-offs for real-time AV use |
| [Deep Learning Survey for Autonomous Driving — ACM Computing Surveys](https://dl.acm.org/doi/full/10.1145/3729420) | Broad survey: detection architectures, segmentation methods, dataset landscape |

---

## Stage 2 — Dataset Annotation

| Resource | What you'll learn |
|---|---|
| [Auto-Labeling Pipeline for AV Perception — NVIDIA Blog](https://developer.nvidia.com/blog/developing-an-end-to-end-auto-labeling-pipeline-for-autonomous-vehicle-perception/) | End-to-end auto-labeling with TensorRT models; 65% reduction in manual effort; FP16 optimization |
| [Advancing AV: Deep Learning Innovations — ReadyTensor (2024)](https://app.readytensor.ai/publications/advancing-autonomous-driving-deep-learning-innovations-for-enhanced-perception-and-decisionmaking-EFEFMQSUNvvm) | Data pipeline strategies, dataset balancing, performance-driven annotation improvement |

---

## Stage 3 — Model Optimization: CUDA & TensorRT

| Resource | What you'll learn |
|---|---|
| [DRIVE AGX, CUDA & TensorRT for AV Perception — NVIDIA Blog](https://developer.nvidia.com/blog/how-drive-agx-cuda-and-tensorrt-achieve-fast-accurate-autonomous-vehicle-perception/) | How CUDA/TensorRT are deployed on real AV hardware; kernel auto-tuning; FP16/INT8 precision |
| [TensorRT Overview — Ultralytics](https://www.ultralytics.com/glossary/tensorrt) | What TensorRT does: layer fusion, precision calibration, kernel selection; PyTorch → ONNX → TensorRT workflow |
| [TensorRT Pipeline Tutorial — LearnOpenCV](https://learnopencv.com/building-industrial-embedded-deep-learning-inference-pipelines-with-tensorrt/) | Hands-on: convert a segmentation model to TensorRT; ~10x throughput gain vs. naive PyTorch FP32 |

---

## Key Concepts to Know Cold

- **Semantic vs. instance segmentation**: semantic assigns a class per pixel; instance segmentation also separates individual objects of the same class (Mask-RCNN)
- **Train/val/test for time-series sensor data**: avoid temporal leakage — split by *sequence/scene*, not by frame; scenes in test set must not appear in training
- **FP16 / INT8 quantization**: reduces memory and increases throughput at the cost of some precision; INT8 requires calibration data
- **PyTorch → ONNX → TensorRT**: standard deployment pipeline for real-time AV inference
- **Data balancing**: rare events (pedestrians at night, occlusions) are underrepresented — need targeted mining and oversampling

---

## Suggested Order

1. NVIDIA Deep Learning for AV PDF — understand the full perception task landscape
2. Segmentation review (ScienceDirect) — understand CNN vs. Transformer trade-offs
3. NVIDIA auto-labeling blog — understand annotation pipeline at scale
4. Ultralytics TensorRT glossary — understand the optimization concepts
5. LearnOpenCV TensorRT tutorial — hands-on model deployment
