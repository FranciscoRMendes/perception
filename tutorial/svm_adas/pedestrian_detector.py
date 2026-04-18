"""
SVM-based Pedestrian Detector for ADAS.

Classic Dalal & Triggs (2005) pipeline:

    image patch  →  HOG features  →  LinearSVC  →  pedestrian / background
                                          ↓
                              sliding window + hard negative mining + NMS
                                          ↓
                                   bounding boxes

Stages:
    1. Synthetic data generation  — pedestrian-like vs background patches
    2. HOG feature extraction     — gradient orientation histograms
    3. SVM training               — LinearSVC with cross-validation
    4. Hard negative mining       — re-train on false positives
    5. Sliding window detection   — multi-scale search over a test scene
    6. Non-maximum suppression    — collapse overlapping boxes
    7. Visualisation              — HOG features, metrics, detections

Usage:
    python pedestrian_detector.py
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from skimage.feature import hog
from skimage.transform import resize
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay


# ── Constants ──────────────────────────────────────────────────────────────────

PATCH_H, PATCH_W = 128, 64          # standard pedestrian patch (height, width)
HOG_PARAMS = dict(
    orientations=9,
    pixels_per_cell=(8, 8),
    cells_per_block=(2, 2),
    block_norm="L2-Hys",
    visualize=False,
    channel_axis=None,
)
RNG = np.random.default_rng(42)


# ── 1. Synthetic data ──────────────────────────────────────────────────────────

def make_pedestrian_patch() -> np.ndarray:
    """Synthetic pedestrian: vertical bright torso + limb gradients + noise."""
    patch = np.zeros((PATCH_H, PATCH_W), dtype=np.float32)

    # torso — bright vertical rectangle
    patch[20:90, 22:42] = 0.8 + RNG.normal(0, 0.05, (70, 20)).clip(-1, 1)

    # head
    patch[8:22, 25:39] = 0.7 + RNG.normal(0, 0.05, (14, 14)).clip(-1, 1)

    # legs — two vertical strips
    patch[90:115, 22:31] = 0.6 + RNG.normal(0, 0.05, (25, 9)).clip(-1, 1)
    patch[90:115, 33:42] = 0.6 + RNG.normal(0, 0.05, (25, 9)).clip(-1, 1)

    # arms
    patch[30:70, 14:22] = 0.5 + RNG.normal(0, 0.05, (40, 8)).clip(-1, 1)
    patch[30:70, 42:50] = 0.5 + RNG.normal(0, 0.05, (40, 8)).clip(-1, 1)

    # background noise
    patch += RNG.normal(0, 0.08, patch.shape)
    return patch.clip(0, 1)


def make_background_patch() -> np.ndarray:
    """Synthetic background: random textures, gradients, and edges."""
    choice = RNG.integers(0, 3)
    if choice == 0:
        # random noise
        patch = RNG.random((PATCH_H, PATCH_W)).astype(np.float32)
    elif choice == 1:
        # horizontal gradient (road / sky)
        patch = np.tile(np.linspace(0, 1, PATCH_H), (PATCH_W, 1)).T.astype(np.float32)
        patch += RNG.normal(0, 0.1, patch.shape)
    else:
        # random blobs (parked cars, buildings)
        patch = RNG.random((PATCH_H, PATCH_W)).astype(np.float32) * 0.3
        for _ in range(RNG.integers(3, 8)):
            r = RNG.integers(0, PATCH_H - 20)
            c = RNG.integers(0, PATCH_W - 20)
            h = RNG.integers(10, 30)
            w = RNG.integers(10, 20)
            patch[r:r + h, c:c + w] = RNG.uniform(0.4, 0.9)
    return patch.clip(0, 1)


def make_dataset(n_pos: int = 500, n_neg: int = 500):
    """Return HOG feature matrix X and labels y."""
    positives = [make_pedestrian_patch() for _ in range(n_pos)]
    negatives = [make_background_patch()  for _ in range(n_neg)]

    X = np.array([hog(p, **HOG_PARAMS) for p in positives + negatives])
    y = np.array([1] * n_pos + [0] * n_neg)
    return X, y, positives, negatives


# ── 2. Hard negative mining ────────────────────────────────────────────────────

def mine_hard_negatives(pipeline, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    """
    Generate background patches that the current model misclassifies as
    pedestrians (false positives), then return their HOG features.

    These are the hardest examples for the SVM — re-training on them
    significantly reduces false positives in practice.
    """
    hard_X, hard_y = [], []
    attempts = 0
    while len(hard_X) < n and attempts < n * 20:
        patch = make_background_patch()
        feat  = hog(patch, **HOG_PARAMS).reshape(1, -1)
        if pipeline.predict(feat)[0] == 1:   # false positive
            hard_X.append(feat[0])
            hard_y.append(0)
        attempts += 1
    print(f"  Hard negative mining: found {len(hard_X)} / {n} requested "
          f"({attempts} attempts)")
    return np.array(hard_X), np.array(hard_y)


# ── 3. Sliding window ──────────────────────────────────────────────────────────

def sliding_window(image: np.ndarray, step: int = 8, scale: float = 1.0
                   ) -> tuple[np.ndarray, int, int]:
    """Yield (patch, row, col) by sliding a window over the image."""
    h, w    = image.shape
    win_h   = int(PATCH_H * scale)
    win_w   = int(PATCH_W * scale)
    for r in range(0, h - win_h, step):
        for c in range(0, w - win_w, step):
            crop  = image[r:r + win_h, c:c + win_w]
            patch = resize(crop, (PATCH_H, PATCH_W), anti_aliasing=True)
            yield patch, r, c, win_h, win_w


def detect(pipeline, image: np.ndarray, scales=(1.0, 1.5, 2.0),
           step: int = 8, conf_threshold: float = 0.6) -> list[tuple]:
    """Run multi-scale sliding window detection. Returns list of (r,c,h,w,conf)."""
    detections = []
    for scale in scales:
        for patch, r, c, wh, ww in sliding_window(image, step=step, scale=scale):
            feat = hog(patch, **HOG_PARAMS).reshape(1, -1)
            prob = pipeline.predict_proba(feat)[0][1]
            if prob >= conf_threshold:
                detections.append((r, c, wh, ww, prob))
    return detections


# ── 4. Non-maximum suppression ─────────────────────────────────────────────────

def iou(boxA: tuple, boxB: tuple) -> float:
    """Intersection over Union for two (r, c, h, w) boxes."""
    rA, cA, hA, wA = boxA[:4]
    rB, cB, hB, wB = boxB[:4]
    inter_r1 = max(rA, rB)
    inter_c1 = max(cA, cB)
    inter_r2 = min(rA + hA, rB + hB)
    inter_c2 = min(cA + wA, cB + wB)
    inter = max(0, inter_r2 - inter_r1) * max(0, inter_c2 - inter_c1)
    union = hA * wA + hB * wB - inter
    return inter / union if union > 0 else 0.0


def nms(detections: list[tuple], iou_threshold: float = 0.3) -> list[tuple]:
    """Suppress overlapping boxes, keeping the highest-confidence one."""
    if not detections:
        return []
    detections = sorted(detections, key=lambda x: x[4], reverse=True)
    kept = []
    while detections:
        best = detections.pop(0)
        kept.append(best)
        detections = [d for d in detections if iou(best, d) < iou_threshold]
    return kept


# ── 5. Synthetic test scene ────────────────────────────────────────────────────

def make_test_scene() -> tuple[np.ndarray, list]:
    """Build a synthetic scene with two pedestrians embedded in background."""
    scene = np.zeros((300, 500), dtype=np.float32)

    # background texture
    scene += RNG.normal(0.3, 0.1, scene.shape)
    scene += np.tile(np.linspace(0.1, 0.5, 300), (500, 1)).T  # sky gradient

    # plant two pedestrians
    gt_boxes = []
    for (r0, c0) in [(50, 80), (60, 300)]:
        ped = make_pedestrian_patch()
        scene[r0:r0 + PATCH_H, c0:c0 + PATCH_W] = ped
        gt_boxes.append((r0, c0, PATCH_H, PATCH_W))

    return scene.clip(0, 1), gt_boxes


# ── 6. Visualisation ───────────────────────────────────────────────────────────

def visualise_hog(patch: np.ndarray) -> None:
    _, hog_img = hog(patch, **{**HOG_PARAMS, "visualize": True})
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(patch, cmap="gray");       axes[0].set_title("Input patch")
    axes[1].imshow(hog_img, cmap="magma");    axes[1].set_title("HOG features")
    for ax in axes: ax.axis("off")
    fig.suptitle("HOG Feature Visualisation", fontweight="bold")
    plt.tight_layout(); plt.show()


def visualise_detections(scene: np.ndarray, detections: list, gt_boxes: list) -> None:
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.imshow(scene, cmap="gray")

    for (r, c, h, w) in gt_boxes:
        ax.add_patch(mpatches.Rectangle(
            (c, r), w, h, linewidth=2, edgecolor="lime", facecolor="none",
            linestyle="--", label="ground truth"))

    for (r, c, h, w, conf) in detections:
        ax.add_patch(mpatches.Rectangle(
            (c, r), w, h, linewidth=2, edgecolor="red", facecolor="none"))
        ax.text(c, r - 4, f"{conf:.2f}", color="red", fontsize=8)

    gt_patch  = mpatches.Patch(edgecolor="lime",  facecolor="none",
                                linestyle="--", label="ground truth", linewidth=2)
    det_patch = mpatches.Patch(edgecolor="red",   facecolor="none",
                                label=f"detection (n={len(detections)})", linewidth=2)
    ax.legend(handles=[gt_patch, det_patch], loc="upper right")
    ax.set_title("HOG + SVM Sliding Window Detector  (after NMS)", fontweight="bold")
    plt.tight_layout(); plt.show()


def visualise_metrics(y_test, y_pred, pipeline) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    ConfusionMatrixDisplay(cm, display_labels=["background", "pedestrian"]).plot(
        ax=axes[0], colorbar=False)
    axes[0].set_title("Confusion Matrix")

    # SVM weight visualisation — reshape to HOG feature map
    svm   = pipeline.named_steps["svm"].estimator
    w     = svm.coef_[0]
    # HOG produces (n_blocks_y, n_blocks_x, cells_per_block_y, cells_per_block_x, orientations)
    # for 128×64 patch with 8px cells, 2×2 block: 15×7×2×2×9 = 3780
    try:
        w_img = w.reshape(15, 7, 2, 2, 9).mean(axis=(2, 3, 4))
        axes[1].imshow(w_img, cmap="RdBu_r", aspect="auto")
        axes[1].set_title("SVM Weights (mean over HOG block)\nblue=background, red=pedestrian")
    except ValueError:
        axes[1].text(0.5, 0.5, "weight reshape not available",
                     ha="center", va="center", transform=axes[1].transAxes)

    plt.tight_layout(); plt.show()


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    print("── 1. Generating synthetic dataset ──────────────────────────────")
    X, y, positives, negatives = make_dataset(n_pos=500, n_neg=500)
    print(f"  X shape: {X.shape}  (N, HOG feature dim)")
    print(f"  Class balance: {y.sum()} pedestrians, {(y==0).sum()} backgrounds")

    # visualise one HOG
    visualise_hog(positives[0])

    print("\n── 2. Training LinearSVC pipeline ───────────────────────────────")
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm",    CalibratedClassifierCV(LinearSVC(C=0.01, max_iter=2000))),
    ])

    cv  = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cvs = cross_val_score(pipeline, X, y, cv=cv, scoring="f1")
    print(f"  5-fold CV F1: {cvs.mean():.3f} ± {cvs.std():.3f}")

    # split and fit
    split = int(0.8 * len(y))
    idx   = RNG.permutation(len(y))
    tr, te = idx[:split], idx[split:]
    pipeline.fit(X[tr], y[tr])

    print("\n── 3. Hard negative mining ──────────────────────────────────────")
    hard_X, hard_y = mine_hard_negatives(pipeline, n=200)
    if len(hard_X):
        X_aug = np.vstack([X[tr], hard_X])
        y_aug = np.hstack([y[tr], hard_y])
        pipeline.fit(X_aug, y_aug)
        print("  Re-trained on augmented set.")

    print("\n── 4. Evaluation ────────────────────────────────────────────────")
    y_pred = pipeline.predict(X[te])
    print(classification_report(y[te], y_pred, target_names=["background", "pedestrian"]))
    visualise_metrics(y[te], y_pred, pipeline)

    print("\n── 5. Sliding window detection on test scene ────────────────────")
    scene, gt_boxes = make_test_scene()
    raw_dets = detect(pipeline, scene, scales=(1.0,), step=12, conf_threshold=0.65)
    final    = nms(raw_dets, iou_threshold=0.3)
    print(f"  Raw detections : {len(raw_dets)}")
    print(f"  After NMS      : {len(final)}")
    print(f"  Ground truth   : {len(gt_boxes)}")
    visualise_detections(scene, final, gt_boxes)


if __name__ == "__main__":
    main()
