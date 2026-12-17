
import os
import sys
import glob
import json
import time
import random
import pandas as pd
import cv2
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")  # aman untuk Colab; gambar tetap tampil lewat plt.show()/inline
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from torch.utils.data import DataLoader, WeightedRandomSampler

# Pastikan folder proyek (yang berisi folder `models/`) ada di sys.path.
# Di Colab, biasanya working directory sudah otomatis benar setelah %cd ke repo,
# tapi baris ini menjaga supaya `import models...` selalu berhasil.
PROJECT_ROOT = os.getcwd()
if PROJECT_ROOT not in sys.path:
    sys.path.append(PROJECT_ROOT)

# -----------------------------------------------------------------------------
# 1) IMPORT SEMUA KOMPONEN DARI DIR `models/` (TIDAK DIUBAH)
# -----------------------------------------------------------------------------
from models.backbone import YOLOv8Backbone
from models.neck import YOLOv8Neck
from models.neck_ema import YOLOv8NeckEMA, EMA_POSITIONS
from models.head import DecoupledHead
from models.yolov8 import YOLOv8
from models.yolov8_ema import YOLOv8EMA
from models.loss import YOLOv8Loss
from models.assigner import TaskAlignedAssigner
from models.decode import Detect, non_max_suppression
from models.tal_utils import make_anchors, dist2bbox, bbox_iou
from models.scales import get_scale
from models.predictor import YOLOv8Predictor


def demo_models_components(num_classes=3, imgsz=640, device="cpu"):
    """
    Contoh pemakaian LANGSUNG tiap method/function penting di dir `models/`,
    dijalankan terpisah dari training - berguna untuk sanity-check arsitektur
    dan memahami alur data (shape tensor) di tiap tahap.
    """
    print("=" * 70)
    print("DEMO: pemakaian komponen di dir models/")
    print("=" * 70)

    x = torch.randn(2, 3, imgsz, imgsz, device=device)

    # --- Backbone ---
    backbone = YOLOv8Backbone(ch_in=3, base_ch=64).to(device)
    p3, p4, p5 = backbone(x)
    print(f"[backbone] out_channels={backbone.out_channels}")
    print(f"[backbone] P3={tuple(p3.shape)}  P4={tuple(p4.shape)}  P5={tuple(p5.shape)}")

    # --- Neck tanpa EMA ---
    neck = YOLOv8Neck(ch=backbone.out_channels, depth=2).to(device)
    n3, n4, n5 = neck(p3, p4, p5)
    print(f"[neck]      N3={tuple(n3.shape)}  N4={tuple(n4.shape)}  N5={tuple(n5.shape)}")

    # --- Neck + EMA (semua posisi) ---
    neck_ema = YOLOv8NeckEMA(ch=backbone.out_channels, depth=2, ema_factor=8, use_ema=None).to(device)
    n3e, n4e, n5e = neck_ema(p3, p4, p5)
    print(f"[neck+EMA]  N3={tuple(n3e.shape)}  N4={tuple(n4e.shape)}  N5={tuple(n5e.shape)}  "
          f"(posisi EMA aktif: {neck_ema.use_ema})")

    # --- Neck + EMA sebagian posisi saja (contoh: hanya di N3 & N4) ---
    neck_ema_partial = YOLOv8NeckEMA(ch=backbone.out_channels, depth=2, use_ema=["td2", "bu1"]).to(device)
    _ = neck_ema_partial(p3, p4, p5)
    print(f"[neck+EMA partial] posisi EMA aktif: {neck_ema_partial.use_ema} "
          f"(posisi lain otomatis nn.Identity)")

    # --- Head (decoupled) ---
    head = DecoupledHead(ch=backbone.out_channels, num_classes=num_classes, reg_max=16).to(device)
    raw_outputs = head((n3e, n4e, n5e))
    for i, o in enumerate(raw_outputs):
        print(f"[head] output scale {i}: {tuple(o.shape)}  (format: 4*reg_max + num_classes channel)")

    # --- Model utuh (backbone+neck_ema+head digabung) ---
    model = YOLOv8EMA(base_ch=64, num_classes=num_classes, scale="n").to(device)
    outs = model(x)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[YOLOv8EMA] jumlah scale output: {len(outs)}, total params: {n_params:,}")

    # --- make_anchors / dist2bbox (util TAL) ---
    anchor_points, stride_tensor = make_anchors(outs, strides=(8, 16, 32))
    print(f"[tal_utils.make_anchors] anchor_points={tuple(anchor_points.shape)}  "
          f"stride_tensor={tuple(stride_tensor.shape)}")

    # --- TaskAlignedAssigner (contoh dengan GT dummy) ---
    assigner = TaskAlignedAssigner(topk=10, num_classes=num_classes).to(device)
    dummy_gt_labels = torch.randint(0, num_classes, (2, 3, 1), device=device)
    dummy_gt_bboxes = torch.rand(2, 3, 4, device=device) * imgsz
    dummy_gt_bboxes[..., 2:] += dummy_gt_bboxes[..., :2]  # pastikan x2>x1, y2>y1
    dummy_mask = torch.ones(2, 3, 1, device=device)
    dummy_pred_scores = torch.rand(2, anchor_points.shape[0], num_classes, device=device)
    dummy_pred_boxes = torch.rand(2, anchor_points.shape[0], 4, device=device) * imgsz
    dummy_pred_boxes[..., 2:] += dummy_pred_boxes[..., :2]
    t_labels, t_boxes, t_scores, fg_mask = assigner(
        dummy_pred_scores, dummy_pred_boxes, anchor_points * stride_tensor,
        dummy_gt_labels, dummy_gt_bboxes, dummy_mask
    )
    print(f"[assigner] fg_mask positive anchors: {fg_mask.sum().item()} / {fg_mask.numel()}")

    # --- Loss (YOLOv8Loss) ---
    loss_fn = YOLOv8Loss(num_classes=num_classes).to(device)
    targets = {"labels": dummy_gt_labels, "bboxes": dummy_gt_bboxes, "mask": dummy_mask}
    total_loss, loss_items = loss_fn(outs, targets)
    print(f"[loss] total={loss_items['total'].item():.4f}  box={loss_items['box'].item():.4f}  "
          f"cls={loss_items['cls'].item():.4f}  dfl={loss_items['dfl'].item():.4f}")

    # --- Decode + NMS (inference) ---
    model.eval()
    with torch.no_grad():
        raw_eval = model(x)
        detector = Detect(num_classes=num_classes).to(device)
        decoded = detector(raw_eval)             # [B, A, 4+nc]
        dets = non_max_suppression(decoded, conf_thres=0.001, iou_thres=0.5)
    print(f"[decode] decoded shape={tuple(decoded.shape)}  contoh jumlah deteksi img-0 setelah NMS: {len(dets[0])}")

    # --- YOLOv8Predictor (wrapper training/inference otomatis) ---
    predictor = YOLOv8Predictor(model, num_classes=num_classes).to(device)
    predictor.eval()
    with torch.no_grad():
        pred_out = predictor(x)   # otomatis decode karena predictor.training == False
    print(f"[predictor] eval-mode output shape: {tuple(pred_out.shape)}")
    print("=" * 70)


# =============================================================================
# 2) PREPROCESSING: letterbox resize + augmentasi ringan
# =============================================================================
def letterbox(img, new_shape=640, color=(114, 114, 114)):
    """Resize + pad gambar ke ukuran persegi `new_shape`, mempertahankan aspect ratio."""
    h0, w0 = img.shape[:2]
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / h0, new_shape[1] / w0)
    new_unpad = (int(round(w0 * r)), int(round(h0 * r)))
    dw, dh = new_shape[1] - new_unpad[0], new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    if (w0, h0) != new_unpad:
        img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)


def xywhn_to_xyxy_letterboxed(boxes_xywhn, r, pad, orig_w, orig_h):
    """Label YOLO ternormalisasi (relatif gambar asli) -> xyxy pixel absolut pada gambar letterboxed."""
    if len(boxes_xywhn) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    boxes = boxes_xywhn.copy().astype(np.float32)
    boxes[:, 0] *= orig_w
    boxes[:, 1] *= orig_h
    boxes[:, 2] *= orig_w
    boxes[:, 3] *= orig_h

    x1 = boxes[:, 0] - boxes[:, 2] / 2
    y1 = boxes[:, 1] - boxes[:, 3] / 2
    x2 = boxes[:, 0] + boxes[:, 2] / 2
    y2 = boxes[:, 1] + boxes[:, 3] / 2

    x1 = x1 * r + pad[0]
    y1 = y1 * r + pad[1]
    x2 = x2 * r + pad[0]
    y2 = y2 * r + pad[1]
    return np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)


def random_hsv(img, h_gain=0.015, s_gain=0.7, v_gain=0.4):
    """Augmentasi warna ringan (HSV jitter), tidak mengubah koordinat bbox."""
    r = np.random.uniform(-1, 1, 3) * [h_gain, s_gain, v_gain] + 1
    hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    dtype = img.dtype
    x = np.arange(0, 256, dtype=r.dtype)
    lut_hue = ((x * r[0]) % 180).astype(dtype)
    lut_sat = np.clip(x * r[1], 0, 255).astype(dtype)
    lut_val = np.clip(x * r[2], 0, 255).astype(dtype)
    img_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
    return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR)


def random_flip_lr(img, boxes_xyxy, p=0.5):
    """Flip horizontal, sesuaikan bbox xyxy."""
    if np.random.rand() < p and len(boxes_xyxy):
        w = img.shape[1]
        img = np.ascontiguousarray(img[:, ::-1, :])
        boxes_xyxy = boxes_xyxy.copy()
        x1 = w - boxes_xyxy[:, 2]
        x2 = w - boxes_xyxy[:, 0]
        boxes_xyxy[:, 0] = x1
        boxes_xyxy[:, 2] = x2
    return img, boxes_xyxy

import os
import shutil
import cv2
import numpy as np
from tqdm.auto import tqdm


# =============================================================================
# OFFLINE PREPROCESSING
# =============================================================================

def xyxy_letterboxed_to_xywhn(boxes_xyxy, imgsz=640):
    """
    Konversi bbox xyxy pixel pada gambar letterbox
    menjadi format YOLO normalized:
        class xc yc w h
    """
    if len(boxes_xyxy) == 0:
        return np.zeros((0, 4), dtype=np.float32)

    boxes = boxes_xyxy.astype(np.float32).copy()

    xc = (boxes[:, 0] + boxes[:, 2]) / 2.0
    yc = (boxes[:, 1] + boxes[:, 3]) / 2.0
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]

    xc /= imgsz
    yc /= imgsz
    w /= imgsz
    h /= imgsz

    result = np.stack([xc, yc, w, h], axis=1)

    # safety clipping
    result = np.clip(result, 0.0, 1.0)

    return result


def save_yolo_label(label_path, classes, boxes_xywhn):
    """
    Simpan label YOLO:
    class xc yc w h
    """
    with open(label_path, "w") as f:
        for cls, box in zip(classes, boxes_xywhn):
            xc, yc, w, h = box
            f.write(
                f"{int(cls)} "
                f"{xc:.8f} "
                f"{yc:.8f} "
                f"{w:.8f} "
                f"{h:.8f}\n"
            )

def preprocess_one_image(
    img_path,
    lbl_path,
    out_img_path,
    out_lbl_path,
    imgsz=640,
    apply_hsv=False,
    apply_flip=False
):
    """
    Preprocess 1 gambar:
    - read original
    - letterbox -> imgsz x imgsz
    - transform bbox
    - optional HSV
    - optional horizontal flip
    - simpan image + label
    """

    img = cv2.imread(img_path)

    if img is None:
        raise FileNotFoundError(
            f"Gagal membaca gambar: {img_path}"
        )

    h0, w0 = img.shape[:2]

    # ---------------------------------------------------------
    # Load label
    # ---------------------------------------------------------
    classes, boxes_xywhn = load_yolo_labels(lbl_path)

    # ---------------------------------------------------------
    # Letterbox
    # ---------------------------------------------------------
    img_lb, r, pad = letterbox(
        img,
        new_shape=imgsz
    )

    boxes_xyxy = xywhn_to_xyxy_letterboxed(
        boxes_xywhn,
        r,
        pad,
        w0,
        h0
    )

    # ---------------------------------------------------------
    # HSV augmentation
    # ---------------------------------------------------------
    if apply_hsv:
        img_lb = random_hsv(img_lb)

    # ---------------------------------------------------------
    # Horizontal flip
    # ---------------------------------------------------------
    if apply_flip:
        img_lb, boxes_xyxy = random_flip_lr(
            img_lb,
            boxes_xyxy,
            p=1.0
        )

    # ---------------------------------------------------------
    # Clip bbox
    # ---------------------------------------------------------
    if len(boxes_xyxy):

        boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clip(
            0,
            imgsz - 1
        )

        boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clip(
            0,
            imgsz - 1
        )

        valid = (
            (boxes_xyxy[:, 2] > boxes_xyxy[:, 0]) &
            (boxes_xyxy[:, 3] > boxes_xyxy[:, 1])
        )

        boxes_xyxy = boxes_xyxy[valid]
        classes = classes[valid]

    # ---------------------------------------------------------
    # Kembali ke YOLO normalized
    # ---------------------------------------------------------
    boxes_out = xyxy_letterboxed_to_xywhn(
        boxes_xyxy,
        imgsz=imgsz
    )

    # ---------------------------------------------------------
    # Save
    # ---------------------------------------------------------
    os.makedirs(
        os.path.dirname(out_img_path),
        exist_ok=True
    )

    os.makedirs(
        os.path.dirname(out_lbl_path),
        exist_ok=True
    )

    # JPEG agar ukuran storage lebih kecil
    cv2.imwrite(
        out_img_path,
        img_lb,
        [cv2.IMWRITE_JPEG_QUALITY, 95]
    )

    save_yolo_label(
        out_lbl_path,
        classes,
        boxes_out
    )


# =============================================================================
# 3) DATASET & DATA SPLITTING
# =============================================================================
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def get_dynamic_weighted_sampler(pairs, num_classes, load_sampler=None):
    """
    Menghitung bobot secara otomatis berdasarkan frekuensi gambar per kelas.
    Bisa digunakan untuk dataset dengan jumlah kelas berapapun.
    """
    if load_sampler != None:
        sampler = torch.load(
            load_sampler,
            map_location="cpu",
            weights_only=False
        )
        print(f"[Sampler] Berhasil Load Sampler dari {load_sampler}")
    else:
        print("[Sampler] Menghitung bobot dinamis untuk dataset...")
        class_img_counts = np.zeros(num_classes)
        image_classes_list = []

        # 1. Hitung jumlah gambar yang mengandung masing-masing kelas
        for img_path, lbl_path in pairs:
            # Asumsi fungsi load_yolo_labels sudah ada dari script sebelumnya
            classes, _ = load_yolo_labels(lbl_path)
            unique_classes = np.unique(classes)
            image_classes_list.append(unique_classes)
            
            for c in unique_classes:
                if int(c) < num_classes:
                    class_img_counts[int(c)] += 1

        # 2. Hitung bobot per kelas (Inverse Frequency)
        # Ditambah 1e-6 untuk menghindari error pembagian dengan nol jika ada kelas kosong
        total_images = len(pairs)
        class_weights = total_images / (class_img_counts + 1e-6)
        
        # 3. Terapkan bobot ke setiap gambar
        sample_weights = []
        for unique_classes in image_classes_list:
            if len(unique_classes) == 0:
                # Jika gambar kosong (background murni), beri bobot standar (1.0)
                sample_weights.append(1.0)
            else:
                # Jika gambar memiliki beberapa kelas, ambil bobot dari KELAS PALING LANGKA (max)
                valid_classes = [int(c) for c in unique_classes if int(c) < num_classes]
                if len(valid_classes) > 0:
                    weight = np.max(class_weights[valid_classes])
                    sample_weights.append(weight)
                else:
                    sample_weights.append(1.0)
                
        sample_weights = torch.tensor(sample_weights, dtype=torch.float)
        
        # 4. Buat Sampler
        sampler = WeightedRandomSampler(
            weights=sample_weights, 
            num_samples=len(sample_weights), 
            replacement=True
        )
        
        print(f"[Sampler] Selesai! Bobot per kelas (Class 0 hingga {num_classes-1}): {class_weights}")
    return sampler

def parse_data_yaml(yaml_path):
    """Baca data.yaml hasil export Roboflow -> dict {nc, names, train, val, test}."""
    try:
        import yaml
        with open(yaml_path, "r") as f:
            data = yaml.safe_load(f)
    except ImportError:
        # fallback parser super-minimal kalau pyyaml tidak tersedia
        data = {}
        with open(yaml_path, "r") as f:
            for line in f:
                line = line.strip()
                if line.startswith("nc:"):
                    data["nc"] = int(line.split(":")[1].strip())
                elif line.startswith("names:"):
                    names_str = line.split(":", 1)[1].strip()
                    data["names"] = eval(names_str)  # ['a','b',...]
                elif line.startswith(("train:", "val:", "test:")):
                    k, v = line.split(":", 1)
                    data[k.strip()] = v.strip()
    return data


def _label_path_for(img_path, images_dir, labels_dir):
    rel = os.path.relpath(img_path, images_dir)
    rel = os.path.splitext(rel)[0] + ".txt"
    return os.path.join(labels_dir, rel)


def list_image_label_pairs(images_dir, labels_dir):
    """Scan folder gambar, cocokkan dengan file label (jika ada)."""
    img_paths = []
    for ext in IMG_EXTS:
        img_paths.extend(glob.glob(os.path.join(images_dir, "**", f"*{ext}"), recursive=True))
    img_paths = sorted(img_paths)
    return [(p, _label_path_for(p, images_dir, labels_dir)) for p in img_paths]


def split_dataset(pairs, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42, shuffle=True):
    """Split list (img_path, lbl_path) menjadi train/val/test berdasarkan rasio (fallback jika data belum ter-split)."""
    total = train_ratio + val_ratio + test_ratio
    train_ratio, val_ratio, test_ratio = train_ratio / total, val_ratio / total, test_ratio / total

    pairs = list(pairs)
    if shuffle:
        random.Random(seed).shuffle(pairs)

    n = len(pairs)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))

    return pairs[:n_train], pairs[n_train:n_train + n_val], pairs[n_train + n_val:]


def get_data_splits(dataset_root, imgsz=640, train_ratio=0.7, val_ratio=0.2, test_ratio=0.1, seed=42):
    """
    Deteksi otomatis struktur data & kembalikan (train_pairs, val_pairs, test_pairs, class_names).

    Mendukung 2 skenario:
    (a) Data SUDAH ter-split (format Roboflow/Ultralytics):
            dataset_root/train/images, dataset_root/train/labels
            dataset_root/valid/images (atau val/images), .../labels
            dataset_root/test/images,  .../labels
            dataset_root/data.yaml  (opsional, untuk ambil nama kelas)
        -> split Roboflow dipakai APA ADANYA (tidak di-random-split ulang).

    (b) Data BELUM ter-split, hanya:
            dataset_root/images, dataset_root/labels
        -> displit otomatis dengan rasio train_ratio/val_ratio/test_ratio (seed tetap agar reproducible).
    """
    class_names = None
    yaml_path = os.path.join(dataset_root, "data.yaml")
    if os.path.exists(yaml_path):
        info = parse_data_yaml(yaml_path)
        class_names = info.get("names")
        print(f"[data] data.yaml ditemukan: nc={info.get('nc')}  names={class_names}")

    train_dir = os.path.join(dataset_root, "train")
    valid_dir = os.path.join(dataset_root, "valid")
    if not os.path.exists(valid_dir):
        valid_dir = os.path.join(dataset_root, "val")
    test_dir = os.path.join(dataset_root, "test")

    if os.path.isdir(train_dir):
        print("[data] struktur pre-split (Roboflow) terdeteksi -> memakai split apa adanya.")
        train_pairs = list_image_label_pairs(os.path.join(train_dir, "images"), os.path.join(train_dir, "labels"))
        val_pairs = (list_image_label_pairs(os.path.join(valid_dir, "images"), os.path.join(valid_dir, "labels"))
                     if os.path.isdir(valid_dir) else [])
        test_pairs = (list_image_label_pairs(os.path.join(test_dir, "images"), os.path.join(test_dir, "labels"))
                      if os.path.isdir(test_dir) else [])
    else:
        print("[data] tidak ada folder train/valid/test -> melakukan random split otomatis.")
        images_dir = os.path.join(dataset_root, "images")
        labels_dir = os.path.join(dataset_root, "labels")
        pairs = list_image_label_pairs(images_dir, labels_dir)
        train_pairs, val_pairs, test_pairs = split_dataset(
            pairs, train_ratio, val_ratio, test_ratio, seed=seed
        )

    print(f"[data] total: train={len(train_pairs)}  val={len(val_pairs)}  test={len(test_pairs)}")
    return train_pairs, val_pairs, test_pairs, class_names


def load_yolo_labels(lbl_path):
    """Baca file label YOLO -> (classes [N], boxes_xywhn [N,4])."""
    if not os.path.exists(lbl_path):
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)

    classes, boxes = [], []
    with open(lbl_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            c = int(float(parts[0]))
            xc, yc, w, h = map(float, parts[1:5])
            classes.append(c)
            boxes.append([xc, yc, w, h])

    if len(classes) == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0, 4), dtype=np.float32)
    return np.array(classes, dtype=np.int64), np.array(boxes, dtype=np.float32)


class YoloDataset(torch.utils.data.Dataset):
    """Dataset YOLO-format dengan preprocessing letterbox + augmentasi opsional."""
    def __init__(self, pairs, imgsz=640, augment=False, hsv=True, flip=True):
        self.pairs = pairs
        self.imgsz = imgsz
        self.augment = augment
        self.hsv = hsv
        self.flip = flip

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        img_path, lbl_path = self.pairs[idx]
        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(f"Gagal membaca gambar: {img_path}")
        h0, w0 = img.shape[:2]

        classes, boxes_xywhn = load_yolo_labels(lbl_path)

        img_lb, r, pad = letterbox(img, self.imgsz)
        boxes_xyxy = xywhn_to_xyxy_letterboxed(boxes_xywhn, r, pad, w0, h0)

        if self.augment:
            if self.hsv:
                img_lb = random_hsv(img_lb)
            if self.flip:
                img_lb, boxes_xyxy = random_flip_lr(img_lb, boxes_xyxy, p=0.5)

        if len(boxes_xyxy):
            boxes_xyxy[:, [0, 2]] = boxes_xyxy[:, [0, 2]].clip(0, self.imgsz - 1)
            boxes_xyxy[:, [1, 3]] = boxes_xyxy[:, [1, 3]].clip(0, self.imgsz - 1)
            valid = (boxes_xyxy[:, 2] > boxes_xyxy[:, 0]) & (boxes_xyxy[:, 3] > boxes_xyxy[:, 1])
            boxes_xyxy = boxes_xyxy[valid]
            classes = classes[valid]

        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0

        labels = torch.from_numpy(classes).long()
        boxes = torch.from_numpy(boxes_xyxy).float()
        return img_tensor, labels, boxes, img_path

class YoloPreprocessedDataset(torch.utils.data.Dataset):
    """
    Dataset yang gambarnya SUDAH:
    - resize + letterbox
    - augmentation (untuk train jika dibuat offline)
    - bbox sudah disesuaikan

    Saat training hanya:
    read image
    -> RGB
    -> tensor
    """

    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):

        img_path, lbl_path = self.pairs[idx]

        # ---------------------------------------------
        # Image sudah 640x640
        # ---------------------------------------------
        img = cv2.imread(img_path)

        if img is None:
            raise FileNotFoundError(
                f"Gagal membaca: {img_path}"
            )

        # Safety check
        if img.shape[0] != img.shape[1]:
            raise ValueError(
                f"Gambar bukan square: "
                f"{img_path} -> {img.shape}"
            )

        # ---------------------------------------------
        # Load label
        # ---------------------------------------------
        classes, boxes_xywhn = load_yolo_labels(
            lbl_path
        )

        # ---------------------------------------------
        # Convert normalized YOLO -> xyxy pixel
        # ---------------------------------------------
        if len(boxes_xywhn):

            h, w = img.shape[:2]

            xc = boxes_xywhn[:, 0] * w
            yc = boxes_xywhn[:, 1] * h
            bw = boxes_xywhn[:, 2] * w
            bh = boxes_xywhn[:, 3] * h

            x1 = xc - bw / 2
            y1 = yc - bh / 2
            x2 = xc + bw / 2
            y2 = yc + bh / 2

            boxes_xyxy = np.stack(
                [x1, y1, x2, y2],
                axis=1
            ).astype(np.float32)

        else:
            boxes_xyxy = np.zeros(
                (0, 4),
                dtype=np.float32
            )

        # ---------------------------------------------
        # BGR -> RGB
        # ---------------------------------------------
        img_rgb = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )

        # ---------------------------------------------
        # numpy -> tensor
        # ---------------------------------------------
        img_tensor = (
            torch.from_numpy(img_rgb)
            .permute(2, 0, 1)
            .float()
            / 255.0
        )

        labels = torch.from_numpy(
            classes
        ).long()

        boxes = torch.from_numpy(
            boxes_xyxy
        ).float()

        return (
            img_tensor,
            labels,
            boxes,
            img_path
        )


def yolo_collate_fn(batch):
    """Gabungkan batch dengan jumlah objek berbeda-beda, dipadding ke N_max."""
    imgs, labels_list, boxes_list, paths = zip(*batch)
    imgs = torch.stack(imgs, 0)

    n_max = max(1, max(len(l) for l in labels_list))
    bs = len(labels_list)

    labels = torch.zeros((bs, n_max, 1), dtype=torch.long)
    bboxes = torch.zeros((bs, n_max, 4), dtype=torch.float32)
    mask = torch.zeros((bs, n_max, 1), dtype=torch.float32)

    for i, (lab, box) in enumerate(zip(labels_list, boxes_list)):
        n = len(lab)
        if n > 0:
            labels[i, :n, 0] = lab
            bboxes[i, :n, :] = box
            mask[i, :n, 0] = 1.0

    return imgs, {"labels": labels, "bboxes": bboxes, "mask": mask}, paths



def build_dataloaders_from_splits_old(train_pairs, val_pairs, test_pairs, num_classes, imgsz=640,
                                   batch_size=16, num_workers=2, augment_train=True):
    
    train_ds = YoloDataset(train_pairs, imgsz=imgsz, augment=augment_train)
    val_ds = YoloDataset(val_pairs, imgsz=imgsz, augment=False)
    test_ds = YoloDataset(test_pairs, imgsz=imgsz, augment=False)

    # Panggil sampler dinamis dengan num_classes
    train_sampler = get_dynamic_weighted_sampler(train_pairs, num_classes)
    
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=train_sampler,
        num_workers=num_workers,
        collate_fn=yolo_collate_fn,
        drop_last=True,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
    )

    # Loader Val dan Test tidak perlu diubah, tetap pakai shuffle=False
    val_loader = (DataLoader(
                    val_ds,
                    batch_size=batch_size,
                    shuffle=False,
                    num_workers=num_workers,
                    collate_fn=yolo_collate_fn,
                    pin_memory=True,
                    persistent_workers=(num_workers > 0),
                ) if len(val_ds) else None)
    
    test_loader = (DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                               num_workers=num_workers, collate_fn=yolo_collate_fn)
                   if len(test_ds) else None)
                   
    return train_loader, val_loader, test_loader

def build_dataloaders_from_splits(
    train_pairs,
    val_pairs,
    test_pairs,
    batch_size=16,
    num_workers=8
):

    train_ds = YoloPreprocessedDataset(
        train_pairs
    )

    val_ds = YoloPreprocessedDataset(
        val_pairs
    )

    test_ds = YoloPreprocessedDataset(
        test_pairs
    )

    # ---------------------------------------------------------
    # Sampler
    # ---------------------------------------------------------

    # ---------------------------------------------------------
    # TRAIN
    # ---------------------------------------------------------
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=yolo_collate_fn,
        drop_last=True,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        prefetch_factor=4 if num_workers > 0 else None,
    )

    # ---------------------------------------------------------
    # VAL
    # ---------------------------------------------------------
    val_loader = (
        DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=yolo_collate_fn,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
            prefetch_factor=4 if num_workers > 0 else None,
        )
        if len(val_ds)
        else None
    )

    # ---------------------------------------------------------
    # TEST
    # ---------------------------------------------------------
    test_loader = (
        DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            collate_fn=yolo_collate_fn,
            pin_memory=True,
            persistent_workers=(num_workers > 0),
            prefetch_factor=4 if num_workers > 0 else None,
        )
        if len(test_ds)
        else None
    )

    return train_loader, val_loader, test_loader

def build_dataset_yolo_preprocessed(
    dataset_root,
    output_root,
    imgsz=640,
    augment_train=True,
    hsv=True,
    flip=True,
    overwrite=False
):
    """
    Membuat dataset YOLO baru yang sudah:
    - resize + letterbox
    - bbox disesuaikan
    - optional HSV augmentation
    - optional horizontal flip augmentation

    Struktur output:
        output_root/
            train/
                images/
                labels/
            val/
                images/
                labels/
            test/
                images/
                labels/

    Train:
        original
        + optional augmented copy

    Val/Test:
        hanya preprocessing tanpa augmentation.
    """

    if os.path.exists(output_root):

        if overwrite:
            print(
                f"[preprocess] Menghapus dataset lama: "
                f"{output_root}"
            )
            shutil.rmtree(output_root)

        else:
            raise FileExistsError(
                f"Output sudah ada: {output_root}\n"
                f"Gunakan overwrite=True jika ingin membuat ulang."
            )

    os.makedirs(output_root, exist_ok=True)

    print("=" * 80)
    print("OFFLINE PREPROCESSING DATASET")
    print("=" * 80)
    print(f"Input : {dataset_root}")
    print(f"Output: {output_root}")
    print(f"Image : {imgsz}x{imgsz}")
    print()

    # ---------------------------------------------------------
    # Copy data.yaml jika ada
    # ---------------------------------------------------------
    yaml_src = os.path.join(
        dataset_root,
        "data.yaml"
    )

    if os.path.exists(yaml_src):

        shutil.copy2(
            yaml_src,
            os.path.join(
                output_root,
                "data.yaml"
            )
        )

        print("[preprocess] data.yaml disalin.")

    # ---------------------------------------------------------
    # Process masing-masing split
    # ---------------------------------------------------------
    split_mapping = {
        "train": "train",
        "val": "val",
        "test": "test",
    }

    # support valid/
    if os.path.isdir(
        os.path.join(dataset_root, "valid")
    ):
        split_mapping["val"] = "valid"

    for output_split, input_split in split_mapping.items():

        input_images = os.path.join(
            dataset_root,
            input_split,
            "images"
        )

        input_labels = os.path.join(
            dataset_root,
            input_split,
            "labels"
        )

        output_images = os.path.join(
            output_root,
            output_split,
            "images"
        )

        output_labels = os.path.join(
            output_root,
            output_split,
            "labels"
        )

        if not os.path.isdir(input_images):
            print(
                f"[preprocess] Skip {input_split}: "
                f"folder tidak ditemukan."
            )
            continue

        pairs = list_image_label_pairs(
            input_images,
            input_labels
        )

        print()
        print(
            f"[preprocess] {input_split.upper()}: "
            f"{len(pairs)} images"
        )

        for img_path, lbl_path in tqdm(
            pairs,
            desc=f"Preprocess {input_split}"
        ):

            filename = os.path.basename(
                img_path
            )

            stem, ext = os.path.splitext(
                filename
            )

            # -------------------------------------------------
            # ORIGINAL
            # -------------------------------------------------
            out_img = os.path.join(
                output_images,
                f"{stem}.jpg"
            )

            out_lbl = os.path.join(
                output_labels,
                f"{stem}.txt"
            )

            preprocess_one_image(
                img_path=img_path,
                lbl_path=lbl_path,
                out_img_path=out_img,
                out_lbl_path=out_lbl,
                imgsz=imgsz,
                apply_hsv=False,
                apply_flip=False
            )

            # -------------------------------------------------
            # TRAIN AUGMENTATION
            # -------------------------------------------------
            if (
                input_split == "train"
                and augment_train
                and (hsv or flip)
            ):

                aug_img = os.path.join(
                    output_images,
                    f"{stem}_aug.jpg"
                )

                aug_lbl = os.path.join(
                    output_labels,
                    f"{stem}_aug.txt"
                )

                preprocess_one_image(
                    img_path=img_path,
                    lbl_path=lbl_path,
                    out_img_path=aug_img,
                    out_lbl_path=aug_lbl,
                    imgsz=imgsz,
                    apply_hsv=hsv,
                    apply_flip=flip
                )

        print(
            f"[preprocess] {output_split} selesai."
        )

    print()
    print("=" * 80)
    print("PREPROCESSING SELESAI")
    print("=" * 80)
    print(f"Dataset baru: {output_root}")

# =============================================================================
# 4) METRICS: precision/recall/AP/mAP
# =============================================================================
def box_iou_xyxy(box1, box2, eps=1e-7):
    area1 = (box1[:, 2] - box1[:, 0]).clamp(0) * (box1[:, 3] - box1[:, 1]).clamp(0)
    area2 = (box2[:, 2] - box2[:, 0]).clamp(0) * (box2[:, 3] - box2[:, 1]).clamp(0)
    lt = torch.max(box1[:, None, :2], box2[None, :, :2])
    rb = torch.min(box1[:, None, 2:], box2[None, :, 2:])
    wh = (rb - lt).clamp(0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2[None, :] - inter + eps
    return inter / union


def compute_ap(recall, precision):
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([1.0], precision, [0.0]))

    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))

    x = np.linspace(0, 1, 101)
    ap = np.trapezoid(np.interp(x, mrec, mpre), x)

    return ap


class DetMetrics:
    """Akumulasi prediksi vs GT lalu hitung precision/recall/AP per kelas & mAP."""
    def __init__(self, num_classes, iou_thresholds=None):
        self.nc = num_classes
        self.iou_thresholds = (
            np.linspace(0.50, 0.95, 10)
            if iou_thresholds is None
            else np.asarray(iou_thresholds, dtype=np.float32)
        )
        self.stats = []

    def update(self, preds, targets):
        for pred, tgt in zip(preds, targets):
            gt_boxes, gt_labels = tgt["boxes"], tgt["labels"]
            n_gt = len(gt_labels)

            if pred is None or len(pred) == 0:
                if n_gt:
                    self.stats.append((np.zeros(0), np.zeros((0, len(self.iou_thresholds)), dtype=bool),
                                        np.zeros(0), gt_labels.cpu().numpy()))
                continue

            pred_boxes = pred[:, :4]
            pred_conf = pred[:, 4].cpu().numpy()
            pred_cls = pred[:, 5].cpu().numpy()
            correct = np.zeros((len(pred), len(self.iou_thresholds)), dtype=bool)

            if n_gt:
                iou = box_iou_xyxy(pred_boxes, gt_boxes).cpu().numpy()
                cls_match = pred_cls[:, None] == gt_labels.cpu().numpy()[None, :]
                order = np.argsort(-pred_conf)

                for ti, thr in enumerate(self.iou_thresholds):
                    matched_gt = set()

                    for pi in order:
                        valid = cls_match[pi].copy()

                        if matched_gt:
                            valid[list(matched_gt)] = False

                        if not np.any(valid):
                            continue

                        candidates = np.where(valid, iou[pi], -1.0)
                        best_j = np.argmax(candidates)
                        best_iou = candidates[best_j]

                        if best_iou >= thr:
                            correct[pi, ti] = True
                            matched_gt.add(best_j)

            self.stats.append((pred_conf, correct, pred_cls, gt_labels.cpu().numpy()))

    def compute(self):
        if len(self.stats) == 0:
            return {"map50": 0.0, "map5095": 0.0, "per_class": {}}

        conf = np.concatenate([s[0] for s in self.stats])
        correct = (np.concatenate([s[1] for s in self.stats]) if len(conf)
                   else np.zeros((0, len(self.iou_thresholds)), dtype=bool))
        pred_cls = np.concatenate([s[2] for s in self.stats])
        target_cls = np.concatenate([s[3] for s in self.stats])

        unique_classes = np.unique(target_cls) if len(target_cls) else np.unique(pred_cls)
        ap_table = np.zeros((len(unique_classes), len(self.iou_thresholds)))
        per_class = {}

        for ci, c in enumerate(unique_classes):
            pc_mask = pred_cls == c
            n_gt = (target_cls == c).sum()
            n_p = pc_mask.sum()
            if n_p == 0 or n_gt == 0:
                per_class[int(c)] = {"ap50": 0.0, "precision": 0.0, "recall": 0.0}
                continue

            c_conf = conf[pc_mask]
            c_correct = correct[pc_mask]
            order = np.argsort(-c_conf)
            c_correct = c_correct[order]

            tp = np.cumsum(c_correct, axis=0)
            fp = np.cumsum(~c_correct, axis=0)
            recall = tp / (n_gt + 1e-16)
            precision = tp / (tp + fp + 1e-16)

            for ti in range(len(self.iou_thresholds)):
                ap_table[ci, ti] = compute_ap(recall[:, ti], precision[:, ti])

            per_class[int(c)] = {
                "ap50": float(ap_table[ci, 0]),
                "precision": float(precision[-1, 0]) if len(precision) else 0.0,
                "recall": float(recall[-1, 0]) if len(recall) else 0.0,
            }

        map50 = float(ap_table[:, 0].mean()) if len(ap_table) else 0.0
        map5095 = float(ap_table.mean()) if len(ap_table) else 0.0
        return {"map50": map50, "map5095": map5095, "per_class": per_class}

    def reset(self):
        self.stats = []


# =============================================================================
# 5) ENGINE: train_one_epoch & validate
# =============================================================================
def train_one_epoch(model, loss_fn, loader, optimizer, device, epoch, total_epochs,
                     grad_clip=10.0):
    model.train()
    running = {"total": 0.0, "box": 0.0, "cls": 0.0, "dfl": 0.0}
    n_batches = len(loader)

    pbar = tqdm(loader, desc=f"Train [{epoch}/{total_epochs}]", leave=False)
    for imgs, targets, _paths in pbar:
        imgs = imgs.to(device, non_blocking=True)
        # FIX: pindahkan seluruh targets ke device sebelum masuk loss_fn,
        # supaya tidak ada operasi campur CPU-GPU implisit di dalam loss_fn.
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}

        raw_outputs = model(imgs)
        loss, loss_items = loss_fn(raw_outputs, targets)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        bs = imgs.shape[0]
        running["total"] += loss_items["total"].item()
        running["box"] += loss_items["box"].item()
        running["cls"] += loss_items["cls"].item()
        running["dfl"] += loss_items["dfl"].item()
        pbar.set_postfix({k: f"{v / (pbar.n + 1):.4f}" for k, v in running.items()})

    return {k: v / n_batches for k, v in running.items()}


@torch.no_grad()
def validate(model, loss_fn, loader, device, compute_map=False, num_classes=80,
             conf_thres=0.001, iou_thres=0.6, strides=(8, 16, 32), reg_max=16):
    """Loss validasi + (opsional) mAP@0.5 / mAP@0.5:0.95."""
    model.eval()
    running = {"total": 0.0, "box": 0.0, "cls": 0.0, "dfl": 0.0}
    n_batches = len(loader)

    detector = Detect(num_classes=num_classes, reg_max=reg_max, strides=strides).to(device)
    det_metrics = DetMetrics(num_classes) if compute_map else None

    pbar = tqdm(loader, desc="Validate", leave=False)
    for imgs, targets, _paths in pbar:
        imgs = imgs.to(device, non_blocking=True)
        # FIX: sama seperti train_one_epoch — pindahkan sekali di sini,
        # lalu dipakai ulang di bawah untuk mAP tanpa transfer lagi.
        targets = {k: v.to(device, non_blocking=True) for k, v in targets.items()}

        raw_outputs = model(imgs)
        loss, loss_items = loss_fn(raw_outputs, targets)

        bs = imgs.shape[0]
        running["total"] += loss_items["total"].item()
        running["box"] += loss_items["box"].item()
        running["cls"] += loss_items["cls"].item()
        running["dfl"] += loss_items["dfl"].item()

        if compute_map:
            decoded = detector(raw_outputs)
            preds = non_max_suppression(decoded, conf_thres=conf_thres, iou_thres=iou_thres)

            # FIX: tidak perlu .to(device) lagi, targets sudah di GPU dari atas.
            gt_labels = targets["labels"]
            gt_bboxes = targets["bboxes"]
            gt_mask = targets["mask"].squeeze(-1).bool()

            batch_targets = []
            for b in range(bs):
                m = gt_mask[b]
                lab = gt_labels[b][m]
                lab = lab.squeeze(-1) if lab.dim() > 1 else lab
                batch_targets.append({"boxes": gt_bboxes[b][m], "labels": lab})
            det_metrics.update(preds, batch_targets)

    result = {k: v / n_batches for k, v in running.items()}
    if compute_map:
        map_out = det_metrics.compute()
        result["map50"] = map_out["map50"]
        result["map5095"] = map_out["map5095"]
        result["per_class"] = map_out["per_class"]
    return result


# =============================================================================
# 6) PLOTTING
# =============================================================================
def plot_loss_curves(history, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    epochs = np.arange(1, len(history["train_total"]) + 1)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    pairs = [("total", "Total Loss"), ("box", "Box (CIoU) Loss"),
             ("cls", "Classification Loss"), ("dfl", "DFL Loss")]
    for ax, (key, title) in zip(axes.flat, pairs):
        ax.plot(epochs, history[f"train_{key}"], label="train", marker="o", markersize=3)
        if len(history[f"val_{key}"]) == len(epochs):
            ax.plot(epochs, history[f"val_{key}"], label="val", marker="s", markersize=3)
        ax.set_title(title)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        ax.grid(alpha=0.3)

    fig.suptitle("Training vs Validation Loss")
    fig.tight_layout()
    path = os.path.join(out_dir, "loss_curves.png")
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"[plot] saved {path}")
    return path


def plot_map_curve(history, out_dir):
    if "val_map50" not in history or len(history["val_map50"]) == 0:
        return None
    os.makedirs(out_dir, exist_ok=True)
    epochs_all = np.arange(1, len(history["val_map50"]) + 1)
    map50 = np.array(history["val_map50"], dtype=float)
    map5095 = np.array(history.get("val_map5095", []), dtype=float)

    valid = ~np.isnan(map50)   # FIX: hanya plot epoch yang benar-benar punya nilai mAP
    epochs = epochs_all[valid]

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(epochs, map50[valid], label="mAP@0.5", marker="o")
    if len(map5095) == len(epochs_all):
        ax.plot(epochs, map5095[valid], label="mAP@0.5:0.95", marker="s")
    ax.set_xlabel("Epoch (checkpoint mAP)")
    ax.set_ylabel("mAP")
    ax.set_title("Validation mAP")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "map_curve.png")
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"[plot] saved {path}")
    return path


def plot_lr_curve(history, out_dir):
    if "lr" not in history or len(history["lr"]) == 0:
        return None
    os.makedirs(out_dir, exist_ok=True)
    epochs = np.arange(1, len(history["lr"]) + 1)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["lr"], marker="o")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "lr_curve.png")
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"[plot] saved {path}")
    return path


def plot_test_per_class(per_class_dict, out_dir, class_names=None):
    os.makedirs(out_dir, exist_ok=True)
    classes = sorted(per_class_dict.keys())
    ap50 = [per_class_dict[c]["ap50"] for c in classes]
    names = [class_names[c] if class_names and c < len(class_names) else str(c) for c in classes]

    fig, ax = plt.subplots(figsize=(max(6, len(classes) * 0.6), 5))
    ax.bar(names, ap50, color="steelblue")
    ax.set_ylabel("AP@0.5")
    ax.set_title("Per-Class AP@0.5 (Test Set)")
    ax.set_ylim(0, 1)
    plt.xticks(rotation=45, ha="right")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "test_per_class_ap50.png")
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"[plot] saved {path}")
    return path


def draw_boxes_on_image(img_rgb, boxes, labels, scores=None, class_names=None, color=(255, 56, 56)):
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img_rgb)
    for i, box in enumerate(boxes):
        x1, y1, x2, y2 = box
        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                              edgecolor=np.array(color) / 255.0, linewidth=2)
        ax.add_patch(rect)
        cls = int(labels[i])
        name = class_names[cls] if class_names and cls < len(class_names) else str(cls)
        text = name if scores is None else f"{name} {scores[i]:.2f}"
        ax.text(x1, max(y1 - 5, 0), text, color="white", fontsize=9,
                 bbox=dict(facecolor=np.array(color) / 255.0, alpha=0.7, pad=1))
    ax.axis("off")
    fig.tight_layout()
    return fig


def save_history_json(history, out_dir, filename="history.json"):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, filename)
    with open(path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"[log] saved {path}")
    return path

def save_history_excel(history, out_dir, filename="history.xlsx"):
    os.makedirs(out_dir, exist_ok=True)
    
    path = os.path.join(out_dir, filename)
    df = pd.DataFrame(history)
    df.to_excel(path, index=False)
    print(f"[log] saved {path}")
    return path

def format_duration(seconds):
    """Ubah detik -> string 'HH:MM:SS' yang enak dibaca."""
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def plot_epoch_time_curve(history, out_dir):
    """Plot durasi tiap epoch (detik) - berguna untuk cek konsistensi kecepatan training."""
    if "epoch_time_sec" not in history or len(history["epoch_time_sec"]) == 0:
        return None
    os.makedirs(out_dir, exist_ok=True)
    epochs = np.arange(1, len(history["epoch_time_sec"]) + 1)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, history["epoch_time_sec"], marker="o", color="purple")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Waktu (detik)")
    total_str = format_duration(sum(history["epoch_time_sec"]))
    ax.set_title(f"Waktu Training per Epoch (total: {total_str})")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path = os.path.join(out_dir, "epoch_time_curve.png")
    fig.savefig(path, dpi=150)
    plt.show()
    plt.close(fig)
    print(f"[plot] saved {path}")
    return path


# =============================================================================
# 7) FUNGSI HIGH-LEVEL: build_model, fit (training-validasi), evaluate (testing/predict)
# =============================================================================
def build_model(num_classes, use_ema=True, scale="n", base_ch=64, neck_depth=2,
                 reg_max=16, ema_factor=8, ema_positions=None, device="cpu"):
    """Bangun YOLOv8 (EMA opsional) dari komponen di dir models/."""
    common_kwargs = dict(ch_in=3, base_ch=base_ch, neck_depth=neck_depth,
                          num_classes=num_classes, reg_max=reg_max, scale=scale)
    if use_ema:
        model = YOLOv8EMA(ema_factor=ema_factor, use_ema=ema_positions, **common_kwargs)
    else:
        model = YOLOv8(**common_kwargs)
    return model.to(device)


def fit(model, train_loader, val_loader, num_classes, epochs=50, lr=1e-3, weight_decay=1e-2, 
        reg_max=16, map_every=0, out_dir="runs/exp", device="cpu", resume=None, patience=20):
    """
    Training + validasi (fit) YOLOv8/(EMA) untuk N epoch.
    Menyimpan checkpoint terbaik (`best.pt`) & terakhir (`last.pt`), history.json,
    dan grafik loss/mAP/LR di `out_dir`. Return: history (dict).
    """
    os.makedirs(out_dir, exist_ok=True)
    loss_fn = YOLOv8Loss(num_classes=num_classes, reg_max=reg_max).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    start_epoch = 1
    best_map = -float("inf")
    epochs_without_improvement = 0
    history = {"train_total": [], "val_total": [], "train_box": [], "val_box": [],
               "train_cls": [], "val_cls": [], "train_dfl": [], "val_dfl": [],
               "val_map50": [], "val_map5095": [], "lr": [], "epoch_time_sec": []}

    if resume and os.path.exists(resume):
        ckpt = torch.load(resume, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = ckpt["epoch"] + 1
        best_map = ckpt.get("best_map", best_map)
        history = ckpt.get("history", history)
        history.setdefault("epoch_time_sec", [])   # jaga-jaga resume dari checkpoint lama
        print(f"[fit] resumed dari {resume}, lanjut epoch {start_epoch}")

    fit_start_time = time.time()   # <-- mulai stopwatch total training (di sini, bukan dari epoch 1
                                    #     kalau resume, supaya waktu yang dicatat = waktu run SEKARANG saja)
    for epoch in range(start_epoch, epochs + 1):
        t0 = time.time()

        train_metrics = train_one_epoch(model, loss_fn, train_loader, optimizer, device, epoch, epochs)

        compute_map = val_loader is not None
        if val_loader is not None:
            val_metrics = validate(model, loss_fn, val_loader, device,
                                    compute_map=compute_map, num_classes=num_classes, reg_max=reg_max)
        else:
            val_metrics = {
                "total": float("nan"),
                "box": float("nan"),
                "cls": float("nan"),
                "dfl": float("nan"),
                "map50": float("nan"),
                "map5095": float("nan"),
            }

        scheduler.step()

        history["train_total"].append(train_metrics["total"])
        history["train_box"].append(train_metrics["box"])
        history["train_cls"].append(train_metrics["cls"])
        history["train_dfl"].append(train_metrics["dfl"])
        history["val_total"].append(val_metrics["total"])
        history["val_box"].append(val_metrics["box"])
        history["val_cls"].append(val_metrics["cls"])
        history["val_dfl"].append(val_metrics["dfl"])
        history["lr"].append(optimizer.param_groups[0]["lr"])
        if compute_map:
            history["val_map50"].append(val_metrics["map50"])
            history["val_map5095"].append(val_metrics["map5095"])

        dt = time.time() - t0
        history["epoch_time_sec"].append(dt)

        map_str = f"  mAP50={val_metrics.get('map50', float('nan')):.4f}" if compute_map else ""
        print(
            f"\n[Epoch {epoch}/{epochs}]"
        )

        print(
            f"  Train | "
            f"loss={train_metrics['total']:.4f} "
            f"box={train_metrics['box']:.4f} "
            f"cls={train_metrics['cls']:.4f} "
            f"dfl={train_metrics['dfl']:.4f}"
        )

        print(
            f"  Val   | "
            f"loss={val_metrics['total']:.4f} "
            f"box={val_metrics['box']:.4f} "
            f"cls={val_metrics['cls']:.4f} "
            f"dfl={val_metrics['dfl']:.4f} "
            f"mAP50={val_metrics['map50']:.4f} "
            f"mAP50-95={val_metrics['map5095']:.4f}"
        )

        print(
            f"  Time  | "
            f"{dt:.1f}s"
        )

        ckpt = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "epoch": epoch, "best_map": best_map, "history": history}
        torch.save(ckpt, os.path.join(out_dir, "last.pt"))
        current_map = val_metrics["map50"]
        if current_map > best_map:
            best_map = current_map
            ckpt["best_map"] = best_map
            
            epochs_without_improvement = 0
            torch.save(ckpt, os.path.join(out_dir, "best.pt"))
            print(f"  -> checkpoint terbaik baru disimpan (map50={best_map}) ")
        else:
            epochs_without_improvement += 1
            print(f"  -> Tidak ada Perubahan. Patience: {epochs_without_improvement}/{patience}")
        if epochs_without_improvement >= patience:
            print(f"Early stopping dipicu pada epoch {epoch}!")
            break

    total_time_sec = time.time() - fit_start_time
    history["total_training_time_sec"] = total_time_sec   # scalar, bukan list -> waktu total run ini saja

    save_history_json(history, out_dir)
    save_history_excel(history, out_dir)
    plot_loss_curves(history, out_dir)
    plot_map_curve(history, out_dir)
    plot_lr_curve(history, out_dir)
    plot_epoch_time_curve(history, out_dir)

    avg_epoch_time = np.mean(history["epoch_time_sec"]) if history["epoch_time_sec"] else float("nan")
    print(f"[fit] Total waktu training run ini: {format_duration(total_time_sec)} "
          f"({total_time_sec:.1f} detik)  |  rata-rata/epoch: {avg_epoch_time:.1f}s")
    print(f"[fit] selesai. Checkpoint & grafik ada di: {out_dir}")
    return history


@torch.no_grad()
def evaluate(model, test_loader, num_classes, class_names=None, conf_thres=0.001, iou_thres=0.45,
             reg_max=16, num_vis=8, out_dir="runs/exp/test", device="cpu"):
    """
    Evaluasi/testing (predict) pada test_loader: hitung mAP@0.5 & mAP@0.5:0.95,
    precision/recall per kelas, simpan grafik bar-chart AP per kelas, dan
    beberapa contoh gambar hasil deteksi. Return: dict hasil metrik.
    """
    os.makedirs(out_dir, exist_ok=True)
    vis_dir = os.path.join(out_dir, "predictions")
    os.makedirs(vis_dir, exist_ok=True)

    model.eval()
    detector = Detect(num_classes=num_classes, reg_max=reg_max).to(device)
    det_metrics = DetMetrics(num_classes)

    n_saved = 0
    for imgs, targets, paths in tqdm(test_loader, desc="Testing"):
        imgs = imgs.to(device)
        raw_outputs = model(imgs)
        decoded = detector(raw_outputs)
        preds = non_max_suppression(decoded, conf_thres=conf_thres, iou_thres=iou_thres)

        gt_labels = targets["labels"].to(device)
        gt_bboxes = targets["bboxes"].to(device)
        gt_mask = targets["mask"].to(device).squeeze(-1).bool()

        batch_targets = []
        for b in range(imgs.shape[0]):
            m = gt_mask[b]
            lab = gt_labels[b][m]
            lab = lab.squeeze(-1) if lab.dim() > 1 else lab
            batch_targets.append({"boxes": gt_bboxes[b][m], "labels": lab})
        det_metrics.update(preds, batch_targets)

        for b in range(imgs.shape[0]):
            if n_saved >= num_vis:
                continue
            img_np = (imgs[b].detach().cpu().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            det = preds[b]
            if len(det):
                boxes = det[:, :4].cpu().numpy()
                scores = det[:, 4].cpu().numpy()
                labels = det[:, 5].cpu().numpy()
            else:
                boxes, scores, labels = np.zeros((0, 4)), np.zeros(0), np.zeros(0)
            fig = draw_boxes_on_image(img_np, boxes, labels, scores, class_names=class_names)
            fname = os.path.basename(paths[b])
            fig.savefig(os.path.join(vis_dir, f"pred_{fname}.png"), dpi=120)
            plt.close(fig)
            n_saved += 1

    results = det_metrics.compute()
    print(f"[evaluate] mAP@0.5      = {results['map50']:.4f}")
    print(f"[evaluate] mAP@0.5:0.95 = {results['map5095']:.4f}")
    for c, m in sorted(results["per_class"].items()):
        name = class_names[c] if class_names and c < len(class_names) else str(c)
        print(f"    class {name:>15s}: AP50={m['ap50']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}")

    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)
    plot_test_per_class(results["per_class"], out_dir, class_names=class_names)

    print(f"[evaluate] selesai. Hasil ada di: {out_dir}")
    return results


@torch.no_grad()
def predict_image(model, image_path, num_classes, imgsz=640, conf_thres=0.25, iou_thres=0.45,
                   reg_max=16, class_names=None, device="cpu", save_path=None):
    """Prediksi 1 gambar tunggal, kembalikan tensor deteksi [N,6] (x1,y1,x2,y2,conf,cls) + tampilkan/simpan hasil."""
    model.eval()
    detector = Detect(num_classes=num_classes, reg_max=reg_max).to(device)

    img_bgr = cv2.imread(image_path)
    if img_bgr is None:
        raise FileNotFoundError(f"Gagal membaca gambar: {image_path}")
    img_lb, r, pad = letterbox(img_bgr, imgsz)
    img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).float().unsqueeze(0).to(device) / 255.0

    raw = model(x)
    decoded = detector(raw)
    det = non_max_suppression(decoded, conf_thres=conf_thres, iou_thres=iou_thres)[0]

    boxes = det[:, :4].cpu().numpy() if len(det) else np.zeros((0, 4))
    scores = det[:, 4].cpu().numpy() if len(det) else np.zeros(0)
    labels = det[:, 5].cpu().numpy() if len(det) else np.zeros(0)

    fig = draw_boxes_on_image(img_rgb, boxes, labels, scores, class_names=class_names)
    if save_path:
        fig.savefig(save_path, dpi=120)
        print(f"[predict_image] hasil disimpan di {save_path}")
    plt.show()
    plt.close(fig)
    return det