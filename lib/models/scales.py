# models/scales.py
YOLOV8_SCALES = {
    # name: (depth_multiple, width_multiple, max_channels)
    "n": (0.33, 0.25, 1024),
    "s": (0.33, 0.50, 1024),
    "m": (0.67, 0.75, 768),
    "l": (1.00, 1.00, 512),
    "x": (1.00, 1.25, 512),
}


def get_scale(scale_name):
    """Return (depth_multiple, width_multiple, max_channels) untuk skala 'n'/'s'/'m'/'l'/'x'."""
    if scale_name not in YOLOV8_SCALES:
        raise ValueError(f"Scale '{scale_name}' tidak dikenal. Pilihan: {list(YOLOV8_SCALES)}")
    return YOLOV8_SCALES[scale_name]
