from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "data" / "smartphones_cleaned_v6.csv"
OUTPUT = ROOT / "data" / "smartphones_multitask.csv"
SEED = 42
LABELS = ["Thấp", "Trung bình", "Cao"]
C = len(LABELS)
TASKS = ["price", "rating_class"]
FIELDS = {
    "ram_capacity": "RAM (GB)",
    "internal_memory": "Bộ nhớ (GB)",
    "processor_speed": "CPU (GHz)",
    "battery_capacity": "Pin (mAh)",
    "fast_charging": "Sạc nhanh (W, 0 nếu không có)",
    "screen_size": "Màn hình (inch)",
    "refresh_rate": "Tần số quét (Hz)",
    "primary_camera_rear": "Camera sau (MP)",
    "primary_camera_front": "Camera trước (MP)",
    "resolution_width": "Chiều rộng (px)",
    "resolution_height": "Chiều cao (px)",
    "has_5g": "Hỗ trợ 5G",
    "has_nfc": "NFC",
}
NUM = list(FIELDS)
FEATURES = NUM + ["brand_name"]

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
