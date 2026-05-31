from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


DATASET_DIR = Path(
    r"C:\Users\HA TRIEU CHINH\Downloads\dataset_vision_tranfomer\Fruits Classification"
)

ARTIFACTS_DIR = BASE_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "fruit_vit.pth"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
CLASS_NAMES_PATH = ARTIFACTS_DIR / "class_names.json"
MODEL_COMPARISON_PATH = ARTIFACTS_DIR / "model_comparison.json"

IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_EPOCHS = 8
LEARNING_RATE = 3e-4
