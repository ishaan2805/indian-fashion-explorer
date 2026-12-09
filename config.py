"""Shared settings for the whole project.

Every script imports its paths from here, so if you move a folder
you only change it in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATA_DIR = ROOT / "data"
CSV_PATH = DATA_DIR / "styles.csv"          # original file from Kaggle
IMAGES_DIR = DATA_DIR / "images"            # the 44k product photos (NOT uploaded to GitHub)

THUMBS_DIR = ROOT / "thumbs"                # small square thumbnails made by prepare_dataset.py
METADATA_PATH = ROOT / "metadata.csv"       # cleaned table, one row per usable image
PREP_REPORT_PATH = ROOT / "prepare_report.txt"

THUMB_SIZE = 128                            # pixels (square)

# ---- Step 2 outputs (extract_features.py) ----
CACHE_DIR = ROOT / "cache"                    # temporary chunks so CLIP can resume
FEATURE_IDS_PATH = ROOT / "feature_ids.npy"   # product ids, same order as the features
COLOUR_PATH = ROOT / "colour_features.npy"    # colour histogram features
EMBEDDINGS_PATH = ROOT / "embeddings.npy"     # CLIP image embeddings
FEATURES_REPORT_PATH = ROOT / "features_report.txt"

CLIP_MODEL = "ViT-B-32-quickgelu"
CLIP_PRETRAINED = "openai"

# ---- Step 3 outputs (grid_generator.py) ----
OUTPUTS_DIR = ROOT / "outputs"                # grid images, comparisons (these ARE committed to GitHub)
