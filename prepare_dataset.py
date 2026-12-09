"""Step 1 - Prepare the dataset.

What this script does, in plain words:
  1. Reads styles.csv and skips the few broken rows.
  2. Cleans the labels (fills blanks with "Unknown", fixes types).
  3. Checks that every product has a real, readable image.
  4. Makes a small square thumbnail for every good image.
  5. Saves metadata.csv (one row per usable product) and a short report.

Run it:
    python prepare_dataset.py
Quick test on the first 500 rows:
    python prepare_dataset.py --limit 500
If your files are somewhere else:
    python prepare_dataset.py --csv "path/to/styles.csv" --images "path/to/images"
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

import config

LABEL_COLUMNS = [
    "gender", "masterCategory", "subCategory", "articleType",
    "baseColour", "season", "usage", "productDisplayName",
]


# ---------------------------------------------------------------- loading
def load_styles(csv_path: Path):
    """Read the CSV. Rows whose product name contains stray commas break the
    format, so pandas skips them. We count how many were skipped."""
    with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
        data_lines = sum(1 for _ in f) - 1  # minus the header line
    df = pd.read_csv(csv_path, on_bad_lines="skip")
    skipped = data_lines - len(df)
    return df, skipped


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]

    # stable ID = the product id from the dataset
    df["id"] = pd.to_numeric(df["id"], errors="coerce")
    df = df.dropna(subset=["id"])
    df["id"] = df["id"].astype(int)
    df = df.drop_duplicates(subset="id").reset_index(drop=True)

    # blanks become "Unknown" so nothing crashes later, but we keep the item
    for col in LABEL_COLUMNS:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
    df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    # Brand guess: product names look like "Peter England Men Party Blue Jeans",
    # so the brand is usually the text before the words Men / Women / Boys /
    # Girls / Unisex. If none of those words appear, use the first word.
    # This is only a rough guess, so the column is named brand_guess.
    before_gender = df["productDisplayName"].str.split(
        r"\b(?:Men|Women|Boys|Girls|Unisex|Kids)\b", n=1, regex=True).str[0].str.strip()
    first_word = df["productDisplayName"].str.split().str[0]
    has_gender_word = df["productDisplayName"].str.contains(
        r"\b(?:Men|Women|Boys|Girls|Unisex|Kids)\b", regex=True)
    use_before = has_gender_word & (before_gender != "")
    df["brand_guess"] = before_gender.where(use_before, first_word)
    df["brand_guess"] = df["brand_guess"].fillna("Unknown")

    # handy flag for the ethnic-wear deep dive
    df["is_ethnic"] = df["usage"].eq("Ethnic")
    return df


# ---------------------------------------------------------------- thumbnails
def make_thumb(job):
    """Make one thumbnail. Returns (id, status) where status is
    'ok', 'missing' (file not found) or 'corrupt' (could not be opened)."""
    item_id, src, dst, size = job
    try:
        if not Path(src).exists():
            return item_id, "missing"
        if Path(dst).exists():  # already done in an earlier run
            return item_id, "ok"
        with Image.open(src) as im:
            im = im.convert("RGB")
            # fit inside a square and pad with white, so nothing gets stretched
            im = ImageOps.pad(im, (size, size), color=(255, 255, 255),
                              method=Image.LANCZOS)
            im.save(dst, "JPEG", quality=85)
        return item_id, "ok"
    except Exception:
        return item_id, "corrupt"


def find_images_dir(path: Path) -> Path:
    """Kaggle sometimes gives images/images/<id>.jpg. Handle both."""
    inner = path / "images"
    return inner if inner.is_dir() else path


# ---------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Prepare the fashion dataset")
    p.add_argument("--csv", type=Path, default=config.CSV_PATH)
    p.add_argument("--images", type=Path, default=config.IMAGES_DIR)
    p.add_argument("--thumb-size", type=int, default=config.THUMB_SIZE)
    p.add_argument("--limit", type=int, default=None,
                   help="only use the first N rows (for quick tests)")
    p.add_argument("--workers", type=int, default=None,
                   help="parallel workers (default: all CPU cores)")
    args = p.parse_args()

    if not args.csv.exists():
        raise SystemExit(f"Cannot find the CSV at: {args.csv}")
    if not args.images.exists():
        raise SystemExit(f"Cannot find the images folder at: {args.images}")
    images_dir = find_images_dir(args.images)

    # 1-2. load and clean
    raw, skipped_rows = load_styles(args.csv)
    df = clean(raw)
    rows_after_clean = len(df)
    if args.limit:
        df = df.head(args.limit)
    print(f"Rows read: {len(raw):,} | broken rows skipped: {skipped_rows} "
          f"| using: {len(df):,}")

    # 3-4. check images + thumbnails
    config.THUMBS_DIR.mkdir(exist_ok=True)
    jobs = [
        (int(i), str(images_dir / f"{i}.jpg"),
         str(config.THUMBS_DIR / f"{i}.jpg"), args.thumb_size)
        for i in df["id"]
    ]
    status = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for item_id, st in tqdm(pool.map(make_thumb, jobs, chunksize=64),
                                total=len(jobs), desc="Thumbnails"):
            status[item_id] = st

    df["image_status"] = df["id"].map(status)
    n_missing = int((df["image_status"] == "missing").sum())
    n_corrupt = int((df["image_status"] == "corrupt").sum())

    if n_missing > 0.5 * len(df):
        print("\nWARNING: more than half of the images were not found.\n"
              f"The script looked in: {images_dir}\n"
              "Probably the images path is wrong. Use --images to fix it.")

    # 5. save the clean table (only usable items), with a fixed order
    good = df[df["image_status"] == "ok"].drop(columns="image_status")
    good = good.reset_index(drop=True)
    good.insert(0, "item_idx", good.index)  # 0..N-1, the original/raster order
    good["thumb_path"] = good["id"].map(lambda i: f"thumbs/{i}.jpg")
    good.to_csv(config.METADATA_PATH, index=False)

    report = (
        "PREPARE DATASET REPORT\n"
        f"CSV rows loaded cleanly:        {len(raw):,}\n"
        f"Broken CSV rows skipped:        {skipped_rows}\n"
        f"Rows after cleaning/dedupe:     {rows_after_clean:,}\n"
        f"Rows used in this run:          {len(df):,}\n"
        f"Images missing:                 {n_missing}\n"
        f"Images unreadable (corrupt):    {n_corrupt}\n"
        f"Final usable items:             {len(good):,}\n"
        f"Ethnic-usage items in final:    {int(good['is_ethnic'].sum()):,}\n"
        f"Thumbnail size:                 {args.thumb_size}x{args.thumb_size}\n"
    )
    config.PREP_REPORT_PATH.write_text(report)
    print("\n" + report)
    print(f"Saved {config.METADATA_PATH.name} and thumbnails in "
          f"{config.THUMBS_DIR.name}/")


if __name__ == "__main__":
    main()
