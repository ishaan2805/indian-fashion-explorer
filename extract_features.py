"""Step 2 - Extract features (turn every image into numbers).

Two kinds of features, so we can compare them later:

  1. COLOUR features  (fast, a minute or two)
     Counts which colours are in the product. The white photo background is
     ignored, otherwise every image would look "mostly white".
     Saved as colour_features.npy  -> one row of 52 numbers per product.

  2. CLIP features  (the slow one, needs torch + open_clip)
     CLIP is a pre-trained AI model that "understands" what a picture shows.
     Saved as embeddings.npy       -> one row of 512 numbers per product.
     It saves progress in chunks, so you can stop it (Ctrl+C) and run the
     same command again to continue.

Both files are in the SAME order as metadata.csv (feature_ids.npy lists the
product ids so we can always double-check the order).

Run it:
    python extract_features.py --limit 200          # quick test
    python extract_features.py --only colour        # colour only
    python extract_features.py                      # everything (all items)
"""
import argparse
import os
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

import config

# ====================================================================
# 1. COLOUR FEATURES
# ====================================================================
# Bins (52 in total):
#   0-3   : neutral colours (black, dark grey, light grey, near-white)
#   4-51  : real colours = 12 hues x 2 saturation levels x 2 brightness levels
N_COLOUR_BINS = 52


def colour_histogram(path):
    """Return a 52-number colour fingerprint for one image (a file path or a PIL image)."""
    if isinstance(path, Image.Image):
        hsv = np.asarray(path.convert("RGB").convert("HSV"), dtype=np.uint8).reshape(-1, 3)
    else:
        with Image.open(path) as im:
            hsv = np.asarray(im.convert("RGB").convert("HSV"), dtype=np.uint8).reshape(-1, 3)
    h = hsv[:, 0].astype(np.int32)
    s = hsv[:, 1].astype(np.int32)
    v = hsv[:, 2].astype(np.int32)  # Pillow uses 0-255 for all three

    # throw away the white studio background (very bright and not coloured)
    keep = ~((v > 237) & (s < 20))
    hist = np.zeros(N_COLOUR_BINS, dtype=np.float64)
    if keep.sum() == 0:                     # the whole image is white
        hist[3] = 1.0
        return hist
    h, s, v = h[keep], s[keep], v[keep]

    neutral = s < 38                        # greyish pixels (saturation < ~15%)
    # neutral pixels: 4 brightness levels
    nb = np.minimum(v[neutral] // 64, 3)
    hist[:4] += np.bincount(nb, minlength=4)
    # coloured pixels: hue (12) x saturation (2) x brightness (2)
    c = ~neutral
    hue_bin = (((h[c] + 11) % 256) * 12) // 256     # +11 keeps reds in one bin
    sat_bin = (s[c] >= 128).astype(np.int32)
    val_bin = (v[c] >= 140).astype(np.int32)
    idx = 4 + hue_bin * 4 + sat_bin * 2 + val_bin
    hist[4:] += np.bincount(idx - 4, minlength=48)

    hist /= hist.sum()                      # fractions that add up to 1
    return hist


def extract_colour(paths):
    feats = np.zeros((len(paths), N_COLOUR_BINS), dtype=np.float32)
    for i, p in enumerate(tqdm(paths, desc="Colour features")):
        feats[i] = colour_histogram(p)
    # square-root trick: makes cosine similarity behave like a proper
    # histogram comparison, and gives every row length 1.
    return np.sqrt(feats)


# ====================================================================
# 2. CLIP FEATURES
# ====================================================================
class ClipEmbedder:
    """Wraps the CLIP model. torch is imported here (not at the top) so the
    colour step still works even if torch is not installed."""

    def __init__(self, device="auto",
                 model_name=config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED):
        # let the Mac GPU fall back to CPU for the rare operation it lacks
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        import torch
        import open_clip

        if device == "auto":
            if torch.backends.mps.is_available():
                device = "mps"          # Apple chip GPU
            elif torch.cuda.is_available():
                device = "cuda"
            else:
                device = "cpu"
        self.torch = torch
        self.device = device
        print(f"Loading CLIP {model_name} ({pretrained}) on: {device}")
        print("(the first time, this downloads the model - about 350 MB)")
        model, _, preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained)
        self.model = model.to(device).eval()
        self.preprocess = preprocess

    def encode_paths(self, paths):
        """List of image paths -> array (n, 512), each row has length 1."""
        torch = self.torch
        tensors = []
        for p in paths:
            with Image.open(p) as im:
                tensors.append(self.preprocess(im.convert("RGB")))
        batch = torch.stack(tensors).to(self.device)
        with torch.no_grad():
            f = self.model.encode_image(batch)
            f = f / f.norm(dim=-1, keepdim=True)
        return f.float().cpu().numpy()


def extract_clip(paths, ids, embedder, batch_size=128, chunk_size=2048):
    """Run CLIP over all images, saving every chunk so we can resume."""
    cache = config.CACHE_DIR
    cache.mkdir(exist_ok=True)

    # if the list of items changed since last time, old chunks are useless
    ids_file = cache / "clip_ids.npy"
    if ids_file.exists() and not np.array_equal(np.load(ids_file), ids):
        print("The item list changed since the last run - starting CLIP fresh.")
        shutil.rmtree(cache)
        cache.mkdir()
    np.save(ids_file, ids)

    n = len(paths)
    chunk_files = []
    bar = tqdm(total=n, desc="CLIP features")
    for k, start in enumerate(range(0, n, chunk_size)):
        end = min(start + chunk_size, n)
        f = cache / f"clip_chunk_{k:05d}.npy"
        chunk_files.append(f)
        if f.exists() and np.load(f, mmap_mode="r").shape[0] == end - start:
            bar.update(end - start)         # done in an earlier run
            continue
        parts = []
        for b in range(start, end, batch_size):
            parts.append(embedder.encode_paths(paths[b:min(b + batch_size, end)]))
            bar.update(len(parts[-1]))
        np.save(f, np.concatenate(parts).astype(np.float32))
    bar.close()
    return np.concatenate([np.load(f) for f in chunk_files])


# ====================================================================
# MAIN
# ====================================================================
def main():
    p = argparse.ArgumentParser(description="Extract colour and CLIP features")
    p.add_argument("--only", choices=["both", "colour", "clip"], default="both")
    p.add_argument("--limit", type=int, default=None,
                   help="only the first N items (for quick tests)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    args = p.parse_args()

    if not config.METADATA_PATH.exists():
        raise SystemExit("metadata.csv not found. Run prepare_dataset.py first.")
    meta = pd.read_csv(config.METADATA_PATH)
    if args.limit:
        meta = meta.head(args.limit)
    ids = meta["id"].to_numpy()
    paths = [str(config.ROOT / t) for t in meta["thumb_path"]]
    print(f"Items: {len(paths):,}")
    np.save(config.FEATURE_IDS_PATH, ids)

    lines = ["FEATURE EXTRACTION REPORT", f"Items: {len(paths):,}"]

    if args.only in ("both", "colour"):
        t0 = time.time()
        colour = extract_colour(paths)
        np.save(config.COLOUR_PATH, colour)
        secs = time.time() - t0
        lines.append(f"Colour features: shape {colour.shape}, {secs:.0f} s")
        print(f"Saved {config.COLOUR_PATH.name} {colour.shape} in {secs:.0f} s")

    if args.only in ("both", "clip"):
        t0 = time.time()
        embedder = ClipEmbedder(args.device)
        emb = extract_clip(paths, ids, embedder, batch_size=args.batch_size)
        # float16 halves the file size (fine for similarity ranking)
        np.save(config.EMBEDDINGS_PATH, emb.astype(np.float16))
        secs = time.time() - t0
        lines.append(f"CLIP ({config.CLIP_MODEL}, {config.CLIP_PRETRAINED}) on "
                     f"{embedder.device}: shape {emb.shape}, {secs:.0f} s")
        print(f"Saved {config.EMBEDDINGS_PATH.name} {emb.shape} in {secs:.0f} s")

    config.FEATURES_REPORT_PATH.write_text("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines))


if __name__ == "__main__":
    main()
