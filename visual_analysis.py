"""Step 3a - the shared "brain" of the project.

Everything the native scripts, the Gradio app and the Streamlit app need
lives here, so all three behave exactly the same way:

  * load_dataset()      load the table + the cached features
  * most_similar()      "find products that look like this one"
  * search_text()       "find products that match these words" (CLIP)
  * search_image()      "find products that look like this photo" (your own photo)
  * filter_indices()    pick a subset (ethnic wear only, women only, ...)
  * arrange()           put items in a grid order (original / random / similarity / label)
  * neighbour_*()       numbers that tell how well a grid keeps similar items together

SIMILARITY METHOD (this goes in the report):
  Every feature row has length 1, so "cosine similarity" is just a dot
  product. 1.0 means identical direction, 0 means nothing in common.
    - "clip"   : cosine similarity of CLIP image embeddings (what it looks like)
    - "colour" : cosine similarity of the colour histograms (which colours)
    - "blend"  : a weighted mix of the two. The two scores live on different
                 scales, so each one is first converted to a z-score (how many
                 standard deviations above average) before mixing.
"""
import math

import numpy as np
import pandas as pd

import config

METHODS = ("clip", "colour", "blend")


# ====================================================================
# LOADING
# ====================================================================
class Dataset:
    """The table and all feature arrays, always in the same row order."""

    def __init__(self, meta, colour, clip, ids):
        self.meta = meta.reset_index(drop=True)
        self.colour = colour      # (N, 52)  rows have length 1
        self.clip = clip          # (N, 512) rows have length 1
        self.ids = ids            # (N,)     product ids

    def __len__(self):
        return len(self.meta)

    def features(self, name):
        if name == "clip":
            return self.clip
        if name == "colour":
            return self.colour
        raise ValueError(f"unknown feature '{name}' (use 'clip' or 'colour')")


def _unit(x):
    """Make every row length 1 again (saving as float16 loses a tiny bit)."""
    x = x.astype(np.float32)
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    norm[norm == 0] = 1.0
    return x / norm


def load_dataset():
    needed = [
        (config.METADATA_PATH, "prepare_dataset.py"),
        (config.FEATURE_IDS_PATH, "extract_features.py"),
        (config.COLOUR_PATH, "extract_features.py"),
        (config.EMBEDDINGS_PATH, "extract_features.py"),
    ]
    for path, script in needed:
        if not path.exists():
            raise FileNotFoundError(
                f"{path.name} not found. Run {script} first.")

    meta = pd.read_csv(config.METADATA_PATH)
    ids = np.load(config.FEATURE_IDS_PATH)
    colour = _unit(np.load(config.COLOUR_PATH))
    clip = _unit(np.load(config.EMBEDDINGS_PATH))

    n = len(ids)
    if not (len(colour) == n and len(clip) == n):
        raise ValueError("The feature files have different lengths. "
                         "Re-run: python extract_features.py")
    # the features may cover only the first N items (a --limit test run)
    if len(meta) < n or not np.array_equal(meta["id"].to_numpy()[:n], ids):
        raise ValueError("The features do not match metadata.csv (different "
                         "items or order). Re-run: python extract_features.py")
    return Dataset(meta.head(n), colour, clip, ids)


def find_index_by_id(ds, product_id):
    hits = np.flatnonzero(ds.ids == int(product_id))
    if len(hits) == 0:
        raise KeyError(f"product id {product_id} is not in the dataset")
    return int(hits[0])


def item_details(ds, idx):
    """Everything we know about one item, as a small dictionary."""
    r = ds.meta.iloc[idx]
    return {
        "id": int(r["id"]),
        "name": r["productDisplayName"],
        "brand (guess)": r["brand_guess"],
        "gender": r["gender"],
        "category": f'{r["masterCategory"]} > {r["subCategory"]} > {r["articleType"]}',
        "colour": r["baseColour"],
        "season": r["season"],
        "year": "" if pd.isna(r["year"]) else int(r["year"]),
        "usage": r["usage"],
    }


# ====================================================================
# FILTERS (pick a subset)
# ====================================================================
def filter_indices(ds, gender=None, master=None, sub=None, article=None,
                   usage=None, colour=None, season=None, year=None,
                   brand=None, ethnic_only=False):
    """Return the positions of items that match ALL the given filters.
    Each filter can be one value or a list of values."""
    m = ds.meta
    keep = np.ones(len(m), dtype=bool)

    def apply(column, values):
        nonlocal keep
        if values is None or values == "" or values == []:
            return
        if isinstance(values, (str, int, float)):
            values = [values]
        keep &= m[column].isin(values).to_numpy()

    apply("gender", gender)
    apply("masterCategory", master)
    apply("subCategory", sub)
    apply("articleType", article)
    apply("usage", usage)
    apply("baseColour", colour)
    apply("season", season)
    apply("year", year)
    apply("brand_guess", brand)
    if ethnic_only:
        keep &= m["is_ethnic"].to_numpy().astype(bool)
    return np.flatnonzero(keep)


# ====================================================================
# SIMILARITY SEARCH
# ====================================================================
def similarity_to(ds, idx, method="clip", blend=0.5):
    """Similarity of EVERY item to item `idx` (an array with N numbers).
    blend = how much weight the colour part gets (0 to 1)."""
    if method == "clip":
        return ds.clip @ ds.clip[idx]
    if method == "colour":
        return ds.colour @ ds.colour[idx]
    if method == "blend":
        def z(s):
            return (s - s.mean()) / (s.std() + 1e-9)
        return (blend * z(ds.colour @ ds.colour[idx])
                + (1 - blend) * z(ds.clip @ ds.clip[idx]))
    raise ValueError(f"unknown method '{method}' (use one of {METHODS})")


def _top_k(scores, k, restrict):
    """Best k positions of a score array (optionally only among `restrict`)."""
    s = scores.astype(np.float64)
    if restrict is not None:
        allowed = np.full(len(s), -np.inf)
        allowed[np.asarray(restrict)] = 0.0
        s = s + allowed
    k = min(k, int(np.isfinite(s).sum()))
    if k <= 0:
        return np.array([], dtype=int), np.array([])
    top = np.argpartition(-s, k - 1)[:k]
    top = top[np.argsort(-s[top])]
    return top, s[top]


def most_similar(ds, idx, k=10, method="clip", blend=0.5, restrict=None):
    """The k items most similar to item `idx` (never the item itself).
    restrict = optional array of positions: only search among those.
    Returns (positions, scores), best first."""
    s = similarity_to(ds, idx, method, blend).astype(np.float64)
    s[idx] = -np.inf
    return _top_k(s, k, restrict)


# ====================================================================
# TEXT SEARCH (CLIP understands words as well as pictures)
# ====================================================================
class ClipModel:
    """CLIP, loaded once. It turns a sentence OR a photo into the same kind of
    512 numbers as the catalogue images, so they can be compared directly."""

    def __init__(self):
        import torch
        import open_clip
        self.torch = torch
        model, _, preprocess = open_clip.create_model_and_transforms(
            config.CLIP_MODEL, pretrained=config.CLIP_PRETRAINED)
        self.model = model.eval()           # CPU is fine for one sentence or photo
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(config.CLIP_MODEL)

    def encode(self, text):
        with self.torch.no_grad():
            f = self.model.encode_text(self.tokenizer([text]))
            f = f / f.norm(dim=-1, keepdim=True)
        return f[0].float().numpy()

    def encode_image(self, image):
        with self.torch.no_grad():
            x = self.preprocess(image.convert("RGB")).unsqueeze(0)
            f = self.model.encode_image(x)
            f = f / f.norm(dim=-1, keepdim=True)
        return f[0].float().numpy()


ClipTextEncoder = ClipModel                 # old name, still works
_clip_model = None


def get_clip_model():
    global _clip_model
    if _clip_model is None:
        _clip_model = ClipModel()
    return _clip_model


def search_text(ds, text, k=24, restrict=None, encoder=None):
    """Find the products that best match a sentence, e.g. 'red embroidered kurta'.
    Returns (positions, scores), best first."""
    encoder = encoder or get_clip_model()
    q = encoder.encode("a product photo of " + text.strip())
    return _top_k(ds.clip @ q, k, restrict)


def colour_of_photo(image):
    """The same 52-number colour fingerprint as the catalogue, for any photo."""
    from extract_features import colour_histogram
    small = image.convert("RGB")
    small.thumbnail((256, 256))
    v = np.sqrt(colour_histogram(small)).astype(np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def search_image(ds, image, k=24, method="clip", blend=0.5, restrict=None, encoder=None):
    """Find the catalogue products that look like ANY photo (for example your own).
    Returns (positions, scores), best first."""
    def z(s):
        return (s - s.mean()) / (s.std() + 1e-9)
    if method in ("clip", "blend"):
        clip_s = ds.clip @ (encoder or get_clip_model()).encode_image(image)
    if method in ("colour", "blend"):
        colour_s = ds.colour @ colour_of_photo(image)
    if method == "clip":
        s = clip_s
    elif method == "colour":
        s = colour_s
    else:
        s = blend * z(colour_s) + (1 - blend) * z(clip_s)
    return _top_k(s, k, restrict)


# ====================================================================
# GRID ARRANGEMENTS
# ====================================================================
def _pca_2d(feats):
    """Squash the features down to 2 numbers per item (linear PCA)."""
    x = feats - feats.mean(axis=0, keepdims=True)
    cov = (x.T @ x) / max(len(x) - 1, 1)
    vals, vecs = np.linalg.eigh(cov)             # sorted small -> big
    top2 = vecs[:, -2:][:, ::-1]                 # the two biggest directions
    return x @ top2


def _rank01(v):
    """Replace values by their rank (0 = smallest, 1 = biggest)."""
    order = np.argsort(np.argsort(v))
    return order / max(len(v) - 1, 1)


def layout_similarity(feats, n_cols, max_assign=2500):
    """Decide where every item goes so that similar items end up close.

    1. Squash each item to 2 numbers with PCA (so we get x and y).
    2. Spread them evenly with ranks, so the whole grid gets used.
    3. Small grids: give every item the grid cell closest to its (x, y), with
       nobody sharing a cell (an optimal "assignment").
       Big grids: cut the items into rows by y, then sort each row by x.

    `feats` must have n_rows * n_cols items.
    Returns `order`: order[cell] = which item sits in that cell (row by row).
    """
    n = len(feats)
    n_rows = n // n_cols
    assert n_rows * n_cols == n, "number of items must fill the grid exactly"
    xy = _pca_2d(feats)
    xr = _rank01(xy[:, 0])
    yr = _rank01(xy[:, 1])

    if n <= max_assign:
        from scipy.optimize import linear_sum_assignment
        gx = np.tile(np.arange(n_cols), n_rows) / max(n_cols - 1, 1)
        gy = np.repeat(np.arange(n_rows), n_cols) / max(n_rows - 1, 1)
        cost = (xr[:, None] - gx[None, :]) ** 2 + (yr[:, None] - gy[None, :]) ** 2
        items, cells = linear_sum_assignment(cost)
        order = np.empty(n, dtype=int)
        order[cells] = items
        return order

    # big grid: rows by y, columns by x
    by_y = np.argsort(yr, kind="stable")
    order = np.empty(n, dtype=int)
    for r in range(n_rows):
        row_items = by_y[r * n_cols:(r + 1) * n_cols]
        row_items = row_items[np.argsort(xr[row_items], kind="stable")]
        order[r * n_cols:(r + 1) * n_cols] = row_items
    return order


def grid_size(n_items, n_cols):
    """How many items actually fit: whole rows only."""
    return (n_items // n_cols) * n_cols


def arrange(ds, indices, arrangement, n_cols, feature="clip", blend=0.5, seed=42):
    """Put the chosen items into grid order.

    arrangement:
      "original"   : the order of the original CSV file (raster order)
      "random"     : shuffled (fixed seed, so it is repeatable)
      "similarity" : similar items next to each other (uses `feature`)
      "label"      : sorted by category, then colour (what the labels say)
    Returns an array of item positions, row by row.
    """
    indices = np.asarray(indices)
    indices = indices[:grid_size(len(indices), n_cols)]
    if len(indices) == 0:
        return indices

    if arrangement == "original":
        return np.sort(indices)
    if arrangement == "random":
        return np.random.default_rng(seed).permutation(indices)
    if arrangement == "label":
        m = ds.meta.iloc[indices]
        keys = (m["id"].to_numpy(),
                m["baseColour"].to_numpy().astype(str),
                m["articleType"].to_numpy().astype(str),
                m["subCategory"].to_numpy().astype(str),
                m["masterCategory"].to_numpy().astype(str))   # last key = main sort
        return indices[np.lexsort(keys)]
    if arrangement == "similarity":
        if feature == "blend":
            feats = np.hstack([ds.colour[indices] * math.sqrt(blend),
                               ds.clip[indices] * math.sqrt(1 - blend)])
        else:
            feats = ds.features(feature)[indices]
        return indices[layout_similarity(feats, n_cols)]
    raise ValueError(f"unknown arrangement '{arrangement}'")


# ====================================================================
# HOW GOOD IS AN ARRANGEMENT?  (numbers for the report)
# ====================================================================
def neighbour_similarity(feats_in_order, n_cols):
    """Average cosine similarity between each tile and its right and lower
    neighbour. Higher = similar items really are next to each other."""
    n_rows = len(feats_in_order) // n_cols
    g = feats_in_order[:n_rows * n_cols].reshape(n_rows, n_cols, -1)
    right = (g[:, :-1] * g[:, 1:]).sum(-1)
    down = (g[:-1] * g[1:]).sum(-1)
    return float(np.concatenate([right.ravel(), down.ravel()]).mean())


def neighbour_label_match(labels_in_order, n_cols):
    """Share of neighbouring tile pairs that have the same label
    (for example the same articleType)."""
    n_rows = len(labels_in_order) // n_cols
    g = np.asarray(labels_in_order[:n_rows * n_cols]).reshape(n_rows, n_cols)
    right = g[:, :-1] == g[:, 1:]
    down = g[:-1] == g[1:]
    return float(np.concatenate([right.ravel(), down.ravel()]).mean())
