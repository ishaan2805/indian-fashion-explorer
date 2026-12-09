"""Step 3b - make grid pictures.

This is the "native Python" way to use the project: run it from the
terminal and it saves pictures in the outputs/ folder.

  python grid_generator.py                       # 5 grids of 600 random items
  python grid_generator.py --ethnic              # same, but ethnic wear only
  python grid_generator.py --poster              # ALL items, ordered by CLIP similarity
  python grid_generator.py --compare 15970       # colour vs CLIP neighbours of product 15970
  python grid_generator.py --compare-random 6    # same, for 6 random products
  python grid_generator.py --search "red kurta"  # find products from words (CLIP)

Useful options:  --n 600  --cols 30  --tile 48  --seed 42
Filters:         --ethnic  --gender Women  --master Apparel  --article Kurtas
"""
import argparse
import math
import re
from functools import lru_cache

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

import config
import visual_analysis as va

ORANGE = (255, 140, 0)      # the item you picked
GREEN = (30, 160, 70)       # items found as similar
GREY_BG = (232, 232, 232)

# (file name, title, arrangement, feature)
GRIDS = [
    ("original", "Original order (CSV)", "original", None),
    ("random", "Random order", "random", None),
    ("similarity_clip", "Similarity order (CLIP)", "similarity", "clip"),
    ("similarity_colour", "Similarity order (colour)", "similarity", "colour"),
    ("label", "By label (category, then colour)", "label", None),
]


# ====================================================================
# DRAWING HELPERS
# ====================================================================
def get_font(size=14):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                    # older Pillow
        return ImageFont.load_default()


@lru_cache(maxsize=8192)
def _load_tile(path, tile):
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.size != (tile, tile):
            im = im.resize((tile, tile), Image.LANCZOS)
        return im.copy()


def load_tile(ds, idx, tile):
    path = str(config.ROOT / ds.meta["thumb_path"].iloc[int(idx)])
    return _load_tile(path, tile)


def render_grid(ds, order, n_cols, tile=48, gap=2, highlights=None, show_progress=False):
    """Draw the thumbnails in `order` (row by row) as one picture.
    highlights = {item position: (r, g, b)} draws a coloured frame."""
    order = list(order)
    n_rows = math.ceil(len(order) / n_cols)
    w = n_cols * (tile + gap) + gap
    h = n_rows * (tile + gap) + gap
    img = Image.new("RGB", (w, h), GREY_BG)
    positions = {}
    it = tqdm(order, desc="Drawing grid") if show_progress else order
    for pos, idx in enumerate(it):
        r, c = divmod(pos, n_cols)
        x, y = gap + c * (tile + gap), gap + r * (tile + gap)
        img.paste(load_tile(ds, idx, tile), (x, y))
        positions[int(idx)] = (x, y)
    if highlights:
        d = ImageDraw.Draw(img)
        width = max(2, tile // 14)
        for idx, colour in highlights.items():
            if int(idx) in positions:
                x, y = positions[int(idx)]
                d.rectangle([x - 1, y - 1, x + tile, y + tile], outline=colour, width=width)
    return img


def add_title(img, text, size=22):
    font = get_font(size)
    bar = size + 16
    out = Image.new("RGB", (img.width, img.height + bar), (255, 255, 255))
    out.paste(img, (0, bar))
    ImageDraw.Draw(out).text((10, 7), text, fill=(30, 30, 30), font=font)
    return out


def make_sheet(images, ncols=3, pad=16):
    """Put several pictures into one contact sheet."""
    w = max(i.width for i in images)
    h = max(i.height for i in images)
    nrows = math.ceil(len(images) / ncols)
    sheet = Image.new("RGB", (ncols * (w + pad) + pad, nrows * (h + pad) + pad), (255, 255, 255))
    for k, im in enumerate(images):
        r, c = divmod(k, ncols)
        sheet.paste(im, (pad + c * (w + pad), pad + r * (h + pad)))
    return sheet


def render_neighbours(ds, query_idx, k=8, methods=(("clip", "CLIP"), ("colour", "Colour")),
                      tile=96, blend=0.5, restrict=None):
    """One row per method: the query product, then its k most similar products.
    This is the picture that shows how CLIP and colour disagree."""
    font = get_font(13)
    font_big = get_font(16)
    label_w, gap, text_h = 70, 6, 34
    n_cols = 1 + k
    w = label_w + n_cols * (tile + gap) + gap + 14
    head = 30
    h = head + len(methods) * (tile + text_h + gap) + gap
    img = Image.new("RGB", (w, h), (255, 255, 255))
    d = ImageDraw.Draw(img)
    q = va.item_details(ds, query_idx)
    d.text((8, 6), f'Query: {q["name"]}  (id {q["id"]})', fill=(30, 30, 30), font=font_big)

    for row, (method, title) in enumerate(methods):
        top, scores = va.most_similar(ds, query_idx, k, method, blend, restrict)
        y = head + row * (tile + text_h + gap)
        d.text((8, y + tile // 2 - 8), title, fill=(30, 30, 30), font=font_big)
        items = [query_idx] + list(top)
        for c, idx in enumerate(items):
            x = label_w + gap + c * (tile + gap)
            img.paste(load_tile(ds, idx, tile), (x, y))
            colour = ORANGE if c == 0 else (200, 200, 200)
            d.rectangle([x - 1, y - 1, x + tile, y + tile], outline=colour, width=3 if c == 0 else 1)
            meta = ds.meta.iloc[int(idx)]
            line1 = "query" if c == 0 else f"{scores[c - 1]:.2f}"
            line2 = f'{meta["articleType"]}, {meta["baseColour"]}'[:int(tile / 6.2)]
            d.text((x, y + tile + 2), line1, fill=(30, 30, 30), font=font)
            d.text((x, y + tile + 17), line2, fill=(90, 90, 90), font=font)
    return img


# ====================================================================
# CHOOSING ITEMS
# ====================================================================
def choose_items(ds, n, seed, **filters):
    """Pick n random items (after filters). n = 0 means all of them."""
    pool = va.filter_indices(ds, **filters)
    if n and n < len(pool):
        pool = np.sort(np.random.default_rng(seed).choice(pool, size=n, replace=False))
    return pool


# ====================================================================
# MAIN JOBS
# ====================================================================
def job_grids(ds, args, filters, out_dir, tag):
    items = choose_items(ds, args.n, args.seed, **filters)
    items = items[:va.grid_size(len(items), args.cols)]
    print(f"Grids of {len(items)} items, {args.cols} columns")
    rows, titled = [], []
    for name, title, arrangement, feature in GRIDS:
        order = va.arrange(ds, items, arrangement, args.cols, feature or "clip", seed=args.seed)
        img = render_grid(ds, order, args.cols, tile=args.tile)
        path = out_dir / f"grid{tag}_{name}.png"
        img.save(path)
        titled.append(add_title(img, title))
        rows.append({
            "arrangement": title,
            "CLIP neighbour sim": va.neighbour_similarity(ds.clip[order], args.cols),
            "colour neighbour sim": va.neighbour_similarity(ds.colour[order], args.cols),
            "same articleType %": 100 * va.neighbour_label_match(ds.meta["articleType"].to_numpy()[order], args.cols),
            "same baseColour %": 100 * va.neighbour_label_match(ds.meta["baseColour"].to_numpy()[order], args.cols),
        })
        print("  saved", path.name)
    sheet = make_sheet(titled, ncols=3)
    sheet.save(out_dir / f"grid{tag}_all_arrangements.png")
    scores = pd.DataFrame(rows).round(3)
    scores.to_csv(out_dir / f"arrangement_scores{tag}.csv", index=False)
    print("\nHow well does each arrangement keep similar items together?")
    print("(higher = neighbours are more alike)\n")
    print(scores.to_string(index=False))


def job_poster(ds, args, filters, out_dir, tag):
    items = choose_items(ds, 0, args.seed, **filters)
    cols = max(10, int(math.sqrt(len(items) * 1.5)))
    items = items[:va.grid_size(len(items), cols)]
    print(f"Poster of {len(items):,} items, {cols} columns, tile {args.poster_tile}px")
    order = va.arrange(ds, items, "similarity", cols, "clip", seed=args.seed)
    img = render_grid(ds, order, cols, tile=args.poster_tile, gap=0, show_progress=True)
    path = out_dir / f"poster{tag}_similarity_clip.png"
    img.save(path)
    print("saved", path.name, img.size)


def job_compare(ds, args, filters, out_dir):
    idxs = [va.find_index_by_id(ds, i) for i in (args.compare or [])]
    if args.compare_random:
        pool = va.filter_indices(ds, **filters)
        rng = np.random.default_rng(args.seed)
        idxs += list(rng.choice(pool, size=min(args.compare_random, len(pool)), replace=False))
    for idx in idxs:
        img = render_neighbours(ds, int(idx), k=args.k)
        pid = int(ds.ids[idx])
        path = out_dir / f"compare_{pid}.png"
        img.save(path)
        print("saved", path.name)


def job_search(ds, args, filters, out_dir):
    restrict = va.filter_indices(ds, **filters) if any(filters.values()) else None
    top, scores = va.search_text(ds, args.search, k=24, restrict=restrict)
    print(f'Top matches for "{args.search}":')
    for i, s in zip(top[:5], scores[:5]):
        print(f"  {s:.3f}  {ds.meta['productDisplayName'].iloc[i]}")
    img = render_grid(ds, top, 8, tile=96, highlights={int(top[0]): ORANGE} if len(top) else None)
    slug = re.sub(r"[^a-z0-9]+", "_", args.search.lower()).strip("_")[:40]
    path = out_dir / f"search_{slug}.png"
    add_title(img, f'Search: "{args.search}"').save(path)
    print("saved", path.name)


def main():
    p = argparse.ArgumentParser(description="Make grid pictures from the cached features")
    p.add_argument("--n", type=int, default=600, help="items per grid (0 = all)")
    p.add_argument("--cols", type=int, default=30)
    p.add_argument("--tile", type=int, default=48, help="tile size in pixels")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--grids", action="store_true", help="make the 5 grids (default when nothing else is asked)")
    p.add_argument("--poster", action="store_true", help="ALL items in one big similarity picture")
    p.add_argument("--poster-tile", type=int, default=14)
    p.add_argument("--compare", type=int, nargs="*", help="product ids to compare colour vs CLIP")
    p.add_argument("--compare-random", type=int, default=0, help="compare N random products")
    p.add_argument("--k", type=int, default=8, help="neighbours shown in a comparison")
    p.add_argument("--search", type=str, help="text search with CLIP")
    p.add_argument("--ethnic", action="store_true", help="only ethnic wear")
    p.add_argument("--gender", nargs="*")
    p.add_argument("--master", nargs="*", help="masterCategory, e.g. Apparel")
    p.add_argument("--article", nargs="*", help="articleType, e.g. Kurtas Sarees")
    p.add_argument("--colour", nargs="*", help="baseColour, e.g. Red")
    args = p.parse_args()

    ds = va.load_dataset()
    print(f"Loaded {len(ds):,} items")
    filters = dict(gender=args.gender, master=args.master, article=args.article,
                   colour=args.colour, ethnic_only=args.ethnic)
    tag = "_ethnic" if args.ethnic else ""
    out_dir = config.OUTPUTS_DIR
    out_dir.mkdir(exist_ok=True)

    asked_other = args.poster or args.compare or args.compare_random or args.search
    if args.grids or not asked_other:
        job_grids(ds, args, filters, out_dir, tag)
    if args.poster:
        job_poster(ds, args, filters, out_dir, tag)
    if args.compare or args.compare_random:
        job_compare(ds, args, filters, out_dir)
    if args.search:
        job_search(ds, args, filters, out_dir)


if __name__ == "__main__":
    main()
