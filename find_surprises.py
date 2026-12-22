"""Step 5 - find the surprises: where the pictures and the shop's labels disagree.

For every one of the ~44,000 products we look at its 10 closest look-alikes (CLIP)
in the WHOLE dataset and ask: do they carry the same item type label?

That gives three things:
  1. type_consistency.csv  how "visually distinct" each item type is
                           (watches: almost always surrounded by watches;
                            kurtis: often surrounded by kurtas and tops)
  2. confused_pairs.csv    pairs of item types that CLIP keeps mixing up
                           (the labels say different things, the pictures look alike)
  3. odd_ones_out.csv      single products whose 10 look-alikes ALL carry another
                           label - often a wrong or strange label in the shop data
  4. surprises.png         a picture of the most common odd ones out (needs thumbs/)

Run it (takes about a minute):
    python find_surprises.py
"""
import argparse
from collections import Counter

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

import config
import visual_analysis as va

K = 10


def neighbours(feats, k=K, chunk=1024):
    """Indices of the k most similar items for every item (itself excluded)."""
    n = len(feats)
    out = np.empty((n, k), dtype=np.int32)
    for start in range(0, n, chunk):
        sims = feats[start:start + chunk] @ feats.T
        rows = np.arange(sims.shape[0])
        sims[rows, rows + start] = -np.inf               # not yourself
        part = np.argpartition(-sims, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sims, part, axis=1), axis=1)
        out[start:start + chunk] = np.take_along_axis(part, order, axis=1)
        print(f"\r  neighbours: {min(start + chunk, n):,}/{n:,}", end="", flush=True)
    print()
    return out


def font(size):
    for name in ["Arial.ttf", "DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc"]:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default()


def picture(ds, odd, path, rows=8, per_row=7, tile=96):
    """One row per 'labelled A, looks like B' case, with a few examples."""
    groups = odd.groupby(["label", "looks_like"]).size().sort_values(ascending=False)
    groups = groups[groups >= 3].head(rows)
    if groups.empty or not config.THUMBS_DIR.exists():
        return False
    label_w, pad, head = 300, 8, 46
    W = label_w + per_row * (tile + pad) + pad
    H = head + len(groups) * (tile + pad) + pad
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((pad, 12), "Labelled one thing, looks like another (all 10 CLIP look-alikes carry the other label)",
           fill=(30, 30, 30), font=font(17))
    y = head
    for (label, looks), count in groups.items():
        d.text((pad, y + 18), f"labelled: {label}", fill=(30, 30, 30), font=font(15))
        d.text((pad, y + 40), f"looks like: {looks}", fill=(30, 140, 60), font=font(15))
        d.text((pad, y + 62), f"{count} products", fill=(120, 120, 120), font=font(13))
        ex = odd[(odd.label == label) & (odd.looks_like == looks)].head(per_row)
        x = label_w
        for idx in ex["item_idx"]:
            p = config.ROOT / ds.meta["thumb_path"].iloc[int(idx)]
            if p.exists():
                with Image.open(p) as t:
                    img.paste(t.convert("RGB").resize((tile, tile)), (x, y))
            d.rectangle([x, y, x + tile - 1, y + tile - 1], outline=(220, 220, 220))
            x += tile + pad
        y += tile + pad
    img.save(path)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default="articleType", help="label column to check (default articleType)")
    args = ap.parse_args()

    ds = va.load_dataset()
    labels = ds.meta[args.label].astype(str).to_numpy()
    print(f"Finding the {K} CLIP look-alikes of all {len(ds):,} products ...")
    nb = neighbours(ds.clip)
    same = labels[nb] == labels[:, None]                 # (N, K) True where the label matches
    agree = same.mean(axis=1)

    out = config.OUTPUTS_DIR
    out.mkdir(exist_ok=True)

    # 1. how visually distinct is each type?
    t = pd.DataFrame({"type": labels, "agree": agree})
    cons = (t.groupby("type")["agree"].agg(["size", "mean"])
             .rename(columns={"size": "products", "mean": "lookalikes_with_same_label_%"}))
    cons = cons[cons.products >= 50]
    cons["lookalikes_with_same_label_%"] = (100 * cons["lookalikes_with_same_label_%"]).round(1)
    cons = cons.sort_values("lookalikes_with_same_label_%", ascending=False)
    cons.to_csv(out / "type_consistency.csv")

    # 2. which pairs of types get mixed up?
    a = np.repeat(labels, K)
    b = labels[nb.ravel()]
    diff = a != b
    pair = Counter(tuple(sorted(p)) for p in zip(a[diff], b[diff]))
    size = Counter(labels)
    rows = []
    for (x, y), c in pair.items():
        if size[x] >= 50 and size[y] >= 50:
            # share of look-alike links of the smaller type that point to the other one
            rows.append((x, y, c, round(100 * c / (K * min(size[x], size[y])), 1)))
    pairs = pd.DataFrame(rows, columns=["type_a", "type_b", "lookalike_links", "mixup_%"])
    pairs = pairs.sort_values("lookalike_links", ascending=False)
    pairs.to_csv(out / "confused_pairs.csv", index=False)

    # 3. odd ones out: all 10 look-alikes carry one other label
    odd_mask = same.sum(axis=1) == 0
    looks_like = []
    for i in np.flatnonzero(odd_mask):
        lab, cnt = Counter(labels[nb[i]]).most_common(1)[0]
        looks_like.append((i, lab, cnt))
    odd = pd.DataFrame(looks_like, columns=["item_idx", "looks_like", "votes"])
    odd = odd[odd.votes >= 8]                            # a clear majority of the 10
    odd["id"] = ds.ids[odd.item_idx]
    odd["label"] = labels[odd.item_idx]
    odd["name"] = ds.meta["productDisplayName"].to_numpy()[odd.item_idx]
    odd = odd[["item_idx", "id", "name", "label", "looks_like", "votes"]]
    odd.to_csv(out / "odd_ones_out.csv", index=False)

    drew = picture(ds, odd, out / "surprises.png")

    # summary
    print(f"\nOverall: {100 * agree.mean():.1f}% of look-alikes share the item type label.")
    print("\nMost visually distinct types:")
    print(cons.head(6).to_string())
    print("\nLeast visually distinct types:")
    print(cons.tail(6).to_string())
    print("\nMost mixed-up pairs:")
    print(pairs.head(10).to_string(index=False))
    print(f"\nOdd ones out (all 10 look-alikes carry another label): {len(odd):,}")
    print(odd.groupby(["label", "looks_like"]).size().sort_values(ascending=False).head(10).to_string())
    print(f"\nSaved in {out}: type_consistency.csv, confused_pairs.csv, odd_ones_out.csv"
          + (", surprises.png" if drew else " (no picture: thumbs/ missing)"))


if __name__ == "__main__":
    main()
