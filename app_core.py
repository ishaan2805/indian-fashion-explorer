"""Step 4a - code shared by the Gradio app and the Streamlit app.

Both apps are only a thin screen on top of this file, so they always give
the same answers. Nothing in here knows about Gradio or Streamlit.

The ideas:
  * GridSettings   what the user asked for (arrangement, filters, size ...)
  * build_grid()   turns settings into a GridState (the picture + where every product sits)
  * cell_at()      "the user clicked at pixel (x, y)" -> which product is that?
  * find_similar() the look-alikes of the chosen product
  * render_view()  the grid picture with the chosen product framed in orange,
                   its look-alikes framed in green, and everything else faded
"""
import functools
import random
from dataclasses import dataclass, field

import numpy as np
from PIL import Image, ImageDraw

import config
import grid_generator as gg
import visual_analysis as va

GAP = 3                                   # pixels between tiles
ORANGE = gg.ORANGE
GREEN = gg.GREEN

# label shown to the user -> (arrangement, feature used for the similarity layout)
ARRANGEMENTS = {
    "Similarity order (CLIP)": ("similarity", "clip"),
    "Similarity order (colour)": ("similarity", "colour"),
    "Similarity order (CLIP + colour blend)": ("similarity", "blend"),
    "Original order (CSV)": ("original", None),
    "Random order": ("random", None),
    "By label (category, then colour)": ("label", None),
}
METHODS = {
    "CLIP (what it looks like)": "clip",
    "Colour (which colours)": "colour",
    "Blend of both": "blend",
}
SCOPE_GRID = "Inside this grid"
SCOPE_ALL = "Whole dataset"
SCOPES = [SCOPE_GRID, SCOPE_ALL]

WELCOME = "Click any product in the grid to see its details and its look-alikes."


class GridError(Exception):
    """Something the user can fix (for example filters that match nothing)."""


# ====================================================================
# DATA
# ====================================================================
@functools.lru_cache(maxsize=1)
def get_dataset():
    return va.load_dataset()


def filter_options(ds):
    """Values for the filter drop-downs, most common first."""
    m = ds.meta

    def by_count(col):
        return [str(v) for v in m[col].value_counts().index]

    return {
        "gender": by_count("gender"),
        "master": by_count("masterCategory"),
        "article": by_count("articleType"),
        "colour": by_count("baseColour"),
    }


# ====================================================================
# SETTINGS AND GRID
# ====================================================================
@dataclass(frozen=True)
class GridSettings:
    arrangement: str = "Similarity order (CLIP)"
    n_items: int = 600
    n_cols: int = 30
    tile: int = 40
    seed: int = 42
    ethnic_only: bool = False
    genders: tuple = ()
    masters: tuple = ()
    articles: tuple = ()
    colours: tuple = ()
    blend: float = 0.5


def make_settings(arrangement, ethnic_only, genders, masters, articles, colours,
                  n_items, n_cols, tile, seed, blend):
    """Clean up whatever the UI gives us (None, lists, floats) into one settings object."""
    def tup(x):
        return tuple(sorted(str(v) for v in (x or [])))

    if arrangement not in ARRANGEMENTS:
        arrangement = "Similarity order (CLIP)"
    return GridSettings(
        arrangement=arrangement,
        n_items=int(n_items or 600),
        n_cols=int(n_cols or 30),
        tile=int(tile or 40),
        seed=int(seed if seed is not None else 42),
        ethnic_only=bool(ethnic_only),
        genders=tup(genders), masters=tup(masters),
        articles=tup(articles), colours=tup(colours),
        blend=float(blend if blend is not None else 0.5),
    )


@dataclass
class GridState:
    settings: GridSettings
    order: np.ndarray            # product positions, row by row
    n_cols: int
    n_rows: int
    tile: int
    image: Image.Image           # the plain grid, no frames
    pool_size: int               # how many products match the filters
    scores: dict
    pos_of: dict = field(default_factory=dict)   # product position -> cell number

    def xy(self, cell):
        r, c = divmod(cell, self.n_cols)
        step = self.tile + GAP
        return GAP + c * step, GAP + r * step


@functools.lru_cache(maxsize=12)
def build_grid(s):
    ds = get_dataset()
    filters = dict(
        gender=list(s.genders) or None, master=list(s.masters) or None,
        article=list(s.articles) or None, colour=list(s.colours) or None,
        ethnic_only=s.ethnic_only,
    )
    pool = va.filter_indices(ds, **filters)
    if len(pool) == 0:
        raise GridError("No products match these filters. Try removing one of them.")
    items = gg.choose_items(ds, s.n_items, s.seed, **filters)
    cols = max(1, min(s.n_cols, len(items)))
    items = items[:va.grid_size(len(items), cols)]

    kind, feature = ARRANGEMENTS[s.arrangement]
    order = va.arrange(ds, items, kind, cols, feature or "clip",
                       blend=s.blend, seed=s.seed)
    image = gg.render_grid(ds, order, cols, tile=s.tile, gap=GAP)

    scores = {}
    if len(order) >= 4:
        scores = {
            "clip": va.neighbour_similarity(ds.clip[order], cols),
            "colour": va.neighbour_similarity(ds.colour[order], cols),
            "type": 100 * va.neighbour_label_match(
                ds.meta["articleType"].to_numpy()[order], cols),
            "base": 100 * va.neighbour_label_match(
                ds.meta["baseColour"].to_numpy()[order], cols),
        }
    return GridState(
        settings=s, order=np.asarray(order), n_cols=cols, n_rows=len(order) // cols,
        tile=s.tile, image=image, pool_size=len(pool), scores=scores,
        pos_of={int(i): p for p, i in enumerate(order)},
    )


def cell_at(state, x, y):
    """A click at pixel (x, y) of the full-size grid picture -> product position (or None)."""
    step = state.tile + GAP
    c = int((x - GAP) // step)
    r = int((y - GAP) // step)
    if not (0 <= c < state.n_cols and 0 <= r < state.n_rows):
        return None
    return int(state.order[r * state.n_cols + c])


def render_view(state, selected=None, similar=()):
    """The grid picture with the chosen product (orange) and its look-alikes (green)
    framed, and everything else faded so the frames stand out."""
    keep = [int(i) for i in similar]
    if selected is not None:
        keep.append(int(selected))
    keep = [i for i in keep if i in state.pos_of]
    if not keep:
        return state.image

    base = state.image
    t = state.tile
    out = Image.blend(base, Image.new("RGB", base.size, (255, 255, 255)), 0.62)
    for idx in keep:
        x, y = state.xy(state.pos_of[idx])
        out.paste(base.crop((x, y, x + t, y + t)), (x, y))

    d = ImageDraw.Draw(out)
    w = max(2, t // 12)
    for idx in similar:
        idx = int(idx)
        if idx in state.pos_of:
            x, y = state.xy(state.pos_of[idx])
            d.rectangle([x - 1, y - 1, x + t, y + t], outline=GREEN, width=w)
    if selected is not None and int(selected) in state.pos_of:
        x, y = state.xy(state.pos_of[int(selected)])
        d.rectangle([x - 2, y - 2, x + t + 1, y + t + 1], outline=ORANGE, width=w + 1)
    return out


# ====================================================================
# SIMILAR PRODUCTS
# ====================================================================
def find_similar(state, item, method="clip", blend=0.5, k=10, scope=SCOPE_GRID):
    """The k products most like `item`. Returns (positions, scores)."""
    ds = get_dataset()
    restrict = state.order if scope == SCOPE_GRID else None
    return va.most_similar(ds, int(item), int(k), method, float(blend), restrict)


def fmt_score(method, score):
    return f"{score:.2f}" if method in ("clip", "colour") else f"{score:+.1f}"


def caption(idx, score, method):
    ds = get_dataset()
    r = ds.meta.iloc[int(idx)]
    return f"{fmt_score(method, score)} · {r['articleType']}"


def label_caption(idx):
    """'Kurtis · 12345': the label the shop gave it, and its id."""
    ds = get_dataset()
    r = ds.meta.iloc[int(idx)]
    return f"{r['articleType']} · {int(r['id'])}"


def short_caption(idx):
    ds = get_dataset()
    r = ds.meta.iloc[int(idx)]
    name = str(r["productDisplayName"])
    return (name[:33] + "…") if len(name) > 34 else name


@functools.lru_cache(maxsize=4096)
def thumb(idx, size=128):
    ds = get_dataset()
    path = config.ROOT / ds.meta["thumb_path"].iloc[int(idx)]
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size != im.width:
            im = im.resize((size, size), Image.LANCZOS)
        return im.copy()


def compare_image(item, blend=0.5, k=8, restrict=None):
    """One row per method (CLIP, colour): the product and its closest matches."""
    return gg.render_neighbours(get_dataset(), int(item), k=int(k), tile=100,
                                blend=float(blend), restrict=restrict)


# ====================================================================
# TEXT FOR THE SCREEN
# ====================================================================
def details_markdown(idx):
    d = va.item_details(get_dataset(), int(idx))
    lines = [
        f"### {d['name']}",
        f"- **Product id:** {d['id']}",
        f"- **Brand (guess):** {d['brand (guess)']}",
        f"- **Category:** {d['category']}",
        f"- **Colour:** {d['colour']}",
        f"- **Gender:** {d['gender']}",
        f"- **Usage:** {d['usage']}",
        f"- **Season / year:** {d['season']} {d['year']}".rstrip(),
    ]
    return "\n".join(lines)


def grid_info_markdown(state):
    s = state.settings
    text = (f"**{len(state.order):,} products** shown "
            f"({state.pool_size:,} match your filters) · {state.n_cols} columns · "
            f"arrangement: *{s.arrangement}*")
    if state.scores:
        sc = state.scores
        text += (
            "\n\n**How well does this arrangement keep look-alikes together?** "
            f"Neighbours share the same item type **{sc['type']:.0f}%** of the time "
            f"and the same colour label **{sc['base']:.0f}%** "
            f"(CLIP similarity of neighbours {sc['clip']:.2f}, colour {sc['colour']:.2f}). "
            "Higher is better; compare with *Random order*."
        )
    return text


def method_help(method):
    return {
        "clip": "CLIP compares what the item looks like: shape, type, style.",
        "colour": "Colour compares which colours appear in the photo (white background ignored).",
        "blend": "Blend mixes both. Each score is first turned into a z-score so they can be added fairly.",
    }[method]


def item_from_id_text(text):
    """'12345' -> product position, or None."""
    try:
        return va.find_index_by_id(get_dataset(), int(str(text).strip()))
    except (ValueError, KeyError):
        return None


def random_item(state, seed=None):
    rng = random.Random(seed)
    return int(state.order[rng.randrange(len(state.order))])


def text_search(query, k=24):
    """Words -> products, using the CLIP text model.
    Returns (positions, scores, message)."""
    empty = (np.array([], dtype=int), np.array([]))
    query = (query or "").strip()
    if not query:
        return empty + ("Type a few words first, for example: red embroidered kurta",)
    try:
        top, sc = va.search_text(get_dataset(), query, k=int(k))
    except Exception as e:  # model missing, no internet on first run, ...
        return empty + (
            "Text search could not load the CLIP model "
            f"({type(e).__name__}: {e}). Run `pip install -r requirements.txt` "
            "and make sure you have internet the first time.",)
    return top, sc, ""


def photo_search(image, method="clip", blend=0.5, k=24):
    """Your own photo -> catalogue look-alikes. Returns (positions, scores, message)."""
    empty = (np.array([], dtype=int), np.array([]))
    if image is None:
        return empty + ("Upload a photo first: a product on a plain background works best.",)
    try:
        top, sc = va.search_image(get_dataset(), image, k=int(k), method=method, blend=float(blend))
    except Exception as e:
        return empty + (
            "Photo search could not load the CLIP model "
            f"({type(e).__name__}: {e}). Run `pip install -r requirements.txt` "
            "and make sure you have internet the first time.",)
    return top, sc, ""


# ====================================================================
# SURPRISES (made by find_surprises.py)
# ====================================================================
SURPRISE_FILES = ("type_consistency.csv", "confused_pairs.csv", "odd_ones_out.csv")


@functools.lru_cache(maxsize=1)
def _surprise_tables():
    import pandas as pd
    paths = [config.OUTPUTS_DIR / f for f in SURPRISE_FILES]
    if not all(p.exists() for p in paths):
        return None
    cons, pairs, odd = (pd.read_csv(p) for p in paths)
    # keep only odd ones out that are in the loaded data (same ids)
    ds = get_dataset()
    pos = {int(i): n for n, i in enumerate(ds.ids)}
    odd = odd[odd["id"].isin(pos)].copy()
    odd["item_idx"] = odd["id"].map(pos)
    groups = (odd.groupby(["label", "looks_like"]).size()
                 .sort_values(ascending=False))
    groups = groups[groups >= 3]
    return cons, pairs, odd, groups


def surprise_choices():
    t = _surprise_tables()
    if t is None:
        return []
    return [f"Labelled {a}, looks like {b} ({n})" for (a, b), n in t[3].items()]


def surprises_parts():
    """(intro, table 1, table 2, table 3, outro) as markdown, for three columns side by side."""
    t = _surprise_tables()
    if t is None:
        return ("**No surprise files yet.** Run `python find_surprises.py` once "
                "(about a minute), then restart the app.", "", "", "", "")
    cons, pairs, odd, _ = t
    pct = cons.columns[2]

    def table(title, df):
        rows = "\n".join(f"| {r.iloc[0]} | {r[pct]:.0f}% |" for _, r in df.iterrows())
        return f"| {title} | Same label |\n|---|---|\n{rows}"

    pair_rows = "\n".join(f"| {r.type_a} / {r.type_b} | {int(r.lookalike_links):,} |"
                           for r in pairs.head(6).itertuples())
    intro = (f"For each of the {len(get_dataset()):,} products, I took its 10 closest CLIP look-alikes "
             "in the whole catalogue and asked: **do they carry the same item type label?** "
             "Where the pictures and the labels disagree, there is something to learn about the data.")
    outro = (f"**{len(odd):,} odd ones out**: products whose 10 look-alikes almost all carry one *other* label. "
             "Pick a group to see them, and click one to open it in the grid explorer.")
    return (intro,
            table("Easiest to recognise", cons.head(6)),
            table("Hardest to recognise", cons.sort_values(pct).head(6)),
            f"| Most mixed up | Links |\n|---|---|\n{pair_rows}",
            outro)


def surprises_markdown():
    return "\n\n".join(p for p in surprises_parts() if p)


def surprise_items(choice, limit=24):
    """The products of one 'labelled A, looks like B' group."""
    t = _surprise_tables()
    if t is None or not choice:
        return []
    odd, groups = t[2], t[3]
    keys = list(groups.index)
    labels = surprise_choices()
    if choice not in labels:
        return []
    a, b = keys[labels.index(choice)]
    return [int(i) for i in odd[(odd.label == a) & (odd.looks_like == b)]["item_idx"].head(limit)]


ABOUT_MD = """
## About this project

**Indian Fashion Explorer** is a mini project for *Visual Intelligence Studio* (Krea University).
It lets you look at about 44,000 fashion product photos as a grid, arranged in different ways,
and find products that look like each other.

### Data
Fashion Product Images (Small) by Param Aggarwal, Kaggle (MIT licence on the Kaggle page).
The photos come from an online store catalogue, so they are not included in the GitHub repository.
Labels such as colour, season and usage were typed in by hand when the catalogue was made, so they can be wrong.
The "Ethnic" label is a *usage* tag: it also covers earrings, shoes and bags worn for ethnic occasions.

Citation: Aggarwal, P. (2019). *Fashion Product Images Dataset*. Kaggle.

### How it works
1. Every photo was turned into numbers, once, in two ways:
   a **colour histogram** (52 numbers, white background ignored) and a **CLIP embedding** (512 numbers, OpenAI ViT-B/32).
2. **Similarity** between two products is the cosine similarity of their numbers (1 = identical direction).
3. The **grid** is laid out in one of several ways:
   *original* CSV order, *random*, *by label*, or *by similarity*
   (the numbers are squashed to 2 values with PCA, then every product is given the free cell closest to its 2 values).
4. The score under the grid tells you how well neighbouring tiles match. Compare the arrangements.

### Photo search and surprises
- **Find by photo**: upload any photo (for example a kurta you own). CLIP turns it into the same 512 numbers
  and finds the closest catalogue products. It works best with one product on a plain background.
- **Surprises**: `find_surprises.py` checked the 10 CLIP look-alikes of every product against its label.
  It shows which item types CLIP recognises easily (ties, sunglasses), which it mixes up
  (kurtas and kurtis, flats and heels, casual and sports shoes) and single products whose label looks wrong.

### Tips
- Pick a product, then switch the arrangement: the green look-alikes move, but they stay look-alikes.
- Compare *CLIP* and *Colour* in the side-by-side picture: CLIP finds the same kind of garment in any colour,
  colour finds the same colour on any kind of garment.
- Photos are tiny (60 x 80 pixels), so CLIP sometimes mixes up items that look alike at that size.
"""
