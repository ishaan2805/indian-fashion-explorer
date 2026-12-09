# Indian Fashion Explorer (Visual Intelligence Studio mini project)

Work in progress. Student: Ishaan Agarwal, Krea University.

## Dataset
Fashion Product Images (Small) by Param Aggarwal, Kaggle.
https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small
Licence on the Kaggle page: MIT. The photos come from an online store catalogue,
so they are NOT included in this repository. Download them yourself (see below).
The professor approved this dataset by email.

Citation: Aggarwal, P. (2019). Fashion Product Images Dataset. Kaggle.

## Setup
```
python -m venv .venv
# Windows:  .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Step 1: prepare the data
1. Download the dataset from Kaggle and put it in `data/` (see `data/README.txt`).
2. Quick test on 500 items:   `python prepare_dataset.py --limit 500`
3. Full run (about 44,000 items): `python prepare_dataset.py`

This creates `metadata.csv`, a `thumbs/` folder and `prepare_report.txt`.

## Step 2: extract features
```
pip install -r requirements.txt        # installs torch + open_clip (a few minutes)
python extract_features.py --limit 200 # quick test
python extract_features.py             # all items
```
Two feature types are saved, in the same order as `metadata.csv`:
- `colour_features.npy`: 52-bin colour histogram per product (HSV, white photo
  background ignored, square-rooted so cosine similarity works as a histogram match)
- `embeddings.npy`: CLIP ViT-B/32 (OpenAI weights, "ViT-B-32-quickgelu" in open_clip) image embedding, 512 numbers per product, length 1
- `feature_ids.npy`: product ids in that same order

CLIP progress is cached in `cache/`, so an interrupted run can be restarted.

## Step 3: similarity and grids
`visual_analysis.py` is the shared brain (load data, similarity search, text search,
filters, grid arrangements). `grid_generator.py` is the native-Python entry point.
```
python grid_generator.py                         # 5 grids of 600 random items + score table
python grid_generator.py --ethnic                # same, ethnic wear only
python grid_generator.py --compare 15970         # colour vs CLIP neighbours of one product
python grid_generator.py --compare-random 6      # same, for 6 random products
python grid_generator.py --search "red kurta"    # text search with CLIP
python grid_generator.py --poster                # every item in one big similarity picture
```
Pictures and `arrangement_scores.csv` are saved in `outputs/` (committed to GitHub, as the
professor suggested: small thumbnail grids are fine, the full photo folder is not).

Similarity: cosine similarity on unit-length features (CLIP embedding, colour histogram,
or a z-score blend of both). Grid arrangements: original CSV order, random (fixed seed),
similarity (PCA to 2D, then optimal assignment of items to grid cells), and by label.
Neighbour scores: average cosine similarity of each tile with its right and lower neighbour,
and the share of neighbouring tiles with the same label.

## Next steps (coming)
Gradio app, Streamlit app, report, video.

## AI use disclosure
| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude | Helped plan the project and write code | (fill in as you go) |

## Collaboration
Collaborators: none (fill in if that changes)


## Step 4: the two apps

Both apps use the same code (`app_core.py` on top of `visual_analysis.py`), so they behave the same.

```bash
python app_gradio.py          # opens http://127.0.0.1:7860
streamlit run app_streamlit.py  # opens http://localhost:8501
```

What you can do in either app:
1. Pick an arrangement (similarity by CLIP / colour / blend, original, random, by label), optionally filter
   (gender, category, item type, colour, "Ethnic" tag) and press **Build grid**. The grid shows how well
   neighbours match (same item type %, same colour %).
2. **Click any product**: it gets an orange frame, its look-alikes get green frames and the rest fades.
   Details, a look-alike gallery and a colour-vs-CLIP comparison appear below/beside.
3. Switch the similarity method (CLIP, colour, blend), the number of look-alikes, and whether to search
   inside the grid or the whole dataset.
4. **Text search**: type a few words (e.g. "red embroidered kurta"); CLIP's text encoder finds matching photos.
5. Jump to a product by id, or press **Random product**.

Both apps load the cached features from `cache/` (no recomputing).
