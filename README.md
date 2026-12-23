# Indian Fashion Explorer

**What does a computer think belongs together, if it only looks at the pictures?**

I arranged 44,419 fashion product photos into grids by what they look like, built two apps to click
through them, and checked where the pictures agree with the shop's own labels and where they don't.

*Visual Intelligence Studio mini project, Krea University, December 2026. Ishaan Agarwal.*

- **Report:** https://docs.google.com/document/d/1KvQiODuPe8SRJ_i8i_3qIVEgVoIufvFP1fSW_krSqvs/edit?usp=sharing
- **3-minute demo video:** https://www.youtube.com/watch?v=7MVjN-uonCQ

![The same 600 products in five arrangements](outputs/grid_all_arrangements.png)
*The same 600 products in five arrangements. Top: original file order, random, sorted by CLIP.
Bottom: sorted by colour, sorted by the shop's labels. In the CLIP grid, shirts, trousers, bags,
watches and shoes each find their own area without being told any labels.*

---

## What you can do

| | |
|---|---|
| **Grid explorer** | Arrange products 6 ways, filter them, and **click any product**: it gets an orange frame, its look-alikes light up in green, everything else fades. |
| **Colour vs CLIP** | Switch what "similar" means. CLIP finds the same *kind* of item; colour finds the same *colours* on anything. |
| **Text search** | Type "red kurta" and CLIP finds matching photos without using any labels. |
| **Find by photo** | Upload your own photo (a kurta you own, a pair of shoes) and find catalogue look-alikes. |
| **Surprises** | See which item types CLIP mixes up, and single products whose label looks wrong. |

Everything works in both a **Gradio** app and a **Streamlit** app, built on the same shared code.

| Gradio: clicking a shoe lights up its look-alikes | Streamlit: a black backpack and its look-alikes |
|---|---|
| ![Gradio app](docs/app_gradio_click.jpg) | ![Streamlit app](docs/app_streamlit_click.jpg) |

![Gradio text search for red kurta](docs/app_gradio_text_search.jpg)

---

## Main findings

**1. Each way of sorting wins at what it was built for.** Same 600 products, five grids, scored by
how often a tile's neighbour has the same label (random is the baseline):

| Arrangement | Neighbour is the same type | Neighbour is the same colour |
|---|---|---|
| Original file order | 6.7% | 9.6% |
| Random | 5.2% | 9.8% |
| **Sorted by CLIP** | **29.3%** | 12.3% |
| **Sorted by colour** | 11.7% | **21.3%** |
| Sorted by the shop's labels (uses the answer) | 53.0% | 31.6% |

**2. CLIP and colour mean different things by "similar".** For a red cap, CLIP finds eight caps in
different colours. Colour finds socks, a kurta, flip-flops and a deodorant, because they share red and navy.

![CLIP vs colour for a red cap](outputs/compare_49807.png)

**3. The pictures and the labels often disagree** (`find_surprises.py`, all 44,419 products, 10 CLIP look-alikes each).
Overall, 79.5% of look-alikes share the item type label. Some types are unmistakable, others blur together:

| Easiest to recognise | Same label | Hardest to recognise | Same label | Most mixed-up pair | Links |
|---|---|---|---|---|---|
| Ties | 99% | Free Gifts | 8% | Casual / Sports Shoes | 7,707 |
| Sunglasses | 99% | Tunics | 13% | Tops / Tshirts | 7,702 |
| Bra | 98% | Kurtis | 18% | Flats / Heels | 4,518 |
| Socks | 98% | Flats | 26% | Kurtas / Kurtis | 1,952 |

- **Kurtis look like kurtas.** Of a kurti's 10 closest look-alikes, 53% are labelled kurtas and only 18% kurtis. The shop's line between the two is not something you can see in the photo. Tunics are the same: 35% of their look-alikes are kurtas.
- **"Free Gifts" look like watches.** Almost half (47%) of their look-alikes are watches. That label says what the item was *for*, not what it *is*.
- **567 odd ones out:** products whose 10 look-alikes almost all carry one other label, for example
  sports shoes that look like casual shoes, flats that look like heels, laptop bags that look like handbags.
- **The "Ethnic" usage tag** (3,208 items) also covers earrings, shoes and bags, not only ethnic clothing.

The full numbers are in `outputs/`: `arrangement_scores.csv`, `type_consistency.csv`,
`confused_pairs.csv` and `odd_ones_out.csv`.

---

## Run it

You need Python 3.9 or newer. On a Mac with an Apple chip, CLIP uses the GPU automatically.

### 1. Set up (once)
```bash
git clone https://github.com/ishaan2805/indian-fashion-explorer.git
cd indian-fashion-explorer
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Get the photos (once)
The photos are not in this repository (see *Dataset* below). Download
[Fashion Product Images (Small)](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small)
from Kaggle, unzip it, and put `styles.csv` and the `images/` folder inside `data/`. Then:
```bash
python prepare_dataset.py          # cleans the table and makes 128 px thumbnails (a few minutes)
```

### 3. Features: already included
`embeddings.npy` (CLIP) and `colour_features.npy` are in the repository, so you can skip this step.
To recompute them yourself (about 5 minutes on an Apple chip):
```bash
python extract_features.py
```

### 4. Open an app
```bash
python app_gradio.py               # opens http://127.0.0.1:7860
streamlit run app_streamlit.py     # opens http://localhost:8501 (press Enter if it asks for an email)
```
Stop an app with **Control + C** in the Terminal. The first text or photo search downloads the
CLIP model (about 350 MB) and takes 20 to 30 seconds.

### 5. Native Python (no app)
```bash
python grid_generator.py                       # 5 grids of 600 products + score table
python grid_generator.py --ethnic              # same, only items tagged "Ethnic"
python grid_generator.py --compare 49807       # colour vs CLIP look-alikes of one product
python grid_generator.py --search "red kurta"  # text search
python grid_generator.py --poster              # every product in one big similarity picture
python find_surprises.py                       # where pictures and labels disagree (about a minute)
```
All pictures and tables are saved in `outputs/`.

---

## How it works

1. **Clean the data** (`prepare_dataset.py`). 22 broken CSV rows skipped, 44,424 rows read,
   5 images missing: **44,419 products** kept. Each has gender, category, item type, colour,
   season, year, usage and name. The original photos are only 60 x 80 pixels; they are padded to
   128 px square thumbnails.
2. **Turn each photo into numbers** (`extract_features.py`), two ways:
   - **Colour:** a 52-bin colour histogram (HSV, white background ignored, square-rooted).
   - **CLIP:** ViT-B/32 with OpenAI weights (`ViT-B-32-quickgelu` in open_clip): 512 numbers that
     describe what the photo shows. 307 seconds for all products on an Apple M-series GPU.
3. **Similarity** (`visual_analysis.py`): all features have length 1, so cosine similarity is a dot
   product. A *blend* mixes CLIP and colour after turning each into a z-score.
4. **Grids**: PCA squashes the features to 2D, then every product gets the grid cell closest to its
   2D position (optimal assignment, `scipy.optimize.linear_sum_assignment`, up to 2,500 items; a
   faster row-and-sort layout above that). Each grid is scored by how similar neighbouring tiles are.
5. **Text and photo search**: CLIP turns a sentence or any photo into the same 512 numbers.
6. **Surprises** (`find_surprises.py`): the 10 nearest CLIP neighbours of every product, compared
   with its label.
7. **Apps**: `app_core.py` holds all app logic, so `app_gradio.py` and `app_streamlit.py` stay thin
   and always give the same answers.

```
prepare_dataset.py  -> metadata.csv, thumbs/
extract_features.py -> embeddings.npy, colour_features.npy, feature_ids.npy
visual_analysis.py  (similarity, search, grid layouts, scores)
  ├── grid_generator.py, find_surprises.py   (native Python, writes outputs/)
  └── app_core.py
        ├── app_gradio.py
        └── app_streamlit.py
```

---

## Dataset

**Fashion Product Images (Small)** by Param Aggarwal, Kaggle (licence on the Kaggle page: MIT).
Version: the "small" set with 60 x 80 px images and `styles.csv`, downloaded December 2026.

Citation: Aggarwal, P. (2019). *Fashion Product Images Dataset*. Kaggle.
https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-small

The photos come from an online store's catalogue, so they are **not** included here. The repository
keeps only small thumbnail grids in `outputs/` and the screenshots in `docs/`, as agreed with the
course instructor, plus the derived numbers (`metadata.csv` and the feature files).

## Limitations

- The photos are tiny (60 x 80 px), so CLIP cannot see fabric, print or embroidery.
- The colour histogram ignores *where* colours are, so a red cap and red flip-flops look alike.
- A flat grid squashes 512 dimensions into 2, so some neighbours will always be unfair.
- The label scores rely on the shop's labels, which are sometimes wrong (see *Surprises*).
- Only one model was tried (CLIP ViT-B/32). A fashion-specific model might separate kurtas, kurtis and tunics better.

## AI use and disclosure

I used a few AI tools for specific parts of the work. The idea, the dataset, the questions,
running every step on my own Mac and deciding which findings matter were my own work.

| Tool | What I used it for | What I did myself |
|---|---|---|
| Claude (Anthropic) | Explaining CLIP and similarity, helping write and debug the code and both apps, editing the report, designing the video thumbnail | Chose the project and dataset, ran every step on the full data, tested the apps, checked every number against my result files |
| Wispr Flow | Voice dictation for my prompts and notes | The ideas in those prompts were mine |
| Higgsfield | Briefly tried AI image generation | Decided not to use generated images; every image here is from the real dataset |

## Collaboration

None. This is my individual project.
