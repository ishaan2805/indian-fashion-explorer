"""Step 4c - the Streamlit app (same features as the Gradio app).

Run it:
    streamlit run app_streamlit.py
A browser tab opens. (If the terminal asks for an email address, just press Enter.)

How to use it:
  1. Build a grid (left sidebar). Pick an arrangement, optionally filter the products.
  2. Click any product in the grid. It gets an orange frame, its look-alikes get green frames,
     and you see its details and the look-alikes below.
  3. Change the arrangement or the similarity method and watch how the look-alikes move.
  4. The "Text search" tab finds products from a few words (CLIP).
  5. "Find by photo" finds catalogue look-alikes of your own photo.
  6. "Surprises" shows where the pictures and the shop's labels disagree (run find_surprises.py once first).

All the real work happens in app_core.py and visual_analysis.py, which the Gradio app shares.
"""
import streamlit as st
from streamlit_image_coordinates import streamlit_image_coordinates

import app_core as core

st.set_page_config(page_title="Indian Fashion Explorer", layout="wide")

st.markdown(
    """
<style>
.hero {padding: 18px 24px; border-radius: 14px; margin-bottom: 14px;
       background: linear-gradient(120deg, #1f1a17 0%, #3a2c22 100%);}
.hero h1 {margin: 0 0 4px 0; font-size: 1.9rem; letter-spacing: -0.5px; color: #fff; padding: 0;}
.hero p {margin: 0; opacity: .85; font-size: 1.0rem; color: #fff;}
.legend {display: flex; gap: 22px; align-items: center; font-size: .92rem; opacity: .9; margin: 6px 2px 14px;}
.chip {display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 6px; vertical-align: -2px;}
.chip.orange {border: 3px solid #ff8c00;}
.chip.green {border: 3px solid #1ea046;}
.chip.faded {background: #ddd; border: 1px solid #ccc;}
.block-container {padding-top: 1.6rem; max-width: 1500px;}
</style>
<div class="hero">
  <h1>Indian Fashion Explorer</h1>
  <p>About 44,000 fashion products, arranged by what they look like. Click a product to find its look-alikes.</p>
</div>
""",
    unsafe_allow_html=True,
)

LEGEND = """
<div class="legend">
  <span><span class="chip orange"></span>the product you clicked</span>
  <span><span class="chip green"></span>its look-alikes</span>
  <span><span class="chip faded"></span>everything else (faded)</span>
</div>
"""


@st.cache_resource(show_spinner="Loading the dataset ...")
def load_everything():
    ds = core.get_dataset()
    return core.filter_options(ds)


opts = load_everything()
ss = st.session_state
ss.setdefault("settings", core.GridSettings())
ss.setdefault("selected", None)        # the chosen product (its position in the dataset)
ss.setdefault("last_click", None)      # the last grid click we already handled
ss.setdefault("id_msg", "")
ss.setdefault("notice", "")
ss.setdefault("search", None)


# ---------------------------------------------------------------- callbacks
def select(item):
    ss.selected = int(item)
    ss.notice = ""


def pick_from_search(item):
    ss.selected = int(item)
    ds = core.get_dataset()
    ss.notice = (f"Opened product {int(ds.ids[int(item)])}. "
                 "Open the **Grid explorer** tab to see it highlighted.")


def go_to_id():
    item = core.item_from_id_text(ss.get("id_text", ""))
    if item is None:
        ss.id_msg = f"No product with id **{ss.get('id_text', '')}** found. Try for example 15970."
    else:
        ss.id_msg = ""
        ss.selected = item


def go_random():
    ss.id_msg = ""
    ss.selected = core.random_item(core.build_grid(ss.settings))


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### 1 · Build the grid")
    with st.form("grid_form"):
        arrangement = st.selectbox("Arrangement", list(core.ARRANGEMENTS), index=0)
        with st.expander("Which products?"):
            ethnic = st.checkbox("Only items with the usage tag 'Ethnic'")
            genders = st.multiselect("Gender", opts["gender"])
            masters = st.multiselect("Main category", opts["master"])
            articles = st.multiselect("Item type", opts["article"])
            colours = st.multiselect("Colour label", opts["colour"])
        with st.expander("Grid size"):
            n_items = st.slider("How many products", 100, 2000, 600, 50)
            n_cols = st.slider("Columns", 8, 60, 30)
            tile = st.slider("Tile size (pixels)", 24, 72, 40, 2)
            seed = st.number_input("Random seed (changes which products are sampled)",
                                   value=42, step=1)
        build = st.form_submit_button("Build grid", type="primary")

    st.markdown("### 2 · Find look-alikes")
    method_label = st.radio("Look-alike means ...", list(core.METHODS))
    method = core.METHODS[method_label]
    st.caption(core.method_help(method))
    blend = st.slider("Colour weight (only used by the blend options)", 0.0, 1.0, 0.5, 0.05)
    k = st.slider("How many look-alikes", 3, 24, 10)
    scope = st.radio("Look for them", core.SCOPES)

if build:
    ss.settings = core.make_settings(arrangement, ethnic, genders, masters, articles,
                                     colours, n_items, n_cols, tile, seed, blend)

# ---------------------------------------------------------------- build the grid
try:
    with st.spinner("Arranging the grid ..."):
        state = core.build_grid(ss.settings)
except core.GridError as e:
    st.error(str(e))
    st.stop()

tab_explore, tab_search, tab_photo, tab_surprise, tab_about = st.tabs(
    ["Grid explorer", "Text search", "Find by photo", "Surprises", "About"])

# ================================================================ GRID EXPLORER
with tab_explore:
    st.markdown(core.grid_info_markdown(state))
    sel = ss.selected
    if sel is not None:
        top, scores = core.find_similar(state, sel, method, blend, k, scope)
    else:
        top, scores = [], []
    view = core.render_view(state, sel, top)

    if True:
        click = streamlit_image_coordinates(view, key="grid_click", width=min(view.width, 1060),
                                            image_format="JPEG", jpeg_quality=92)
        st.markdown(LEGEND, unsafe_allow_html=True)
        # a click arrives as pixel coordinates of the picture as shown; scale them back
        if click and click.get("unix_time") != ss.last_click:
            ss.last_click = click.get("unix_time")
            scale = view.width / click["width"]
            item = core.cell_at(state, click["x"] * scale, click["y"] * scale)
            if item is not None and item != sel:
                ss.selected = item
                ss.notice = ""
                st.rerun()

    c1, c2, c3 = st.columns([1, 2, 2], gap="large")
    with c1:
        if sel is not None:
            st.image(core.thumb(sel, 224), width=200)
    with c2:
        if sel is None:
            st.info(core.WELCOME)
        else:
            st.markdown(core.details_markdown(sel))
    with c3:
        st.markdown("##### Or choose a product")
        st.text_input("Product id", key="id_text", placeholder="for example 15970",
                      label_visibility="collapsed", on_change=go_to_id)
        b1, b2 = st.columns(2)
        b1.button("Go to id", on_click=go_to_id)
        b2.button("Random product", on_click=go_random)
        if ss.id_msg:
            st.warning(ss.id_msg)

    if sel is not None:
        st.markdown("#### Look-alikes")
        per_row = 8
        for start in range(0, len(top), per_row):
            cols = st.columns(per_row)
            for j, (i, s) in enumerate(zip(top[start:start + per_row], scores[start:start + per_row])):
                with cols[j]:
                    st.image(core.thumb(i, 128), caption=core.caption(i, s, method), width=130)
                    st.button("Open", key=f"open_{start + j}_{int(i)}", on_click=select, args=(int(i),))
        st.markdown("#### Colour vs CLIP, side by side")
        restrict = state.order if scope == core.SCOPE_GRID else None
        st.image(core.compare_image(sel, blend, 8, restrict), width=1060)

# ================================================================ TEXT SEARCH
with tab_search:
    st.markdown("Describe a product in a few words. CLIP matches your words to the photos, "
                "so no labels are used.")
    with st.form("search_form"):
        query = st.text_input("Describe a product", placeholder="for example: red embroidered kurta")
        go = st.form_submit_button("Search", type="primary")
    if go:
        with st.spinner("Searching (the first search loads the CLIP model) ..."):
            ss.search = core.text_search(query, 24)
    if ss.notice:
        st.success(ss.notice)
    if ss.search is not None:
        s_top, s_scores, s_msg = ss.search
        if s_msg:
            st.warning(s_msg)
        else:
            st.markdown(f"The best {len(s_top)} matches. Click **Open** to look at one in the grid explorer.")
            per_row = 6
            for start in range(0, len(s_top), per_row):
                cols = st.columns(per_row)
                for j, (i, s) in enumerate(zip(s_top[start:start + per_row], s_scores[start:start + per_row])):
                    with cols[j]:
                        st.image(core.thumb(i, 128), caption=core.caption(i, s, "clip"), width=150)
                        st.button("Open", key=f"sopen_{start + j}_{int(i)}",
                                  on_click=pick_from_search, args=(int(i),))

# ================================================================ FIND BY PHOTO
with tab_photo:
    st.markdown("Upload any photo, for example a kurta or a pair of shoes you own. "
                "The look-alike setting in the sidebar (CLIP, colour or blend) decides what *similar* means. "
                "One product on a plain background works best.")
    if ss.notice:
        st.success(ss.notice)
    p1, p2 = st.columns([1, 3], gap="large")
    with p1:
        upload = st.file_uploader("Your photo", type=["jpg", "jpeg", "png", "webp"])
        if upload is not None:
            from PIL import Image
            photo = Image.open(upload).convert("RGB")
            st.image(photo, width=240)
    with p2:
        if upload is not None:
            with st.spinner("Looking for look-alikes (the first search loads the CLIP model) ..."):
                p_top, p_scores, p_msg = core.photo_search(photo, method, blend, 24)
            if p_msg:
                st.warning(p_msg)
            else:
                st.markdown(f"The {len(p_top)} catalogue products closest to your photo. "
                            "Click **Open** to look at one in the grid explorer.")
                per_row = 6
                for start in range(0, len(p_top), per_row):
                    cols = st.columns(per_row)
                    for j, (i, s) in enumerate(zip(p_top[start:start + per_row], p_scores[start:start + per_row])):
                        with cols[j]:
                            st.image(core.thumb(i, 128), caption=core.caption(i, s, method), width=130)
                            st.button("Open", key=f"popen_{start + j}_{int(i)}",
                                      on_click=pick_from_search, args=(int(i),))

# ================================================================ SURPRISES
with tab_surprise:
    intro, t1, t2, t3, outro = core.surprises_parts()
    st.markdown(intro)
    for col, part in zip(st.columns(3), (t1, t2, t3)):
        col.markdown(part)
    if outro:
        st.markdown(outro)
    choices = core.surprise_choices()
    if choices:
        pick = st.selectbox("Odd ones out", choices)
        items = core.surprise_items(pick)
        per_row = 8
        for start in range(0, len(items), per_row):
            cols = st.columns(per_row)
            for j, i in enumerate(items[start:start + per_row]):
                with cols[j]:
                    st.image(core.thumb(i, 128), caption=core.label_caption(i), width=120)
                    st.button("Open", key=f"uopen_{start + j}_{i}", on_click=pick_from_search, args=(i,))

# ================================================================ ABOUT
with tab_about:
    st.markdown(core.ABOUT_MD)
