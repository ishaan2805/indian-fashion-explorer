"""Step 4b - the Gradio app.

Run it:
    python app_gradio.py
A browser tab opens. (Use --no-browser if you do not want that, --port 7861 to change the port.)

How to use it:
  1. Build a grid (left side). Pick an arrangement, optionally filter the products.
  2. Click any product in the grid. It gets an orange frame, its look-alikes get green frames,
     and you see its details and the look-alikes below.
  3. Change the arrangement or the similarity method and watch how the same product's
     look-alikes move around.
  4. The "Text search" tab finds products from a few words (CLIP).
  5. "Find by photo" finds catalogue look-alikes of your own photo.
  6. "Surprises" shows where the pictures and the shop's labels disagree (run find_surprises.py once first).

All the real work happens in app_core.py and visual_analysis.py, which the Streamlit app shares.
"""
import argparse

import gradio as gr

import app_core as core

CSS = """
.gradio-container {max-width: 1500px !important;}
.hero {padding: 18px 22px; border-radius: 14px; margin-bottom: 6px;
       background: linear-gradient(120deg, #1f1a17 0%, #3a2c22 100%); color: #fff;}
.hero h1 {margin: 0 0 4px 0; font-size: 1.9rem; letter-spacing: -0.5px; color: #fff;}
.hero p {margin: 0; opacity: .82; font-size: 1.0rem; color: #fff;}
.legend {display: flex; gap: 22px; align-items: center; font-size: .92rem; opacity: .9; margin: 4px 2px 10px;}
.chip {display: inline-block; width: 14px; height: 14px; border-radius: 3px; margin-right: 6px; vertical-align: -2px;}
.chip.orange {border: 3px solid #ff8c00;}
.chip.green {border: 3px solid #1ea046;}
.chip.faded {background: #ddd; border: 1px solid #ccc;}
#grid-img img {cursor: pointer;}
"""

HERO = """
<div class="hero">
  <h1>Indian Fashion Explorer</h1>
  <p>About 44,000 fashion products, arranged by what they look like. Click a product to find its look-alikes.</p>
</div>
"""

LEGEND = """
<div class="legend">
  <span><span class="chip orange"></span>the product you clicked</span>
  <span><span class="chip green"></span>its look-alikes</span>
  <span><span class="chip faded"></span>everything else (faded)</span>
</div>
"""


def build_ui():
    ds = core.get_dataset()
    opts = core.filter_options(ds)
    default = core.GridSettings()
    first_method = next(iter(core.METHODS))

    theme = gr.themes.Soft(primary_hue="orange", secondary_hue="amber", neutral_hue="stone")
    with gr.Blocks(theme=theme, css=CSS, title="Indian Fashion Explorer") as demo:
        gr.HTML(HERO)

        selected = gr.State(None)        # the chosen product (its position in the dataset)
        displayed = gr.State(None)       # the settings of the grid picture that is on screen
        similar_items = gr.State([])
        search_items = gr.State([])
        photo_items = gr.State([])
        surprise_list = gr.State([])

        with gr.Row():
            # ------------------------------------------------ controls
            with gr.Column(scale=1, min_width=330):
                gr.Markdown("### 1 · Build the grid")
                arrangement = gr.Dropdown(list(core.ARRANGEMENTS), value=default.arrangement,
                                          label="Arrangement")
                with gr.Accordion("Which products?", open=False):
                    ethnic = gr.Checkbox(False, label="Only items with the usage tag 'Ethnic'")
                    gender = gr.Dropdown(opts["gender"], multiselect=True, label="Gender")
                    master = gr.Dropdown(opts["master"], multiselect=True, label="Main category")
                    article = gr.Dropdown(opts["article"], multiselect=True, label="Item type")
                    colour = gr.Dropdown(opts["colour"], multiselect=True, label="Colour label")
                with gr.Accordion("Grid size", open=False):
                    n_items = gr.Slider(100, 2000, value=default.n_items, step=50,
                                        label="How many products")
                    n_cols = gr.Slider(8, 60, value=default.n_cols, step=1, label="Columns")
                    tile = gr.Slider(24, 72, value=default.tile, step=2, label="Tile size (pixels)")
                    seed = gr.Number(value=default.seed, precision=0,
                                     label="Random seed (changes which products are sampled)")
                build_btn = gr.Button("Build grid", variant="primary")

                gr.Markdown("### 2 · Find look-alikes")
                method = gr.Radio(list(core.METHODS), value=first_method, label="Look-alike means ...")
                method_note = gr.Markdown(core.method_help("clip"))
                blend = gr.Slider(0, 1, value=default.blend, step=0.05,
                                  label="Colour weight (only used by the blend options)")
                k = gr.Slider(3, 24, value=10, step=1, label="How many look-alikes")
                scope = gr.Radio(core.SCOPES, value=core.SCOPE_GRID, label="Look for them")

            # ------------------------------------------------ results
            with gr.Column(scale=3):
                with gr.Tabs() as tabs:
                    with gr.Tab("Grid explorer", id="explore"):
                        grid_info = gr.Markdown()
                        grid_img = gr.Image(type="pil", interactive=False, show_label=False,
                                            elem_id="grid-img", show_download_button=True,
                                            show_share_button=False)
                        gr.HTML(LEGEND)
                        with gr.Row():
                            id_box = gr.Textbox(label="Or type a product id", placeholder="for example 15970",
                                                lines=1, max_lines=1, scale=3)
                            id_btn = gr.Button("Go", scale=1)
                            rnd_btn = gr.Button("Random product", scale=2)
                        status = gr.Markdown()
                        with gr.Row():
                            with gr.Column(scale=1, min_width=250):
                                detail_img = gr.Image(type="pil", interactive=False, show_label=False,
                                                      height=250, show_download_button=False,
                                                      show_share_button=False)
                                detail_md = gr.Markdown(core.WELCOME)
                            with gr.Column(scale=2):
                                gr.Markdown("#### Look-alikes (click one to jump to it)")
                                similar_gallery = gr.Gallery(show_label=False, columns=5, rows=2,
                                                             height=340, object_fit="contain",
                                                             allow_preview=False)
                        gr.Markdown("#### Colour vs CLIP, side by side")
                        compare_img = gr.Image(type="pil", interactive=False, show_label=False,
                                               show_download_button=True, show_share_button=False)

                    with gr.Tab("Text search", id="search"):
                        gr.Markdown(
                            "Describe a product in a few words. CLIP matches your words to the photos, "
                            "so no labels are used. Click a result to open it in the grid explorer.")
                        with gr.Row():
                            query = gr.Textbox(label="Describe a product", scale=4,
                                               placeholder="for example: red embroidered kurta")
                            search_btn = gr.Button("Search", variant="primary", scale=1)
                        search_msg = gr.Markdown()
                        search_gallery = gr.Gallery(show_label=False, columns=6, rows=4, height=560,
                                                    object_fit="contain", allow_preview=False)

                    with gr.Tab("Find by photo", id="photo"):
                        gr.Markdown(
                            "Upload any photo, for example a kurta or a pair of shoes you own. "
                            "The look-alike setting on the left (CLIP, colour or blend) decides what *similar* means. "
                            "One product on a plain background works best.")
                        with gr.Row():
                            with gr.Column(scale=1, min_width=260):
                                photo_in = gr.Image(type="pil", label="Your photo", height=300,
                                                    sources=["upload", "clipboard"])
                                photo_btn = gr.Button("Find look-alikes", variant="primary")
                            with gr.Column(scale=3):
                                photo_msg = gr.Markdown()
                                photo_gallery = gr.Gallery(show_label=False, columns=6, rows=3, height=470,
                                                           object_fit="contain", allow_preview=False)

                    with gr.Tab("Surprises", id="surprises"):
                        intro, t1, t2, t3, outro = core.surprises_parts()
                        gr.Markdown(intro)
                        with gr.Row():
                            gr.Markdown(t1)
                            gr.Markdown(t2)
                            gr.Markdown(t3)
                        gr.Markdown(outro)
                        choices = core.surprise_choices()
                        surprise_pick = gr.Dropdown(choices, value=choices[0] if choices else None,
                                                    label="Odd ones out")
                        surprise_gallery = gr.Gallery(show_label=False, columns=8, rows=3, height=420,
                                                      object_fit="contain", allow_preview=False)

                    with gr.Tab("About", id="about"):
                        gr.Markdown(core.ABOUT_MD)

        # ------------------------------------------------ the one function that draws everything
        OUT = [grid_img, grid_info, detail_img, detail_md, similar_gallery, compare_img,
               status, selected, similar_items, displayed]
        VIEW_IN = [displayed, selected, method, blend, k, scope]

        def view(settings, sel, method_label, blend_v, k_v, scope_v, message=""):
            try:
                state = core.build_grid(settings)
            except core.GridError as e:
                raise gr.Error(str(e))
            m = core.METHODS[method_label]
            info = core.grid_info_markdown(state)
            if sel is None:
                return (state.image, info, None, core.WELCOME, [], None, message, None, [], settings)
            top, scores = core.find_similar(state, sel, m, blend_v, k_v, scope_v)
            gallery = [(core.thumb(i, 128), core.caption(i, s, m)) for i, s in zip(top, scores)]
            restrict = state.order if scope_v == core.SCOPE_GRID else None
            return (core.render_view(state, sel, top), info, core.thumb(sel, 224),
                    core.details_markdown(sel), gallery,
                    core.compare_image(sel, blend_v, 8, restrict), message,
                    int(sel), [int(i) for i in top], settings)

        # ------------------------------------------------ events
        def on_build(arr, eth, g, m_, a, c, n, cols, t, sd, bl, sel, meth, kk, sc):
            settings = core.make_settings(arr, eth, g, m_, a, c, n, cols, t, sd, bl)
            return view(settings, sel, meth, bl, kk, sc)

        build_in = [arrangement, ethnic, gender, master, article, colour,
                    n_items, n_cols, tile, seed, blend, selected, method, k, scope]
        build_btn.click(on_build, build_in, OUT)
        arrangement.change(on_build, build_in, OUT)
        demo.load(on_build, build_in, OUT)

        def on_click(disp, sel, meth, bl, kk, sc, evt: gr.SelectData):
            disp = disp or core.GridSettings()
            state = core.build_grid(disp)
            x, y = evt.index
            item = core.cell_at(state, x, y)
            return view(disp, sel if item is None else item, meth, bl, kk, sc)

        grid_img.select(on_click, VIEW_IN, OUT)

        def on_refresh(disp, sel, meth, bl, kk, sc):
            return view(disp or core.GridSettings(), sel, meth, bl, kk, sc)

        for control in (method, scope):
            control.change(on_refresh, VIEW_IN, OUT)
        for control in (blend, k):
            control.release(on_refresh, VIEW_IN, OUT)
        method.change(lambda label: core.method_help(core.METHODS[label]), method, method_note)

        def on_pick(disp, sel, meth, bl, kk, sc, items, evt: gr.SelectData):
            disp = disp or core.GridSettings()
            idx = evt.index if isinstance(evt.index, int) else evt.index[0]
            item = items[idx] if 0 <= idx < len(items) else sel
            return view(disp, item, meth, bl, kk, sc)

        similar_gallery.select(on_pick, VIEW_IN + [similar_items], OUT)

        def on_id(disp, sel, meth, bl, kk, sc, text):
            disp = disp or core.GridSettings()
            item = core.item_from_id_text(text)
            if item is None:
                return view(disp, sel, meth, bl, kk, sc,
                            message=f"No product with id **{text}** found. Try for example 15970.")
            return view(disp, item, meth, bl, kk, sc)

        id_btn.click(on_id, VIEW_IN + [id_box], OUT)
        id_box.submit(on_id, VIEW_IN + [id_box], OUT)

        def on_random(disp, sel, meth, bl, kk, sc):
            disp = disp or core.GridSettings()
            return view(disp, core.random_item(core.build_grid(disp)), meth, bl, kk, sc)

        rnd_btn.click(on_random, VIEW_IN, OUT)

        # ------------------------------------------------ text search
        def on_search(text):
            top, scores, msg = core.text_search(text, 24)
            gallery = [(core.thumb(i, 128), core.caption(i, s, "clip")) for i, s in zip(top, scores)]
            if not msg:
                msg = f"The best {len(top)} matches. Click one to open it in the grid explorer."
            return gallery, [int(i) for i in top], msg

        search_out = [search_gallery, search_items, search_msg]
        search_btn.click(on_search, query, search_out)
        query.submit(on_search, query, search_out)

        def on_search_pick(disp, sel, meth, bl, kk, sc, items, evt: gr.SelectData):
            disp = disp or core.GridSettings()
            idx = evt.index if isinstance(evt.index, int) else evt.index[0]
            item = items[idx] if 0 <= idx < len(items) else sel
            return view(disp, item, meth, bl, kk, sc) + (gr.Tabs(selected="explore"),)

        search_gallery.select(on_search_pick, VIEW_IN + [search_items], OUT + [tabs])

        # ------------------------------------------------ find by photo
        def on_photo(image, meth, bl):
            m = core.METHODS[meth]
            top, scores, msg = core.photo_search(image, m, bl, 24)
            gallery = [(core.thumb(i, 128), core.caption(i, s, m)) for i, s in zip(top, scores)]
            if not msg:
                msg = (f"The {len(top)} catalogue products closest to your photo "
                       f"({meth.split(' (')[0]}). Click one to open it in the grid explorer.")
            return gallery, [int(i) for i in top], msg

        photo_out = [photo_gallery, photo_items, photo_msg]
        photo_btn.click(on_photo, [photo_in, method, blend], photo_out)
        photo_in.upload(on_photo, [photo_in, method, blend], photo_out)
        photo_gallery.select(on_search_pick, VIEW_IN + [photo_items], OUT + [tabs])

        # ------------------------------------------------ surprises
        def on_surprise(choice):
            items = core.surprise_items(choice)
            return [(core.thumb(i, 128), core.label_caption(i)) for i in items], items

        surprise_pick.change(on_surprise, surprise_pick, [surprise_gallery, surprise_list])
        demo.load(on_surprise, surprise_pick, [surprise_gallery, surprise_list])
        surprise_gallery.select(on_search_pick, VIEW_IN + [surprise_list], OUT + [tabs])

    return demo


def main():
    parser = argparse.ArgumentParser(description="Indian Fashion Explorer (Gradio)")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser tab")
    parser.add_argument("--share", action="store_true", help="make a temporary public link")
    args = parser.parse_args()
    demo = build_ui()
    demo.queue().launch(server_name="127.0.0.1", server_port=args.port,
                        inbrowser=not args.no_browser, share=args.share)


if __name__ == "__main__":
    main()
