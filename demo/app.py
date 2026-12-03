"""ein-mishpat-ai demo: search Tanakh, Mishnah, Talmud Bavli, Mishneh Torah and the Hebrew Torah commentaries by meaning,
in Hebrew or English.

    pip install -r requirements.txt && python app.py        # then open http://127.0.0.1:7860
    python app.py --models 0.6b,1.7b,14b --device cuda       # several models on a GPU: choose one per search

--models (or $EIN_MODELS): which models to load, default 1.7b; each comes with its own vectors in the index. The 14B
needs a GPU with about 30 GB of memory (on a CPU about 60 GB of RAM and seconds per query). --device (or $EIN_DEVICE):
cpu (default) or cuda. --model-dir (or $EIN_MODEL_DIR): a folder with local copies of the models (ein-mishpat-ai-1.7b,
…) instead of downloading them. The index is taken from ./index if present, else from $EIN_INDEX, else downloaded once
from the Hugging Face dataset ai-arie/ein-mishpat-ai-index (only the vectors of the chosen models). The search itself is
in search.py and can be used without this interface.
"""

from __future__ import annotations

import argparse
import html
import os

from search import LAYER_NAMES, LAYERS, Index

_ap = argparse.ArgumentParser(description="ein-mishpat-ai demo")
_ap.add_argument("--models", default=os.environ.get("EIN_MODELS", "1.7b"), help="comma-separated: 0.6b,1.7b,14b")
_ap.add_argument("--device", default=os.environ.get("EIN_DEVICE", "cpu"), help="cpu or cuda")
_ap.add_argument("--model-dir", default=os.environ.get("EIN_MODEL_DIR"), help="folder with local copies of the models")
ARGS, _ = _ap.parse_known_args()
ix = Index(models=[m.strip() for m in ARGS.models.split(",") if m.strip()], device=ARGS.device, model_dir=ARGS.model_dir)
for _m in ix.models:
    ix.model[_m].encode(["warm-up"], prompt_name="query")
SHORT = ix.has_short()  # the index has its short passages (short/): offer them, off by default (2026-12-03)
MODEL_LABELS = {"0.6b": "0.6B (fastest)", "1.7b": "1.7B (default)", "14b": "14B (best on topics)"}
WORKS = ix.works
LIC = {"public_domain": "Public Domain", "cc0": "CC0", "cc_by": "CC-BY", "cc_by_sa": "CC-BY-SA",
       "unknown": "license unknown (Sefaria)"}
KINDS = {  # label -> the model's instruction (prompt name)
    "Question or description": "query",
    "Topic (a few words)": "topic",
    "Ruling → its Talmud sources": "sources_of_ruling",
    "Commentary → the text it explains": "commentary_to_text",
    "Passage → its parallels": "parallels",
}
ORDERS = {"By similarity": "similarity", "By layer: Tanakh → Mishnah → Talmud → Mishneh Torah → commentaries": "layers"}
EXAMPLES_EN = [
    "Until what time may the evening Shema be recited?",
    "Does saving a life override the Sabbath?",
    "How many witnesses are needed to convict in a capital case?",
    "Why did Moses strike the rock instead of speaking to it?",
    "The reward for honoring father and mother",
    "A soft answer turns away anger",
]
EXAMPLES_HE = ["האם מותר לאכול לפני תפילת שחרית", "מאימתי קורין את שמע בערבית", "פיקוח נפש דוחה את השבת"]
# A ruling as the query (Mishneh Torah, Scroll of Esther and Hanukkah 3:2): kind "Ruling", search in Talmud Bavli only.
EXAMPLES_PASSAGE = ["וכשגברו ישראל על אויביהם ואבדום בכ\"ה בחדש כסלו היה ונכנסו להיכל ולא מצאו שמן טהור במקדש אלא פך אחד ולא היה בו להדליק אלא יום אחד בלבד והדליקו ממנו נרות המערכה שמונה ימים עד שכתשו זיתים והוציאו שמן טהור:"]
HOWTO = """
**What to type**
- **A question**, in English or Hebrew: *Until what time may the evening Shema be recited?* The results are Hebrew and
  Aramaic passages; an English question finds them even where no English translation exists.
- **A passage**: paste a ruling, a Mishnah, a verse or a comment, and choose the kind of search that fits. To see the
  Talmud sources of a Mishneh Torah ruling, choose *Ruling → its Talmud sources* and search in *Talmud Bavli* only.
- **A topic**: *visiting the sick*. This works less well than a full question; add a few words if the results miss.

**Order of the results**
- *By similarity*: the passages closest in meaning to the query, whatever their age or authority.
- *By layer*: the best passages of each layer, in historical order: Tanakh, Mishnah, Talmud, Mishneh Torah, Torah
  commentaries. Only passages among the 50 closest of the whole search are shown, so a layer may be missing when none
  of its passages is close. "rank" is the passage's place in the order by similarity.
- The Talmud prints each Mishnah before discussing it. With *Show a Mishnah printed in the Talmud as that Mishnah*, such
  a passage is shown as the Mishnah, with the place where the Talmud prints it, and counts as Mishnah.

**Reading the results**
- Every result links to the passage on Sefaria. English is shown where a freely licensed translation exists.
- The score is the similarity between your query and the passage (higher is closer). Compare scores within one
  search, not between searches.

**Short passages**
- Outside the Tanakh, passages under 50 characters, often a single line of the Talmud such as *וחכמים אומרים עד
  חצות*, are left out unless you tick *Also search passages under 50 characters*. The models tend to put such lines
  first, ahead of the passages that answer, so they are off by default. Every verse of the Tanakh is always searched.

**Where it is weak**
- Two-word topics, and queries of only a few words.
- It is a finding aid. Check every result in the sources; it rules on nothing.
"""


def url(ref: str) -> str:
    return "https://www.sefaria.org/" + ref.replace(" ", "_")


def card(r: dict, n: int, show_rank: bool) -> str:
    link = lambda ref: f"<a href='{url(ref)}' target='_blank'>{html.escape(ref)}</a>"  # noqa: E731
    head = f"<b>{n}. {link(r['ref'])}</b> · {LAYER_NAMES[r['layer']]} · score {r['score']:.3f}"
    if show_rank:
        head += f" · rank {r['rank']}"
    if r.get("short"):
        head += " · short passage"
    notes = []
    if r["printed_in"]:
        notes.append("as printed in the Talmud at " + ", ".join(link(x) for x in r["printed_in"]))
    if r["also"]:
        notes.append("also found: " + ", ".join(link(x) for x in r["also"]))
    sub = "".join(f"<div style='font-size:0.85em;opacity:0.8'>{x}</div>" for x in notes)
    en = (f"<div style='margin-top:6px'>{html.escape(r['en'])}</div>"
          f"<div style='font-size:0.8em;opacity:0.7'>English: {LIC.get(r['license_en'], r['license_en'])}</div>"
          if r.get("en") else "<div style='font-size:0.8em;opacity:0.7'>(no freely licensed English translation)</div>")
    return (f"<div style='border:1px solid #8884;border-radius:8px;padding:10px;margin:8px 0'>{head}{sub}"
            f"<div dir='rtl' style='font-size:1.15em;margin-top:6px'>{html.escape(r['he'])}</div>"
            f"<div style='font-size:0.8em;opacity:0.7'>Hebrew/Aramaic: {LIC.get(r['license_he'], r['license_he'])}</div>"
            f"{en}</div>")


def render(rows: list[dict], order: str) -> str:
    if not rows:
        return "_Type a question, a topic or a passage._"
    if order == "similarity":
        return "\n".join(card(r, n, False) for n, r in enumerate(rows, 1))
    out, n = [], 0
    for layer in LAYERS:
        group = [r for r in rows if r["layer"] == layer]
        if group:
            out.append(f"<h3 style='margin:14px 0 2px'>{LAYER_NAMES[layer]}</h3>")
            for r in group:
                n += 1
                out.append(card(r, n, True))
    return "\n".join(out)


def go(query: str, works: list[str], kind: str, order_label: str, merge: bool, model: str | None = None,
       short: bool = False) -> str:
    order = ORDERS[order_label]
    rows = ix.search(query, works=works or WORKS, k=10, order=order, merge_mishnah=merge, prompt_name=KINDS[kind],
                     model=model or ix.models[0], short=bool(short))
    return render(rows, order)


def footer() -> str:
    meta = ix.meta[ix.models[0]]
    counts = ", ".join(f"{w['len']:,} {LAYER_NAMES[w['work']]}" for w in
                       sorted(meta.get("works", []), key=lambda w: LAYERS.index(w["work"])))
    names = ", ".join(f"[{ix.meta[m]['model']}](https://huggingface.co/{ix.meta[m]['model']})" for m in ix.models)
    return ("**A retrieval aid, not a halachic authority.** Results are suggestions to check in the sources. "
            f"Model{'s' if len(ix.models) > 1 else ''}: {names} (CC BY-NC 4.0). Texts from "
            "[Sefaria](https://www.sefaria.org), each under its own license (shown per result; CC-BY-SA texts remain "
            "CC-BY-SA); credits in `ATTRIBUTION.md` of the index. "
            f"Index: {meta['rows']:,} passages ({counts}); Tanakh in the Masoretic text, every verse; elsewhere "
            f"passages under {meta['min_chars']} characters are left out"
            + (", unless ticked." if SHORT else "."))


def build_ui():
    import gradio as gr

    with gr.Blocks(title="ein-mishpat-ai") as demo:
        gr.Markdown("# ein-mishpat-ai\nFind Jewish sources **by meaning**, in Hebrew or English: Tanakh, Mishnah, "
                    "Talmud Bavli, Mishneh Torah and the Hebrew commentaries on the Torah.")
        with gr.Row():
            q = gr.Textbox(label="Question, topic or passage", scale=4)
            btn = gr.Button("Search", variant="primary", scale=1)
        with gr.Row():
            kind = gr.Dropdown(list(KINDS), value="Question or description", label="Kind of search")
            order = gr.Radio(list(ORDERS), value="By similarity", label="Order of the results")
        model = gr.Radio([(MODEL_LABELS.get(m, m), m) for m in ix.models], value=ix.models[0], label="Model",
                         visible=len(ix.models) > 1)
        works = gr.CheckboxGroup([(LAYER_NAMES[w], w) for w in WORKS], value=WORKS, label="Search in")
        merge = gr.Checkbox(True, label="Show a Mishnah printed in the Talmud as that Mishnah")
        short = gr.Checkbox(False, label="Also search passages under 50 characters (single lines; they tend to push "
                            "the passages that answer down)", visible=SHORT)
        out = gr.HTML()
        gr.Examples(EXAMPLES_EN, inputs=q, label="Try a question in English")
        gr.Examples(EXAMPLES_HE, inputs=q, label="Try a question in Hebrew")
        gr.Examples(EXAMPLES_PASSAGE, inputs=q,
                    label="Try a ruling of the Mishneh Torah (kind: Ruling → its Talmud sources; search in Talmud Bavli)")
        with gr.Accordion("How to use it, and what it is good for", open=False):
            gr.Markdown(HOWTO)
        gr.Markdown(footer())
        inputs = [q, works, kind, order, merge, model, short]
        btn.click(go, inputs, out)
        q.submit(go, inputs, out)
        for c in (kind, order, merge, model, short):
            c.change(go, inputs, out)
    return demo


if __name__ == "__main__":
    build_ui().launch()
