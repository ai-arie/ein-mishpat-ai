# ein-mishpat-ai demo

Search Tanakh, Mishnah, Talmud Bavli, Mishneh Torah and the Hebrew commentaries on the Torah **by meaning**, in Hebrew
or English, with [ein-mishpat-ai-1.7b](https://huggingface.co/ai-arie/ein-mishpat-ai-1.7b). An English question finds
the Hebrew/Aramaic passage even when no translation exists. Where a freely licensed English translation exists, it is
shown.

**A retrieval aid, not a halachic authority.** Results are suggestions to check in the sources.

## Run it

You run the demo on your own computer; it needs no GPU. Python 3.10 or 3.11, about 10 GB of memory and 5 GB of disk.

```bash
git clone https://github.com/ai-arie/ein-mishpat-ai
cd ein-mishpat-ai/demo
pip install -r requirements.txt      # best in a fresh virtual environment
python app.py                        # then open http://127.0.0.1:7860
```

The first start downloads the [search index](https://huggingface.co/datasets/ai-arie/ein-mishpat-ai-index)
(184,648 passages and the 1.7B model's vectors, 0.8 GB) and the model (3.4 GB) from Hugging Face; later starts take
about a minute. The short passages (see "How to use it") are downloaded only the first time you search them (0.1 GB
for the 1.7B). A search then takes about half a second, since only the query is encoded.

**Choosing the model.** Every model has its own vectors in the index, because a query must be encoded by the model
that encoded the passages. Load one or several:

```bash
python app.py --models 0.6b                            # smallest and fastest (CPU)
python app.py --models 0.6b,1.7b,14b --device cuda     # all three on one GPU; a "Model" switch appears in the app
```

For a GPU, install with `pip install -r requirements-gpu.txt` instead (the CUDA build of torch; `requirements.txt`
installs the smaller CPU-only build).

| model | download (model + vectors) | runs on | memory | per search (measured 2026-11-21/22) |
|---|---|---|---|---|
| 0.6b | 1.2 + 0.4 GB | CPU | about 5 GB | about 0.35 s on 16 CPU cores |
| 1.7b (default) | 3.4 + 0.8 GB | CPU | about 10 GB (13 GB while loading) | about 0.65 s on 16 CPU cores |
| 14b | 27 + 1.9 GB | GPU with ≥ 32 GB | 28 GB on the GPU | 0.04 s on an A100 (loading: about 50 s) |

The 1.7B is close to the 14B on finding related sources; the 14B is clearly better only on short topic searches; the
0.6B is a little weaker (numbers on the model cards). All three together need about 40 GB of GPU memory.

- `--model-dir /path` (or `EIN_MODEL_DIR`): a folder with local copies of the models (`ein-mishpat-ai-1.7b`, …).
- `EIN_INDEX=/path/to/index`: use an index folder you built yourself (see "Build the index yourself").
- `GRADIO_SERVER_PORT=7861`, `GRADIO_SERVER_NAME=0.0.0.0`: another port, or reachable from other computers.

### On a laptop

- **Memory decides the model.** 16 GB or more: the default 1.7b. 8 GB: `python app.py --models 0.6b` (the 1.7b
  would swap heavily). If the app is killed while loading, it ran out of memory: start it with the 0.6b.
- **Disk:** about 5 GB for the 1.7b (2 GB for the 0.6b), in the Hugging Face cache (`~/.cache/huggingface`).
- **Python 3.10 or 3.11**, in a virtual environment. macOS's own `python3` is often older and Homebrew's often newer;
  [uv](https://docs.astral.sh/uv/) gets the right one without touching the system:

  ```bash
  cd ein-mishpat-ai/demo
  uv venv --python 3.11 .venv
  source .venv/bin/activate          # Windows: .venv\Scripts\activate
  uv pip install -r requirements.txt
  python app.py
  ```

- **CPU only.** Keep the default `--device cpu`; Apple's GPU backend (`mps`) is not supported. The times in the table
  were measured on Linux; a recent laptop should be in the same range.
- **Offline:** after the first start everything is cached, so `HF_HUB_OFFLINE=1 python app.py` starts without internet.
- **To remove it again:** delete the `ein-mishpat-ai` folder and, in `~/.cache/huggingface/hub`, the folders
  `models--ai-arie--ein-mishpat-ai-*` and `datasets--ai-arie--ein-mishpat-ai-index`.

## How to use it

- **Ask a question** in English or Hebrew, for example *Until what time may the evening Shema be recited?* or
  *האם מותר לאכול לפני תפילת שחרית*.
- **Paste a passage** (a ruling, a Mishnah, a verse, a comment) and choose the kind of search that fits. To see the
  Talmud sources of a Mishneh Torah ruling, choose *Ruling → its Talmud sources* and search in *Talmud Bavli* only.
- **Type a topic**, such as *visiting the sick*. A full question works better than two words.
- **Order of the results.** *By similarity* lists the passages closest in meaning, whatever their age or authority.
  *By layer* shows the best passages of each layer in historical order: Tanakh, Mishnah, Talmud, Mishneh Torah, Torah
  commentaries (only passages among the 50 closest of the whole search, so a layer is left out when none of its passages
  is close; each result shows its rank by similarity).
- **A Mishnah printed in the Talmud.** The Babylonian Talmud prints each Mishnah before discussing it. By default such a
  passage is shown as that Mishnah ("Mishnah Berakhot 1:1, as printed in the Talmud at Berakhot 2a:1"), counted as
  Mishnah, and merged with the standalone Mishnah into one result. Untick the box to see the Talmud passages as they
  are.
- **Search in**: tick the works to search.
- **Short passages.** Outside the Tanakh, the 23,225 passages under 50 characters, often a single line of the Talmud
  such as *וחכמים אומרים עד חצות*, are left out unless you tick *Also search passages under 50 characters*. The models
  tend to put such lines first, ahead of the passages that answer, so the box is off by default; tick it when you look
  for a particular line. Every verse of the Tanakh is always searched.
- Weak spots: two-word topics and very short queries.

## Use the search without the app

`search.py` holds the search; the app only displays it.

```python
from search import Index

ix = Index()          # the published index and the 1.7B; or Index(models=["0.6b", "14b"], device="cuda")
for r in ix.search("Until what time may the evening Shema be recited?", order="layers"):
    print(r["layer"], r["ref"], round(r["score"], 3), "rank", r["rank"], r["printed_in"])
```

`search()` takes `model` (one of the loaded models), `works` (which works to search), `k`, `order` (`"similarity"` or `"layers"`), `pool` and
`per_layer` (for the order by layer), `merge_mishnah`, `prompt_name` (the model's instruction: `query`, `topic`,
`sources_of_ruling`, `commentary_to_text`, `parallels`, …), `exclude` (passages never to return) and `short`
(`True`: also search the passages under 50 characters; each result says whether it is one, in `short`).

## Build the index yourself

`scripts/build_index.py` in the [code repository](https://github.com/ai-arie/ein-mishpat-ai) builds the index, one
model at a time, from the published passages (for example with a model of your own):

```bash
pip install -e .                     # in the repository root
python scripts/build_index.py all --model ai-arie/ein-mishpat-ai-1.7b --from-hub --out demo/index
```

or from a fresh Sefaria download (after the data steps of the repository's README), without `--from-hub`. Both build
the main part and the short passages (folder `short/`). Encoding on one A100 GPU takes about 15 minutes with the 1.7B
and about 2 hours with the 14B, plus a few minutes for the short passages; on a CPU, many hours. The app uses
`demo/index` when that folder exists.

## Licenses and credits

- **Texts:** from [Sefaria](https://www.sefaria.org), each under its own license, shown with every result. All versions
  are credited in the index's `ATTRIBUTION.md`. The index is CC BY-SA 4.0 because of the CC-BY-SA texts (the
  Wikisource Bavli). 1,491 commentary passages have Sefaria's license "unknown", 184 of them among the short passages
  (see the index card).
- **Code and model:** the app code is Apache-2.0; the model is CC BY-NC 4.0 (non-commercial).
- **More:** part of the [ein-mishpat-ai collection](https://huggingface.co/collections/ai-arie/ein-mishpat-ai-6afc0fa20fb9a883001d53bd); code on
  [GitHub](https://github.com/ai-arie/ein-mishpat-ai).
- **Acknowledgements:** Compute resources were provided by the hessian.AI Innovation Lab, funded by the Hessian Ministry
  for Digital Strategy and Innovation (grant no. S-DIW04/0013/003).

---

> הֲפֹךְ בָּהּ וַהֲפֹךְ בָּהּ, דְּכֹלָּא בָהּ
>
> *Turn it and turn it, for everything is in it.*
>
> — Pirkei Avot 5:22
