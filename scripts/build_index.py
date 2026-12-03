"""Build the search index of the demo: Tanakh, Mishnah, Talmud Bavli, Mishneh Torah and the Hebrew commentaries on the
Torah, encoded with one of the ein-mishpat-ai models.

The published index (Hugging Face dataset ai-arie/ein-mishpat-ai-index) was built with this script, once per model
(0.6B, 1.7B, 14B): one passages.parquet, and per model a folder with its vectors. Rebuild it from a fresh Sefaria
download, or add a model of your own.

Two ways to get the passages (step `corpus`):
  --from-hub   take the passages of the published index (quick: only Hugging Face is needed)
  (default)    build them from a Sefaria download made with this repository's data pipeline
               (scripts/download_sefaria.py, then scripts/build_data.py; needs `pip install -e .`)

usage:
  python scripts/build_index.py corpus [--from-hub [REPO_OR_DIR]] [--out DIR]
  python scripts/build_index.py encode --model MODEL [--out DIR] [--shard k --num-shards n] [--batch-size 64]
  python scripts/build_index.py assemble --model MODEL [--out DIR] [--key KEY] [--name NAME]
  python scripts/build_index.py all --model MODEL [--from-hub [REPO_OR_DIR]] [--out DIR]   # the three steps in one go
  python scripts/build_index.py encode|assemble --short --model MODEL [--out DIR]   # the short passages only

MODEL: a Hugging Face name (ai-arie/ein-mishpat-ai-1.7b) or a local folder. DIR (default demo/index) receives
corpus.parquet, the encoded parts under parts/, then passages.parquet and KEY/embeddings.npy + KEY/meta.json, which is
what demo/app.py reads. KEY (default: the size in the model name, e.g. 1.7b) names the model in the app. Encoding
resumes from the parts already written. Several GPUs: start one `encode` per GPU with CUDA_VISIBLE_DEVICES=i and
--shard i --num-shards n, then `assemble`. Time for 184,648 passages on one A100: about 15 minutes with the 1.7B, about
2 hours with the 14B; on a CPU, many hours.

Short passages: outside the Tanakh (every verse of which is in the main part), passages under 50 characters are kept
apart in short/ (short/passages.parquet, short/KEY/embeddings.npy + meta.json; step `corpus` writes corpus_short.parquet,
`encode --short` and `assemble --short` do the rest; `all` does both parts). The fine-tuned models tend to rank such
single lines first, ahead of the passages that answer, so the demo searches them only when asked (2026-12-03).
Their column `pos` is the place of the passage in the reading order of both parts together.

Rules of the index: Hebrew/Aramaic without vowel points or cantillation is what is encoded; the Torah and the Five Megillot are the Masoretic
text; the freely licensed English of the same reference is shown next to a passage (English with Sefaria's "unknown"
licence is not); every row keeps its licence. A Talmud passage that prints a Mishnah carries that Mishnah's reference
(Sefaria's "mishnah in talmud" links) in the column `mishnah`.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import polars as pl

HUB = "ai-arie/ein-mishpat-ai-index"
MIN_CHARS = 50
COLUMNS = ["id", "title", "work", "he", "en", "license_he", "license_en", "mishnah"]
# Sefaria category prefix -> work. Base texts and the Hebrew commentaries on the Torah.
WORKS = {
    "Tanakh > Torah": "Tanakh", "Tanakh > Prophets": "Tanakh", "Tanakh > Writings": "Tanakh",
    "Mishnah > Seder": "Mishnah", "Talmud > Bavli > Seder": "Bavli",
    **{f"Halakhah > Mishneh Torah > Sefer {s}": "Mishneh Torah" for s in
       ["Madda", "Ahavah", "Zemanim", "Nashim", "Kedushah", "Haflaah", "Zeraim", "Avodah", "Korbanot", "Taharah",
        "Nezikim", "Kinyan", "Mishpatim", "Shoftim"]},
}
COMMENTARY = r"^Tanakh > (Rishonim|Acharonim) on Tanakh > .* > Torah"


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


# ------------------------------------------------------------------ corpus
def corpus_from_hub(src: str, out: Path) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    """The passages of the published index (a dataset repo or a local folder holding passages.parquet), and its short
    passages (short/passages.parquet) where it has them."""
    p = Path(src)

    def get(name: str) -> Path | None:
        if p.exists():
            f = (p if p.is_dir() else p.parent) / name
            return f if f.exists() else None
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import EntryNotFoundError

        try:
            return Path(hf_hub_download(src, name, repo_type="dataset"))
        except EntryNotFoundError:
            return None

    main = pl.read_parquet(p if p.is_file() else get("passages.parquet")).select(COLUMNS)
    s = get("short/passages.parquet")
    return main, (pl.read_parquet(s).select(*COLUMNS, "pos") if s else None)


def mishnah_in_talmud(links_path: Path, order: pl.DataFrame) -> pl.DataFrame:
    """Bavli ref -> the Mishnah refs it prints, from Sefaria's "mishnah in talmud" links. Long ranges that the link
    table keeps unexpanded are expanded here along the Bavli's own segment order."""
    lk = (pl.scan_parquet(links_path).filter(pl.col("conn_type") == "mishnah in talmud")
          .select("cat1", "refs1", "first1", "last1", "cat2", "refs2", "first2", "last2").collect())
    # orient every link as (Talmud side, Mishnah side)
    a = lk.filter(pl.col("cat1") == "Talmud").select(
        pl.col("refs1").alias("t_refs"), pl.col("first1").alias("t_first"), pl.col("last1").alias("t_last"),
        pl.col("refs2").alias("m_refs"), pl.col("first2").alias("m_first"), pl.col("last2").alias("m_last"))
    b = lk.filter(pl.col("cat2") == "Talmud").select(
        pl.col("refs2").alias("t_refs"), pl.col("first2").alias("t_first"), pl.col("last2").alias("t_last"),
        pl.col("refs1").alias("m_refs"), pl.col("first1").alias("m_first"), pl.col("last1").alias("m_last"))
    pos = {r: i for i, r in enumerate(order["ref"].to_list())}
    refs = order["ref"].to_list()

    def expand(rs, first, last):
        if rs:
            return list(rs)
        if first in pos and last in pos and pos[first] <= pos[last]:
            return refs[pos[first]:pos[last] + 1]
        return [first] if first else []

    rows: dict[str, list[str]] = {}
    for t_refs, t_first, t_last, m_refs, m_first, m_last in pl.concat([a, b]).iter_rows():
        ms = list(m_refs) if m_refs else [x for x in (m_first, m_last) if x]
        for t in expand(t_refs, t_first, t_last):
            rows.setdefault(t, [])
            rows[t] += [m for m in ms if m not in rows[t]]
    return pl.DataFrame({"id": list(rows), "mishnah": list(rows.values())},
                        schema={"id": pl.String, "mishnah": pl.List(pl.String)})


def corpus_from_sefaria() -> tuple[pl.DataFrame, pl.DataFrame]:
    """The passages from this repository's processed Sefaria download (data/processed, data/meta): the main part, and
    the short passages (outside the Tanakh, under MIN_CHARS characters) with their place `pos` in the reading order of
    both parts together."""
    sys.path.insert(0, str(Path(__file__).parent))
    from masoretic import masoretic  # scripts/masoretic.py: the Masoretic text of the Torah and the Five Megillot

    from ein_mishpat_ai.utils.io import load_yaml, resolve

    P = load_yaml("configs/data.yaml")["processed"]
    t = (pl.scan_parquet(resolve(P["texts"]))
         .select("ref", "lang", "title", "categories", "license", "synthetic", "seg_order", "address", "text_clean",
                 "text_plain")
         .filter(~pl.col("synthetic")).collect())
    work = pl.lit(None, dtype=pl.String)
    for pre, lab in WORKS.items():
        work = pl.when(pl.col("categories").str.starts_with(pre)).then(pl.lit(lab)).otherwise(work)
    work = pl.when(pl.col("categories").str.contains(COMMENTARY)).then(pl.lit("Torah commentary")).otherwise(work)
    t = t.with_columns(work.alias("work")).filter(pl.col("work").is_not_null())
    he = t.filter(pl.col("lang") == "he").select("ref", "title", "work", "address", pl.col("text_plain").alias("he"),
                                                 pl.col("license").alias("license_he"))
    mt = masoretic().rename({"id": "ref"})
    he = (he.join(mt, on="ref", how="left")
          .with_columns(pl.coalesce("text_mt", "he").alias("he"), pl.coalesce("license_mt", "license_he").alias("license_he"))
          .drop("text_mt", "license_mt"))
    en = t.filter((pl.col("lang") == "en") & (pl.col("license") != "unknown")).select(
        "ref", pl.col("text_clean").alias("en"), pl.col("license").alias("license_en"))
    assert he["ref"].is_unique().all() and en["ref"].is_unique().all()
    c = (he.with_columns(((pl.col("he").str.len_chars() < MIN_CHARS) & (pl.col("work") != "Tanakh")).alias("short"))
         .join(en, on="ref", how="left").rename({"ref": "id"}))
    order = (t.filter((pl.col("lang") == "he") & (pl.col("work") == "Bavli"))
             .sort("title", "address").select("ref"))
    mi = mishnah_in_talmud(resolve(P["links"]), order)
    c = c.join(mi, on="id", how="left")
    # reading order: by work, then book, then chapter and verse / page and line
    rank = {w: i for i, w in enumerate(["Tanakh", "Mishnah", "Bavli", "Mishneh Torah", "Torah commentary"])}
    c = c.with_columns(pl.col("work").replace_strict(rank, return_dtype=pl.Int32).alias("_w")).sort("_w", "title", "address")
    c = c.with_row_index("pos").with_columns(pl.col("pos").cast(pl.Int64))
    return c.filter(~pl.col("short")).select(COLUMNS), c.filter(pl.col("short")).select(*COLUMNS, "pos")


def corpus(a: argparse.Namespace) -> None:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    c, s = corpus_from_hub(a.from_hub, out) if a.from_hub else corpus_from_sefaria()
    assert c["id"].is_unique().all() and c["he"].null_count() == 0
    c.write_parquet(out / "corpus.parquet", compression="zstd")
    print(c.group_by("work").agg(pl.len(), pl.col("en").is_not_null().sum().alias("with_english")).sort("work"))
    print(c.group_by("license_he").len().sort("license_he"))
    print("Talmud passages that print a Mishnah:", c["mishnah"].is_not_null().sum())
    print("rows", c.height, "->", out / "corpus.parquet")
    if s is None:
        (out / "corpus_short.parquet").unlink(missing_ok=True)
        print("no short passages in", a.from_hub)
        return
    n = c.height + s.height
    assert s["id"].is_unique().all() and not set(s["id"]) & set(c["id"]) and s["he"].null_count() == 0
    assert s["pos"].is_unique().all() and s["pos"].min() >= 0 and s["pos"].max() < n
    s.write_parquet(out / "corpus_short.parquet", compression="zstd")
    print(s.group_by("work", "license_he").len().sort("work", "license_he"))
    print("short rows", s.height, "->", out / "corpus_short.parquet")


# ------------------------------------------------------------------ encode
def load_model(name: str, device: str | None):
    import torch
    from sentence_transformers import SentenceTransformer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
    m = SentenceTransformer(name, device=device, model_kwargs={"dtype": dtype})
    m.max_seq_length = min(512, m.max_seq_length or 512)
    return m


def parts_dir(out: Path, model: str, short: bool = False) -> Path:
    return out / ("parts_short" if short else "parts") / model.replace("/", "__")


def corpus_file(out: Path, short: bool = False) -> Path:
    return out / ("corpus_short.parquet" if short else "corpus.parquet")


def encode(a: argparse.Namespace) -> None:
    out = Path(a.out)
    c = pl.read_parquet(corpus_file(out, a.short), columns=["id", "he"])
    # by length, so that a batch holds passages of similar length (less padding); shard k takes every n-th row
    c = c.with_columns(pl.col("he").str.len_chars().alias("_n")).sort("_n", "id").drop("_n")
    c = c.with_row_index("_i").filter(pl.col("_i") % a.num_shards == a.shard).drop("_i")
    d = parts_dir(out, a.model, a.short)
    d.mkdir(parents=True, exist_ok=True)
    size = 20_000
    todo = [j for j in range(0, c.height, size) if not (d / f"s{a.shard:02d}_{j // size:04d}.npy").exists()]
    print(f"shard {a.shard}/{a.num_shards}: {c.height} passages, {len(todo)} of {-(-c.height // size)} parts to do",
          flush=True)
    if not todo:
        return
    m = load_model(a.model, a.device)
    for j in todo:
        p = c.slice(j, size)
        e = m.encode(p["he"].to_list(), prompt="", batch_size=a.batch_size, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
        stem = d / f"s{a.shard:02d}_{j // size:04d}"
        p.select("id").write_parquet(f"{stem}.parquet")
        np.save(f"{stem}.tmp.npy", e)
        Path(f"{stem}.tmp.npy").replace(f"{stem}.npy")  # the .npy marks the part as done
        print(f"part {j // size} done ({p.height} passages)", flush=True)


# ------------------------------------------------------------------ assemble
def assemble(a: argparse.Namespace) -> None:
    root = Path(a.out)
    c = pl.read_parquet(corpus_file(root, a.short))
    out = root / "short" if a.short else root  # the short passages: a part of their own (old apps never read it)
    out.mkdir(exist_ok=True)
    name = a.name or a.model
    key = a.key or (re.search(r"ein-mishpat-ai-([\w.]+)$", name.rstrip("/")) or [None, Path(name).name])[1]
    if a.short:
        main = pl.read_parquet(root / "passages.parquet", columns=["id"])["id"]
        assert not set(main) & set(c["id"]) and c["pos"].max() < main.len() + c.height, "short part does not fit the main part"
    d = parts_dir(root, a.model, a.short)
    files = sorted(f for f in d.glob("s*_*.npy") if not f.name.endswith(".tmp.npy"))
    ids = pl.concat([pl.read_parquet(f.with_suffix(".parquet")) for f in files])["id"]
    emb = np.concatenate([np.load(f) for f in files])
    assert len(ids) == emb.shape[0] == c.height and ids.is_unique().all(), (len(ids), emb.shape, c.height)
    row = {x: i for i, x in enumerate(ids.to_list())}
    emb = emb[[row[x] for x in c["id"].to_list()]]  # the corpus order: rows of passages.parquet = rows of embeddings
    n = np.linalg.norm(emb.astype(np.float32), axis=1)
    assert np.allclose(n, 1, atol=1e-2), (n.min(), n.max())
    if (out / "passages.parquet").exists():  # shared by all models: the same rows in the same order
        old = pl.read_parquet(out / "passages.parquet", columns=["id"])["id"]
        assert old.equals(c["id"]), "passages.parquet holds other rows: build every model from the same corpus"
    c.write_parquet(out / "passages.parquet", compression="zstd")
    (out / key).mkdir(exist_ok=True)
    np.save(out / key / "embeddings.npy", emb.astype(np.float16))
    prompts = {}
    try:
        cfg = Path(a.model) / "config_sentence_transformers.json"
        if not cfg.exists():
            from huggingface_hub import hf_hub_download

            cfg = Path(hf_hub_download(a.model, "config_sentence_transformers.json"))
        prompts = json.loads(cfg.read_text()).get("prompts", {})
    except Exception as e:  # the app reads the prompts from the model itself; meta.json only records them
        print("prompts not recorded:", e)
    meta = {"model": name, "key": key, "rows": int(emb.shape[0]), "dim": int(emb.shape[1]), "dtype": "float16",
            "query_prefix": prompts.get("query", ""), "document_prefix": "", "min_chars": MIN_CHARS,
            "min_chars_applies_to": "all works except the Tanakh",
            **({"part": f"short: passages under {MIN_CHARS} characters, searched only when asked"} if a.short else {}),
            "torah_text": "Masoretic (Tanach with Nikkud, vowel points removed)",
            "works": c.group_by("work").len().sort("work").to_dicts(), "built": now()}
    (out / key / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(emb.shape, f"{emb.nbytes / 1e9:.2f} GB ->", out / key)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["corpus", "encode", "assemble", "all"])
    ap.add_argument("--model", default="ai-arie/ein-mishpat-ai-1.7b")
    ap.add_argument("--out", default="demo/index")
    ap.add_argument("--name", help="model name written to meta.json (default: --model); the app loads this model "
                    "to encode queries, so give the Hugging Face name when --model is a local copy of it")
    ap.add_argument("--key", help="folder of this model's vectors (default: the size in the model name, e.g. 1.7b)")
    ap.add_argument("--from-hub", nargs="?", const=HUB, default=None, metavar="REPO_OR_DIR")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    ap.add_argument("--short", action="store_true", help="encode/assemble the short passages (short/)")
    a = ap.parse_args()
    if a.step in ("corpus", "all"):
        corpus(a)
    if a.step in ("encode", "all"):
        encode(a)
    if a.step in ("assemble", "all"):
        assemble(a)
    if a.step == "all" and not a.short and corpus_file(Path(a.out), True).exists():  # then the short part
        a.short = True
        encode(a)
        assemble(a)


if __name__ == "__main__":
    main()
