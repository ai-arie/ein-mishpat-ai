"""Search the ein-mishpat-ai index by meaning, without any user interface.

    from search import Index
    ix = Index()                                   # the published index + the 1.7B model (downloads both once)
    # ix = Index(models=["0.6b", "1.7b", "14b"], device="cuda")   # all three, choose per search with model=…
    for r in ix.search("Until what time may the evening Shema be recited?", order="layers"):
        print(r["layer"], r["ref"], round(r["score"], 3))

The model ranks passages by closeness of meaning to the query, not by age or authority. Two optional steps work on the
ranked list:
- order="layers": the best hits shown layer by layer in historical order (Tanakh, Mishnah, Talmud, Mishneh Torah, Torah
  commentaries). Only hits among the `pool` best of the whole search take part, so a layer is never filled with
  passages that have little to do with the query.
- merge_mishnah=True: the Babylonian Talmud prints each Mishnah before discussing it. Such a Talmud passage is shown as
  that Mishnah ("Mishnah Berakhot 1:1, as printed in the Talmud at Berakhot 2a:1") and belongs to the Mishnah layer; the
  printed and the standalone Mishnah, and several passages of one printed Mishnah, become one result.

A retrieval aid, not a halachic authority.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np
import polars as pl

INDEX_REPO = "ai-arie/ein-mishpat-ai-index"
# layers in historical order; the values of the column `work` of the index
LAYERS = ["Tanakh", "Mishnah", "Bavli", "Mishneh Torah", "Torah commentary"]
LAYER_NAMES = {"Tanakh": "Tanakh", "Mishnah": "Mishnah", "Bavli": "Talmud Bavli", "Mishneh Torah": "Mishneh Torah",
               "Torah commentary": "Torah commentaries"}
_MARKS = re.compile("[֑-ְ֯-ׇֽֿׁׂׅׄ]")


def plain_hebrew(s: str) -> str:
    """Without vowel points, cantillation, maqaf and paseq, as the index text (the models were trained on such text)."""
    s = _MARKS.sub("", s).replace("־", " ").replace("׀", " ")
    return re.sub(r"\s+", " ", re.sub(r"\{[פס]\}", " ", s)).strip()


def find_index(path: str | os.PathLike | None = None, models: tuple[str, ...] = ("1.7b",)) -> Path:
    """The index folder: `path`, else $EIN_INDEX, else ./index next to this file, else the published dataset (only the
    files of the chosen models are downloaded)."""
    for p in (path, os.environ.get("EIN_INDEX"), Path(__file__).parent / "index"):
        if p and (Path(p) / "passages.parquet").exists():
            return Path(p)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(str(path or INDEX_REPO), repo_type="dataset",
                                  allow_patterns=["passages.parquet", "*.md", *(f"{m}/*" for m in models)]))


class Index:
    """The passages, and for each chosen model its vectors and the model itself (a query must be encoded by the model
    that encoded the passages). models: folder names in the index, e.g. ("1.7b",) or ("0.6b", "1.7b", "14b").
    model_dir: a folder holding local copies of the models (ein-mishpat-ai-1.7b, …) instead of downloading them."""

    def __init__(self, path: str | os.PathLike | None = None, models: tuple[str, ...] | list[str] = ("1.7b",),
                 device: str = "cpu", model_dir: str | os.PathLike | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        models = tuple(models)
        d = find_index(path, models)
        self.P = pl.read_parquet(d / "passages.parquet")
        self.works = [w for w in LAYERS if w in set(self.P["work"].unique().to_list())]
        self._work = self.P["work"].to_numpy()
        self._row = {x: i for i, x in enumerate(self.P["id"].to_list())}
        self._mishnah = self.P["mishnah"].to_list() if "mishnah" in self.P.columns else [None] * self.P.height
        self.device = device
        self.meta, self.model, self._emb = {}, {}, {}
        for key in models:
            if not (d / key / "embeddings.npy").exists():
                raise FileNotFoundError(f"no vectors for model {key!r} in {d}")
            self.meta[key] = json.loads((d / key / "meta.json").read_text())
            emb = np.load(d / key / "embeddings.npy")
            assert emb.shape[0] == self.P.height, (key, emb.shape)
            # on a GPU the vectors stay there (float16, fast); on a CPU they are float32 (numpy is slow on float16)
            self._emb[key] = torch.from_numpy(emb).to(device) if device != "cpu" else emb.astype(np.float32)
            name = str(Path(model_dir) / f"ein-mishpat-ai-{key}") if model_dir else self.meta[key]["model"]
            m = SentenceTransformer(name, device=device,
                                    model_kwargs={"dtype": torch.float32 if device == "cpu" else torch.bfloat16})
            m.max_seq_length = 256
            self.model[key] = m
        self.models = list(models)

    def scores(self, query: str, prompt_name: str = "query", model: str | None = None) -> np.ndarray:
        key = model or self.models[0]
        q = self.model[key].encode([plain_hebrew(query)], prompt_name=prompt_name, normalize_embeddings=True,
                                   convert_to_tensor=self.device != "cpu", convert_to_numpy=self.device == "cpu")[0]
        e = self._emb[key]
        if self.device == "cpu":
            return e @ q.astype(np.float32)
        return (e @ q.to(e.dtype)).float().cpu().numpy()

    def search(self, query: str, works: list[str] | None = None, k: int = 10, order: str = "similarity",
               pool: int = 50, per_layer: int = 3, merge_mishnah: bool = True, prompt_name: str = "query",
               exclude: list[str] | None = None, model: str | None = None) -> list[dict]:
        """Results for a question, a topic or a passage (Hebrew, Aramaic or English).

        works: search only these works (values of LAYERS); exclude: passage ids never to return (e.g. the query
        passage). order: "similarity" (the k best) or "layers" (up to per_layer per layer, among the pool best).
        model: which of the loaded models to search with (default: the first).
        Each result: ref (what to show), id (the passage), layer, work, score, rank (1 = most similar passage of the
        search), he, en, license_he, license_en, printed_in (Talmud passages that print this Mishnah), also (other
        passages merged into this result)."""
        query = (query or "").strip()
        if not query:
            return []
        s = self.scores(query, prompt_name, model)
        if works is not None and set(works) != set(self.works):
            s = np.where(np.isin(self._work, list(works)), s, -np.inf)
        if exclude:
            s[self.P["id"].is_in(exclude).to_numpy()] = -np.inf
        n = pool if order == "layers" else (k * 4 if merge_mishnah else k)  # room for merged passages
        n = min(n, int(np.isfinite(s).sum()))
        if n <= 0:
            return []
        top = np.argpartition(-s, n - 1)[:n]
        top = top[np.argsort(-s[top])]
        results: list[dict] = []
        keys: list[set] = []
        for rank, i in enumerate(top.tolist(), 1):
            row = self.P.row(i, named=True)
            ms = self._mishnah[i] if merge_mishnah else None
            r = {**row, "ref": row["id"], "layer": row["work"], "score": float(s[i]), "rank": rank, "printed_in": [],
                 "also": []}
            r.pop("mishnah", None)
            key = set()
            if merge_mishnah and row["work"] == "Mishnah":
                key = {row["id"]}
            elif ms:  # a Talmud passage that prints a Mishnah
                key = set(ms)
                r["layer"] = "Mishnah"
                r["ref"] = _join_refs(ms)
                r["printed_in"] = [row["id"]]
            hit = next((j for j, kk in enumerate(keys) if key and kk & key), None)
            if hit is not None:  # the same Mishnah again: keep the better-ranked result, note this passage
                kept = results[hit]
                if row["work"] == "Bavli":
                    kept["printed_in"].append(row["id"])
                else:
                    kept["also"].append(row["id"])
                keys[hit] |= key
                continue
            results.append(r)
            keys.append(key)
        for r in results:  # in reading order (the index is in reading order)
            r["printed_in"].sort(key=lambda x: self._row.get(x, 0))
        if order == "layers":
            out = []
            for layer in LAYERS:
                out += [r for r in results if r["layer"] == layer][:per_layer]
            return out
        return results[:k]


def _join_refs(refs: list[str]) -> str:
    """["Mishnah Makkot 1:7", "Mishnah Makkot 1:8"] -> "Mishnah Makkot 1:7-8"."""
    if len(refs) == 1:
        return refs[0]
    head = refs[0].rsplit(" ", 1)[0]
    if all(r.rsplit(" ", 1)[0] == head for r in refs):
        a, b = refs[0].rsplit(" ", 1)[1], refs[-1].rsplit(" ", 1)[1]
        if a.split(":")[0] == b.split(":")[0]:
            return f"{refs[0]}-{b.split(':')[-1]}"
        return f"{refs[0]}-{b}"
    return ", ".join(refs)
