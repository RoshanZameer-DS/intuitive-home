"""Long-term agent memory: "patterns of life" per home, chunked and embedded into a vector store.

Two kinds of memory per home: a routine summary (typical leave/return, climate and energy habits, learned from the
training days only) and a day-by-day diary. Chroma is the store; VectorStore is the seam where Pinecone or Weaviate
would plug in. Embeddings: Chroma's default local MiniLM model (no API, no data leaves the machine).
"""
import chromadb
import numpy as np
import pandas as pd
from langchain_text_splitters import RecursiveCharacterTextSplitter

SPLITTER = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=40)
WEEKEND = (0, 6)  # DuckDB dayofweek: 0 = Sunday, 6 = Saturday


def _runs(mask):
    """Hours where a boolean 24-array flips: returns (leave_hour, return_hour) of the longest away run, else None."""
    away = ~mask
    best, cur, start = None, 0, 0
    for h in range(24):
        if away[h]:
            if cur == 0:
                start = h
            cur += 1
            if best is None or cur > best[2]:
                best = (start, h + 1, cur)
        else:
            cur = 0
    return None if best is None or best[2] < 3 else (best[0], best[1] % 24)


def routine(g):
    """Typical leave/return hour on weekdays and weekends for one home, from its hourly presence."""
    out = {}
    for name, days in (("weekday", [1, 2, 3, 4, 5]), ("weekend", list(WEEKEND))):
        d = g[g.dow.isin(days)]
        p = d.groupby("hod").present.mean().reindex(range(24), fill_value=1.0).to_numpy() >= 0.5
        out[name] = _runs(p)
    return out


def home_documents(g, key):
    """[(text, metadata)] for one home: routine summary plus diary, ready to chunk."""
    r = routine(g)
    docs = []
    for name, run in r.items():
        t = (f"On {name}s the resident is usually away from about {run[0]:02d}:00 and back around {run[1]:02d}:00."
             if run else f"On {name}s the resident is usually home all day, no regular absence.")
        docs.append((t, {"kind": "routine", "day_type": name, "leave_hour": run[0] if run else -1,
                         "return_hour": run[1] if run else -1}))
    home_hrs = g[g.present]
    cool = home_hrs.groupby(home_hrs.hod >= 18).temp_mean.mean()
    docs.append((f"Climate habits: indoor temperature averages {g.temp_mean.mean():.1f} C overall, "
                 f"{home_hrs.temp_mean.mean():.1f} C while someone is home. Average draw {g.kw_mean.mean():.2f} kW, "
                 f"evening (after 18:00) draw {g[g.hod >= 18].kw_mean.mean():.2f} kW.", {"kind": "habits"}))
    base = g.kw_mean.median()
    spikes = g[g.kw_max > base + 2.5]
    docs.append((("Energy anomalies: " + "; ".join(f"{h:%Y-%m-%d %H}h reached {k:.1f} kW" for h, k in zip(spikes.hour, spikes.kw_max)))
                 if len(spikes) else "Energy anomalies: none recorded.", {"kind": "anomaly"}))
    for day, d in g.groupby(g.hour.dt.date):
        away = d[~d.present].hod.tolist()
        docs.append((f"{day} ({d.hour.dt.day_name().iloc[0]}): " + (f"away during hours {away[0]:02d}-{away[-1]:02d}, " if away else "home all day, ")
                     + f"peak {d.kw_max.max():.1f} kW, max temperature {d.temp_max.max():.1f} C.", {"kind": "diary", "date": str(day)}))
    return docs


class VectorStore:
    """Thin seam over the vector DB: add, query, delete by home. Swap this class to move to Pinecone or Weaviate."""

    def __init__(self, path=None, name="homes"):
        self.client = chromadb.PersistentClient(path) if path else chromadb.EphemeralClient()
        self.col = self.client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})

    def add_home(self, key, docs):
        ids, texts, metas = [], [], []
        for i, (text, meta) in enumerate(docs):
            for j, chunk in enumerate(SPLITTER.split_text(text)):
                ids.append(f"{key}-{i}-{j}")
                texts.append(chunk)
                metas.append({**meta, "home_key": key})
        self.col.add(ids=ids, documents=texts, metadatas=metas)
        return len(ids)

    def query(self, text, key, k=3, kind=None):
        where = {"home_key": key} if kind is None else {"$and": [{"home_key": key}, {"kind": kind}]}
        r = self.col.query(query_texts=[text], n_results=k, where=where)
        return [{"text": t, **m} for t, m in zip(r["documents"][0], r["metadatas"][0])]

    def delete_home(self, key):
        n = len(self.col.get(where={"home_key": key})["ids"])
        self.col.delete(where={"home_key": key})
        return n

    def count_home(self, key):
        return len(self.col.get(where={"home_key": key})["ids"])


def build_memory(gold, store):
    """Fill the store from gold (training days only; the caller decides the cut). Returns chunk count."""
    return sum(store.add_home(k, home_documents(g, k)) for k, g in gold.groupby("home_key"))


QUESTIONS = {  # question -> expected memory kind, for the retrieval check
    "when does the resident usually leave and come back on weekdays": "routine",
    "what is the typical indoor temperature and energy use": "habits",
    "were there any unusual energy spikes": "anomaly",
}


def retrieval_eval(store, keys, k=3):
    """hit@k: does the right kind of memory come back for each question? (no metadata filter on kind)"""
    hits = {q: 0 for q in QUESTIONS}
    for key in keys:
        for q, kind in QUESTIONS.items():
            hits[q] += any(r["kind"] == kind for r in store.query(q, key, k))
    return {q: round(v / len(keys), 3) for q, v in hits.items()}
