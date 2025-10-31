import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple, Iterable, Optional

import numpy as np
import pandas as pd
from rdflib import Graph as RDFGraph, Namespace, URIRef
from rdflib.namespace import RDF

# Optional vector backend
try:
    import faiss  # type: ignore
    HAVE_FAISS = True
except Exception:
    faiss = None
    HAVE_FAISS = False

# Optional LLM (reduce/map synthesis). Falls back to embedding-only if unavailable.
try:
    import openai  # type: ignore
    HAVE_OPENAI = True
except Exception:
    openai = None
    HAVE_OPENAI = False

from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

FF   = Namespace("http://example.org/ff#")
GEO  = Namespace("http://www.opengis.net/ont/geosparql#")
TIME = Namespace("http://www.w3.org/2006/time#")
XSD_URI = "http://www.w3.org/2001/XMLSchema#"

# -----------------------------
# Loading helpers
# -----------------------------

def load_kg(ttl_path: Path) -> RDFGraph:
    g = RDFGraph()
    g.parse(ttl_path, format="turtle")
    return g


def load_meta() -> pd.DataFrame:
    parquet = DATA / "vectors_meta.parquet"
    csv = DATA / "vectors_meta.csv"
    if parquet.exists():
        return pd.read_parquet(parquet)
    if csv.exists():
        return pd.read_csv(csv)
    raise FileNotFoundError("No vectors metadata found (vectors_meta.parquet or vectors_meta.csv).")


def load_vectors(index_path: Path) -> Tuple[str, object]:
    """Return (mode, payload).
    mode='faiss' -> payload=(faiss_module, faiss_index)
    mode='numpy' -> payload=np.ndarray (loaded from .npy next to index)
    """
    try:
        if HAVE_FAISS and index_path.exists():
            idx = faiss.read_index(str(index_path))
            return "faiss", (faiss, idx)
    except Exception as e:
        # fall through to numpy
        print(f"[WARN] Could not load FAISS index: {e}")
    npy = index_path.with_suffix(".npy")
    if npy.exists():
        emb = np.load(npy)
        return "numpy", emb
    # if neither exists, return a sentinel
    return "none", None


# -----------------------------
# Graph filters (time / bbox)
# -----------------------------

def events_in_time(g: RDFGraph, t0_iso: str, t1_iso: str) -> List[str]:
    q = f"""
    PREFIX ff: <http://example.org/ff#>
    PREFIX time: <http://www.w3.org/2006/time#>
    PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>
    SELECT DISTINCT ?event WHERE {{
      ?obs a ff:Observation ; ff:aboutEvent ?event ; time:hasTime ?inst .
      ?inst time:inXSDDateTime ?t .
      FILTER (?t >= xsd:dateTime(\"{t0_iso}\") && ?t <= xsd:dateTime(\"{t1_iso}\"))
    }}
    """
    return [str(r["event"]) for r in g.query(q)]


def events_in_bbox(g: RDFGraph, bbox: Tuple[float, float, float, float]) -> List[str]:
    min_lon, min_lat, max_lon, max_lat = bbox
    q = """
    PREFIX ff: <http://example.org/ff#>
    PREFIX geo: <http://www.opengis.net/ont/geosparql#>
    SELECT ?event ?wkt WHERE {
      ?event a ff:Event ; ff:hasGeometry ?geom .
      ?geom geo:asWKT ?wkt .
    }
    """
    ev_ok = []
    for row in g.query(q):
        ev_uri, wkt_lit = str(row["event"]), str(row["wkt"])
        try:
            wkt = wkt_lit.strip()
            if not wkt.lower().startswith("point"):
                continue
            inner = wkt[wkt.find("(")+1:wkt.find(")")]
            lon, lat = [float(x) for x in inner.split()]
            if (min_lon <= lon <= max_lon) and (min_lat <= lat <= max_lat):
                ev_ok.append(ev_uri)
        except Exception:
            continue
    return ev_ok


def entities_mentioned_by_events(g: RDFGraph, event_uris: Iterable[str]) -> Tuple[set, Dict[str, set]]:
    """Return (all_entities_set, mapping event->set(entities))."""
    all_ents: set = set()
    by_event: Dict[str, set] = {}
    for ev in event_uris:
        for _, _, ent in g.triples((URIRef(ev), FF.mentionsEntity, None)):
            ent_s = str(ent)
            by_event.setdefault(ev, set()).add(ent_s)
            all_ents.add(ent_s)
    return all_ents, by_event


# -----------------------------
# Community selection
# -----------------------------

def load_communities(communities_path: Path) -> Dict[str, List[str]]:
    """Load mapping: community_id -> [entity_uri,...]."""
    return json.loads(communities_path.read_text())


def load_summaries(summaries_path: Path) -> Dict[str, Dict[str, object]]:
    """Load mapping: community_id -> {"members": [...], "summary": "..."}."""
    return json.loads(summaries_path.read_text())


def shortlist_communities(
    g: RDFGraph,
    communities: Dict[str, List[str]],
    t0_iso: str,
    t1_iso: str,
    bbox: Optional[Tuple[float, float, float, float]] = None,
) -> List[str]:
    """Return a list of community IDs that intersect entities mentioned by events in time/bbox."""
    ev_time = set(events_in_time(g, t0_iso, t1_iso))
    if bbox is not None:
        ev_bbox = set(events_in_bbox(g, bbox))
        evs = ev_time & ev_bbox if ev_time else ev_bbox
    else:
        evs = ev_time

    # If no event constraints matched, allow all communities
    if not evs:
        return list(communities.keys())

    ent_set, _ = entities_mentioned_by_events(g, evs)

    shortlisted = []
    ent_set = set(ent_set)
    for cid, members in communities.items():
        if ent_set.intersection(members):
            shortlisted.append(cid)
    # Fallback: if nothing intersected, return all
    return shortlisted or list(communities.keys())


# -----------------------------
# Embedding utilities
# -----------------------------

def embed_texts(model: SentenceTransformer, texts: List[str]) -> np.ndarray:
    embs = model.encode(texts, normalize_embeddings=True)
    if isinstance(embs, list):
        embs = np.asarray(embs)
    return embs.astype(np.float32)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float((a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# -----------------------------
# Map phase (partial answers per community)
# -----------------------------

def _split_sentences(text: str) -> List[str]:
    # quick & dirty; summaries are short, so this is fine
    import re
    parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def map_partial_answer(
    query: str,
    cid: str,
    summary: str,
    enc: SentenceTransformer,
    top_sentences: int = 3,
) -> Tuple[float, str, str]:
    """Return (score_0_100, community_id, partial_answer).
    If OpenAI is configured, ask the LLM for a short partial answer + score.
    Otherwise, pick top-N sentences by embedding similarity and compute a heuristic score.
    """
    if HAVE_OPENAI and (openai is not None):
        try:
            client = openai.OpenAI()  # requires OPENAI_API_KEY env var
            prompt = f"""
You are given a community summary about forest-fire related data. Question: {query}
Using ONLY this summary, write a short partial answer (3-5 sentences) and a helpfulness score (0-100).
Respond as JSON with fields: answer, score.
\n--- SUMMARY ---\n{summary}\n--- END ---
"""
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role":"user","content":prompt}],
                temperature=0.2,
            )
            content = resp.choices[0].message.content
            data = json.loads(content)
            score = float(data.get("score", 0))
            ans = str(data.get("answer", "")).strip()
            return max(0.0, min(100.0, score)), cid, ans
        except Exception:
            # fall back to embedding route
            pass

    # Embedding-based fallback (no external LLM)
    sents = _split_sentences(summary)
    if not sents:
        return 0.0, cid, ""
    qv = embed_texts(enc, [query])[0]
    sv = embed_texts(enc, sents)
    sims = (sv @ qv)  # since normalized, this is cosine
    order = np.argsort(-sims)[: max(1, min(top_sentences, len(sents)))]
    chosen = [sents[i] for i in order]
    score = float(np.mean(sims[order]) * 100.0)
    ans = " ".join(chosen)
    return max(0.0, min(100.0, score)), cid, ans


# -----------------------------
# Reduce phase (global answer)
# -----------------------------

def reduce_answer(
    query: str,
    partials: List[Tuple[float, str, str]],
    enc: SentenceTransformer,
    k: int = 8,
) -> str:
    """Combine top-k partials. If OpenAI is available, ask it to synthesize; else merge sentences."""
    partials = sorted(partials, key=lambda x: -x[0])[:k]
    if not partials:
        return "No relevant information found in the selected communities. Try widening time/bbox."

    if HAVE_OPENAI and (openai is not None):
        try:
            client = openai.OpenAI()
            context = "\n\n".join([f"[CID {cid}] (score={score:.1f})\n{ans}" for score, cid, ans in partials])
            prompt = f"""
Question: {query}
You are given partial answers from several graph communities (each tagged with [CID ...]).
Write ONE coherent global answer that integrates the key points. Be concise, faithful to the partials, and avoid speculation.
At the end, include a line: Sources: <list of CIDs used>.
\n--- PARTIALS ---\n{context}\n--- END ---
"""
            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role":"user","content":prompt}],
                temperature=0.2,
            )
            return resp.choices[0].message.content.strip()
        except Exception:
            pass

    # Embedding-only fallback: stitch the strongest sentences and deduplicate.
    lines: List[str] = []
    used_cids: List[str] = []
    for score, cid, ans in partials:
        if ans:
            used_cids.append(cid)
            lines.extend(_split_sentences(ans))

    # Deduplicate while preserving order
    seen = set()
    uniq = []
    for s in lines:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    # Keep it brief
    uniq = uniq[:12]
    if not uniq:
        return "No relevant information found in the selected communities."
    body = " ".join(uniq)
    srcs = ", ".join(dict.fromkeys(used_cids))
    return f"{body}\n\nSources: {srcs}"


# -----------------------------
# Evidence retrieval (optional, vector index)
# -----------------------------

def search_evidence(
    query: str,
    meta: pd.DataFrame,
    backend: Tuple[str, object],
    enc: SentenceTransformer,
    k: int = 5,
) -> List[dict]:
    mode, payload = backend
    if mode == "none" or payload is None:
        return []

    qv = embed_texts(enc, [query])[0]

    if mode == "faiss":
        faiss_mod, index = payload  # type: ignore
        D, I = index.search(qv.reshape(1, -1), k)
        rows = []
        for rank, (d, i) in enumerate(zip(D[0], I[0])):
            if i < 0 or i >= len(meta):
                continue
            row = meta.iloc[int(i)].to_dict()
            row["score"] = float(d)
            rows.append(row)
        return rows

    if mode == "numpy":
        vecs: np.ndarray = payload  # type: ignore
        sims = vecs @ qv
        order = np.argsort(-sims)[:k]
        rows = []
        for i in order:
            row = meta.iloc[int(i)].to_dict()
            row["score"] = float(sims[int(i)])
            rows.append(row)
        return rows

    return []


# -----------------------------
# Main
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="GraphRAG: map→reduce over community summaries")
    ap.add_argument("--kg", default=str(DATA / "forestfire_kg.ttl"))
    ap.add_argument("--communities", default=str(DATA / "communities.json"))
    ap.add_argument("--summaries", default=str(DATA / "community_summaries.json"))
    ap.add_argument("--index", default=str(DATA / "vectors.faiss"), help="FAISS index (or .npy fallback) for evidence search")
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")

    ap.add_argument("--query", default="smoke plume with crackling sound, likely fire")
    ap.add_argument("--t0", default="2025-01-01T00:00:00Z")
    ap.add_argument("--t1", default="2025-12-31T23:59:59Z")
    ap.add_argument("--bbox", nargs=4, type=float, default=None, metavar=("MIN_LON","MIN_LAT","MAX_LON","MAX_LAT"))

    ap.add_argument("--prefilter_top_m", type=int, default=64, help="(optional) prefilter communities by query→summary cosine; 0=disable")
    ap.add_argument("--map_top_sentences", type=int, default=3, help="#sentences per partial answer (embedding fallback)")
    ap.add_argument("--reduce_top_k", type=int, default=8, help="#partials to reduce into global answer")

    ap.add_argument("--evidence_k", type=int, default=3, help="show top-k evidence rows from the vector index")

    args = ap.parse_args()

    kg_path = Path(args.kg)
    com_path = Path(args.communities)
    sum_path = Path(args.summaries)
    idx_path = Path(args.index)

    if not kg_path.exists():
        print(f"[ERR] KG not found: {kg_path}")
        return
    if not com_path.exists():
        print(f"[ERR] Communities not found: {com_path}")
        return
    if not sum_path.exists():
        print(f"[ERR] Community summaries not found: {sum_path}")
        return

    print("[INFO] Loading KG...")
    rdf = load_kg(kg_path)
    print(f"[INFO] KG triples: {len(rdf)}")

    print("[INFO] Loading communities & summaries...")
    communities = load_communities(com_path)                # cid -> [entity_uri,...]
    summaries = load_summaries(sum_path)                    # cid -> {members, summary}

    # Shortlist communities based on graph/time/bbox
    bbox = tuple(args.bbox) if args.bbox else None
    cids = shortlist_communities(rdf, communities, args.t0, args.t1, bbox)
    print(f"[INFO] Candidate communities after time/bbox filter: {len(cids)} / {len(communities)}")

    print("[INFO] Loading encoder...")
    enc = SentenceTransformer(args.model)

    # Optional prefilter by cosine(query, summary)
    if args.prefilter_top_m and args.prefilter_top_m > 0:
        qs = embed_texts(enc, [args.query])[0]
        sum_texts = [summaries[cid]["summary"] for cid in cids]
        sv = embed_texts(enc, sum_texts)
        sims = sv @ qs
        order = np.argsort(-sims)[: min(args.prefilter_top_m, len(cids))]
        cids = [cids[i] for i in order]
        print(f"[INFO] After vector prefilter: {len(cids)} communities")

    # Map phase
    partials: List[Tuple[float, str, str]] = []
    for cid in cids:
        s = str(summaries[cid].get("summary", ""))
        score, cid_ret, ans = map_partial_answer(args.query, cid, s, enc, top_sentences=args.map_top_sentences)
        if score > 0 and ans:
            partials.append((score, cid_ret, ans))

    if not partials:
        print("[WARN] No partial answers generated.")
        print("[HINT] Try relaxing time/bbox, or disable prefilter (set --prefilter_top_m 0).")
        return

    # Reduce phase
    print("[INFO] Reducing partials into a global answer...")
    global_answer = reduce_answer(args.query, partials, enc, k=args.reduce_top_k)

    print("\n================ GLOBAL ANSWER ================\n")
    print(global_answer)
    print("\n================ MAP PARTIALS (top 8) ================\n")
    for score, cid, ans in sorted(partials, key=lambda x: -x[0])[:8]:
        preview = ans.replace("\n", " ")
        if len(preview) > 220:
            preview = preview[:217] + "..."
        print(f"[CID {cid}] score={score:.1f}  partial: {preview}")

    # Optional evidence from vector index/meta
    if args.evidence_k and args.evidence_k > 0:
        meta = None
        backend = ("none", None)
        try:
            meta = load_meta()
            backend = load_vectors(idx_path)
        except Exception as e:
            print(f"[WARN] Evidence search unavailable: {e}")
        if meta is not None:
            hits = search_evidence(args.query, meta, backend, enc, k=args.evidence_k)
            if hits:
                print("\n================ TOP EVIDENCE ================\n")
                for i, h in enumerate(hits, 1):
                    print(f"{i:>2}. score={h['score']:.4f}  modality={h.get('modality')}  event={h.get('event_id')}")
                    print(f"    time={h.get('time')}  uri={h.get('uri')}")
                    preview = str(h.get('text',''))[:200].replace("\n"," ")
                    print(f"    text={preview}")


if __name__ == "__main__":
    main()
