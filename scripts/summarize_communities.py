# scripts/summarize_communities.py
import json
from pathlib import Path
import pandas as pd
from rdflib import Graph, Namespace
import re

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TTL  = DATA / "forestfire_kg.ttl"

FF   = Namespace("http://example.org/ff#")
TIME = Namespace("http://www.w3.org/2006/time#")
GEO  = Namespace("http://www.opengis.net/ont/geosparql#")

DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")

def load_meta():
    pq = DATA / "vectors_meta.parquet"
    if pq.exists():
        return pd.read_parquet(pq)
    csv = DATA / "vectors_meta.csv"
    if csv.exists():
        return pd.read_csv(csv)
    return pd.DataFrame(columns=["event_id","time","text","modality","uri"])

def uri_to_event_id(ev_uri: str) -> str:
    # your event URIs look like ff:Event_<event_id>
    return ev_uri.rsplit("_", 1)[-1]

def gather_for_events(rdf: Graph, ev_uris: list[str], meta: pd.DataFrame, max_items=200):
    rows = []
    # texts from meta
    ev_ids = set(uri_to_event_id(u) for u in ev_uris)
    m = meta[meta["event_id"].isin(ev_ids)].copy()
    if not m.empty:
        m = m.sort_values(by="time", na_position="last")
        for _, r in m.head(max_items).iterrows():
            rows.append({
                "source": "meta",
                "event_id": r.get("event_id"),
                "time": r.get("time"),
                "modality": r.get("modality"),
                "text": r.get("text","")[:500]
            })

    # labels from KG (optional)
    q = """
    PREFIX ff: <http://example.org/ff#>
    SELECT ?event ?lbl WHERE {
      ?obs a ff:Observation ; ff:aboutEvent ?event ; ff:classifiedBy ?run .
      ?run ff:outputLabel ?lbl .
    }"""
    labels = {}
    for row in rdf.query(q):
        ev = str(row["event"]); lbl = str(row["lbl"])
        if ev in ev_uris:
            labels.setdefault(ev, set()).add(lbl)

    if labels:
        rows.append({"source":"kg", "labels": {ev: list(v) for ev,v in labels.items()}})

    return rows

def summarize_payload(cid: str, payload: list[dict]) -> str:
    # Minimal deterministic summary; you can swap this for an LLM call.
    n_items = sum(1 for p in payload if p.get("source")=="meta")
    mods = {}
    for p in payload:
        if p.get("source")=="meta":
            m = p.get("modality")
            if m:
                mods[m] = mods.get(m,0)+1
    parts = [f"Community {cid}: {n_items} evidence rows."]
    if mods:
        parts.append("Modality counts: " + ", ".join(f"{k}:{v}" for k,v in sorted(mods.items())))
    return " ".join(parts)

def main():
    comm_path = DATA / "communities.json"
    if not comm_path.exists():
        print("No communities.json found.")
        return
    rdf = Graph(); rdf.parse(TTL, format="turtle")
    meta = load_meta()

    com = json.loads(comm_path.read_text())
    out = {}
    for cid, members in com.items():
        payload = gather_for_events(rdf, members, meta)
        summary = summarize_payload(cid, payload)
        out[cid] = {"members": members, "summary": summary}

    (DATA / "community_summaries.json").write_text(json.dumps(out, indent=2))
    print(f"Wrote summaries for {len(out)} communities.")

if __name__ == "__main__":
    main()
