# scripts/build_communities.py
from pathlib import Path
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import RDF
import networkx as nx
from networkx.algorithms.community import louvain_communities
from datetime import datetime
import re
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TTL  = DATA / "forestfire_kg.ttl"

FF   = Namespace("http://example.org/ff#")
TIME = Namespace("http://www.w3.org/2006/time#")
GEO  = Namespace("http://www.opengis.net/ont/geosparql#")

DATE_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})")

def load_kg():
    g = Graph()
    g.parse(TTL, format="turtle")
    return g

def event_uris(g: Graph):
    return [str(s) for s in g.subjects(RDF.type, FF.Event)]

def event_date_keys(g: Graph):
    q = """
    PREFIX ff: <http://example.org/ff#>
    PREFIX time: <http://www.w3.org/2006/time#>
    SELECT ?event ?t WHERE {
      ?obs a ff:Observation ; ff:aboutEvent ?event ; time:hasTime ?inst .
      ?inst time:inXSDDateTime ?t .
    }"""
    out = {}
    for r in g.query(q):
        ev = str(r["event"]); t = str(r["t"])
        m = DATE_RE.match(t)
        if m:
            out.setdefault(ev, set()).add(m.group(1))
    return out  # ev -> {YYYY-MM-DD,...}

def event_labels(g: Graph):
    q = """
    PREFIX ff: <http://example.org/ff#>
    SELECT ?event ?lbl WHERE {
      ?obs a ff:Observation ; ff:aboutEvent ?event ; ff:classifiedBy ?run .
      ?run ff:outputLabel ?lbl .
    }"""
    out = {}
    for r in g.query(q):
        ev = str(r["event"]); lbl = str(r["lbl"])
        out.setdefault(ev, set()).add(lbl)
    return out  # ev -> {label_uri,...}

def event_modalities(g: Graph):
    q = """
    PREFIX ff: <http://example.org/ff#>
    SELECT ?event ?mod WHERE {
      ?obs a ff:Observation ; ff:aboutEvent ?event ; ff:hasModality ?mod .
    }"""
    out = {}
    for r in g.query(q):
        ev = str(r["event"]); mod = str(r["mod"])
        out.setdefault(ev, set()).add(mod)
    return out  # ev -> {mod_uri,...}

def event_geocells(g: Graph, cell=0.1):
    q = """
    PREFIX ff: <http://example.org/ff#>
    PREFIX geo: <http://www.opengis.net/ont/geosparql#>
    SELECT ?event ?wkt WHERE {
      ?event a ff:Event ; ff:hasGeometry ?geom .
      ?geom geo:asWKT ?wkt .
    }"""
    out = {}
    for r in g.query(q):
        ev = str(r["event"]); wkt = str(r["wkt"]).strip()
        if not wkt.lower().startswith("point"):
            continue
        inner = wkt[wkt.find("(")+1:wkt.find(")")]
        try:
            lon, lat = [float(x) for x in inner.split()]
            gx = round(lon / cell) * cell
            gy = round(lat / cell) * cell
            out[ev] = (gx, gy)
        except Exception:
            pass
    return out  # ev -> (gx, gy)

def main():
    g = load_kg()
    evs = event_uris(g)
    if not evs:
        print("No events found; cannot build communities.")
        (DATA / "communities.json").write_text(json.dumps({}, indent=2))
        return

    dates = event_date_keys(g)
    labels = event_labels(g)
    mods   = event_modalities(g)
    cells  = event_geocells(g)

    G = nx.Graph()
    for ev in evs:
        G.add_node(ev)

    # Index by keys to connect co-occurring events
    index: dict[str, list[str]] = {}

    def add_index(key, ev):
        index.setdefault(key, []).append(ev)

    for ev, ds in dates.items():
        for d in ds:
            add_index(f"date::{d}", ev)

    for ev, ls in labels.items():
        for l in ls:
            add_index(f"label::{l}", ev)

    for ev, ms in mods.items():
        for m in ms:
            add_index(f"mod::{m}", ev)

    for ev, cell in cells.items():
        add_index(f"cell::{cell[0]:.3f},{cell[1]:.3f}", ev)

    # Connect all pairs within each bucket
    for key, members in index.items():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            for j in range(i+1, len(members)):
                u, v = members[i], members[j]
                w = G[u][v]["weight"] + 1 if G.has_edge(u, v) else 1
                G.add_edge(u, v, weight=w)

    if G.number_of_edges() == 0:
        print("Warning: built an event graph with nodes but no edges; every event will become its own community.")
        # louvain would just return each node; that’s okay

    comms = louvain_communities(G, weight="weight", seed=42)
    out = {}
    for idx, comm in enumerate(comms):
        out[str(idx)] = list(comm)

    (DATA / "communities.json").write_text(json.dumps(out, indent=2))
    print(f"Communities: {len(out)} groups; nodes covered: {G.number_of_nodes()}")

if __name__ == "__main__":
    main()
