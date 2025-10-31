# scripts/build_kg.py
import json, uuid, hashlib
from pathlib import Path
from dateutil import parser as dt
from datetime import datetime, timezone
import pandas as pd
from rdflib import Graph, Namespace, URIRef, Literal
from rdflib.namespace import RDF, RDFS, XSD


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ONTO = ROOT / "ontologies" / "forestfire.ttl"
OUT  = ROOT / "data" / "forestfire_kg.ttl"

FF   = Namespace("http://example.org/ff#")
TIME = Namespace("http://www.w3.org/2006/time#")
GEO  = Namespace("http://www.opengis.net/ont/geosparql#")
SOSA = Namespace("http://www.w3.org/ns/sosa/")
PROV = Namespace("http://www.w3.org/ns/prov#")

def uri(ns, kind, id_):
    return URIRef(f"{ns}{kind}_{id_}")

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def make_time_instant(g: Graph, iso_dt: str):
    inst_uri = uri(FF, "Instant", uuid.uuid4().hex)
    g.add((inst_uri, RDF.type, TIME.Instant))
    g.add((inst_uri, TIME.inXSDDateTime, Literal(iso_dt, datatype=XSD.dateTime)))
    return inst_uri

def upsert_event(g: Graph, event_id: str, lat: float|None, lon: float|None):
    e = uri(FF, "Event", event_id)
    if (e, RDF.type, FF.Event) not in g:
        g.add((e, RDF.type, FF.Event))
        # Only add geometry if both lat and lon are present
        if lat is not None and lon is not None:
            geom = uri(FF, "Geom", event_id)
            g.add((geom, RDF.type, GEO.Geometry))
            wkt = f"POINT({lon} {lat})"  # GeoSPARQL uses lon lat
            g.add((geom, GEO.asWKT, Literal(wkt, datatype=GEO.wktLiteral)))
            g.add((e, FF.hasGeometry, geom))
    return e

def add_observation(g: Graph, event_uri: URIRef, modality_name: str, time_iso: str|None,
                    source_uri: str|None, label_name: str|None, conf: float|None,
                    model_name="FireClassifier", model_ver="v1"):
    obs_id = uuid.uuid4().hex
    obs_uri = uri(FF, "Obs", obs_id)
    g.add((obs_uri, RDF.type, FF.Observation))
    g.add((event_uri, FF.hasObservation, obs_uri))
    g.add((obs_uri, FF.aboutEvent, event_uri))

    if time_iso:
        inst = make_time_instant(g, time_iso)
        g.add((obs_uri, TIME.hasTime, inst))

    mod_uri = uri(FF, "Modality", modality_name)
    g.add((mod_uri, RDF.type, FF.Modality))
    g.add((obs_uri, FF.hasModality, mod_uri))

    # provenance/model
    run_uri = uri(FF, "ModelRun", uuid.uuid4().hex)
    g.add((run_uri, RDF.type, FF.ModelRun))
    g.add((run_uri, FF.modelName, Literal(model_name)))
    g.add((run_uri, FF.modelVersion, Literal(model_ver)))
    if conf is not None:
        g.add((run_uri, FF.confidence, Literal(float(conf))))
    if label_name:
        lbl_uri = uri(FF, "Label", label_name)
        g.add((lbl_uri, RDF.type, FF.Label))
        g.add((run_uri, FF.outputLabel, lbl_uri))
    g.add((obs_uri, FF.classifiedBy, run_uri))

    if source_uri:
        g.add((obs_uri, FF.sourceURI, Literal(source_uri, datatype=XSD.anyURI)))

    return obs_uri

def normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    # strip, lower, collapse spaces/underscores
    new_cols = []
    for c in df.columns:
        c2 = c.replace("\ufeff","").strip().lower()
        c2 = c2.replace(" ", "_")
        new_cols.append(c2)
    df.columns = new_cols
    # fix specific oddities like "rain_"
    df.columns = [c.rstrip("_") for c in df.columns]
    return df

def derive_event_id_from_row(row: dict) -> str:
    # Use date if available, else hash of row index content
    y = row.get("year"); m = row.get("month"); d = row.get("day")
    if pd.notna(y) and pd.notna(m) and pd.notna(d):
        base = f"{int(y):04d}-{int(m):02d}-{int(d):02d}"
    else:
        base = sha1(json.dumps(row, sort_keys=True))
    return "E" + sha1(base)[:10]

def row_to_iso(row: dict) -> str|None:
    # If 'time' present → parse; else if day/month/year → 00:00:00Z
    t = row.get("time")
    if pd.notna(t) if "time" in row else False:
        try:
            return dt.isoparse(str(t)).replace(tzinfo=timezone.utc).isoformat().replace("+00:00","Z")
        except Exception:
            pass
    y = row.get("year"); m = row.get("month"); d = row.get("day")
    if pd.notna(y) and pd.notna(m) and pd.notna(d):
        return f"{int(y):04d}-{int(m):02d}-{int(d):02d}T00:00:00Z"
    return None

def map_label(v: str|None) -> str:
    if not v:
        return "Uncertain"
    s = str(v).strip().lower()
    if "not" in s and "fire" in s:
        return "NoFire"
    if "fire" in s:
        return "FireDetected"
    return "Uncertain"

def main():
    g = Graph()
    g.bind("ff", FF); g.bind("time", TIME); g.bind("geo", GEO)
    g.bind("sosa", SOSA); g.bind("prov", PROV)
    g.parse(ONTO, format="turtle")

    # ---------- Load tabular ----------
    tab_path = DATA / "tabular.csv"
    if not tab_path.exists():
        raise FileNotFoundError(f"Missing {tab_path}. Put your table there.")

    tab = pd.read_csv(tab_path)
    tab = normalize_headers(tab)

    # --- coerce day/month/year to numeric (header-rows inside data become NaN) ---
    for c in ("day","month","year"):
        if c in tab.columns:
            tab[c] = pd.to_numeric(tab[c], errors="coerce")

    # Optional: drop rows that are clearly headers or empty (all three NaN)
    if set(["day","month","year"]).issubset(tab.columns):
        tab = tab[~(tab["day"].isna() & tab["month"].isna() & tab["year"].isna())].reset_index(drop=True)

    # Make columns if missing
    has_event = "event_id" in tab.columns
    has_latlon = set(["lat","lon"]).issubset(set(tab.columns))

    records = tab.to_dict("records")
    latlon_by_event: dict[str, dict] = {}

    for i, row in enumerate(records):
        # event id
        event_id = row.get("event_id")
        if not has_event:
            event_id = derive_event_id_from_row(row)
        # geometry (optional)
        lat = float(row["lat"]) if has_latlon and pd.notna(row.get("lat")) else None
        lon = float(row["lon"]) if has_latlon and pd.notna(row.get("lon")) else None
        if lat is not None and lon is not None:
            latlon_by_event[event_id] = {"lat": lat, "lon": lon}

        event_uri = upsert_event(g, event_id, lat, lon)

        # time
        iso = row_to_iso(row)

        # label from Classes (or your own column)
        label_col = None
        for cand in ["classes", "class", "label", "labels"]:
            if cand in row:
                label_col = row[cand]; break
        label = map_label(label_col)

        # Pack a tiny textual summary into provenance later if you wish; here we just add an Observation
        add_observation(
            g, event_uri, "Tabular", iso,
            source_uri="", label_name=label, conf=float(row.get("confidence")) if "confidence" in row else None,
            model_name="TabularIngest", model_ver="v1"
        )

    # ---------- Load image captions (optional) ----------
    img_path = DATA / "image_text.jsonl"
    if img_path.exists():
        for line in img_path.read_text().splitlines():
            j = json.loads(line)
            event_id = j.get("event_id") or ("E" + sha1(j.get("capture_time_utc","") + j.get("caption",""))[:10])
            # prefer tabular lat/lon; else take from JSON center
            lat = lon = None
            if event_id in latlon_by_event:
                lat = latlon_by_event[event_id]["lat"]; lon = latlon_by_event[event_id]["lon"]
            else:
                c = j.get("center") or {}
                lat = c.get("lat"); lon = c.get("lon")
                if lat is not None and lon is not None:
                    lat = float(lat); lon = float(lon)
            event_uri = upsert_event(g, event_id, lat, lon)

            time_iso = j.get("time") or j.get("capture_time_utc")
            try:
                time_iso = dt.isoparse(time_iso).isoformat().replace("+00:00","Z") if time_iso else None
            except Exception:
                time_iso = None

            add_observation(
                g, event_uri, "Image", time_iso,
                source_uri=j.get("uri") or j.get("provenance", {}).get("uri"),
                label_name=None, conf=None,
                model_name="ImageCaption", model_ver=j.get("provenance",{}).get("caption_model","unknown")
            )

    # ---------- Load audio transcripts (optional) ----------
    aud_path = DATA / "audio_text.jsonl"
    if aud_path.exists():
        for line in aud_path.read_text().splitlines():
            j = json.loads(line)
            event_id = j.get("event_id") or ("E" + sha1(j.get("time","") + j.get("transcript",""))[:10])
            lat = lon = None
            if event_id in latlon_by_event:
                lat = latlon_by_event[event_id]["lat"]; lon = latlon_by_event[event_id]["lon"]
            else:
                c = j.get("center") or {}
                lat = c.get("lat"); lon = c.get("lon")
                if lat is not None and lon is not None:
                    lat = float(lat); lon = float(lon)
            event_uri = upsert_event(g, event_id, lat, lon)

            time_iso = j.get("time")
            try:
                time_iso = dt.isoparse(time_iso).isoformat().replace("+00:00","Z") if time_iso else None
            except Exception:
                time_iso = None

            add_observation(
                g, event_uri, "Audio", time_iso,
                source_uri=j.get("uri") or j.get("provenance", {}).get("uri"),
                label_name=None, conf=None,
                model_name="AudioTranscribe", model_ver=j.get("provenance",{}).get("asr_model","unknown")
            )

    g.serialize(destination=OUT, format="turtle")
    print(f"Wrote KG to {OUT} with {len(g)} triples.")

if __name__ == "__main__":
    main()
