# scripts/build_vectors.py
import json
from pathlib import Path
import numpy as np
import pandas as pd
from dateutil import parser as dt

from sentence_transformers import SentenceTransformer

# Try FAISS; fall back to .npy if not available (e.g., NumPy 2.x)
try:
    import faiss  # may fail with numpy>=2
    HAVE_FAISS = True
except Exception as e:
    print(f"[WARN] FAISS not available: {e}\n"
          f"-> Falling back to saving raw vectors without an index.")
    faiss = None
    HAVE_FAISS = False

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

def _normalize_headers(df: pd.DataFrame) -> pd.DataFrame:
    new_cols = []
    for c in df.columns:
        c2 = c.replace("\ufeff","").strip().lower().replace(" ", "_")
        c2 = c2.rstrip("_")
        new_cols.append(c2)
    df.columns = new_cols
    return df

def _derive_event_id_from_tabrow(row: dict) -> str:
    # Prefer YYYY-MM-DD if present; else hash the row to keep it deterministic
    import hashlib
    y, m, d = row.get("year"), row.get("month"), row.get("day")
    try:
        if not (pd.isna(y) or pd.isna(m) or pd.isna(d)):
            y, m, d = int(y), int(m), int(d)
            base = f"{y:04d}-{m:02d}-{d:02d}"
        else:
            raise ValueError
    except Exception:
        base = json.dumps(row, sort_keys=True)
    return "E" + hashlib.sha1(base.encode("utf-8")).hexdigest()[:10]

def _row_to_iso(row: dict) -> str | None:
    # Use explicit 'time' if present; else build from Y/M/D at midnight UTC
    t = row.get("time")
    if t is not None and not (isinstance(t, float) and pd.isna(t)):
        try:
            return dt.isoparse(str(t)).isoformat().replace("+00:00","Z")
        except Exception:
            pass
    y, m, d = row.get("year"), row.get("month"), row.get("day")
    try:
        if not (pd.isna(y) or pd.isna(m) or pd.isna(d)):
            y, m, d = int(y), int(m), int(d)
            return f"{y:04d}-{m:02d}-{d:02d}T00:00:00Z"
    except Exception:
        pass
    return None

def load_tabular_text() -> pd.DataFrame:
    """Load data/tabular.csv and produce text rows robustly across schemas."""
    path = DATA / "tabular.csv"
    if not path.exists():
        return pd.DataFrame(columns=["event_id","time","text","modality","uri"])

    df = pd.read_csv(path)
    df = _normalize_headers(df)

    # Coerce day/month/year to numeric if present (header rows inside data -> NaN)
    for c in ("day","month","year"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    if set(["day","month","year"]).issubset(df.columns):
        df = df[~(df["day"].isna() & df["month"].isna() & df["year"].isna())].reset_index(drop=True)

    rows = []
    cols = set(df.columns)

    # Detect style A (already has event_id/time/lat/lon) vs style B (Algerian format)
    style_a = "event_id" in cols or "time" in cols or "lat" in cols or "lon" in cols

    for r in df.to_dict("records"):
        if style_a:
            event_id = r.get("event_id") or _derive_event_id_from_tabrow(r)
            time_iso = _row_to_iso(r)
            lat = r.get("lat"); lon = r.get("lon")
            humidity = r.get("humidity") or r.get("rh") or r.get("rh_pct")
            wind = r.get("wind_kmh") or r.get("ws") or r.get("wind_ms")
            temp = r.get("temp_c") or r.get("temperature")
            label = r.get("label") or r.get("classes")

            txt = (
                f"[TABULAR] event={event_id} time={time_iso} "
                f"lat={lat} lon={lon} temp={temp} humidity={humidity} wind={wind} "
                f"label={label}"
            )
        else:
            # Algerian-like: day,month,year,Temperature,RH,Ws,Rain,FFMC,DMC,DC,ISI,BUI,FWI,Classes
            event_id = _derive_event_id_from_tabrow(r)
            time_iso = _row_to_iso(r)
            temp = r.get("temperature")
            rh = r.get("rh")
            ws = r.get("ws")
            rain = r.get("rain")
            ffmc = r.get("ffmc"); dmc = r.get("dmc"); dc = r.get("dc")
            isi = r.get("isi"); bui = r.get("bui"); fwi = r.get("fwi")
            klass = r.get("classes")

            txt = (
                f"[TABULAR] event={event_id} date={time_iso} "
                f"T={temp}C RH={rh}% Ws={ws}m/s Rain={rain} "
                f"FFMC={ffmc} DMC={dmc} DC={dc} ISI={isi} BUI={bui} FWI={fwi} "
                f"label={klass}"
            )

        rows.append({
            "event_id": event_id,
            "time": time_iso,
            "text": txt,
            "modality": "Tabular",
            "uri": ""
        })

    return pd.DataFrame(rows)

def _read_jsonl_or_json(path: Path):
    """Return list of dicts; supports JSONL or single JSON."""
    if not path.exists():
        return []
    txt = path.read_text().strip()
    if not txt:
        return []
    # Detect JSONL vs JSON
    if txt.startswith("{") or txt.startswith("["):
        # Could be JSON or a single object; if list, return the list; else wrap single dict
        try:
            obj = json.loads(txt)
            if isinstance(obj, list):
                return obj
            elif isinstance(obj, dict):
                return [obj]
        except Exception:
            pass
    # Fallback: JSONL
    out = []
    for line in txt.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out

def load_image_text() -> pd.DataFrame:
    """Use caption text; support either top-level 'caption' or provenance.caption_text."""
    rows = []
    path = DATA / "image_text.jsonl"
    recs = _read_jsonl_or_json(path)
    for j in recs:
        event_id = j.get("event_id") or "EIMG_" + (j.get("image_id") or "unknown")
        time_iso = j.get("time") or j.get("capture_time_utc")
        caption = j.get("caption") or j.get("provenance", {}).get("caption_text") or ""
        # lat/lon sometimes at center
        c = j.get("center") or {}
        lat = c.get("lat"); lon = c.get("lon")
        txt = f"[IMAGE] event={event_id} time={time_iso} lat={lat} lon={lon} caption={caption}"
        rows.append({
            "event_id": event_id,
            "time": time_iso,
            "text": txt,
            "modality": "Image",
            "uri": j.get("uri") or j.get("provenance", {}).get("uri") or ""
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["event_id","time","text","modality","uri"])

def load_audio_text() -> pd.DataFrame:
    """Load YAMNet-detected audio events JSONL (our patched script output)."""
    rows = []
    path = DATA / "events.jsonl"  # adjust if you named it differently
    if not path.exists():
        path = DATA / "audio_text.jsonl"  # fallback
    recs = _read_jsonl_or_json(path)
    for j in recs:
        event_id = j.get("event_id") or "EAUD_" + Path(j.get("audio_file","unknown.wav")).stem
        time_iso = j.get("capture_time_utc") or j.get("time")
        labels = j.get("labels") or []
        if labels:
            label_txt = ";".join([f"{d.get('type')}:{d.get('mean_confidence',d.get('confidence',''))}" for d in labels])
        else:
            label_txt = ""
        c = j.get("center") or {}
        lat = c.get("lat"); lon = c.get("lon")
        txt = f"[AUDIO] event={event_id} time={time_iso} lat={lat} lon={lon} labels={label_txt}"
        rows.append({
            "event_id": event_id,
            "time": time_iso,
            "text": txt,
            "modality": "Audio",
            "uri": j.get("audio_file","")
        })
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=["event_id","time","text","modality","uri"])

def main():
    tab = load_tabular_text()
    img = load_image_text()
    aud = load_audio_text()

    # Combine; some may be empty
    parts = [df for df in [tab, img, aud] if not df.empty]
    if not parts:
        print("No data found to embed.")
        return
    all_df = pd.concat(parts, ignore_index=True)

    model = SentenceTransformer(MODEL_NAME)
    embs = model.encode(all_df["text"].tolist(), convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
    dim = embs.shape[1]

    # Save index or raw vectors
    if HAVE_FAISS:
        index = faiss.IndexFlatIP(dim)  # cosine (normalized)
        index.add(embs)
        faiss.write_index(index, str(DATA / "vectors.faiss"))
        print(f"Wrote FAISS index with {len(all_df)} vectors (dim={dim})")
    else:
        np.save(DATA / "vectors.npy", embs)
        print(f"Wrote raw vectors to {DATA / 'vectors.npy'} (dim={dim})")

    all_df.to_parquet(DATA / "vectors_meta.parquet", index=False)
    print(f"Saved metadata for {len(all_df)} items to vectors_meta.parquet")

if __name__ == "__main__":
    main()
