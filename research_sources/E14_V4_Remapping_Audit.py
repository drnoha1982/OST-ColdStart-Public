from pathlib import Path
import pandas as pd
import tempfile
import re

# ------------------------------------------------------------
# 1. Find the mounted Google Drive project folder
# ------------------------------------------------------------
PROJECT_NAME = "BioDataRevision"
D = None

for root in Path("/content").iterdir():
    candidate = root / "MyDrive" / PROJECT_NAME
    if (candidate / "disease_family_holdout_v4" / "mondo_terms.csv").is_file():
        D = candidate
        break

if D is None:
    from google.colab import drive
    MOUNT = Path(tempfile.mkdtemp(prefix="e14_remap_", dir="/content"))
    drive.mount(str(MOUNT))
    candidate = MOUNT / "MyDrive" / PROJECT_NAME
    assert (candidate / "disease_family_holdout_v4" / "mondo_terms.csv").is_file(), \
        "Could not locate BioDataRevision/disease_family_holdout_v4/mondo_terms.csv"
    D = candidate

E11 = D / "disease_family_holdout_v4"
TERMS_FILE = E11 / "mondo_terms.csv"
MAPPING_FILE = E11 / "validated_mondo_mapping.csv"
OUT = D / "E14_remapping_candidates_v1"
OUT.mkdir(parents=True, exist_ok=True)

assert TERMS_FILE.is_file(), TERMS_FILE
assert MAPPING_FILE.is_file(), MAPPING_FILE

print("PROJECT:", D)
print("MONDO TERMS:", TERMS_FILE)
print("VALIDATED MAPPING:", MAPPING_FILE)

# ------------------------------------------------------------
# 2. Read the local MONDO release used by the E11 audit
# ------------------------------------------------------------
terms = pd.read_csv(TERMS_FILE, dtype=str).fillna("")
mapping = pd.read_csv(MAPPING_FILE, dtype=str).fillna("")

assert "mondo_id" in terms.columns, terms.columns.tolist()
assert "name" in terms.columns, terms.columns.tolist()
assert "resolved_mondo" in mapping.columns, mapping.columns.tolist()

mapped_ids = set(mapping["resolved_mondo"].astype(str).str.strip())
mapped_ids.discard("")
map_by_mondo = {}
for mondo_id, group in mapping.groupby("resolved_mondo"):
    map_by_mondo[str(mondo_id)] = group

# ------------------------------------------------------------
# 3. Candidate disease concepts requiring exact remapping
#    Do not auto-select a MONDO term. These are search targets.
# ------------------------------------------------------------
queries = {
    "FDA_00034": [
        "epithelial ovarian cancer", "ovarian adenocarcinoma",
        "fallopian tube cancer", "primary peritoneal carcinoma"
    ],
    "FDA_00037": ["alveolar soft part sarcoma"],
    "FDA_00042": ["chronic lymphocytic leukemia", "small lymphocytic lymphoma"],
    "FDA_00054": ["diffuse large B-cell lymphoma", "high-grade B-cell lymphoma"],
    "FDA_00086": ["urothelial carcinoma", "bladder urothelial carcinoma", "transitional cell carcinoma"],
    "FDA_00154": ["large B-cell lymphoma", "diffuse large B-cell lymphoma"],
    "FDA_00158": ["muscle-invasive bladder cancer", "bladder urothelial carcinoma"],
    "FDA_00166": ["anal canal squamous cell carcinoma", "squamous cell carcinoma of the anal canal"],
    "FDA_00169": ["non-muscle-invasive bladder cancer", "bladder urothelial carcinoma"],
    "FDA_00170": ["head and neck squamous cell carcinoma", "head-neck squamous cell carcinoma"],
    "FDA_00177": ["non-muscle-invasive bladder cancer", "bladder urothelial carcinoma"]
}

# Search across every text field because MONDO synonyms may be stored separately.
text_cols = [c for c in terms.columns if terms[c].dtype == object]

def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()

records = []
for event_id, target_terms in queries.items():
    for target in target_terms:
        target_norm = norm(target)
        exact = terms[terms["name"].map(norm) == target_norm].copy()

        if len(exact):
            hits = exact.copy()
            match_type = "EXACT_LABEL"
        else:
            # Search all fields for the target phrase, retaining the best direct matches.
            mask = pd.Series(False, index=terms.index)
            for col in text_cols:
                mask = mask | terms[col].map(norm).str.contains(re.escape(target_norm), na=False)
            hits = terms[mask].copy()
            match_type = "TEXT_MATCH" if len(hits) else "NO_LOCAL_MATCH"

        if hits.empty:
            records.append({
                "event_id": event_id,
                "target_disease_term": target,
                "mondo_id": "",
                "mondo_name": "",
                "obsolete": "",
                "match_type": match_type,
                "already_in_validated_primekg_mapping": False,
                "review_decision": "MANUAL_LOOKUP_REQUIRED"
            })
            continue

        for _, r in hits.head(30).iterrows():
            records.append({
                "event_id": event_id,
                "target_disease_term": target,
                "mondo_id": r.get("mondo_id", ""),
                "mondo_name": r.get("name", ""),
                "obsolete": r.get("obsolete", ""),
                "match_type": match_type,
                "already_in_validated_primekg_mapping": str(r.get("mondo_id", "")) in mapped_ids,
                "primekg_disease_indices": ";".join(map_by_mondo.get(str(r.get("mondo_id", "")), pd.DataFrame()).get("disease_index", pd.Series(dtype=str)).astype(str).unique()),
                "primekg_original_ids": ";".join(map_by_mondo.get(str(r.get("mondo_id", "")), pd.DataFrame()).get("original_id", pd.Series(dtype=str)).astype(str).unique()),
                "review_decision": "DO_NOT_AUTO_ACCEPT"
            })

result = pd.DataFrame(records)
result.to_csv(OUT / "E14_Mondo_Remapping_Candidates.csv", index=False)

# ------------------------------------------------------------
# 4. Create a compact event-level queue for manual adjudication
# ------------------------------------------------------------
queue = pd.DataFrame([
    {"event_id": ev, "target_disease_terms": "; ".join(vals),
     "action": "Select only an exact disease concept supported by FDA label wording; verify it exists in the PrimeKG snapshot."}
    for ev, vals in queries.items()
])
queue.to_csv(OUT / "E14_Remapping_Queue.csv", index=False)

print("\nMONDO term columns:", terms.columns.tolist())
print("Validated mapping columns:", mapping.columns.tolist())
print("Candidate rows:", len(result))
print("Events in remapping queue:", len(queue))
print("Output folder:", OUT)
print("\nTOP CANDIDATES")
print(result.head(40).to_string(index=False))
print("\nREMAPPING CANDIDATES GENERATED")
