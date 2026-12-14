from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import normalize
THERAPEUTIC_RELATIONS={"indication","contraindication","off-label use"}
KG_COLUMNS=["relation","x_index","x_type","y_index","y_type"]

def build_transfer_cache(kg_path: Path, cache_dir: Path, chunk_size: int):
    cache_dir.mkdir(parents=True, exist_ok=True)
    context_file = cache_dir / "disease_context.npz"
    diseases_file = cache_dir / "disease_indices.npy"
    drugs_file = cache_dir / "drug_indices.npy"
    indications_file = cache_dir / "indications.npz"
    adjacency_file = cache_dir / "disease_disease_adjacency.npz"
    manifest_file = cache_dir / "cache_manifest.json"

    if all(p.exists() for p in [context_file, diseases_file, drugs_file, indications_file, adjacency_file, manifest_file]):
        context = sparse.load_npz(context_file).tocsr()
        disease_ids = np.load(diseases_file)
        drug_ids = np.load(drugs_file)
        indications = sparse.load_npz(indications_file).tocsr()
        adjacency = sparse.load_npz(adjacency_file).tocsr()
        return context, disease_ids, drug_ids, indications, adjacency

    context_edges: set[tuple[int, str, int]] = set()
    disease_set: set[int] = set()
    drug_set: set[int] = set()
    indication_pairs: set[tuple[int, int]] = set()  # disease, drug
    disease_pairs: set[tuple[int, int]] = set()

    for chunk in pd.read_csv(kg_path, usecols=KG_COLUMNS, chunksize=chunk_size):
        xd = chunk[chunk["x_type"].eq("disease")]
        yd = chunk[chunk["y_type"].eq("disease")]
        disease_set.update(xd["x_index"].astype(int).tolist())
        disease_set.update(yd["y_index"].astype(int).tolist())
        drug_set.update(chunk.loc[chunk["x_type"].eq("drug"), "x_index"].astype(int).tolist())
        drug_set.update(chunk.loc[chunk["y_type"].eq("drug"), "y_index"].astype(int).tolist())

        inds = chunk[
            chunk["relation"].eq("indication")
            & chunk["x_type"].eq("drug")
            & chunk["y_type"].eq("disease")
        ][["x_index", "y_index"]].drop_duplicates()
        indication_pairs.update((int(y), int(x)) for x, y in inds.itertuples(index=False))

        dd = chunk[
            chunk["relation"].eq("disease_disease")
            & chunk["x_type"].eq("disease")
            & chunk["y_type"].eq("disease")
        ][["x_index", "y_index"]]
        for x, y in dd.astype(int).itertuples(index=False):
            if x != y:
                disease_pairs.add(tuple(sorted((int(x), int(y)))))

        nontherapy = chunk[~chunk["relation"].isin(THERAPEUTIC_RELATIONS)]
        for row in nontherapy[nontherapy["x_type"].eq("disease")].itertuples(index=False):
            context_edges.add((int(row.x_index), str(row.relation), int(row.y_index)))
        for row in nontherapy[nontherapy["y_type"].eq("disease")].itertuples(index=False):
            context_edges.add((int(row.y_index), str(row.relation), int(row.x_index)))

    disease_ids = np.array(sorted(disease_set), dtype=np.int64)
    drug_ids = np.array(sorted(drug_set), dtype=np.int64)
    drow = {int(v): i for i, v in enumerate(disease_ids)}
    dcol = {int(v): i for i, v in enumerate(drug_ids)}

    feature_keys = sorted({(rel, nbr) for _, rel, nbr in context_edges})
    fcol = {v: i for i, v in enumerate(feature_keys)}
    cr = np.fromiter((drow[d] for d, _, _ in context_edges), dtype=np.int64)
    cc = np.fromiter((fcol[(r, n)] for _, r, n in context_edges), dtype=np.int64)
    context = sparse.csr_matrix(
        (np.ones(len(context_edges), dtype=np.float32), (cr, cc)),
        shape=(len(disease_ids), len(feature_keys)), dtype=np.float32,
    )

    ir, ic = [], []
    for disease, drug in indication_pairs:
        if disease in drow and drug in dcol:
            ir.append(drow[disease]); ic.append(dcol[drug])
    indications = sparse.csr_matrix(
        (np.ones(len(ir), dtype=np.int8), (np.asarray(ir), np.asarray(ic))),
        shape=(len(disease_ids), len(drug_ids)), dtype=np.int8,
    )

    ar, ac = [], []
    for a, b in disease_pairs:
        if a in drow and b in drow:
            ai, bi = drow[a], drow[b]
            ar.extend([ai, bi]); ac.extend([bi, ai])
    adjacency = sparse.csr_matrix(
        (np.ones(len(ar), dtype=np.float32), (np.asarray(ar), np.asarray(ac))),
        shape=(len(disease_ids), len(disease_ids)), dtype=np.float32,
    )
    adjacency = normalize(adjacency, norm="l1", axis=1).tocsr()

    sparse.save_npz(context_file, context)
    np.save(diseases_file, disease_ids)
    np.save(drugs_file, drug_ids)
    sparse.save_npz(indications_file, indications)
    sparse.save_npz(adjacency_file, adjacency)
    manifest = {
        "diseases": int(len(disease_ids)), "drugs": int(len(drug_ids)),
        "indications": int(indications.nnz), "context_features": int(context.shape[1]),
        "context_nonzero": int(context.nnz), "disease_adjacency_nonzero": int(adjacency.nnz),
        "therapeutic_relations_excluded_from_context": sorted(THERAPEUTIC_RELATIONS),
    }
    manifest_file.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return context, disease_ids, drug_ids, indications, adjacency

def smoothed_context(base_context, adjacency, strength: float):
    if strength == 0:
        return base_context
    return normalize(base_context + strength * (adjacency @ base_context), norm="l2", axis=1).tocsr()