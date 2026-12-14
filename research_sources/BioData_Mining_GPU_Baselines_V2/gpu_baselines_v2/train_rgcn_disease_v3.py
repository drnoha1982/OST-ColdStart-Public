#!/usr/bin/env python3
"""Leakage-controlled GPU R-GCN for PrimeKG disease-level therapeutic cold start.

Protocol
--------
Tuning stage:
  - train diseases provide indication supervision
  - validation + test diseases have indication/contraindication/off-label-use
    edges removed from the message-passing graph
  - checkpoint selection uses validation macro NDCG@10

Final stage:
  - train + validation diseases provide indication supervision
  - only test diseases have therapeutic edges removed
  - train from scratch for the validation-selected epoch count
  - evaluate test diseases once

The disease split CSV must come from the frozen treatment-profile-grouped
splits used by the study.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn

THERAPEUTIC_RELATIONS = {"indication", "contraindication", "off-label use"}
REQUIRED_COLUMNS = ["relation", "x_index", "x_type", "y_index", "y_type"]


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def sha256_file(path: Path, block_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def load_split(split_csv: Path, stage: str) -> dict:
    split = pd.read_csv(split_csv)
    needed = {"disease_index", "split"}
    missing = needed - set(split.columns)
    if missing:
        raise ValueError(f"Split CSV missing columns: {sorted(missing)}")

    disease_sets = {
        name: set(split.loc[split["split"].eq(name), "disease_index"].astype(int))
        for name in ["train", "validation", "test"]
    }
    if any(
        disease_sets[a] & disease_sets[b]
        for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]
    ):
        raise AssertionError("Disease split overlap detected")

    if stage == "tuning":
        supervision = disease_sets["train"]
        evaluation = disease_sets["validation"]
        held_out = disease_sets["validation"] | disease_sets["test"]
    elif stage == "final":
        supervision = disease_sets["train"] | disease_sets["validation"]
        evaluation = disease_sets["test"]
        held_out = disease_sets["test"]
    else:
        raise ValueError(stage)

    return {
        "frame": split,
        "sets": disease_sets,
        "supervision": supervision,
        "evaluation": evaluation,
        "held_out": held_out,
    }


def scan_kg(kg_path: Path, split_info: dict, chunk_size: int = 400_000) -> dict:
    """First pass: inventory, indication labels, relation list, leakage-removal counts."""
    relations = set()
    drugs = set()
    nodes = set()
    indication_pairs: list[tuple[int, int]] = []  # (drug, disease)
    raw_rows = 0
    removed_therapeutic_rows = 0

    held = split_info["held_out"]

    for chunk in pd.read_csv(kg_path, usecols=REQUIRED_COLUMNS, chunksize=chunk_size):
        raw_rows += len(chunk)
        relations.update(chunk["relation"].astype(str).unique().tolist())
        nodes.update(chunk["x_index"].astype(int).tolist())
        nodes.update(chunk["y_index"].astype(int).tolist())
        drugs.update(chunk.loc[chunk["x_type"].eq("drug"), "x_index"].astype(int).tolist())
        drugs.update(chunk.loc[chunk["y_type"].eq("drug"), "y_index"].astype(int).tolist())

        ind = chunk[
            chunk["relation"].eq("indication")
            & chunk["x_type"].eq("drug")
            & chunk["y_type"].eq("disease")
        ][["x_index", "y_index"]].drop_duplicates()
        indication_pairs.extend(map(tuple, ind.astype(int).to_numpy()))

        therapeutic = chunk["relation"].isin(THERAPEUTIC_RELATIONS)
        incident = chunk["x_index"].astype(int).isin(held) | chunk["y_index"].astype(int).isin(held)
        removed_therapeutic_rows += int((therapeutic & incident).sum())

    indication = np.unique(np.asarray(indication_pairs, dtype=np.int64), axis=0)
    relation_names = sorted(relations)
    drug_indices = np.asarray(sorted(drugs), dtype=np.int64)

    all_split_diseases = set().union(*split_info["sets"].values())
    present_diseases = set(indication[:, 1].tolist())
    missing_split_diseases = all_split_diseases - present_diseases
    if missing_split_diseases:
        raise AssertionError(f"Split diseases missing indication labels in KG: {len(missing_split_diseases)}")

    supervision_mask = np.isin(indication[:, 1], list(split_info["supervision"]))
    evaluation_mask = np.isin(indication[:, 1], list(split_info["evaluation"]))
    held_mask = np.isin(indication[:, 1], list(split_info["held_out"]))

    return {
        "raw_rows": raw_rows,
        "node_count": len(nodes),
        "max_node_index": max(nodes),
        "relations": relation_names,
        "drug_indices": drug_indices,
        "indication": indication,
        "supervision_pairs": indication[supervision_mask],
        "evaluation_pairs": indication[evaluation_mask],
        "held_indication_pairs": indication[held_mask],
        "removed_therapeutic_rows": removed_therapeutic_rows,
    }


def build_graph(
    kg_path: Path,
    split_info: dict,
    relation_names: list[str],
    chunk_size: int = 400_000,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int], dict]:
    """Second pass: remove held-out therapeutic edges, then add typed inverse edges."""
    relation_to_id = {name: i for i, name in enumerate(relation_names)}
    held = split_info["held_out"]
    edges: list[np.ndarray] = []
    edge_types: list[np.ndarray] = []
    kept_rows = 0
    removed_rows = 0
    leakage = 0

    for chunk in pd.read_csv(kg_path, usecols=REQUIRED_COLUMNS, chunksize=chunk_size):
        therapeutic = chunk["relation"].isin(THERAPEUTIC_RELATIONS)
        incident = chunk["x_index"].astype(int).isin(held) | chunk["y_index"].astype(int).isin(held)
        remove = therapeutic & incident
        removed_rows += int(remove.sum())
        frame = chunk.loc[~remove]
        kept_rows += len(frame)

        # Defensive leakage check after filtering.
        t2 = frame["relation"].isin(THERAPEUTIC_RELATIONS)
        i2 = frame["x_index"].astype(int).isin(held) | frame["y_index"].astype(int).isin(held)
        leakage += int((t2 & i2).sum())

        edges.append(frame[["x_index", "y_index"]].to_numpy(dtype=np.int64, copy=True))
        edge_types.append(frame["relation"].map(relation_to_id).to_numpy(dtype=np.int64, copy=True))

    if leakage:
        raise AssertionError(f"Held-out therapeutic leakage detected: {leakage}")

    edge = np.concatenate(edges, axis=0)
    etype = np.concatenate(edge_types, axis=0)
    forward_count = len(edge)
    relation_count = len(relation_names)

    # R-GCN receives both directions, with inverse relations represented separately.
    inverse = edge[:, ::-1].copy()
    edge = np.concatenate([edge, inverse], axis=0)
    etype = np.concatenate([etype, etype + relation_count], axis=0)

    edge_index = torch.from_numpy(edge.T.copy()).long()
    edge_type = torch.from_numpy(etype).long()
    manifest = {
        "source_rows_kept": int(forward_count),
        "removed_held_out_therapeutic_rows": int(removed_rows),
        "held_out_therapeutic_leakage": int(leakage),
        "message_passing_edges_with_inverses": int(edge_index.shape[1]),
        "forward_relations": int(relation_count),
        "rgcn_relation_types_with_inverses": int(2 * relation_count),
    }
    return edge_index, edge_type, relation_to_id, manifest


class RGCNLinkPredictor(nn.Module):
    def __init__(self, node_count: int, relation_count: int, dimension: int, num_bases: int) -> None:
        super().__init__()
        from torch_geometric.nn import RGCNConv
        self.entity = nn.Embedding(node_count, dimension)
        self.conv1 = RGCNConv(dimension, dimension, 2 * relation_count, num_bases=num_bases)
        self.conv2 = RGCNConv(dimension, dimension, 2 * relation_count, num_bases=num_bases)
        self.decoder_relation = nn.Embedding(relation_count, dimension)
        nn.init.xavier_uniform_(self.entity.weight)
        nn.init.xavier_uniform_(self.decoder_relation.weight)

    def encode(self, edge_index: torch.Tensor, edge_type: torch.Tensor) -> torch.Tensor:
        z = self.conv1(self.entity.weight, edge_index, edge_type).relu()
        return self.conv2(z, edge_index, edge_type)

    def score_pairs(
        self,
        z: torch.Tensor,
        drugs: torch.Tensor,
        diseases: torch.Tensor,
        relation_id: int,
    ) -> torch.Tensor:
        r = self.decoder_relation.weight[relation_id]
        return (z[drugs] * r * z[diseases]).sum(dim=-1)

    def score_matrix(
        self,
        z: torch.Tensor,
        diseases: torch.Tensor,
        drugs: torch.Tensor,
        relation_id: int,
    ) -> torch.Tensor:
        r = self.decoder_relation.weight[relation_id]
        query = z[diseases] * r
        return query @ z[drugs].T


def sample_negative_drugs(
    positive_pairs: np.ndarray,
    drug_indices: np.ndarray,
    negative_ratio: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    known: dict[int, set[int]] = {}
    for drug, disease in positive_pairs:
        known.setdefault(int(disease), set()).add(int(drug))

    neg_drugs = np.empty(len(positive_pairs) * negative_ratio, dtype=np.int64)
    neg_diseases = np.repeat(positive_pairs[:, 1], negative_ratio).astype(np.int64)
    position = 0
    for _, disease in positive_pairs:
        blocked = known[int(disease)]
        for _ in range(negative_ratio):
            candidate = int(drug_indices[rng.integers(0, len(drug_indices))])
            while candidate in blocked:
                candidate = int(drug_indices[rng.integers(0, len(drug_indices))])
            neg_drugs[position] = candidate
            position += 1
    return neg_drugs, neg_diseases


def disease_metrics(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    from tie_aware_metrics import expected_metrics
    return expected_metrics(labels, scores)


def evaluate(
    model: RGCNLinkPredictor,
    z: torch.Tensor,
    evaluation_pairs: np.ndarray,
    drug_indices: np.ndarray,
    relation_id: int,
    device: torch.device,
) -> tuple[dict, pd.DataFrame]:
    diseases = np.asarray(sorted(np.unique(evaluation_pairs[:, 1])), dtype=np.int64)
    disease_tensor = torch.from_numpy(diseases).to(device)
    drug_tensor = torch.from_numpy(drug_indices).to(device)

    with torch.no_grad():
        scores = model.score_matrix(z, disease_tensor, drug_tensor, relation_id).detach().cpu().numpy()

    drug_to_col = {int(drug): i for i, drug in enumerate(drug_indices)}
    positives_by_disease: dict[int, set[int]] = {}
    for drug, disease in evaluation_pairs:
        positives_by_disease.setdefault(int(disease), set()).add(int(drug))

    rows = []
    label_matrix = np.zeros_like(scores, dtype=np.int8)
    for row, disease in enumerate(diseases):
        labels = np.zeros(len(drug_indices), dtype=np.int8)
        for drug in positives_by_disease[int(disease)]:
            labels[drug_to_col[drug]] = 1
        label_matrix[row] = labels
        met = disease_metrics(labels, scores[row])
        met["disease_index"] = int(disease)
        met["positive_count"] = int(labels.sum())
        rows.append(met)

    per_disease = pd.DataFrame(rows)
    aggregate = {key: float(per_disease[key].mean()) for key in ["mrr", "average_precision", "hits@10", "ndcg@10", "recall@10", "auroc"]}
    aggregate["evaluated_diseases"] = int(len(per_disease))
    aggregate["evaluation_indications"] = int(per_disease["positive_count"].sum())
    return aggregate, per_disease, dict(scores=scores, labels=label_matrix, disease_ids=diseases, drug_ids=drug_indices)


def audit_report(args, split_info: dict, scan: dict, graph_manifest: dict | None = None) -> dict:
    report = {
        "protocol": "treatment-profile-grouped disease-level therapeutic cold start",
        "stage": args.stage,
        "kg_path": str(Path(args.kg).resolve()),
        "kg_sha256": sha256_file(Path(args.kg)),
        "split_csv": str(Path(args.split_csv).resolve()),
        "split_counts": {k: len(v) for k, v in split_info["sets"].items()},
        "held_out_diseases": len(split_info["held_out"]),
        "supervision_diseases": len(split_info["supervision"]),
        "evaluation_diseases": len(split_info["evaluation"]),
        "raw_rows": scan["raw_rows"],
        "nodes": scan["node_count"],
        "max_node_index": scan["max_node_index"],
        "candidate_drugs": int(len(scan["drug_indices"])),
        "relations": int(len(scan["relations"])),
        "total_indications": int(len(scan["indication"])),
        "supervision_indications": int(len(scan["supervision_pairs"])),
        "evaluation_indications": int(len(scan["evaluation_pairs"])),
        "held_out_indications": int(len(scan["held_indication_pairs"])),
        "therapeutic_rows_to_remove": int(scan["removed_therapeutic_rows"]),
        "therapeutic_relations_removed": sorted(THERAPEUTIC_RELATIONS),
        "non_therapeutic_context_for_held_out_diseases": "retained",
        "external_labels_read": False,
    }
    if graph_manifest is not None:
        report.update(graph_manifest)
    return report


def main(args) -> None:
    from run_transfer import HASH
    assert sha256_file(Path(args.kg)) == HASH, "Unexpected KG hash"
    split_info = load_split(Path(args.split_csv), args.stage)
    frame = split_info["frame"]
    assert len(frame)==1363 and frame.disease_index.is_unique and frame.groupby("split_group")["split"].nunique().max()==1
    scan = scan_kg(Path(args.kg), split_info, args.chunk_size)

    assert len(scan["drug_indices"])==7957 and len(scan["indication"])==9388
    if args.audit_only:
        _, _, _, graph_manifest = build_graph(Path(args.kg), split_info, scan["relations"], args.chunk_size)
        report = audit_report(args, split_info, scan, graph_manifest)
        Path(args.output_manifest).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required. In Colab choose Runtime > Change runtime type > GPU.")

    seed_all(args.seed)
    device = torch.device("cuda")
    edge_index, edge_type, relation_to_id, graph_manifest = build_graph(
        Path(args.kg), split_info, scan["relations"], args.chunk_size
    )
    if "indication" not in relation_to_id:
        raise AssertionError("indication relation missing from graph")
    indication_id = relation_to_id["indication"]

    edge_index = edge_index.to(device)
    edge_type = edge_type.to(device)
    node_count = scan["max_node_index"] + 1
    model = RGCNLinkPredictor(
        node_count=node_count,
        relation_count=len(scan["relations"]),
        dimension=args.dimension,
        num_bases=args.num_bases,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    rng = np.random.default_rng(args.seed)

    positive_pairs = scan["supervision_pairs"]
    positive_drugs = torch.from_numpy(positive_pairs[:, 0]).long().to(device)
    positive_diseases = torch.from_numpy(positive_pairs[:, 1]).long().to(device)

    history = []
    best_ndcg = -np.inf
    best_key = (-np.inf, -np.inf, -np.inf)
    best_epoch = 0
    wait = 0
    run_epochs = args.epochs
    if args.stage == "final":
        if args.selected_epochs is None or args.selected_epochs < 1:
            raise ValueError("--selected-epochs is required for --stage final")
        run_epochs = args.selected_epochs

    for epoch in range(1, run_epochs + 1):
        started = time.time()
        model.train()
        z = model.encode(edge_index, edge_type)

        neg_drugs_np, neg_diseases_np = sample_negative_drugs(
            positive_pairs, scan["drug_indices"], args.negative_ratio, rng
        )
        neg_drugs = torch.from_numpy(neg_drugs_np).long().to(device)
        neg_diseases = torch.from_numpy(neg_diseases_np).long().to(device)

        pos_score = model.score_pairs(z, positive_drugs, positive_diseases, indication_id)
        neg_score = model.score_pairs(z, neg_drugs, neg_diseases, indication_id)
        loss = nn.functional.softplus(-pos_score).mean() + nn.functional.softplus(neg_score).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        record = {
            "epoch": epoch,
            "loss": float(loss.detach().cpu()),
            "seconds": float(time.time() - started),
        }

        if args.stage == "tuning":
            model.eval()
            with torch.no_grad():
                z_eval = model.encode(edge_index, edge_type)
            metrics, per_disease, predictions = evaluate(
                model,
                z_eval,
                scan["evaluation_pairs"],
                scan["drug_indices"],
                indication_id,
                device,
            )
            record.update(metrics)
            key = tuple(metrics[k] for k in ("ndcg@10", "average_precision", "mrr"))
            improved = key > best_key
            if improved:
                best_key = key
                best_ndcg = metrics["ndcg@10"]
                best_epoch = epoch
                wait = 0
                torch.save(
                    {
                        "epoch": epoch,
                        "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "best_ndcg@10": best_ndcg,
                        "config": vars(args),
                    },
                    args.checkpoint,
                )
                per_disease.to_csv(args.per_disease, index=False)
                np.savez_compressed(args.scores, **predictions)
            else:
                wait += 1

        history.append(record)
        print(json.dumps(record), flush=True)
        pd.DataFrame(history).to_csv(args.history, index=False)
        if args.stage == "tuning" and wait >= args.patience:
            break

    final_test_metrics = None
    if args.stage == "final":
        model.eval()
        with torch.no_grad():
            z_eval = model.encode(edge_index, edge_type)
        final_test_metrics, per_disease, predictions = evaluate(
            model,
            z_eval,
            scan["evaluation_pairs"],
            scan["drug_indices"],
            indication_id,
            device,
        )
        per_disease.to_csv(args.per_disease, index=False)
        np.savez_compressed(args.scores, **predictions)
        best_epoch = run_epochs
        torch.save(
            {
                "epoch": run_epochs,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "config": vars(args),
            },
            args.checkpoint,
        )
        print(json.dumps({"final_test": final_test_metrics}), flush=True)

    report = audit_report(args, split_info, scan, graph_manifest)
    report.update(
        {
            "status": "training_complete",
            "selection_metric": "macro validation NDCG@10" if args.stage == "tuning" else "fixed epoch count selected on validation stage",
            "best_epoch": int(best_epoch),
            "best_validation_ndcg@10": float(best_ndcg) if args.stage == "tuning" else None,
            "final_test_metrics": final_test_metrics,
            "negative_sampling": f"{args.negative_ratio} type-valid drug negatives per positive; known indications excluded",
            "candidate_ranking": "all drug nodes",
            "checkpoint": str(Path(args.checkpoint).resolve()),
            "history": str(Path(args.history).resolve()),
            "config": vars(args),
            "best_validation_key": list(best_key) if args.stage == "tuning" else None,
            "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda,
            "gpu_name": torch.cuda.get_device_name(0),
        }
    )
    Path(args.output_manifest).write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--kg", required=True)
    parser.add_argument("--split-csv", required=True)
    parser.add_argument("--stage", choices=["tuning", "final"], default="tuning")
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--scores", required=True)
    parser.add_argument("--checkpoint", default="rgcn_disease_best.pt")
    parser.add_argument("--history", default="rgcn_disease_history.csv")
    parser.add_argument("--per-disease", default="rgcn_disease_per_disease.csv")
    parser.add_argument("--output-manifest", default="rgcn_disease_manifest.json")
    parser.add_argument("--dimension", type=int, default=64)
    parser.add_argument("--num-bases", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--negative-ratio", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--selected-epochs", type=int)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--seed", type=int, default=20210801)
    parser.add_argument("--chunk-size", type=int, default=400_000)
    main(parser.parse_args())
