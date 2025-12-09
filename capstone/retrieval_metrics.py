#!/usr/bin/env python3
"""
retrieval_evaluate_ignore_none.py

Evaluates retrieval (top-K) on your memmap + paths + aligned metadata.
Ignores items with missing labels (None/NaN) for ground-truth,
optionally ignores retrieved items with missing labels as well.

Outputs:
 - mAP, MRR, Precision@K, Recall@K, Acc@1
 - per-class precision/recall/count
 - CSV of per-query results and example failures
"""

import argparse, sys, json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import precision_score, recall_score
from sklearn.metrics import average_precision_score
from sklearn.metrics.pairwise import cosine_similarity
from math import isfinite

def load_memmap(memmap_path, nrows, dim):
    return np.memmap(str(memmap_path), dtype='float32', mode='r', shape=(nrows, dim))

def topk_indices(sim, k):
    # returns indices sorted by decreasing similarity (excludes self if flagged outside)
    return np.argsort(sim)[::-1][:k]

def compute_metrics_for_queries(feats, paths, meta_df, eval_attr, K=8, require_same_cluster=False):
    n = feats.shape[0]
    sims_all = None
    results = []
    # iconvenient but simple: compute pairwise cosine similarity row by row (memory ok for your sizes)
    for q in range(n):
        qpath = paths[q]
        qmeta = meta_df.loc[q]
        qlabel = qmeta.get(eval_attr, None)
        if pd.isna(qlabel) or (qlabel is None):
            # skip queries without ground-truth
            results.append({"query_idx": q, "skipped": True})
            continue
        # similarity to all
        sim = cosine_similarity(feats[q:q+1], feats)[0]
        # zero out self (so self isn't counted as match)
        sim[q] = -1.0
        # optionally restrict to same cluster if available & required
        if require_same_cluster and 'cluster' in meta_df.columns:
            qcl = qmeta.get('cluster', None)
            mask = np.ones_like(sim, dtype=bool)
            # keep only same cluster and non-noise
            mask = (meta_df['cluster'].values == qcl)
            # but leave self excluded
            mask[q] = False
            # set sim to very low for masked-out items
            sim[~mask] = -2.0
        # rank top K
        ranks = topk_indices(sim, K)
        # gather retrieved labels, ignore those with missing labels
        retrieved = []
        relevant_mask = []
        for r in ranks:
            rval = meta_df.loc[r].get(eval_attr, None)
            retrieved.append((int(r), float(sim[r]), rval, paths[r]))
            relevant_mask.append(False if (pd.isna(rval) or (rval is None)) else (rval == qlabel))
        # compute metrics for this query:
        # Precision@K = (# retrieved with same label among labeled retrieved) / K  (we'll count only labeled retrieved as possible matches)
        num_labeled_retrieved = sum(0 if (pd.isna(x[2]) or x[2] is None) else 1 for x in retrieved)
        num_correct = sum(1 for v in relevant_mask if v)
        precision_at_k = num_correct / K
        # recall: from entire dataset (all items with label == qlabel)
        total_relevant_in_db = int((meta_df[eval_attr] == qlabel).sum())
        recall_at_k = (num_correct / total_relevant_in_db) if total_relevant_in_db>0 else 0.0
        # average precision for this query (binary relevance vector over the ranked list, excluding unlabeled retrieved)
        ap_num = 0.0
        hit = 0
        denom_counted = 0
        for idx_in_rank, r in enumerate(ranks, start=1):
            rval = meta_df.loc[r].get(eval_attr, None)
            if pd.isna(rval) or (rval is None):
                continue
            denom_counted += 1
            if rval == qlabel:
                hit += 1
                ap_num += hit / denom_counted
        ap = (ap_num / total_relevant_in_db) if total_relevant_in_db>0 else 0.0
        # MRR contribution: reciprocal rank of first correct (only labeled considered)
        rr = 0.0
        for pos, r in enumerate(ranks, start=1):
            rval = meta_df.loc[r].get(eval_attr, None)
            if pd.isna(rval) or (rval is None):
                continue
            if rval == qlabel:
                rr = 1.0 / pos
                break
        acc1 = 1 if (not (pd.isna(retrieved[0][2]) or (retrieved[0][2] is None))) and (retrieved[0][2] == qlabel) else 0

        results.append({
            "query_idx": q,
            "query_path": paths[q],
            "query_label": qlabel,
            "topk": retrieved,
            "num_correct_in_topk": int(num_correct),
            "precision_at_k": float(precision_at_k),
            "recall_at_k": float(recall_at_k),
            "ap": float(ap),
            "rr": float(rr),
            "acc1": int(acc1),
            "total_relevant_in_db": int(total_relevant_in_db),
        })
    return results

def summarize(results):
    # filter evaluated queries
    eval_rows = [r for r in results if not r.get('skipped', False)]
    if len(eval_rows)==0:
        print("No labeled queries to evaluate.")
        return
    mAP = np.mean([r['ap'] for r in eval_rows])
    MRR = np.mean([r['rr'] for r in eval_rows])
    Pk = np.mean([r['precision_at_k'] for r in eval_rows])
    Rk = np.mean([r['recall_at_k'] for r in eval_rows])
    Acc1 = np.mean([r['acc1'] for r in eval_rows])
    print("Evaluated queries:", len(eval_rows))
    print(f"mAP: {mAP:.4f}")
    print(f"MRR: {MRR:.4f}")
    print(f"Precision@K_mean: {Pk:.4f}")
    print(f"Recall@K_mean: {Rk:.4f}")
    print(f"Acc@1_mean: {Acc1:.4f}")
    return {"mAP":mAP,"MRR":MRR,"P@K":Pk,"R@K":Rk,"Acc1":Acc1}

def per_class_stats(results, meta_df, eval_attr):
    # compute per-class precision/recall (treat retrieval-top1 as prediction)
    eval_rows = [r for r in results if not r.get('skipped', False)]
    # top1 predicted label if labeled
    y_true = []
    y_pred = []
    for r in eval_rows:
        qlabel = r['query_label']
        top1_label = r['topk'][0][2] if len(r['topk'])>0 else None
        if pd.isna(top1_label) or (top1_label is None):
            # treat as unknown; we still include as prediction None
            y_true.append(qlabel)
            y_pred.append(None)
        else:
            y_true.append(qlabel)
            y_pred.append(top1_label)
    df = pd.DataFrame({"y_true": y_true, "y_pred": y_pred})
    classes = [c for c in sorted(df['y_true'].unique()) if pd.notna(c)]
    out = []
    for cls in classes:
        tp = ((df['y_true']==cls) & (df['y_pred']==cls)).sum()
        fp = ((df['y_true']!=cls) & (df['y_pred']==cls)).sum()
        fn = ((df['y_true']==cls) & (df['y_pred']!=cls)).sum()
        prec = tp / (tp+fp) if (tp+fp)>0 else 0.0
        rec  = tp / (tp+fn) if (tp+fn)>0 else 0.0
        out.append({"class":cls, "tp":int(tp), "fp":int(fp), "fn":int(fn), "precision":prec, "recall":rec})
    return pd.DataFrame(out)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--memmap', required=True)
    ap.add_argument('--paths', required=True)
    ap.add_argument('--meta', required=True)
    ap.add_argument('--k', type=int, default=8)
    ap.add_argument('--eval_attr', default='tumor_size_bin')
    ap.add_argument('--require_same_cluster', action='store_true')
    ap.add_argument('--outdir', default='retrieval_eval_out')
    args = ap.parse_args()

    MEM = Path(args.memmap)
    PATHS = Path(args.paths)
    META  = Path(args.meta)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # load paths
    paths = [l.strip() for l in PATHS.read_text(encoding='utf-8').splitlines() if l.strip()]
    # load metadata (aligned file expected)
    meta_df = pd.read_csv(META)
    # Ensure meta rows align with paths (must be same length)
    if len(meta_df) != len(paths):
        print("Warning: meta rows != paths length. Attempting to align by basename.")
        meta_df['fname'] = meta_df.apply(lambda r: Path(str(r.get('image_path', ''))).name if 'image_path' in meta_df.columns else Path(str(r.get('fname', ''))).name, axis=1)
        # build dict
        mapd = { Path(row['fname']).name: row for _, row in meta_df.iterrows() }
        aligned = []
        for p in paths:
            bn = Path(p).name
            if bn in mapd:
                aligned.append(mapd[bn])
            else:
                # placeholder row
                aligned.append({c: None for c in meta_df.columns})
                aligned[-1]['image_path'] = p
                aligned[-1]['fname'] = bn
        meta_df = pd.DataFrame(aligned).reset_index(drop=True)

    n = len(paths)
    # infer memmap rows and dim
    # assume dim 2048 as earlier used
    dim_guess = 2048
    mm = np.memmap(str(MEM), dtype='float32', mode='r')
    # try to reshape
    total = mm.size
    if total % dim_guess != 0:
        # infer dim by dividing rows from paths
        rows = len(paths)
        if total % rows == 0:
            dim = int(total // rows)
        else:
            dim = dim_guess
    else:
        dim = dim_guess
    rows = total // dim
    print("Loaded embeddings shape: (%d, %d)" % (rows, dim))
    feats = np.memmap(str(MEM), dtype='float32', mode='r', shape=(rows, dim))
    feats = np.asarray(feats)
    # if feats longer than paths, truncate
    if feats.shape[0] > len(paths):
        feats = feats[:len(paths)]
    # compute results
    results = compute_metrics_for_queries(feats, paths, meta_df, args.eval_attr, K=args.k, require_same_cluster=args.require_same_cluster)
    summary = summarize(results)
    percls = per_class_stats(results, meta_df, args.eval_attr)
    percls.to_csv(outdir / "per_class_precision_recall.csv", index=False)
    pd.DataFrame(results).to_json(outdir / "per_query_results.jsonl", orient='records', lines=True)
    print("\nPer-class stats saved to:", outdir / "per_class_precision_recall.csv")
    print("Per-query JSONL saved to:", outdir / "per_query_results.jsonl")
    # show a few failing queries with top-k
    fails = [r for r in results if (not r.get('skipped',False)) and r['acc1']==0]
    print("\nExample failing queries (first 10):")
    for r in fails[:10]:
        print("Q idx", r['query_idx'], "label", r['query_label'], "top1:", r['topk'][0][2], "path:", r['query_path'])
        for i,t in enumerate(r['topk'], start=1):
            print(f"  {i}: idx={t[0]} sim={t[1]:.4f} label={t[2]} path={t[3]}")
    print("\nDone.")

if __name__ == "__main__":
    main()
