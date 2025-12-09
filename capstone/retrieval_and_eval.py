#!/usr/bin/env python3
"""
retrieval_and_eval.py

Usage examples:
  # single query by index
  python retrieval_and_eval.py \
    --memmap "/Users/sowmyaalamuri/Desktop/Capstoneproject/brats_slices_224/pipeline_output_fast/feats_resnet50_subset_fixed.memmap" \
    --paths  "/Users/sowmyaalamuri/Desktop/Capstoneproject/brats_slices_224/pipeline_output_fast/paths_subset.txt" \
    --meta   "/Users/sowmyaalamuri/Desktop/Capstoneproject/brats_slices_224/pipeline_output_fast/clustering_outputs_improved/clustered_metadata_improved.csv" \
    --query_idx 0 --k 8 --outdir "./retrieval_out"

  # evaluate on first 200 queries
  python retrieval_and_eval.py --memmap ... --paths ... --meta ... --eval_first_n 200 --k 10 --outdir ./retrieval_eval

Notes:
 - metric computations use the metadata attribute you pass to --eval_attr (e.g. "tumor_size_bin").
 - cluster-aware retrieval: --require_same_cluster will only retrieve items in the same 'cluster' as the query (if cluster exists in meta).
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import math, json, sys
import os

# -------- helpers --------
def infer_memmap_shape(path, feat_dim_guess=2048):
    b = Path(path).stat().st_size
    for d in (feat_dim_guess, 2048, 1024, 512, 256, 128):
        if b % (4*d) == 0:
            rows = b // (4*d)
            return int(rows), int(d)
    raise RuntimeError("cannot infer memmap shape")

def load_embeddings(memmap_path, expected_rows=None, feat_dim_guess=2048):
    rows, dim = infer_memmap_shape(memmap_path, feat_dim_guess)
    if expected_rows is not None:
        rows = min(rows, expected_rows)
    mm = np.memmap(str(memmap_path), dtype='float32', mode='r', shape=(rows, dim))
    arr = np.asarray(mm[:rows])
    return arr

def read_paths(paths_txt):
    with open(paths_txt, 'r', encoding='utf-8') as fh:
        p = [line.strip() for line in fh.readlines() if line.strip()]
    return p

def align_metadata(meta_csv, paths):
    df_meta = pd.read_csv(meta_csv)
    # try to create 'fname' and map
    def get_fname(x):
        try:
            return Path(str(x)).name
        except:
            return str(x)
    # columns may vary; try common column names
    for col in ['image_path', 'filename', 'file', 'path']:
        if col in df_meta.columns:
            df_meta['fname'] = df_meta[col].apply(get_fname)
            break
    if 'fname' not in df_meta.columns:
        # try to infer some possible column
        df_meta['fname'] = df_meta.apply(lambda r: Path(str(r.iloc[0])).name if len(r)>0 else '', axis=1)
    meta_map = {row['fname']: row.to_dict() for _, row in df_meta.iterrows()}
    aligned = []
    for p in paths:
        fn = Path(p).name
        if fn in meta_map:
            aligned.append(meta_map[fn])
        else:
            # minimal fallback
            aligned.append({'image_path': p, 'fname': fn})
    df_aligned = pd.DataFrame(aligned)
    return df_aligned

def normalize_rows(x):
    # returns L2-normalized rows
    n = np.linalg.norm(x, axis=1, keepdims=True)
    n[n==0] = 1.0
    return x / n

def compute_cosine_similarity(query_vec, gallery):
    # query_vec should be normalized (1,D) and gallery normalized (N,D)
    return (gallery @ query_vec.ravel()).astype(float)

def make_result_grid(image_paths, out_path, thumbs=(128,128), cols=4, pad=4, bg=(255,255,255)):
    rows = math.ceil(len(image_paths)/cols)
    w, h = thumbs
    W = cols*w + (cols+1)*pad
    H = rows*h + (rows+1)*pad
    out = Image.new('RGB', (W,H), color=bg)
    i = 0
    for r in range(rows):
        for c in range(cols):
            if i >= len(image_paths):
                break
            p = image_paths[i]
            try:
                im = Image.open(p).convert('RGB').resize((w,h))
            except Exception:
                im = Image.new('RGB', (w,h), color=(200,200,200))
            x = c*w + (c+1)*pad
            y = r*h + (r+1)*pad
            out.paste(im, (x,y))
            i += 1
    out.save(out_path)

def average_precision_at_k(relevances):
    # relevances: binary list (1 if relevant) in ranking order
    # compute AP (not truncated) using definition: sum(precision@i * rel_i)/#relevant
    relevances = np.asarray(relevances, dtype=float)
    if relevances.sum() == 0:
        return 0.0
    cumsum = np.cumsum(relevances)
    precisions = cumsum / (np.arange(len(relevances)) + 1)
    ap = (precisions * relevances).sum() / relevances.sum()
    return float(ap)

# -------- main --------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--memmap", required=True)
    p.add_argument("--paths", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--outdir", required=True)
    p.add_argument("--k", type=int, default=8)
    qgroup = p.add_mutually_exclusive_group(required=False)
    qgroup.add_argument("--query_idx", type=int, help="index into paths/memmap to use as query (0-based)")
    qgroup.add_argument("--query_image", type=str, help="path to an image file to use as query (will be embedded by fallback)")
    p.add_argument("--require_same_cluster", action="store_true", help="restrict retrieval candidates to same 'cluster' value (if 'cluster' present in meta)")
    p.add_argument("--eval_first_n", type=int, default=0, help="evaluate metrics over first N queries (if >0)")
    p.add_argument("--eval_attr", type=str, default=None, help="metadata attribute for relevance (e.g. tumor_size_bin)")
    p.add_argument("--thumb_size", type=int, default=128)
    p.add_argument("--cols", type=int, default=4)
    args = p.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # load paths & embeddings
    paths = read_paths(args.paths)
    embeddings = load_embeddings(args.memmap, expected_rows=len(paths))
    if embeddings.shape[0] != len(paths):
        print(f"Warning: embeddings rows {embeddings.shape[0]} != paths {len(paths)}. Truncating paths.")
        paths = paths[:embeddings.shape[0]]
    print("Loaded embeddings:", embeddings.shape)

    # align metadata
    meta = align_metadata(args.meta, paths)
    print("Aligned metadata rows:", len(meta.columns), "columns; entries:", len(meta))

    # normalize embeddings for cosine similarity
    emb_norm = normalize_rows(embeddings)

    # create helper to retrieve for a single query index
    def retrieve_for_index(qidx, topk=args.k, require_same_cluster=False):
        qvec = emb_norm[qidx:qidx+1]  # (1,D)
        gallery_idx = np.arange(emb_norm.shape[0])
        # optionally restrict gallery
        if require_same_cluster and 'cluster' in meta.columns:
            qcluster = meta.loc[qidx,'cluster']
            mask = (meta['cluster'] == qcluster).values
            # always allow the query itself
            mask[qidx] = True
            candidate_idx = np.where(mask)[0]
        else:
            candidate_idx = gallery_idx
        # compute cosine sim
        sims = compute_cosine_similarity(qvec, emb_norm[candidate_idx])
        # map back to global indices
        order = np.argsort(-sims)  # descending
        sorted_idx = candidate_idx[order]
        sorted_sims = sims[order]
        # exclude query itself at top (if present)
        filtered_pairs = [(int(i), float(s)) for i,s in zip(sorted_idx, sorted_sims) if int(i) != int(qidx)]
        top_pairs = filtered_pairs[:topk]
        return top_pairs, filtered_pairs  # top_k, full ranking

    # evaluation helpers
    def relevance_vector_for_attribute(qidx, ranking_indices, attr):
        # attribute-based relevance: relevant if attr value equals query's attr value (nan!=nan)
        if attr not in meta.columns:
            return np.zeros(len(ranking_indices), dtype=int)
        qval = meta.loc[qidx, attr]
        # treat NaN specially
        if pd.isna(qval):
            return np.zeros(len(ranking_indices), dtype=int)
        rels = []
        for idx in ranking_indices:
            val = meta.loc[idx, attr] if idx < len(meta) else None
            rels.append(1 if (not pd.isna(val) and str(val) == str(qval)) else 0)
        return np.array(rels, dtype=int)

    # run either single query or evaluation batch
    if args.eval_first_n and args.eval_first_n > 0:
        Nq = min(args.eval_first_n, embeddings.shape[0])
        aps = []
        precs = []
        recs = []
        print(f"Evaluating first {Nq} queries (attr={args.eval_attr}) ...")
        for qi in range(Nq):
            topk_pairs, full_rank = retrieve_for_index(qi, topk=args.k, require_same_cluster=args.require_same_cluster)
            ranking_indices = [i for i,_ in full_rank]  # ordered
            rels = relevance_vector_for_attribute(qi, ranking_indices, args.eval_attr) if args.eval_attr else None
            if rels is not None:
                ap = average_precision_at_k(rels)
                # compute precision@k and recall@k using topk
                topk_inds = ranking_indices[:args.k]
                rels_topk = relevance_vector_for_attribute(qi, topk_inds, args.eval_attr)
                precision_k = rels_topk.sum() / max(1, len(rels_topk))
                # recall = retrieved relevant / total relevant in gallery (exclude query)
                total_relevant = ((meta[args.eval_attr].astype(str) == str(meta.loc[qi,args.eval_attr])).sum() - 1)
                recall_k = rels_topk.sum() / max(1, total_relevant) if total_relevant>0 else 0.0
            else:
                ap = 0.0; precision_k = 0.0; recall_k = 0.0
            aps.append(ap); precs.append(precision_k); recs.append(recall_k)
        mean_ap = float(np.mean(aps))
        mean_prec = float(np.mean(precs))
        mean_rec = float(np.mean(recs))
        print(f"Results over {Nq} queries -> mAP: {mean_ap:.4f}   mean P@{args.k}: {mean_prec:.4f}   mean R@{args.k}: {mean_rec:.4f}")
        # save summary
        summary = {"mAP": mean_ap, f"mean_P@{args.k}": mean_prec, f"mean_R@{args.k}": mean_rec, "n_queries": Nq}
        json.dump(summary, open(Path(args.outdir)/"retrieval_eval_summary.json","w"), indent=2)
        print("Saved eval summary to:", Path(args.outdir)/"retrieval_eval_summary.json")
        return

    # single-query flow
    if args.query_idx is None and args.query_image is None:
        print("No query specified: using query_idx=0")
        args.query_idx = 0

    if args.query_image:
        # fallback: find the path among gallery if present; else can't embed new image here (we don't include embed code)
        qpath = Path(args.query_image)
        if qpath.exists():
            # if the image exists in gallery, use its index; else error (embedding external image not implemented)
            qname = qpath.name
            found = None
            for i,pth in enumerate(paths):
                if Path(pth).name == qname:
                    found = i; break
            if found is None:
                print("Query image not found in gallery paths. This script does not embed external images. Add image to gallery or implement embed step.")
                sys.exit(1)
            qidx = found
        else:
            print("Query image path doesn't exist:", args.query_image); sys.exit(1)
    else:
        qidx = int(args.query_idx)

    topk, full_rank = retrieve_for_index(qidx, topk=args.k, require_same_cluster=args.require_same_cluster)
    print("Query idx:", qidx, "path:", paths[qidx])
    print("Top-K results:")
    for rank, (idx, sim) in enumerate(topk, start=1):
        cl = meta['cluster'].iloc[idx] if 'cluster' in meta.columns else "NA"
        print(f"  {rank:2d}: idx={idx:5d} sim={sim:.4f} cluster={cl} path={paths[idx]}")

    # save ranked CSV
    ranked = []
    for pos, (idx, sim) in enumerate(full_rank, start=1):
        rec = {
            'rank': pos, 'index': int(idx), 'sim': float(sim), 'path': paths[idx]
        }
        # attach metadata fields if available
        if idx < len(meta):
            for c in meta.columns:
                rec[c] = meta.iloc[idx].get(c, None)
        ranked.append(rec)
    df_rank = pd.DataFrame(ranked)
    csv_out = Path(args.outdir)/f"retrieval_q{qidx}_ranked.csv"
    df_rank.to_csv(csv_out, index=False)
    print("Saved ranked CSV:", csv_out)

    # compute metrics for this query if eval_attr provided
    if args.eval_attr:
        ranking_indices = [i for i,_ in full_rank]
        rels = relevance_vector_for_attribute(qidx, ranking_indices, args.eval_attr)
        ap = average_precision_at_k(rels)
        topk_inds = ranking_indices[:args.k]
        rels_topk = relevance_vector_for_attribute(qidx, topk_inds, args.eval_attr)
        precision_k = rels_topk.sum() / max(1, len(rels_topk))
        total_relevant = ((meta[args.eval_attr].astype(str) == str(meta.loc[qidx,args.eval_attr])).sum() - 1)
        recall_k = rels_topk.sum() / max(1, total_relevant) if total_relevant>0 else 0.0
        print(f"Query metrics for attr '{args.eval_attr}': AP={ap:.4f}  P@{args.k}={precision_k:.4f}  R@{args.k}={recall_k:.4f}")

    # build and save result grid image (top-k thumbnails)
    topk_paths = [paths[idx] for idx,_ in topk]
    grid_out = Path(args.outdir)/f"retrieval_q{qidx}_top{args.k}.png"
    make_result_grid(topk_paths, grid_out, thumbs=(args.thumb_size, args.thumb_size), cols=args.cols, pad=4, bg=(255,255,255))
    print("Saved result grid:", grid_out)

    print("Done.")

if __name__ == "__main__":
    main()
