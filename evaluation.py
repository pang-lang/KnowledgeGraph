"""
Evaluation utilities for Knowledge Graph Extraction

Metrics covered:
- Entity extraction: precision, recall, F1 (exact match and relaxed match)
- Relation extraction: precision, recall, F1 (triple-level; relaxed head/tail match)
- Personality traits: MAE, RMSE, Pearson r (when gold scores available);
  categorical bucket accuracy (high/med/low) otherwise

Gold and prediction formats
---------------------------
Use the JSON exported by KnowledgeGraphExtractor.export_to_json as prediction format.
Gold format should mirror that structure with nodes (id, type, personality_traits) and
edges (source, target, predicate). Personality traits in gold can be numeric 0-1.
"""

from typing import Dict, List, Tuple, Any, Callable
from dataclasses import dataclass
import json
import math


@dataclass
class PRF:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int

    @staticmethod
    def from_counts(tp: int, fp: int, fn: int) -> "PRF":
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        return PRF(precision, recall, f1, tp, fp, fn)


def _normalize_text_lenient(s: str) -> str:
    return " ".join(s.strip().lower().split())

def _normalize_text_strict(s: str) -> str:
    # Only trim spaces; keep case and inner spacing
    return s.strip()


def load_graph_json(path: str) -> Dict[str, Any]:
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def _node_key_exact(node: Dict[str, Any], norm: Callable[[str], str]) -> Tuple[str, str]:
    return (norm(node.get('id', '')), node.get('type', ''))


def _node_key_relaxed(node: Dict[str, Any], norm: Callable[[str], str]) -> str:
    return norm(node.get('id', ''))


def evaluate_entities(gold: Dict[str, Any], pred: Dict[str, Any], *, strict: bool = False, include_relaxed: bool = True) -> Dict[str, PRF]:
    gold_nodes = gold.get('nodes', [])
    pred_nodes = pred.get('nodes', [])
    norm = _normalize_text_strict if strict else _normalize_text_lenient

    # Exact match: id + type
    gold_exact = {_node_key_exact(n, norm) for n in gold_nodes}
    pred_exact = {_node_key_exact(n, norm) for n in pred_nodes}

    tp_exact = len(gold_exact & pred_exact)
    fp_exact = len(pred_exact - gold_exact)
    fn_exact = len(gold_exact - pred_exact)

    exact = PRF.from_counts(tp_exact, fp_exact, fn_exact)

    # Relaxed match: id only
    if include_relaxed:
        gold_relaxed = {_node_key_relaxed(n, norm) for n in gold_nodes}
        pred_relaxed = {_node_key_relaxed(n, norm) for n in pred_nodes}

        tp_relaxed = len(gold_relaxed & pred_relaxed)
        fp_relaxed = len(pred_relaxed - gold_relaxed)
        fn_relaxed = len(gold_relaxed - pred_relaxed)

        relaxed = PRF.from_counts(tp_relaxed, fp_relaxed, fn_relaxed)

    # Per-type PRF (exact)
    types = set([n.get('type', '') for n in gold_nodes] + [n.get('type', '') for n in pred_nodes])
    per_type: Dict[str, PRF] = {}
    for t in types:
        gold_t = {(norm(n.get('id', '')), n.get('type', '')) for n in gold_nodes if n.get('type', '') == t}
        pred_t = {(norm(n.get('id', '')), n.get('type', '')) for n in pred_nodes if n.get('type', '') == t}
        tp = len(gold_t & pred_t)
        fp = len(pred_t - gold_t)
        fn = len(gold_t - pred_t)
        per_type[t] = PRF.from_counts(tp, fp, fn)

    out = {'exact': exact, **{f'type::{k}': v for k, v in per_type.items()}}
    if include_relaxed:
        out['relaxed'] = relaxed
    return out


def _edge_key_exact(e: Dict[str, Any], norm: Callable[[str], str]) -> Tuple[str, str, str]:
    return (norm(e.get('source', '')), e.get('predicate', ''), norm(e.get('target', '')))


def _edge_key_relaxed(e: Dict[str, Any], norm: Callable[[str], str]) -> Tuple[str, str]:
    # Relaxed: ignore predicate, only head-tail
    return (norm(e.get('source', '')), norm(e.get('target', '')))


def evaluate_relations(gold: Dict[str, Any], pred: Dict[str, Any], *, strict: bool = False, include_relaxed: bool = True) -> Dict[str, PRF]:
    gold_edges = gold.get('edges', [])
    pred_edges = pred.get('edges', [])
    norm = _normalize_text_strict if strict else _normalize_text_lenient

    gold_exact = {_edge_key_exact(e, norm) for e in gold_edges}
    pred_exact = {_edge_key_exact(e, norm) for e in pred_edges}

    tp_exact = len(gold_exact & pred_exact)
    fp_exact = len(pred_exact - gold_exact)
    fn_exact = len(gold_exact - pred_exact)
    exact = PRF.from_counts(tp_exact, fp_exact, fn_exact)

    if include_relaxed:
        gold_relaxed = {_edge_key_relaxed(e, norm) for e in gold_edges}
        pred_relaxed = {_edge_key_relaxed(e, norm) for e in pred_edges}

        tp_relaxed = len(gold_relaxed & pred_relaxed)
        fp_relaxed = len(pred_relaxed - gold_relaxed)
        fn_relaxed = len(gold_relaxed - pred_relaxed)
        relaxed = PRF.from_counts(tp_relaxed, fp_relaxed, fn_relaxed)

    # Per-predicate PRF (exact)
    predicates = set([e.get('predicate', '') for e in gold_edges] + [e.get('predicate', '') for e in pred_edges])
    per_pred: Dict[str, PRF] = {}
    for p in predicates:
        gold_p = {(norm(e.get('source', '')), p, norm(e.get('target', ''))) for e in gold_edges if e.get('predicate', '') == p}
        pred_p = {(norm(e.get('source', '')), p, norm(e.get('target', ''))) for e in pred_edges if e.get('predicate', '') == p}
        tp = len(gold_p & pred_p)
        fp = len(pred_p - gold_p)
        fn = len(gold_p - pred_p)
        per_pred[p] = PRF.from_counts(tp, fp, fn)

    out = {'exact': exact, **{f'predicate::{k}': v for k, v in per_pred.items()}}
    if include_relaxed:
        out['relaxed'] = relaxed
    return out


def bucket_trait(value: float) -> str:
    if value is None:
        return 'unknown'
    if value >= 0.66:
        return 'high'
    if value >= 0.33:
        return 'medium'
    return 'low'


def evaluate_personality(gold: Dict[str, Any], pred: Dict[str, Any], *, strict: bool = False) -> Dict[str, Any]:
    # Map node id -> traits
    norm = _normalize_text_strict if strict else _normalize_text_lenient
    gold_traits = {norm(n.get('id', '')): n.get('personality_traits', {}) for n in gold.get('nodes', [])}
    pred_traits = {norm(n.get('id', '')): n.get('personality_traits', {}) for n in pred.get('nodes', [])}

    traits = set()
    for d in list(gold_traits.values()) + list(pred_traits.values()):
        traits.update(d.keys())

    results = {}
    for t in sorted(traits):
        g_vals = []
        p_vals = []
        for node_id, g in gold_traits.items():
            if t in g and node_id in pred_traits and t in pred_traits[node_id]:
                g_vals.append(float(g[t]))
                p_vals.append(float(pred_traits[node_id][t]))
        if not g_vals:
            results[t] = {
                'paired': 0,
                'mae': None,
                'rmse': None,
                'pearson_r': None,
                'bucket_accuracy': None
            }
            continue

        # Numeric metrics
        diffs = [abs(a - b) for a, b in zip(g_vals, p_vals)]
        mae = sum(diffs) / len(diffs)
        rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(g_vals, p_vals)) / len(g_vals))

        # Pearson correlation
        def pearson(a, b):
            n = len(a)
            mean_a = sum(a) / n
            mean_b = sum(b) / n
            num = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b))
            den_a = math.sqrt(sum((x - mean_a) ** 2 for x in a))
            den_b = math.sqrt(sum((y - mean_b) ** 2 for y in b))
            den = den_a * den_b
            return (num / den) if den != 0 else 0.0

        r = pearson(g_vals, p_vals)

        # Bucket accuracy
        g_b = [bucket_trait(x) for x in g_vals]
        p_b = [bucket_trait(x) for x in p_vals]
        acc = sum(1 for x, y in zip(g_b, p_b) if x == y) / len(g_b)

        results[t] = {
            'paired': len(g_vals),
            'mae': mae,
            'rmse': rmse,
            'pearson_r': r,
            'bucket_accuracy': acc
        }

    return results


def evaluate_all(gold_path: str, pred_path: str, *, strict: bool = False, include_relaxed: bool = True) -> Dict[str, Any]:
    gold = load_graph_json(gold_path)
    pred = load_graph_json(pred_path)

    ent = evaluate_entities(gold, pred, strict=strict, include_relaxed=include_relaxed)
    rel = evaluate_relations(gold, pred, strict=strict, include_relaxed=include_relaxed)
    per = evaluate_personality(gold, pred, strict=strict)

    def prf_to_dict(d: Dict[str, PRF]):
        out = {}
        for k, v in d.items():
            out[k] = {
                'precision': v.precision,
                'recall': v.recall,
                'f1': v.f1,
                'tp': v.tp,
                'fp': v.fp,
                'fn': v.fn
            }
        return out

    return {
        'entities': prf_to_dict(ent),
        'relations': prf_to_dict(rel),
        'personality': per
    }


if __name__ == "__main__":
    import argparse
    import os
    import hashlib
    parser = argparse.ArgumentParser(description='Evaluate knowledge graph predictions against gold.')
    parser.add_argument('--gold', required=True, help='Path to gold JSON')
    parser.add_argument('--pred', required=True, help='Path to prediction JSON (exported)')
    parser.add_argument('--out', default=None, help='Output JSON file (defaults next to pred)')
    parser.add_argument('--strict', action='store_true', help='Strict matching (case/space sensitive)')
    parser.add_argument('--no_relaxed', action='store_true', help='Disable relaxed metrics')
    args = parser.parse_args()

    results = evaluate_all(args.gold, args.pred, strict=args.strict, include_relaxed=(not args.no_relaxed))

    # Self-evaluation warning
    try:
        def file_hash(p):
            h = hashlib.sha256()
            with open(p, 'rb') as f:
                for chunk in iter(lambda: f.read(8192), b''):
                    h.update(chunk)
            return h.hexdigest()
        if file_hash(args.gold) == file_hash(args.pred):
            results['warning'] = 'gold_and_pred_identical_files_detected (self_evaluation)'
    except Exception:
        pass

    out_path = args.out
    if out_path is None:
        pred_dir = os.path.dirname(os.path.abspath(args.pred)) or '.'
        pred_base = os.path.splitext(os.path.basename(args.pred))[0]
        out_path = os.path.join(pred_dir, f"{pred_base}_evaluation.json")
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    print(f"Saved: {out_path}")


