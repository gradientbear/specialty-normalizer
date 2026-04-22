#!/usr/bin/env python3
"""
specialty_normalizer.py
────────────────────────────────────────────────────────────────────────────────
Production-quality specialty normalization pipeline.
Maps messy hospital specialty text (Column D) to canonical names (Column C)
using sentence embeddings and cosine similarity.

Supports two embedding backends:
  • sentence_transformers  (default, no cloud credentials needed)
  • vertex_ai              (higher quality, requires GCP project)

Usage
─────
    python specialty_normalizer.py --excel your_file.xlsx

    # Switch to Vertex AI
    python specialty_normalizer.py --excel your_file.xlsx \\
        --backend vertex_ai --vertex_project my-gcp-project

    # Adjust threshold
    python specialty_normalizer.py --excel your_file.xlsx --threshold 0.80
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import os
import pickle
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from tqdm import tqdm

# ── Logging ───────────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Config:
    excel_path: str

    # Matching
    similarity_threshold: float = 0.75

    # Embedding
    backend: str = "vertex_ai"   # "sentence_transformers" | "vertex_ai"
    st_model: str = "text-embedding-004"       # 384-d, fast, good on short text
    batch_size: int = 256

    # Vertex AI (only used when backend == "vertex_ai")
    vertex_project: Optional[str] = None
    vertex_location: str = "us-central1"
    vertex_model: str = "text-embedding-004"  # 768-d
    # Use SEMANTIC_SIMILARITY because both sides are the same text type
    vertex_task_type: str = "SEMANTIC_SIMILARITY"
    # Reduce to 256 for short text to halve similarity compute; None = full dim
    vertex_output_dimensionality: Optional[int] = None

    # I/O
    cache_dir: str = ".embed_cache"
    output_path: str = "specialty_mapping_results.xlsx"


# ══════════════════════════════════════════════════════════════════════════════
# 1. data_loader
# ══════════════════════════════════════════════════════════════════════════════

def data_loader(config: Config) -> pd.DataFrame:
    """
    Parse the Crosswalk sheet from the Excel file.

    Column positions (A–D):
        A → taxonomy_code      (optional)
        B → specialty_code     (unique ID)
        C → canonical          (ground-truth canonical name)
        D → variation          (messy source text)

    Returns a clean DataFrame with those four columns.
    Drops rows where canonical or variation is null / blank.
    """
    log.info(f"Reading workbook: {config.excel_path}")
    raw = pd.read_excel(
        config.excel_path,
        sheet_name="Crosswalk",
        header=0,
        engine="openpyxl",
        dtype=str,           # read everything as string to avoid silent type coercion
    )

    if raw.shape[1] < 4:
        raise ValueError(
            f"Crosswalk sheet has only {raw.shape[1]} columns; expected at least 4 (A–D)."
        )

    # Rename by position so header-row content doesn't matter
    raw.columns = (
        ["taxonomy_code", "specialty_code", "canonical", "variation"]
        + [f"_extra_{i}" for i in range(raw.shape[1] - 4)]
    )
    df = raw[["taxonomy_code", "specialty_code", "canonical", "variation"]].copy()

    before = len(df)
    df.replace(r"^\s*$", pd.NA, regex=True, inplace=True)   # blank strings → NA
    df.dropna(subset=["specialty_code", "canonical", "variation"], inplace=True)
    df = df.reset_index(drop=True)

    log.info(f"Crosswalk rows: {before:,} → {len(df):,} after dropping nulls/blanks")

    # Warn when the same canonical name maps to multiple specialty codes
    dup_check = df.groupby("canonical")["specialty_code"].nunique()
    ambiguous = dup_check[dup_check > 1]
    if not ambiguous.empty:
        log.warning(
            f"{len(ambiguous)} canonical names map to >1 specialty_code. "
            "First occurrence will be used for prediction. "
            f"Examples: {ambiguous.head(3).to_dict()}"
        )

    return df


# ══════════════════════════════════════════════════════════════════════════════
# 2. text_cleaner
# ══════════════════════════════════════════════════════════════════════════════

# Keep hyphens — they carry meaning in medical text (e.g. "inpatient-outpatient")
_PUNCT = re.compile(r"[^\w\s\-]")
_SPACE = re.compile(r"\s+")


def text_cleaner(text: str) -> str:
    """Lowercase → strip punctuation (keep hyphens) → collapse whitespace."""
    text = str(text).lower().strip()
    text = _PUNCT.sub(" ", text)
    text = _SPACE.sub(" ", text).strip()
    return text


def clean_series(s: pd.Series) -> pd.Series:
    return s.map(text_cleaner)


# ══════════════════════════════════════════════════════════════════════════════
# 3. embedding_generator  (class)
# ══════════════════════════════════════════════════════════════════════════════

class EmbeddingGenerator:
    """
    Thin wrapper around SentenceTransformers or Vertex AI.

    Key design points
    ─────────────────
    • encode() always returns L2-normalised float32 (N, D) arrays.
      That means dot(A, B.T) == cosine_similarity(A, B) everywhere.
    • Uses per-text incremental cache: only new/unseen texts are encoded.
      Adding 10 rows to a 13 k dataset encodes only 10 texts, not 13 010.
      Cache is stored as one pickle per model: {text → embedding_vector}.
    • Cache writes are atomic (write to temp file, then rename) to survive
      process crashes mid-write.
    """

    def __init__(self, config: Config):
        self.config = config
        self._cache_dir = Path(config.cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._st_model = None
        self._vx_model = None
        self._vx_input_cls = None
        self._cache: Dict[str, np.ndarray] = {}
        self._load_cache()
        self._init_backend()

    # ── Backend initialisation ────────────────────────────────────────────────

    def _init_backend(self) -> None:
        if self.config.backend == "sentence_transformers":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError:
                raise ImportError(
                    "sentence-transformers not installed. "
                    "Run: pip install sentence-transformers"
                )
            log.info(f"Loading SentenceTransformer model: {self.config.st_model}")
            self._st_model = SentenceTransformer(self.config.st_model)

        elif self.config.backend == "vertex_ai":
            try:
                import vertexai
                from vertexai.language_models import TextEmbeddingInput, TextEmbeddingModel
            except ImportError:
                raise ImportError(
                    "google-cloud-aiplatform not installed. "
                    "Run: pip install google-cloud-aiplatform"
                )
            if not self.config.vertex_project:
                raise ValueError(
                    "vertex_project must be set when using the vertex_ai backend."
                )
            vertexai.init(
                project=self.config.vertex_project,
                location=self.config.vertex_location,
            )
            log.info(f"Loading Vertex AI model: {self.config.vertex_model}")
            self._vx_model = TextEmbeddingModel.from_pretrained(self.config.vertex_model)
            self._vx_input_cls = TextEmbeddingInput

        else:
            raise ValueError(
                f"Unknown backend '{self.config.backend}'. "
                "Choose 'sentence_transformers' or 'vertex_ai'."
            )

    # ── Per-text incremental cache ────────────────────────────────────────────

    def _cache_file(self) -> Path:
        """One cache file per model, keyed by model identifier."""
        model_id = (
            self.config.st_model
            if self.config.backend == "sentence_transformers"
            else self.config.vertex_model
        )
        safe_name = re.sub(r"[^\w\-.]", "_", model_id)
        return self._cache_dir / f"embeddings_{safe_name}.pkl"

    def _load_cache(self) -> None:
        path = self._cache_file()
        if path.exists():
            try:
                with open(path, "rb") as fh:
                    self._cache = pickle.load(fh)
                log.info(f"Cache loaded: {len(self._cache):,} texts from {path.name}")
            except (pickle.UnpicklingError, EOFError, Exception) as exc:
                log.warning(f"Cache file corrupt ({exc}), starting fresh.")
                self._cache = {}
        else:
            self._cache = {}

    def _save_cache(self) -> None:
        """Atomic write: temp file → rename. Survives crashes mid-write."""
        path = self._cache_file()
        fd, tmp_path = tempfile.mkstemp(
            dir=str(self._cache_dir), suffix=".pkl.tmp"
        )
        try:
            with os.fdopen(fd, "wb") as fh:
                pickle.dump(self._cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
            # On Windows, can't rename over existing file — remove first
            if path.exists():
                path.unlink()
            os.rename(tmp_path, str(path))
        except BaseException:
            # Clean up temp file on any failure
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
            raise

    # ── Public API ────────────────────────────────────────────────────────────

    def encode(self, texts: List[str], desc: str = "Encoding") -> np.ndarray:
        """
        Encode a list of strings into L2-normalised float32 embeddings.
        Returns ndarray of shape (len(texts), embedding_dim).

        Only texts not already in the cache are sent to the model.
        """
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        # Identify uncached texts (preserve order, deduplicate)
        seen: set = set()
        uncached_unique: List[str] = []
        for t in texts:
            if t not in self._cache and t not in seen:
                uncached_unique.append(t)
                seen.add(t)

        n_cached = len(texts) - sum(1 for t in texts if t not in self._cache)

        if uncached_unique:
            log.info(
                f"[{desc}] {len(uncached_unique):,} new texts to encode, "
                f"{n_cached:,} already cached"
            )
            new_embeddings = self._encode_batch(uncached_unique, desc)
            for t, emb in zip(uncached_unique, new_embeddings):
                self._cache[t] = emb
            self._save_cache()
            log.info(f"[{desc}] Cache updated: {len(self._cache):,} total texts")
        else:
            log.info(f"[{desc}] All {len(texts):,} texts found in cache")

        # Assemble result in the original order
        result = np.stack([self._cache[t] for t in texts])
        return result

    # ── Internal encoding (dispatches to backend) ─────────────────────────────

    def _encode_batch(self, texts: List[str], desc: str = "") -> np.ndarray:
        if self.config.backend == "sentence_transformers":
            return self._encode_st(texts)
        else:
            return self._encode_vertex(texts, desc)

    def _encode_st(self, texts: List[str]) -> np.ndarray:
        return self._st_model.encode(
            texts,
            batch_size=self.config.batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,   # built-in L2 norm
            convert_to_numpy=True,
        )

    def _encode_vertex(self, texts: List[str], desc: str) -> np.ndarray:
        """
        Vertex AI has a hard limit of 250 texts per request.
        We add retry with backoff so transient quota errors don't kill the run.
        """
        batch_size = min(self.config.batch_size, 250)
        all_vecs: List[np.ndarray] = []

        for start in tqdm(range(0, len(texts), batch_size), desc=desc):
            batch = texts[start : start + batch_size]
            inputs = [
                self._vx_input_cls(text=t, task_type=self.config.vertex_task_type)
                for t in batch
            ]

            # Build kwargs for get_embeddings
            embed_kwargs: dict = {"auto_truncate": True}
            if self.config.vertex_output_dimensionality is not None:
                embed_kwargs["output_dimensionality"] = (
                    self.config.vertex_output_dimensionality
                )

            for attempt in range(3):
                try:
                    result = self._vx_model.get_embeddings(inputs, **embed_kwargs)
                    vecs = np.array([e.values for e in result], dtype=np.float32)
                    break
                except Exception as exc:
                    if attempt == 2:
                        raise
                    wait = 5 * (attempt + 1)
                    log.warning(
                        f"Vertex batch {start} failed ({exc}). "
                        f"Retry {attempt + 1}/2 in {wait}s …"
                    )
                    time.sleep(wait)
            all_vecs.append(vecs)

        embeddings = np.vstack(all_vecs)

        # L2-normalise (Vertex does not do this automatically)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        embeddings = embeddings / np.maximum(norms, 1e-9)
        return embeddings


# ══════════════════════════════════════════════════════════════════════════════
# 4. similarity_matcher
# ══════════════════════════════════════════════════════════════════════════════

def similarity_matcher(
    variation_texts: List[str],
    variation_embeddings: np.ndarray,   # (N, D)  L2-normalised
    canonical_texts: List[str],
    canonical_embeddings: np.ndarray,   # (M, D)  L2-normalised
    canonical_code_lookup: Dict[str, List[str]],
    threshold: float = 0.75,
) -> pd.DataFrame:
    """
    Vectorised cosine-similarity match.

    Because both embedding matrices are L2-normalised, the dot product
    IS the cosine similarity.  The full (N × M) matrix is computed in a
    single BLAS GEMM call — no Python loops over rows.

    Memory estimate: 13 000 × 500 × 4 bytes ≈ 26 MB — well within bounds.
    For much larger canonical sets (> 50 k) swap to FAISS IndexFlatIP.

    canonical_code_lookup maps each canonical_clean text to ALL valid
    specialty codes (not just the first), so the output is transparent
    about ambiguity.

    Returns a DataFrame with columns:
        original_text, predicted_canonical_name, predicted_specialty_code,
        all_valid_codes, similarity_score, confidence_flag
    """
    log.info(
        f"Matching {len(variation_texts):,} variations "
        f"→ {len(canonical_texts):,} canonicals …"
    )

    # (N_var, N_can)  — one BLAS call
    sim_matrix: np.ndarray = variation_embeddings @ canonical_embeddings.T

    best_idx: np.ndarray = np.argmax(sim_matrix, axis=1)                              # (N,)
    best_scores: np.ndarray = sim_matrix[np.arange(len(variation_texts)), best_idx]   # (N,)

    pred_canonicals = [canonical_texts[i] for i in best_idx]
    pred_codes = [canonical_code_lookup[c][0] for c in pred_canonicals]  # first code
    all_codes = [
        "; ".join(canonical_code_lookup[c]) for c in pred_canonicals
    ]

    return pd.DataFrame(
        {
            "original_text": variation_texts,
            "predicted_canonical_name": pred_canonicals,
            "predicted_specialty_code": pred_codes,
            "all_valid_codes": all_codes,
            "similarity_score": best_scores.round(4).astype(float),
            "confidence_flag": np.where(best_scores >= threshold, "high", "low"),
        }
    )


# ══════════════════════════════════════════════════════════════════════════════
# 5. evaluator
# ══════════════════════════════════════════════════════════════════════════════

def evaluator(
    predictions: pd.DataFrame,
    true_canonicals: pd.Series,
    variation_texts: pd.Series,
    threshold: float = 0.75,
) -> Tuple[Dict, pd.DataFrame]:
    """
    Compare predictions against ground-truth canonical names.

    Splits results into two groups for honest reporting:
      • trivial  — variation text is identical to canonical after cleaning
                   (e.g. "Cardiology" → "cardiology").  These always match;
                   they don't test the model.
      • semantic — variation differs from canonical (e.g. "Heart Doctor"
                   → "cardiology").  This is the real model accuracy.

    Returns
    ───────
    report        : dict of summary metrics
    top_incorrect : DataFrame of up to 20 worst incorrect matches
    """
    pred = predictions.copy()
    pred["true_canonical"] = true_canonicals.values
    pred["variation_clean"] = variation_texts.values
    pred["is_correct"] = pred["predicted_canonical_name"] == pred["true_canonical"]
    pred["is_trivial"] = pred["variation_clean"] == pred["true_canonical"]

    total = len(pred)
    correct = int(pred["is_correct"].sum())
    accuracy = correct / total if total else 0.0

    # ── Confidence-band accuracy ──────────────────────────────────────────────
    high_conf = pred[pred["confidence_flag"] == "high"]
    hc_acc = high_conf["is_correct"].mean() if len(high_conf) else 0.0

    low_conf = pred[pred["confidence_flag"] == "low"]
    lc_acc = low_conf["is_correct"].mean() if len(low_conf) else 0.0

    # ── Trivial vs. semantic split ────────────────────────────────────────────
    trivial = pred[pred["is_trivial"]]
    semantic = pred[~pred["is_trivial"]]

    trivial_acc = trivial["is_correct"].mean() if len(trivial) else 0.0
    semantic_acc = semantic["is_correct"].mean() if len(semantic) else 0.0

    # ── Score distribution ────────────────────────────────────────────────────
    scores = pred["similarity_score"]

    report = {
        "total_rows":                    total,
        "correct_matches":               correct,
        "overall_accuracy_%":            round(accuracy * 100, 2),
        "──────────────────────":         "──────────",
        "trivial_rows (var==canon)":     len(trivial),
        "trivial_accuracy_%":            round(trivial_acc * 100, 2),
        "semantic_rows (var≠canon)":     len(semantic),
        "semantic_accuracy_%":           round(semantic_acc * 100, 2),
        "───────────────────────":        "──────────",
        "high_confidence_rows":          len(high_conf),
        "high_confidence_accuracy_%":    round(hc_acc * 100, 2),
        "low_confidence_rows":           len(low_conf),
        "low_confidence_accuracy_%":     round(lc_acc * 100, 2),
        "────────────────────────":       "──────────",
        "similarity_mean":               round(float(scores.mean()), 4),
        "similarity_median":             round(float(scores.median()), 4),
        "similarity_p10":                round(float(scores.quantile(0.10)), 4),
        "similarity_p25":                round(float(scores.quantile(0.25)), 4),
        "similarity_p75":                round(float(scores.quantile(0.75)), 4),
        "similarity_p90":                round(float(scores.quantile(0.90)), 4),
    }

    # ── Top incorrect (prioritise semantic errors — they're actionable) ───────
    incorrect = pred[~pred["is_correct"]].copy()
    top_incorrect = (
        incorrect
        .sort_values(["is_trivial", "similarity_score"], ascending=[True, False])
        .head(20)
        [["original_text", "true_canonical", "predicted_canonical_name",
          "similarity_score", "is_trivial"]]
        .reset_index(drop=True)
    )

    return report, top_incorrect


# ══════════════════════════════════════════════════════════════════════════════
# 6. main_pipeline
# ══════════════════════════════════════════════════════════════════════════════

def main_pipeline(config: Config) -> pd.DataFrame:
    """
    Orchestrates all stages and writes results to an Excel workbook.

    Returns the full prediction DataFrame.
    """
    t0 = time.time()

    # ── Stage 1: Load ─────────────────────────────────────────────────────────
    df = data_loader(config)

    # ── Stage 2: Clean ────────────────────────────────────────────────────────
    df["canonical_clean"] = clean_series(df["canonical"])
    df["variation_clean"] = clean_series(df["variation"])

    # Drop rows where cleaning produced empty strings
    df = df[(df["canonical_clean"] != "") & (df["variation_clean"] != "")].reset_index(drop=True)
    log.info(f"Rows after text cleaning: {len(df):,}")

    # ── Stage 3: Build canonical index ────────────────────────────────────────
    # Build a lookup: canonical_clean → [list of all valid specialty_codes]
    # This preserves multi-code mappings instead of silently dropping them.
    canonical_code_lookup: Dict[str, List[str]] = {}
    for _, row in df[["canonical_clean", "specialty_code"]].iterrows():
        canon = row["canonical_clean"]
        code = row["specialty_code"]
        if canon not in canonical_code_lookup:
            canonical_code_lookup[canon] = []
        if code not in canonical_code_lookup[canon]:
            canonical_code_lookup[canon].append(code)

    # One embedding per unique canonical name.
    canonical_texts: List[str] = list(canonical_code_lookup.keys())
    log.info(f"Unique canonical names: {len(canonical_texts):,}")

    n_multi = sum(1 for codes in canonical_code_lookup.values() if len(codes) > 1)
    if n_multi:
        log.info(
            f"  └─ {n_multi} canonical names map to multiple specialty codes "
            f"(all codes preserved in output 'all_valid_codes' column)"
        )

    # ── Stage 4: Embed ────────────────────────────────────────────────────────
    generator = EmbeddingGenerator(config)

    canonical_embeddings = generator.encode(canonical_texts, desc="Canonical names")

    # Embed only unique variation strings to avoid redundant work
    unique_variations: List[str] = df["variation_clean"].unique().tolist()
    log.info(
        f"Unique variations: {len(unique_variations):,} "
        f"(of {len(df):,} total rows)"
    )
    unique_var_embeddings = generator.encode(unique_variations, desc="Variations")

    # Map unique embeddings back to all rows
    var_to_idx: Dict[str, int] = {t: i for i, t in enumerate(unique_variations)}
    row_indices = [var_to_idx[t] for t in df["variation_clean"].tolist()]
    all_var_embeddings: np.ndarray = unique_var_embeddings[row_indices]

    # ── Stage 5: Match ────────────────────────────────────────────────────────
    predictions = similarity_matcher(
        variation_texts=df["variation_clean"].tolist(),
        variation_embeddings=all_var_embeddings,
        canonical_texts=canonical_texts,
        canonical_embeddings=canonical_embeddings,
        canonical_code_lookup=canonical_code_lookup,
        threshold=config.similarity_threshold,
    )

    # ── Stage 6: Evaluate ─────────────────────────────────────────────────────
    report, top_incorrect = evaluator(
        predictions,
        df["canonical_clean"],
        df["variation_clean"],       # pass variations for trivial/semantic split
        config.similarity_threshold,
    )

    _print_report(report, top_incorrect)

    # ── Stage 7: Build final output DataFrame ─────────────────────────────────
    output_df = predictions.copy()
    output_df.insert(0, "original_variation_raw", df["variation"].values)
    output_df["true_canonical"] = df["canonical_clean"].values
    output_df["true_specialty_code"] = df["specialty_code"].values
    output_df["is_correct"] = (
        output_df["predicted_canonical_name"] == output_df["true_canonical"]
    )

    # ── Stage 8: Save ─────────────────────────────────────────────────────────
    _save_results(output_df, report, top_incorrect, config.output_path)

    log.info(f"Pipeline complete in {time.time() - t0:.1f} s")
    return output_df


# ── Helpers ───────────────────────────────────────────────────────────────────

def _print_report(report: Dict, top_incorrect: pd.DataFrame) -> None:
    bar = "=" * 62
    log.info(f"\n{bar}")
    log.info("  EVALUATION REPORT")
    log.info(bar)
    for key, val in report.items():
        log.info(f"  {key:<40} {val}")
    log.info(bar)

    if not top_incorrect.empty:
        log.info("\n  Top 20 Incorrect Matches (semantic errors first, then by score):\n")
        log.info(top_incorrect.to_string(index=False))
    log.info("")


def _save_results(
    output_df: pd.DataFrame,
    report: Dict,
    top_incorrect: pd.DataFrame,
    path: str,
) -> None:
    # Filter out separator lines from report for Excel output
    clean_report = {k: v for k, v in report.items() if not str(k).startswith("──")}
    report_df = (
        pd.DataFrame.from_dict(clean_report, orient="index", columns=["value"])
        .rename_axis("metric")
        .reset_index()
    )

    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        output_df.to_excel(writer, sheet_name="Predictions", index=False)
        report_df.to_excel(writer, sheet_name="Report", index=False)
        if not top_incorrect.empty:
            top_incorrect.to_excel(writer, sheet_name="Top20_Incorrect", index=False)

    log.info(f"Results written → {path}")


# ══════════════════════════════════════════════════════════════════════════════
# CLI entry point
# ══════════════════════════════════════════════════════════════════════════════

def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Specialty Normalization Pipeline",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--excel",        required=True,             help="Path to input Excel file")
    p.add_argument("--threshold",    type=float, default=0.75,  help="Similarity confidence threshold")
    p.add_argument("--batch_size",   type=int,   default=256,   help="Embedding batch size")
    p.add_argument("--backend",      default="sentence_transformers",
                   choices=["sentence_transformers", "vertex_ai"])
    p.add_argument("--st_model",     default="all-MiniLM-L6-v2",
                   help="SentenceTransformers model name")
    p.add_argument("--vertex_project",  default=None,           help="GCP project ID (vertex_ai only)")
    p.add_argument("--vertex_location", default="us-central1")
    p.add_argument("--vertex_model",    default="text-embedding-004")
    p.add_argument("--vertex_output_dim", type=int, default=None,
                   help="Reduce Vertex AI embedding dimensionality (e.g. 256)")
    p.add_argument("--cache_dir",    default=".embed_cache")
    p.add_argument("--output",       default="specialty_mapping_results.xlsx")
    return p


if __name__ == "__main__":
    args = _build_arg_parser().parse_args()

    cfg = Config(
        excel_path=args.excel,
        similarity_threshold=args.threshold,
        batch_size=args.batch_size,
        backend=args.backend,
        st_model=args.st_model,
        vertex_project=args.vertex_project,
        vertex_location=args.vertex_location,
        vertex_model=args.vertex_model,
        vertex_output_dimensionality=args.vertex_output_dim,
        cache_dir=args.cache_dir,
        output_path=args.output,
    )

    results = main_pipeline(cfg)
    print(f"\nFirst 10 predictions:\n{results.head(10).to_string(index=False)}")
