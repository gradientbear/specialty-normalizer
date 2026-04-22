#!/usr/bin/env python3
"""
api.py
──────────────────────────────────────────────────────────────────────────────
FastAPI wrapper around the specialty normalization pipeline.

Startup: loads and pre-caches all canonical embeddings from the Crosswalk
         so that inference is just one dot-product per request.

Run:
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Endpoints:
    POST /normalize          — normalize one or more specialty strings
    GET  /health             — liveness check
    GET  /canonical_count    — how many canonical names are indexed
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from specialty_normalizer import (
    Config,
    EmbeddingGenerator,
    clean_series,
    data_loader,
    similarity_matcher,
)

log = logging.getLogger(__name__)

# ── FastAPI app ────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Specialty Normalizer API",
    description="Map messy hospital specialty text to canonical names via sentence embeddings.",
    version="1.1.0",
)

# ── App state (populated at startup) ──────────────────────────────────────────

class _State:
    canonical_texts: List[str] = []
    canonical_code_lookup: Dict[str, List[str]] = {}
    canonical_embeddings: np.ndarray = np.empty((0, 0))
    generator: EmbeddingGenerator | None = None
    threshold: float = 0.75


_state = _State()


# ── Startup ───────────────────────────────────────────────────────────────────

@app.on_event("startup")
async def startup_event() -> None:
    """
    Load canonical embeddings once at startup.
    Set EXCEL_PATH and optionally THRESHOLD, BACKEND, ST_MODEL env vars.
    """
    excel_path = os.environ.get("EXCEL_PATH")
    if not excel_path:
        raise RuntimeError("Set EXCEL_PATH environment variable before starting the API.")

    cfg = Config(
        excel_path=excel_path,
        similarity_threshold=float(os.environ.get("THRESHOLD", "0.75")),
        backend=os.environ.get("BACKEND", "sentence_transformers"),
        st_model=os.environ.get("ST_MODEL", "all-MiniLM-L6-v2"),
        vertex_project=os.environ.get("VERTEX_PROJECT"),
        vertex_location=os.environ.get("VERTEX_LOCATION", "us-central1"),
        vertex_model=os.environ.get("VERTEX_MODEL", "text-embedding-004"),
    )
    _state.threshold = cfg.similarity_threshold

    df = data_loader(cfg)
    df["canonical_clean"] = clean_series(df["canonical"])

    # Build canonical_code_lookup: canonical_clean → [all valid codes]
    canonical_code_lookup: Dict[str, List[str]] = {}
    for _, row in df[["canonical_clean", "specialty_code"]].iterrows():
        canon = row["canonical_clean"]
        code = row["specialty_code"]
        if canon not in canonical_code_lookup:
            canonical_code_lookup[canon] = []
        if code not in canonical_code_lookup[canon]:
            canonical_code_lookup[canon].append(code)

    _state.canonical_texts = list(canonical_code_lookup.keys())
    _state.canonical_code_lookup = canonical_code_lookup

    _state.generator = EmbeddingGenerator(cfg)
    _state.canonical_embeddings = _state.generator.encode(
        _state.canonical_texts, desc="Canonical names (startup)"
    )
    log.info(f"API ready. {len(_state.canonical_texts):,} canonical names indexed.")


# ── Request / Response schemas ────────────────────────────────────────────────

class NormalizeRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1, max_length=500, examples=[["cardiology", "cardiologist"]])
    threshold: float | None = Field(
        default=None,
        description="Override the default confidence threshold for this request.",
    )


class NormalizeResult(BaseModel):
    original_text: str
    predicted_canonical_name: str
    predicted_specialty_code: str
    all_valid_codes: str
    similarity_score: float
    confidence_flag: str


class NormalizeResponse(BaseModel):
    results: List[NormalizeResult]
    threshold_used: float


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/normalize", response_model=NormalizeResponse)
def normalize(request: NormalizeRequest) -> NormalizeResponse:
    """
    Normalize one or more specialty strings.

    - Cleans input text (lowercase, strip punctuation).
    - Computes embeddings for the input batch.
    - Returns the best-matching canonical name for each input.
    """
    if _state.generator is None:
        raise HTTPException(status_code=503, detail="Model not yet loaded.")

    threshold = request.threshold if request.threshold is not None else _state.threshold

    from specialty_normalizer import text_cleaner
    cleaned = [text_cleaner(t) for t in request.texts]

    var_embeddings = _state.generator.encode(cleaned, desc="API request")

    df_preds = similarity_matcher(
        variation_texts=cleaned,
        variation_embeddings=var_embeddings,
        canonical_texts=_state.canonical_texts,
        canonical_embeddings=_state.canonical_embeddings,
        canonical_code_lookup=_state.canonical_code_lookup,
        threshold=threshold,
    )

    results = [
        NormalizeResult(
            original_text=row.original_text,
            predicted_canonical_name=row.predicted_canonical_name,
            predicted_specialty_code=row.predicted_specialty_code,
            all_valid_codes=row.all_valid_codes,
            similarity_score=row.similarity_score,
            confidence_flag=row.confidence_flag,
        )
        for row in df_preds.itertuples(index=False)
    ]

    return NormalizeResponse(results=results, threshold_used=threshold)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "canonical_names_indexed": len(_state.canonical_texts)}


@app.get("/canonical_count")
def canonical_count() -> dict:
    return {"count": len(_state.canonical_texts)}
