# Specialty Normalizer — Project Description

A guide for software engineers who want to understand what this project does,
how it works, and why specific ML techniques were chosen.

---

## The Problem

Hospitals record medical specialties as free-text. The same specialty gets typed
dozens of different ways:

```
"Cardiology"
"CARDIOLOGY"
"Cardiology - Adult"
"Heart Doctor"
"cardio"
"Interventional Cardiology/Cath Lab"
```

All of these should map to one canonical name: **"cardiology"**.

We have an Excel file ("Crosswalk") with ~13,000 rows. Each row is a known pair:

| Column C (canonical)  | Column D (messy variation)        |
|-----------------------|-----------------------------------|
| cardiology            | Heart Doctor                      |
| cardiology            | CARDIOLOGY                        |
| cardiology            | Interventional Cardiology/Cath Lab|
| nephrology            | kidney specialist                 |

The goal: given any messy text, automatically find the correct canonical name.

**Why not just use string matching?**
`"Heart Doctor"` shares zero characters with `"cardiology"`.
Fuzzy string matching (Levenshtein distance, etc.) would fail here because the
words are completely different — but the *meaning* is the same. We need
something that understands meaning.

---

## The ML Technique: Sentence Embeddings + Cosine Similarity

This project uses exactly two ML concepts. Both are simple once you see them.

### Concept 1: Sentence Embeddings

An **embedding model** is a neural network that converts text into a fixed-size
array of numbers (a "vector"). For example:

```
"cardiology"    → [0.12, -0.45, 0.78, 0.33, ..., 0.05]   (384 numbers)
"heart doctor"  → [0.11, -0.43, 0.76, 0.35, ..., 0.06]   (384 numbers)
"nephrology"    → [0.88, 0.12, -0.34, 0.56, ..., -0.71]   (384 numbers)
```

The key property: **texts with similar meaning produce similar vectors**.
"cardiology" and "heart doctor" end up near each other in 384-dimensional space,
while "nephrology" ends up far away.

The model we use (`all-MiniLM-L6-v2`) was trained on hundreds of millions of
sentence pairs from the internet. It learned which phrases mean the same thing.
We don't train or fine-tune it — we just use it as-is. This is the same idea as
using a pre-trained image classifier to extract features, except for text.

**Why this specific model?**

| Model                   | Dimensions | Speed    | When to use                   |
|------------------------|------------|----------|-------------------------------|
| `all-MiniLM-L6-v2`    | 384        | Fast     | Default. Good for short text. |
| `text-embedding-004`  | 768        | API call | Higher quality, costs money.  |

- `all-MiniLM-L6-v2` is a SentenceTransformers model that runs locally on CPU.
  384 dimensions is enough for short specialty names (<50 characters). It's free
  and fast (~5,000 texts/second on CPU).
- `text-embedding-004` is Google's Vertex AI model. It produces 768-dimensional
  vectors with slightly better quality, but requires a GCP project and costs
  ~$0.025 per million tokens.

We chose `text-embedding-004` over `text-embedding-005` because `005` is designed
for asymmetric retrieval (query→document), while `004` supports the
`SEMANTIC_SIMILARITY` task type — the correct formulation when both sides are the
same kind of short text.

### Concept 2: Cosine Similarity

Once we have two vectors, we need a number that says "how similar are these?"

**Cosine similarity** measures the angle between two vectors, ignoring their
length. It returns a value between -1 and 1:

```
cosine("cardiology", "heart doctor")  = 0.89   (very similar)
cosine("cardiology", "nephrology")    = 0.34   (different)
cosine("cardiology", "cardiology")    = 1.00   (identical)
```

**Why cosine and not Euclidean distance?**
For normalised vectors (which ours are), cosine similarity equals the dot product
and is mathematically equivalent to Euclidean distance. But the dot product can
be computed as a single matrix multiplication — one line of numpy:

```python
similarity_matrix = variation_embeddings @ canonical_embeddings.T
```

This one line computes the similarity of every variation against every canonical
name simultaneously. For 13,000 variations × 500 canonicals, that's 6.5 million
similarity scores computed in ~50 milliseconds using BLAS (the optimised linear
algebra library that numpy calls under the hood).

### How it all fits together

```
Step 1:  Embed all canonical names    → matrix of shape (500, 384)
Step 2:  Embed all variation texts    → matrix of shape (13000, 384)
Step 3:  Matrix multiply              → similarity matrix (13000, 500)
Step 4:  For each row, take argmax    → index of best-matching canonical
```

That's the entire ML pipeline. Everything else is data loading, cleaning, caching,
and evaluation.

---

## Project Structure

```
root/
├── specialty_normalizer.py          # Main pipeline (all core logic)
├── api.py                           # FastAPI HTTP wrapper
├── specialty_normalizer_notebook.ipynb  # Jupyter notebook for Vertex AI Workbench
├── requirements.txt                 # Python dependencies
├── VERTEX_AI_WORKBENCH_SETUP.md     # Step-by-step GCP setup guide
├── QUICK_START_VERTEX.md            # TL;DR cheat sheet
├── description.md                   # This file
└── .embed_cache/                    # Auto-created: cached embeddings (pickle)
```

### specialty_normalizer.py — the core

This single file contains the full pipeline. It's structured as six functions
that run in sequence:

```
data_loader() → text_cleaner() → EmbeddingGenerator → similarity_matcher() → evaluator() → output
```

### api.py — HTTP wrapper

A FastAPI server that loads canonical embeddings once at startup, then serves
`POST /normalize` requests. Each request only needs to embed the incoming text
(not the canonical names), making inference fast.

### specialty_normalizer_notebook.ipynb — Jupyter version

The same pipeline broken into 19 cells for interactive use on Vertex AI
Workbench. Each cell corresponds to one stage and prints progress.

---

## Code Walkthrough (specialty_normalizer.py)

### Lines 57–80: Config dataclass

```python
@dataclass
class Config:
    excel_path: str
    similarity_threshold: float = 0.75
    backend: str = "sentence_transformers"
    st_model: str = "all-MiniLM-L6-v2"
    ...
```

All settings in one place. `@dataclass` auto-generates `__init__`, so you can
create a config with `Config(excel_path="file.xlsx", threshold=0.8)`.

Key settings:
- `similarity_threshold` (0.75): If the best match scores below this, the result
  is flagged as "low confidence". 0.75 is a reasonable default — tune it after
  looking at the evaluation report.
- `backend`: Either `"sentence_transformers"` (local, free) or `"vertex_ai"`
  (cloud, paid, slightly better quality).
- `vertex_output_dimensionality`: Vertex AI lets you reduce the embedding from
  768 to e.g. 256 dimensions. For short text, 256 is nearly as good and halves
  the size of the similarity matrix.

### Lines 87–138: data_loader()

```python
def data_loader(config: Config) -> pd.DataFrame:
```

Reads the "Crosswalk" sheet from Excel. Key details:

- **Line 106** — `dtype=str`: Reads everything as strings. Without this, pandas
  might silently convert specialty codes like `"001"` to the integer `1`, which
  causes join failures later.
- **Lines 114–118** — Renames columns by position (A=0, B=1, C=2, D=3) instead
  of by header text. This makes the code resilient to whatever the actual column
  headers say in the Excel file.
- **Line 122** — `df.replace(r"^\s*$", pd.NA, regex=True)`: Converts cells that
  contain only whitespace into proper NA values, so `dropna` catches them.
- **Lines 128–136** — Ambiguity detection: warns if the same canonical text maps
  to multiple specialty codes. This is a data quality issue — the model can't
  tell them apart because it only sees the text.

### Lines 145–159: text_cleaner()

```python
_PUNCT = re.compile(r"[^\w\s\-]")
_SPACE = re.compile(r"\s+")

def text_cleaner(text: str) -> str:
    text = str(text).lower().strip()       # "Cardiology (Adult)" → "cardiology (adult)"
    text = _PUNCT.sub(" ", text)           # "cardiology (adult)" → "cardiology  adult "
    text = _SPACE.sub(" ", text).strip()   # "cardiology  adult " → "cardiology adult"
    return text
```

Three transformations:
1. **Lowercase** — so "CARDIOLOGY" and "Cardiology" match.
2. **Remove punctuation** — so "OB/GYN" becomes "ob gyn". The regex `[^\w\s\-]`
   removes everything that isn't a word character, whitespace, or hyphen. Hyphens
   are kept because they carry meaning in medical text ("inpatient-outpatient").
3. **Collapse whitespace** — so double spaces from punctuation removal become
   single spaces.

This cleaning is used for **deduplication and comparison** — deciding whether
two texts are "the same". The embedding model also sees the cleaned text.

### Lines 166–378: EmbeddingGenerator class

This is the largest section. Its job: take a list of strings, return a numpy
array of embedding vectors. It handles two backends, caching, and batching.

**Why a class and not a function?**
Because the embedding model is expensive to load (~2 seconds). The class loads
it once in `__init__` and reuses it across multiple `encode()` calls.

#### Lines 188–189, 245–256: Per-text incremental cache

```python
self._cache: Dict[str, np.ndarray] = {}
self._load_cache()
```

The cache is a Python dict: `{"cardiology": array([0.12, -0.45, ...]), ...}`.
It's stored as a single pickle file per model (e.g., `.embed_cache/embeddings_all-MiniLM-L6-v2.pkl`).

**Why per-text instead of per-batch?**
The previous version hashed the entire text list into one cache key. If you added
one new row to the 13k dataset, the hash changed and all 13k texts were re-encoded.
The per-text cache means only the new row gets encoded. This is critical for
Vertex AI where encoding costs money.

#### Lines 258–277: Atomic cache save

```python
def _save_cache(self) -> None:
    fd, tmp_path = tempfile.mkstemp(dir=str(self._cache_dir), suffix=".pkl.tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            pickle.dump(self._cache, fh, protocol=pickle.HIGHEST_PROTOCOL)
        if path.exists():
            path.unlink()
        os.rename(tmp_path, str(path))
    except BaseException:
        os.unlink(tmp_path)
        raise
```

Writes to a temp file first, then renames. If the process crashes mid-write,
the old cache is still intact. Without this, a crash could leave a half-written
pickle that corrupts the cache on next load.

#### Lines 281–316: encode() — the main method

```python
def encode(self, texts: List[str], desc: str = "Encoding") -> np.ndarray:
```

1. Checks which texts are already in the cache.
2. Deduplicates the uncached texts (if "cardiology" appears in 50 rows, encode
   it once, not 50 times).
3. Sends only uncached, unique texts to the model.
4. Stores new embeddings in the cache and saves to disk.
5. Assembles the final array in the original order.

The return value is always shape `(len(texts), embedding_dim)` with L2-normalised
float32 vectors.

#### Lines 326–333: SentenceTransformers backend

```python
def _encode_st(self, texts: List[str]) -> np.ndarray:
    return self._st_model.encode(
        texts,
        batch_size=self.config.batch_size,
        normalize_embeddings=True,   # L2-normalise so dot product = cosine
        convert_to_numpy=True,
    )
```

`normalize_embeddings=True` is important: it makes each vector have length 1.
This means the dot product between any two vectors equals their cosine similarity.
Without this, we'd need an extra normalisation step.

#### Lines 335–378: Vertex AI backend

```python
def _encode_vertex(self, texts: List[str], desc: str) -> np.ndarray:
```

Key differences from the local backend:
- **Batch limit of 250** (line 340): Vertex AI rejects requests with >250 texts.
  We chunk automatically.
- **Retry with backoff** (lines 357–370): If a request fails (quota, network),
  we wait 5s, 10s, 15s and retry. Three failures = raise.
- **`auto_truncate=True`** (line 351): Texts exceeding the token limit are
  truncated instead of failing.
- **Manual L2 normalisation** (lines 375–377): Vertex AI doesn't normalise its
  output, so we do it ourselves. `norms = np.linalg.norm(...)` computes the
  length of each vector, then we divide each vector by its length.

### Lines 385–437: similarity_matcher()

```python
def similarity_matcher(
    variation_texts,
    variation_embeddings,      # shape (N, D)
    canonical_texts,
    canonical_embeddings,      # shape (M, D)
    canonical_code_lookup,     # dict: canonical_text → [code1, code2, ...]
    threshold=0.75,
) -> pd.DataFrame:
```

This is where the actual matching happens. The entire function is five lines of
real logic:

```python
# Line 417: Matrix multiply — the core operation
sim_matrix = variation_embeddings @ canonical_embeddings.T    # shape (N, M)

# Line 419: For each variation, find the index of the highest-scoring canonical
best_idx = np.argmax(sim_matrix, axis=1)                      # shape (N,)

# Line 420: Extract the actual scores at those indices
best_scores = sim_matrix[np.arange(len(variation_texts)), best_idx]
```

**What's happening on line 417?**

`@` is Python's matrix multiplication operator. If `variation_embeddings` has
shape (13000, 384) and `canonical_embeddings.T` has shape (384, 500), the result
is (13000, 500). Each cell `[i, j]` is the dot product of variation `i` with
canonical `j` — which equals their cosine similarity because both are L2-normalised.

This single line computes all 6.5 million similarity scores at once. numpy
delegates to BLAS (Basic Linear Algebra Subprograms), a highly optimised C/Fortran
library that uses CPU vector instructions (AVX, SSE). It runs in ~50ms.

**What's happening on line 420?**

`np.arange(len(variation_texts))` creates `[0, 1, 2, ..., 12999]`.
`sim_matrix[np.arange(...), best_idx]` uses numpy fancy indexing: for row `i`,
take the column at `best_idx[i]`. This extracts the actual similarity score
of each best match.

**canonical_code_lookup** (line 390): Instead of a simple list of codes, this is
a dict mapping each canonical text to ALL valid specialty codes. If "cardiology"
maps to both code "100" and code "200", the output shows:
- `predicted_specialty_code`: "100" (the first/primary code)
- `all_valid_codes`: "100; 200" (all valid codes, semicolon-separated)

### Lines 444–526: evaluator()

```python
def evaluator(predictions, true_canonicals, variation_texts, threshold):
```

Compares the model's predictions against the known ground truth from the
Crosswalk. The key insight is the **trivial vs. semantic split**:

```python
# Line 469
pred["is_trivial"] = pred["variation_clean"] == pred["true_canonical"]
```

A "trivial" match is when the variation text is already identical to the canonical
after cleaning (e.g., "Cardiology" cleaned to "cardiology" matches canonical
"cardiology"). The model doesn't need to do any real work — the embedding of
identical strings always matches itself.

A "semantic" match is when the variation is genuinely different (e.g., "heart
doctor" → "cardiology"). This is the real test of the model's quality.

The report shows both:
```
overall_accuracy_%:         95.2
trivial_accuracy_%:         100.0    ← always 100%, not informative
semantic_accuracy_%:        87.3     ← THIS is the real number
```

Without this split, you might think your model is 95% accurate when it's really
87% — the 8% gap is just trivial identity matches inflating the number.

**Top-20 incorrect matches** (lines 516–524): Shows the 20 errors where the model
was most confidently wrong — high similarity score but wrong canonical. These are
the most instructive failures because they reveal cases where the model is
confused rather than uncertain.

### Lines 533–626: main_pipeline()

The orchestrator. Calls everything in order:

```
Stage 1: data_loader()           → raw DataFrame
Stage 2: clean_series()          → add canonical_clean, variation_clean columns
Stage 3: Build canonical index   → dict of canonical_text → [codes]
Stage 4: EmbeddingGenerator      → embed canonicals and variations
Stage 5: similarity_matcher()    → predictions DataFrame
Stage 6: evaluator()             → accuracy report
Stage 7: Build output DataFrame  → add ground-truth columns for comparison
Stage 8: _save_results()         → write Excel with 3 sheets
```

**Lines 580–591: Variation deduplication optimisation**

```python
unique_variations = df["variation_clean"].unique().tolist()
unique_var_embeddings = generator.encode(unique_variations, desc="Variations")

var_to_idx = {t: i for i, t in enumerate(unique_variations)}
row_indices = [var_to_idx[t] for t in df["variation_clean"].tolist()]
all_var_embeddings = unique_var_embeddings[row_indices]
```

If the same variation text appears in 50 rows, we embed it once and then index
back into the results. This can reduce the number of texts sent to the model
by 3–5x. The `var_to_idx` dict maps each unique text to its position in the
unique array, and `row_indices` maps each row back to the right embedding.

### Lines 646–666: _save_results()

Writes an Excel workbook with three sheets:
- **Predictions**: Full results (one row per input variation)
- **Report**: Accuracy metrics, score distribution
- **Top20_Incorrect**: The 20 most confidently wrong predictions

### Lines 695–713: CLI entry point

```bash
python specialty_normalizer.py --excel your_file.xlsx --threshold 0.80
```

Uses `argparse` to parse command-line flags, constructs a `Config`, and runs
`main_pipeline()`.

---

## Code Walkthrough (api.py)

### Lines 50–58: Application state

```python
class _State:
    canonical_texts: List[str] = []
    canonical_code_lookup: Dict[str, List[str]] = {}
    canonical_embeddings: np.ndarray = np.empty((0, 0))
    generator: EmbeddingGenerator | None = None
    threshold: float = 0.75
```

At startup, the canonical embeddings are loaded into memory and stay there for
the lifetime of the process. Each incoming request only needs to embed the new
text, not the canonical names.

### Lines 63–104: Startup event

Runs once when the server starts. Reads the Excel file, builds the canonical
index, computes and caches all canonical embeddings. After this, the `/normalize`
endpoint only needs to:
1. Clean the incoming text (~0ms)
2. Embed it (~10ms for local model, ~200ms for Vertex AI)
3. Matrix multiply against cached canonicals (~1ms)

### Lines 133–173: /normalize endpoint

```python
@app.post("/normalize")
def normalize(request: NormalizeRequest):
```

Accepts a JSON body with a list of texts (max 500) and an optional threshold
override. Returns the best-matching canonical name, specialty code, similarity
score, and confidence flag for each input.

---

## Output Format

The pipeline produces an Excel file with these columns:

| Column | Description |
|--------|-------------|
| `original_variation_raw` | The original messy text from Column D, unchanged |
| `original_text` | The cleaned version used for matching |
| `predicted_canonical_name` | The canonical name the model chose |
| `predicted_specialty_code` | The primary specialty code for that canonical |
| `all_valid_codes` | All valid codes (if multiple map to the same canonical) |
| `similarity_score` | 0.0 to 1.0 — how confident the model is |
| `confidence_flag` | "high" if score >= threshold, else "low" |
| `true_canonical` | The actual canonical from the Crosswalk (for evaluation) |
| `true_specialty_code` | The actual code from the Crosswalk |
| `is_correct` | Whether predicted matches true |

---

## Why Not Simpler Approaches?

| Approach | Problem |
|----------|---------|
| **Exact string match** | Misses "Heart Doctor" → "cardiology" (0 characters in common) |
| **Fuzzy matching (Levenshtein)** | Compares character-by-character. "Heart Doctor" is edit-distance 11 from "cardiology" — no match. Only works for typos. |
| **TF-IDF + cosine** | Bag-of-words model. "Heart Doctor" and "cardiology" share no words, so similarity = 0. Can't handle synonyms. |
| **Sentence embeddings** | Understands meaning. "Heart Doctor" and "cardiology" land near each other because the model learned from millions of text pairs that these are related. |

The trade-off: embedding models are more expensive to run than string matching.
But for 13k short texts, encoding takes ~3 seconds on CPU. That's acceptable.

---

## Performance Characteristics

| Operation | Time | Memory |
|-----------|------|--------|
| Load Excel (13k rows) | ~2s | ~50 MB |
| Load embedding model | ~2s | ~90 MB (MiniLM) |
| Encode 13k texts (CPU) | ~3s | ~20 MB embeddings |
| Encode 13k texts (Vertex AI) | ~30s | ~40 MB embeddings |
| Similarity matrix (13k × 500) | ~50ms | ~26 MB |
| Total pipeline (CPU) | ~8s | ~200 MB |
| Total pipeline (Vertex AI) | ~40s | ~200 MB |
| Second run (cached) | ~3s | ~200 MB |

The per-text cache means that after the first run, subsequent runs with the same
or slightly modified dataset are nearly instant — only new texts are encoded.

---

## Key Libraries

| Library | Role | Why this one |
|---------|------|-------------|
| `pandas` | Data loading, manipulation | Industry standard for tabular data |
| `openpyxl` | Excel file reading/writing | Required by pandas for .xlsx files |
| `numpy` | Embedding arrays, matrix math | The `@` operator delegates to BLAS for fast matrix multiply |
| `sentence-transformers` | Local embedding model | Wraps HuggingFace models with an easy `.encode()` API |
| `google-cloud-aiplatform` | Vertex AI embedding model | Google's managed embedding API |
| `tqdm` | Progress bars | Shows progress during batch encoding |
| `fastapi` | HTTP API (api.py) | Modern async web framework with auto-generated OpenAPI docs |
| `pickle` | Embedding cache serialization | Built-in, fast for numpy arrays |

---

## Glossary

| Term | Meaning |
|------|---------|
| **Embedding** | A fixed-size vector of numbers that represents the meaning of a text. Similar texts → similar vectors. |
| **L2 normalisation** | Scaling a vector so its length (Euclidean norm) equals 1. After this, dot product = cosine similarity. |
| **Cosine similarity** | A measure of angle between two vectors. 1.0 = identical direction, 0.0 = perpendicular, -1.0 = opposite. |
| **BLAS** | Basic Linear Algebra Subprograms. A low-level C/Fortran library that numpy uses for fast matrix multiplication. |
| **GEMM** | General Matrix Multiply. The specific BLAS operation that `@` calls. |
| **Canonical name** | The "correct" / standardised version of a specialty name. |
| **Variation** | A messy, non-standard version of a specialty name that needs to be mapped to a canonical. |
| **Crosswalk** | The Excel sheet that contains known (canonical, variation) pairs — the ground truth. |
| **Trivial match** | A variation that is identical to its canonical after text cleaning. Not a real test of the model. |
| **Semantic match** | A variation that differs from its canonical in wording, not just formatting. The real test of the model. |
