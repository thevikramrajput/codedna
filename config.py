"""
CodeDNA Configuration
=====================
Central configuration for the CodeDNA codebase genome analyzer.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ─── Endee Configuration ────────────────────────────────────────────
ENDEE_HOST = os.getenv("ENDEE_HOST", "localhost")
ENDEE_PORT = int(os.getenv("ENDEE_PORT", "8080"))
ENDEE_AUTH_TOKEN = os.getenv("ENDEE_AUTH_TOKEN", "")
ENDEE_BASE_URL = f"http://{ENDEE_HOST}:{ENDEE_PORT}/api/v1"

# ─── Index Configuration ────────────────────────────────────────────
# Dense index for function-level code embeddings
DENSE_INDEX_NAME = "code_functions"
DENSE_DIMENSION = 384  # all-MiniLM-L6-v2 / CodeBERT dimension
DENSE_SPACE_TYPE = "cosine"

# Hybrid index for combined semantic + keyword search
HYBRID_INDEX_NAME = "code_hybrid"
HYBRID_DENSE_DIM = 384
HYBRID_SPARSE_DIM = 30000  # Vocabulary size for TF-IDF

# Anti-pattern reference index
ANTIPATTERN_INDEX_NAME = "anti_patterns"
ANTIPATTERN_DIMENSION = 384

# ─── Embedding Model Configuration ──────────────────────────────────
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "TaylorAI/bge-micro-v2"
)
CODE_EMBEDDING_MODEL = os.getenv(
    "CODE_EMBEDDING_MODEL", "microsoft/codebert-base"
)
MAX_SEQUENCE_LENGTH = 512

# ─── Parser Configuration ───────────────────────────────────────────
SUPPORTED_LANGUAGES = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".ts": "javascript",
    ".tsx": "javascript",
    ".java": "java",
}

# Minimum lines of code for a function to be indexed
MIN_FUNCTION_LOC = 3
MAX_FUNCTION_LOC = 500

# ─── Code Health Configuration ───────────────────────────────────────
# Threshold for anti-pattern similarity (0-1, higher = more similar)
ANTIPATTERN_SIMILARITY_THRESHOLD = 0.80
HEALTH_SCORE_WEIGHTS = {
    "complexity": 0.3,
    "pattern_violations": 0.35,
    "code_duplication": 0.2,
    "documentation": 0.15,
}

# ─── Application Configuration ──────────────────────────────────────
APP_NAME = "CodeDNA"
APP_VERSION = "1.0.0"
APP_DESCRIPTION = "AI-Powered Codebase Genome Analyzer"
BATCH_SIZE = 500  # Vectors to upsert per batch (Optimized for speed)
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ─── Paths ──────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PATTERNS_DIR = os.path.join(BASE_DIR, "patterns")
CACHE_DIR = os.path.join(BASE_DIR, ".cache")
os.makedirs(CACHE_DIR, exist_ok=True)

# ─── Deployment / Backend Selection ─────────────────────────────────
# Vector backend: "local" keeps everything in-process (no database server,
# works on any free Python host). Set to "endee" to use an Endee server.
VECTOR_BACKEND = os.getenv("VECTOR_BACKEND", "local")

# Embedding backend: "fastembed" (ONNX, no torch) or "sentence-transformers".
EMBEDDING_BACKEND = os.getenv("EMBEDDING_BACKEND", "fastembed")
FASTEMBED_MODEL = os.getenv("FASTEMBED_MODEL", "BAAI/bge-small-en-v1.5")

# Hybrid search blend: weight of dense similarity vs sparse TF-IDF similarity.
# Both scores are min-max scaled before blending; dense carries the ranking and
# sparse breaks ties / rewards keyword hits, so dense keeps the larger weight.
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.7"))

# Analysis limits (keep a free 1-2 core host responsive).
MAX_REPO_BYTES = int(os.getenv("MAX_REPO_BYTES", str(120 * 1024 * 1024)))
MAX_ANALYSIS_UNITS = int(os.getenv("MAX_ANALYSIS_UNITS", "300"))
MAX_PROJECTION_UNITS = int(os.getenv("MAX_PROJECTION_UNITS", "200"))

# Characters of code fed to the embedding model per unit (speed vs context).
EMBED_CODE_CHARS = int(os.getenv("EMBED_CODE_CHARS", "600"))
EMBED_MAX_TOKENS = int(os.getenv("EMBED_MAX_TOKENS", "256"))
