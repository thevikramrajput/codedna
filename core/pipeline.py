"""
CodeDNA Pipeline
================
Everything the Streamlit app needs to turn a public GitHub URL into an
analysis result, kept out of the UI module so it can be run headless
(tests, smoke checks) as well as from the page.

No git binary required: the repo is fetched as a tarball from codeload.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import shutil
import tarfile
import tempfile
from typing import Any, Callable, Dict, List, Optional, Tuple

import requests

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import config
from core.parser import CodeParser, CodeUnit

logger = logging.getLogger(__name__)

GITHUB_URL_RE = re.compile(
    r"^https?://(?:www\.)?github\.com/(?P<owner>[A-Za-z0-9_.-]+)/(?P<repo>[A-Za-z0-9_.-]+?)(?:\.git)?/?$"
)
USER_AGENT = "CodeDNA/1.0 (+https://github.com/thevikramrajput/codedna)"
_BRANCH_CACHE: Dict[str, str] = {}
_SEEDED = {"done": False}

STEPS = {
    "clone": "📥 Fetching repository...",
    "parse": "🔍 Parsing source files...",
    "embed": "🧠 Generating AI embeddings...",
    "index": "📦 Building vector index...",
    "health": "🏥 Running health diagnostics...",
    "genome": "📈 Building genome map...",
    "done": "✅ Analysis complete!",
}


def parse_repo_url(url: str) -> Tuple[str, str]:
    """Return (owner, repo) for a public GitHub URL."""
    match = GITHUB_URL_RE.match((url or "").strip())
    if not match:
        raise ValueError(
            "Enter a public GitHub repository URL, for example "
            "https://github.com/pallets/flask"
        )
    owner = match.group("owner")
    repo = match.group("repo")
    if owner.lower() in {"orgs", "topics", "search", "collections"}:
        raise ValueError("That link is not a repository. Paste the repo's own URL.")
    return owner, repo


def repo_name(url: str) -> str:
    try:
        owner, repo = parse_repo_url(url)
        return f"{owner}/{repo}"
    except ValueError:
        return url


def _default_branch(owner: str, repo: str) -> Optional[str]:
    key = f"{owner}/{repo}".lower()
    if key in _BRANCH_CACHE:
        return _BRANCH_CACHE[key]
    try:
        response = requests.get(
            f"https://api.github.com/repos/{owner}/{repo}",
            headers={"User-Agent": USER_AGENT, "Accept": "application/vnd.github+json"},
            timeout=10,
        )
    except requests.RequestException as exc:
        logger.warning("Branch lookup failed: %s", exc)
        return None
    if response.status_code == 404:
        raise ValueError(f"Repository {owner}/{repo} was not found, or it is private.")
    if response.status_code != 200:
        logger.warning("Branch lookup returned HTTP %s", response.status_code)
        return None
    branch = response.json().get("default_branch") or "main"
    _BRANCH_CACHE[key] = branch
    return branch


def fetch_repo(url: str, dest: Optional[str] = None) -> str:
    """Download a public repo tarball and return the extracted directory."""
    owner, repo = parse_repo_url(url)
    key = f"{owner}/{repo}".lower()
    root = dest or os.path.join(
        tempfile.gettempdir(), "codedna_" + re.sub(r"[^a-z0-9]+", "_", key)[:40]
    )
    if os.path.exists(root):
        shutil.rmtree(root, ignore_errors=True)
    os.makedirs(root, exist_ok=True)

    # "HEAD" resolves to the default branch without an API call, which keeps us
    # clear of GitHub's unauthenticated rate limit on shared host IPs.
    branches = ["HEAD"]
    for branch in ("main", "master"):
        if branch not in branches:
            branches.append(branch)

    last_error: Optional[Exception] = None
    payload: Optional[bytes] = None
    for branch in branches:
        tarball_url = (
            f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/{branch}"
        )
        try:
            with requests.get(
                tarball_url,
                headers={"User-Agent": USER_AGENT},
                timeout=60,
                stream=True,
            ) as response:
                if response.status_code == 404:
                    last_error = ValueError(f"Branch '{branch}' not found for {owner}/{repo}")
                    continue
                response.raise_for_status()
                buffer = io.BytesIO()
                size = 0
                for chunk in response.iter_content(chunk_size=1 << 16):
                    size += len(chunk)
                    if size > config.MAX_REPO_BYTES:
                        raise ValueError(
                            f"Repository is larger than {config.MAX_REPO_BYTES // (1024 * 1024)} MB. "
                            "Try a smaller repo."
                        )
                    buffer.write(chunk)
                payload = buffer.getvalue()
                break
        except ValueError:
            raise
        except requests.RequestException as exc:
            last_error = exc

    if payload is None:
        fallback = _default_branch(owner, repo)
        if fallback and fallback not in branches:
            tarball_url = (
                f"https://codeload.github.com/{owner}/{repo}/tar.gz/refs/heads/{fallback}"
            )
            try:
                response = requests.get(
                    tarball_url, headers={"User-Agent": USER_AGENT}, timeout=60
                )
                if response.status_code == 200:
                    payload = response.content
            except requests.RequestException as exc:
                last_error = exc
    if payload is None:
        raise ValueError(f"Could not download {owner}/{repo}: {last_error}")

    extracted = 0
    with tarfile.open(fileobj=io.BytesIO(payload), mode="r:gz") as archive:
        members = []
        for member in archive.getmembers():
            name = member.name
            if name.startswith("/") or ".." in name.split("/"):
                continue
            if not member.isfile():
                continue
            if member.size and extracted + member.size > config.MAX_REPO_BYTES * 2:
                break
            extracted += member.size or 0
            members.append(member)
        archive.extractall(root, members=members)

    entries = [os.path.join(root, name) for name in os.listdir(root)]
    directories = [path for path in entries if os.path.isdir(path)]
    if len(directories) == 1:
        return directories[0]
    return root


# Directories and file names that hold tests, docs or sample code. They are
# excluded from the analysis: on a real repo they are half the files, they match
# search keywords hard (a "DigestAuth" search returned test_digest_auth_with_200
# above the DigestAuth class), and they skew the health score.
EXCLUDED_DIRS = {
    "test", "tests", "testing", "docs", "doc", "examples", "example",
    "benchmark", "benchmarks", "vendor", "node_modules", "site-packages",
}
EXCLUDED_FILE_RE = re.compile(
    r"(^test_.*\.py$|_test\.py$|^conftest\.py$|\.test\.[jt]sx?$|\.spec\.[jt]sx?$|Test\.java$)"
)


def is_test_or_doc_path(file_path: str) -> bool:
    parts = (file_path or "").replace("\\", "/").split("/")
    if any(part.lower() in EXCLUDED_DIRS for part in parts[:-1]):
        return True
    return bool(parts and EXCLUDED_FILE_RE.search(parts[-1]))


def source_units(units: List[CodeUnit]) -> List[CodeUnit]:
    return [unit for unit in units if not is_test_or_doc_path(unit.file_path)]


def spread_units(units: List[CodeUnit], cap: int) -> List[CodeUnit]:
    """
    Pick `cap` units spread across the repo's files.

    Taking the first N units in file order covers only the alphabetically first
    files, so on a large repo semantic search never sees whole packages (auth
    code that sits late in the tree, and anything under tests/ or docs/, was
    always dropped). Round-robin over files keeps the same unit budget while
    covering the whole tree.
    """
    by_file: Dict[str, List[CodeUnit]] = {}
    for unit in sorted(units, key=lambda u: (u.file_path, u.start_line)):
        by_file.setdefault(unit.file_path, []).append(unit)
    picked: List[CodeUnit] = []
    depth = 0
    while len(picked) < cap:
        added = False
        for group in by_file.values():
            if depth < len(group):
                picked.append(group[depth])
                added = True
                if len(picked) >= cap:
                    break
        if not added:
            break
        depth += 1
    return picked


def build_embedder():
    """Embedding backend: fastembed (ONNX) by default, sentence-transformers if asked."""
    backend = (getattr(config, "EMBEDDING_BACKEND", "fastembed") or "fastembed").lower()
    if backend == "fastembed":
        try:
            from core.fastembedder import FastEmbedder

            return FastEmbedder()
        except Exception as exc:
            logger.warning("fastembed unavailable (%s); trying sentence-transformers", exc)
    from core.embedder import CodeEmbedder

    return CodeEmbedder()


def ensure_antipatterns(indexer, embedder) -> int:
    """Seed the curated anti-pattern library into the vector index once per process."""
    if _SEEDED["done"]:
        return 0
    patterns_file = os.path.join(config.PATTERNS_DIR, "anti_patterns.json")
    if not os.path.exists(patterns_file):
        logger.warning("Anti-pattern library missing at %s", patterns_file)
        return 0
    with open(patterns_file, "r", encoding="utf-8") as handle:
        patterns = json.load(handle)
    count = indexer.upsert_antipatterns(patterns)
    _SEEDED["done"] = True
    return count


def analyze_repo(url: str, progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    """Run the full CodeDNA analysis for a public GitHub repo URL."""
    from core.sparse import SparseVectorGenerator
    from core.local_backend import build_backend
    from core.analyzer import CodeHealthAnalyzer
    from core.evolution import EvolutionTracker

    def step(name: str) -> None:
        if progress:
            progress(name)

    result: Dict[str, Any] = {"name": repo_name(url), "truncated": False}

    step("clone")
    result["path"] = fetch_repo(url)

    step("parse")
    units = CodeParser().parse_directory(result["path"], recursive=True)
    if not units:
        raise ValueError("No Python, JavaScript or Java code found in that repository.")
    units = source_units(units)
    if not units:
        raise ValueError(
            "That repository only holds tests, docs or examples, so there is no source code to analyze."
        )
    if len(units) > config.MAX_ANALYSIS_UNITS:
        units = spread_units(units, config.MAX_ANALYSIS_UNITS)
        result["truncated"] = True
        logger.info("Truncated analysis to %s code units", config.MAX_ANALYSIS_UNITS)
    result["units"] = units

    languages: Dict[str, int] = {}
    unit_types: Dict[str, int] = {}
    total_loc = 0
    total_complexity = 0
    for unit in units:
        languages[unit.language] = languages.get(unit.language, 0) + 1
        unit_types[unit.unit_type] = unit_types.get(unit.unit_type, 0) + 1
        total_loc += unit.loc
        total_complexity += unit.complexity
    result.update(
        lc=languages,
        tc=unit_types,
        loc=total_loc,
        cx=round(total_complexity / len(units), 1),
    )

    step("embed")
    embedder = build_embedder()
    sparse_gen = SparseVectorGenerator()
    if len(units) > 5:
        sparse_gen.fit(units)

    step("index")
    indexer, searcher = build_backend(embedder, sparse_gen)
    indexer.setup_indexes()
    ensure_antipatterns(indexer, embedder)
    result["ir"] = indexer.index_codebase(units)

    step("health")
    result["health"] = CodeHealthAnalyzer(searcher=searcher).analyze_codebase(units)

    step("genome")
    try:
        sample = units
        if len(sample) > config.MAX_PROJECTION_UNITS:
            stride = max(1, len(sample) // config.MAX_PROJECTION_UNITS)
            sample = sample[::stride][: config.MAX_PROJECTION_UNITS]
        if len(sample) >= 5:
            dense = indexer.store.get_index(config.DENSE_INDEX_NAME)
            vectors = (
                [dense.vector_for(unit.id) for unit in sample] if dense is not None else None
            )
            if vectors and all(v is not None for v in vectors):
                result["evo"] = EvolutionTracker(embedder=embedder).get_embedding_projections(
                    sample, method="tsne", embeddings=vectors
                )
            else:
                result["evo"] = EvolutionTracker(embedder=embedder).get_embedding_projections(
                    sample, method="tsne"
                )
        else:
            result["evo"] = None
    except Exception as exc:
        logger.warning("Genome map skipped: %s", exc)
        result["evo"] = None

    result["embedder"] = embedder
    result["searcher"] = searcher
    result["indexer"] = indexer
    step("done")
    return result
