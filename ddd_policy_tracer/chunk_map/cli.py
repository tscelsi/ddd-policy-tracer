"""Operator commands for building and opening the chunk map."""

from __future__ import annotations

import argparse
import logging
import os
import threading
import webbrowser
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from dotenv import load_dotenv

from ddd_policy_tracer.paths import DATA_DIR, ROOT_DIR
from ddd_policy_tracer.utils.logger import configure_logging

from .service_layer import ChunkMapExplorer
from .sqlite_corpus import SQLiteChunkCorpus
from .sqlite_map import SQLiteChunkMapStore
from .web import create_app

logger = logging.getLogger(__name__)


def run_chunk_map_cli(argv: Sequence[str], *, stdout: TextIO) -> int:
    """Build the chunk map, or open it, building it first when there is none."""
    load_dotenv(ROOT_DIR.parent / ".env", override=False)
    default_database = Path(os.environ.get("RAG_DATABASE_PATH", str(DATA_DIR / "new4.db")))
    parser = argparse.ArgumentParser(
        prog="ddd-policy-tracer chunk-map",
        description="Explore embedded chunks on a clustered map in the browser.",
    )
    parser.add_argument(
        "action",
        nargs="?",
        choices=["open", "build"],
        default="open",
        help="open the map (default), or rebuild it after chunks have changed",
    )
    parser.add_argument("--database", type=Path, default=default_database)
    parser.add_argument(
        "--map",
        type=Path,
        default=None,
        help="Map file (default: chunk_map.db beside the database)",
    )
    parser.add_argument(
        "--min-cluster-size",
        type=int,
        default=None,
        help="Smallest number of chunks that counts as a cluster (default: scales, up to 150)",
    )
    parser.add_argument("--port", type=int, default=5050)
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser tab")
    parser.add_argument("--frontend", default="http://localhost:3000", help="Front end address")
    args = parser.parse_args(list(argv))
    configure_logging("info")
    if not args.database.is_file():
        stdout.write(f"There is no chunk database at {args.database}\n")
        return 1

    corpus = SQLiteChunkCorpus(args.database)
    store = SQLiteChunkMapStore(
        args.map or args.database.with_name("chunk_map.db"),
        args.database,
    )
    if args.action == "build" or not store.exists():
        _build(corpus, store, args.min_cluster_size)
        if args.action == "build":
            stdout.write("Built the chunk map\n")
            return 0

    import uvicorn

    explorer = ChunkMapExplorer(
        store,
        corpus,
        _LazyQueryEmbedder(),
    )
    address = f"http://127.0.0.1:{args.port}"
    stdout.write(f"Chunk map: {address}\n")
    if not args.no_browser:
        threading.Timer(1, webbrowser.open, [address]).start()
    uvicorn.run(
        create_app(explorer, speech_url=f"{args.frontend.rstrip('/')}/speeches/"),
        host="127.0.0.1",
        port=args.port,
        log_level="warning",
    )
    return 0


def _build(
    corpus: SQLiteChunkCorpus,
    store: SQLiteChunkMapStore,
    min_cluster_size: int | None,
) -> None:
    """Lay out the current chunks and replace the saved map."""
    from .layout import build_chunk_map  # UMAP is slow to import and only needed here.

    logger.info("Reading embeddings")
    embedded = corpus.load_embedded()
    store.save(build_chunk_map(embedded, min_cluster_size=min_cluster_size), embedded.texts)


class _LazyQueryEmbedder:
    """Load the embedding model on the first search by meaning, not at startup."""

    def __init__(self) -> None:
        """Guard the first load, which concurrent searches would otherwise repeat."""
        self._lock = threading.Lock()

    def __call__(self, query: str) -> list[float]:
        """Embed a query the same way retrieval does."""
        with self._lock:
            from ddd_policy_tracer.enrichment.embedding import EmbeddingService

            vector = EmbeddingService.get_instance().embed_one(query, prompt_name="query")
        return [float(value) for value in vector]
