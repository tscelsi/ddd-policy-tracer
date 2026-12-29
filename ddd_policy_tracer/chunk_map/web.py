"""Serve the chunk map page and the small API behind it."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .service_layer import ChunkMapExplorer, RankedPoints

PAGE = Path(__file__).with_name("page.html")


class ReadRequest(BaseModel):
    """Name the points whose text is wanted."""

    points: Annotated[list[int], Field(max_length=200)]


def create_app(explorer: ChunkMapExplorer, *, speech_url: str) -> FastAPI:
    """Build the explorer; ``speech_url`` is where the front end shows a whole speech."""
    app = FastAPI(title="Chunk map")

    @app.get("/", include_in_schema=False)
    def read_page() -> FileResponse:
        """Return the single-page explorer."""
        return FileResponse(PAGE, media_type="text/html", headers={"cache-control": "no-cache"})

    @app.get("/api/map")
    def read_summary() -> dict[str, Any]:
        """Describe the map and its clusters."""
        return {**explorer.summary(), "speech_url": speech_url}

    @app.get("/api/points")
    def read_columns() -> Response:
        """Return every point as packed little-endian arrays."""
        return Response(explorer.columns(), media_type="application/octet-stream")

    @app.post("/api/chunks")
    def read_chunks(request: ReadRequest) -> list[dict[str, Any]]:
        """Return the text and context of the requested points."""
        return [
            {
                **asdict(item.chunk),
                "point": item.point,
                "previous_point": item.previous_point,
                "next_point": item.next_point,
            }
            for item in explorer.read(request.points)
        ]

    @app.get("/api/find/{chunk_id}")
    def find_chunk(chunk_id: str) -> dict[str, int]:
        """Return the point for a chunk identifier."""
        point = explorer.find_point(chunk_id)
        if point is None:
            raise HTTPException(status_code=404, detail="That chunk is not on the map.")
        return {"point": point}

    @app.get("/api/similar/{point}")
    def read_similar(
        point: int,
        limit: Annotated[int, Query(ge=1, le=4000)] = 200,
    ) -> RankedPoints:
        """Return the points closest in meaning to one point."""
        matches = explorer.similar(point, limit=limit)
        if matches is None:
            raise HTTPException(status_code=404, detail="That chunk is not on the map.")
        return matches

    @app.get("/api/search")
    def search(
        q: Annotated[str, Query(min_length=1, max_length=500)],
        mode: Literal["words", "meaning"] = "words",
        limit: Annotated[int, Query(ge=1, le=4000)] = 300,
    ) -> RankedPoints:
        """Search by the words in a chunk, or by meaning; only meaning needs a limit."""
        if mode == "words":
            return explorer.search_words(q)
        try:
            return explorer.search_meaning(q, limit=limit)
        except OSError as exc:  # The embedding model could not be loaded.
            raise HTTPException(
                status_code=503,
                detail="The embedding model could not be loaded, so only word search works.",
            ) from exc

    return app
