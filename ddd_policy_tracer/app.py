"""Main application entry point for the Policy Tracer API, built with FastAPI."""

import asyncio
import logging
import os
import sqlite3
from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI

from ddd_policy_tracer.api.claims import router as claims_router
from ddd_policy_tracer.api.completion import router as completion_router
from ddd_policy_tracer.api.explore import router as explore_router
from ddd_policy_tracer.completion._evaluation.query_variants import (
    OllamaQueryVariantDrafter,
    OpenAIQueryVariantDrafter,
    QueryVariantDrafter,
)
from ddd_policy_tracer.completion.claim_search.reading import RuleBasedQuestionReader
from ddd_policy_tracer.completion.claim_search.service_layer import ClaimSearchService
from ddd_policy_tracer.completion.claim_search.sqlite_claims import SQLiteClaimIndex
from ddd_policy_tracer.completion.filtering.catalog_names import (
    CatalogBillStrategy,
    CatalogSpeakerStrategy,
)
from ddd_policy_tracer.completion.filtering.clarification import ClarificationStrategy
from ddd_policy_tracer.completion.filtering.composite_extractor import (
    CompositeMetadataFilterExtractor,
    FieldExtractionStrategy,
    FirstAnswerStrategy,
)
from ddd_policy_tracer.completion.filtering.followups import FollowUpExtractor
from ddd_policy_tracer.completion.filtering.lanes import EvidenceLaneStrategy
from ddd_policy_tracer.completion.filtering.metadata_filter_extractor import (
    AbstractMetadataFilterExtractor,
    MetadataFilterExtractorConfig,
    OllamaMetadataFilterExtractor,
    OpenAIMetadataFilterExtractor,
)
from ddd_policy_tracer.completion.filtering.resolvers import (
    BillNameResolver,
    TalkerNameResolver,
)
from ddd_policy_tracer.completion.filtering.resolvers.resolver_manager import ResolverManager
from ddd_policy_tracer.completion.filtering.rule_based_dates import RuleBasedDateStrategy
from ddd_policy_tracer.completion.filtering.rule_based_roles import (
    DocumentReferenceStrategy,
    PageRoleStrategy,
    UnsupportedFilterStrategy,
)
from ddd_policy_tracer.completion.filtering.small_model_dates import OllamaDateStrategy
from ddd_policy_tracer.completion.retrieval.sqlite_explorer import (
    SQLitePageContextCatalog,
    SQLiteSpeechExplorer,
)
from ddd_policy_tracer.completion.retrieval.sqlite_retrieval import SQLiteHybridRetriever
from ddd_policy_tracer.completion.service_layer import RagCompletionService
from ddd_policy_tracer.completion.synthesis.answer_synthesizer import (
    AnswerSynthesizer,
)
from ddd_policy_tracer.completion.synthesis.generators.base_generator import AbstractAnswerGenerator
from ddd_policy_tracer.completion.synthesis.generators.ollama_generator import (
    OllamaAnswerGenerator,
    OllamaAnswerGeneratorConfig,
)
from ddd_policy_tracer.completion.synthesis.generators.openai_generator import (
    OpenAIAnswerGenerator,
    OpenAIAnswerGeneratorConfig,
)
from ddd_policy_tracer.enrichment.chunking.adapters import SQLiteDocumentChunkRepository
from ddd_policy_tracer.enrichment.embedding import EmbeddingService
from ddd_policy_tracer.ingestion.hansard.bill_repository import SQLiteBillRepository
from ddd_policy_tracer.ingestion.hansard.models import Bill, Talker
from ddd_policy_tracer.ingestion.hansard.talker_repository import SQLiteTalkerRepository
from ddd_policy_tracer.paths import DATA_DIR
from ddd_policy_tracer.utils.db_manager import DbManager, get_db_async

logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

ENV_FILE = Path(__file__).resolve().parents[1] / ".env"


def load_app_environment(env_file: Path = ENV_FILE) -> None:
    """Load local app settings without overriding explicitly configured environment values."""
    load_dotenv(dotenv_path=env_file, override=False)


def create_answer_generator() -> AbstractAnswerGenerator:
    """Build the configured local or hosted answer-generation adapter."""
    provider = os.environ.get("RAG_ANSWER_GENERATOR", "ollama").strip().lower()
    if provider == "ollama":
        return OllamaAnswerGenerator(
            OllamaAnswerGeneratorConfig(
                model=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
                host=os.environ.get("OLLAMA_HOST"),
            ),
        )
    if provider == "openai":
        return OpenAIAnswerGenerator(
            OpenAIAnswerGeneratorConfig(
                model=os.environ.get("OPENAI_MODEL", "gpt-6-luna"),
            ),
        )
    raise ValueError("RAG_ANSWER_GENERATOR must be either 'ollama' or 'openai'")


def create_query_variant_drafter() -> QueryVariantDrafter:
    """Build the query-review drafter with the application's configured provider and model."""
    provider = os.environ.get("RAG_ANSWER_GENERATOR", "ollama").strip().lower()
    if provider == "ollama":
        return OllamaQueryVariantDrafter(
            model=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
            host=os.environ.get("OLLAMA_HOST"),
        )
    if provider == "openai":
        return OpenAIQueryVariantDrafter(
            model=os.environ.get("OPENAI_MODEL", "gpt-6-luna"),
        )
    raise ValueError("RAG_ANSWER_GENERATOR must be either 'ollama' or 'openai'")


def create_metadata_filter_extractor(
    talkers: Sequence[Talker] = (),
    bills: Sequence[Bill] = (),
    *,
    corpus_start: date | None = None,
) -> AbstractMetadataFilterExtractor:
    """Build the metadata extractor from per-filter strategies, with the LLM as a fallback.

    - Speakers and bills: matching against the talker and bill catalogs
      (RAG_METADATA_NAMES=catalog, the default; "llm" turns it off). An empty
      catalog leaves that field to the LLM. With both catalogs and rule dates,
      comparisons and chronologies become evidence lanes, clarification
      questions are asked by rules, and follow-ups apply their correction to the
      earlier filters.
    - Dates: rules, then a small Ollama model for the questions the rules defer on
      (RAG_METADATA_DATES=rules+small, the default; "rules" for rules alone, "llm"
      to turn it off). OLLAMA_DATES_MODEL picks the model (default qwen2.5:3b).
    - Unsupported filters, source and seed speeches, and page and passage roles:
      rules (RAG_METADATA_ROLES=rules, the default; "llm" turns them off).

    The LLM answers only what these leave out or defer on
    (RAG_METADATA_FALLBACK=llm, the default); with RAG_METADATA_FALLBACK=none no
    LLM is called and deferred filters stay empty.
    """
    fallback_mode = os.environ.get("RAG_METADATA_FALLBACK", "llm").strip().lower()
    if fallback_mode not in {"llm", "none"}:
        raise ValueError("RAG_METADATA_FALLBACK must be 'llm' or 'none'")
    llm = create_llm_metadata_filter_extractor() if fallback_mode == "llm" else None
    names_on = os.environ.get("RAG_METADATA_NAMES", "catalog").strip().lower() != "llm"
    speakers = CatalogSpeakerStrategy(talkers) if names_on and talkers else None
    bill_strategy = CatalogBillStrategy(bills) if names_on and bills else None
    dates = create_date_strategy(corpus_start)
    strategies: list[FieldExtractionStrategy] = []
    if speakers is not None and dates is not None:
        rules = RuleBasedDateStrategy(corpus_start=corpus_start)
        strategies.append(EvidenceLaneStrategy(speakers, dates, rules=rules))
    else:
        strategies.extend(strategy for strategy in (speakers, dates) if strategy is not None)
    if bill_strategy is not None:
        strategies.append(bill_strategy)
    if speakers is not None and bill_strategy is not None:
        strategies.append(ClarificationStrategy(speakers, bill_strategy))
    if os.environ.get("RAG_METADATA_ROLES", "rules").strip().lower() != "llm":
        strategies.extend(
            [UnsupportedFilterStrategy(), DocumentReferenceStrategy(), PageRoleStrategy()],
        )
    if not strategies:
        if llm is None:
            raise ValueError("RAG_METADATA_FALLBACK=none needs at least one rule strategy")
        return llm
    logger.info(
        "Metadata filters from %s; fallback: %s",
        ", ".join(strategy.name for strategy in strategies),
        fallback_mode,
    )
    composite = CompositeMetadataFilterExtractor(strategies, fallback=llm)
    if speakers is None or bill_strategy is None or dates is None:
        return composite
    return FollowUpExtractor(
        composite,
        speakers,
        bill_strategy,
        dates=RuleBasedDateStrategy(corpus_start=corpus_start),
        fallback=llm,
    )


def create_date_strategy(corpus_start: date | None = None) -> FieldExtractionStrategy | None:
    """Build the configured date strategy, or None to leave dates to the LLM."""
    mode = os.environ.get("RAG_METADATA_DATES", "rules+small").strip().lower()
    if mode == "llm":
        return None
    rules = RuleBasedDateStrategy(corpus_start=corpus_start)
    if mode == "rules":
        return rules
    if mode != "rules+small":
        raise ValueError("RAG_METADATA_DATES must be 'rules+small', 'rules' or 'llm'")
    small = OllamaDateStrategy(
        os.environ.get("OLLAMA_DATES_MODEL", "qwen2.5:3b"),
        host=os.environ.get("OLLAMA_HOST"),
        defer_on_error=True,
    )
    return FirstAnswerStrategy([rules, small])


def load_corpus_start(database_path: Path) -> date | None:
    """Return the first sitting date with speeches, or None if it cannot be read."""
    try:
        with sqlite3.connect(f"file:{database_path}?mode=ro", uri=True) as connection:
            row = connection.execute(
                "SELECT MIN(date) FROM hansard_speech_parts WHERE type = 'speech'",
            ).fetchone()
        return date.fromisoformat(str(row[0])[:10]) if row and row[0] else None
    except (sqlite3.Error, ValueError):
        logger.warning("Could not read the corpus start date from %s", database_path)
        return None


def create_llm_metadata_filter_extractor() -> (
    OllamaMetadataFilterExtractor | OpenAIMetadataFilterExtractor
):
    """Build the LLM metadata extractor with the configured answer-generation provider."""
    provider = os.environ.get("RAG_ANSWER_GENERATOR", "ollama").strip().lower()
    if provider == "ollama":
        config = MetadataFilterExtractorConfig(
            model=os.environ.get("OLLAMA_MODEL", "llama3.1:8b"),
            host=os.environ.get("OLLAMA_HOST"),
        )
        return OllamaMetadataFilterExtractor(config)
    if provider == "openai":
        config = MetadataFilterExtractorConfig(
            model=os.environ.get("OPENAI_MODEL", "gpt-6-luna"),
            temperature=1.0,
        )
        return OpenAIMetadataFilterExtractor(config)
    raise ValueError("RAG_ANSWER_GENERATOR must be either 'ollama' or 'openai'")


async def load_name_catalogs(
    talker_repository: SQLiteTalkerRepository,
    bill_repository: SQLiteBillRepository,
) -> tuple[list[Talker], list[Bill]]:
    """Load the talker and bill catalogs, or empty ones if the database lacks them."""
    try:
        return await talker_repository.list_talkers(), await bill_repository.list_bills()
    except Exception:
        logger.exception("Could not load talker and bill catalogs; using the LLM for names")
        return [], []


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[dict[str, object], None]:
    """Load shared retrieval and generation resources for the application lifetime."""
    load_app_environment()
    embed_service = EmbeddingService.get_instance()
    database_path = Path(os.environ.get("RAG_DATABASE_PATH", str(DATA_DIR / "new4.db")))
    database_manager = DbManager(db_path=str(database_path))
    database_connection = None
    retriever = None
    app_started = False
    try:
        if await asyncio.to_thread(database_path.is_file):
            database_connection = await database_manager.get_db()
            await SQLiteDocumentChunkRepository(database_manager).init()
        retriever = SQLiteHybridRetriever(database_path)
        speech_explorer = SQLiteSpeechExplorer(database_path)
        talker_repository = SQLiteTalkerRepository(database_path)
        # Bills come from the SQLite database the Hansard pipeline writes, so bills
        # ingested by `hansard run` (or backfilled by `hansard save-parts`) resolve.
        bill_repository = SQLiteBillRepository(database_path)
        talkers, bills = await load_name_catalogs(talker_repository, bill_repository)
        corpus_start = await asyncio.to_thread(load_corpus_start, database_path)
        resolver_manager = ResolverManager(
            resolvers=[
                TalkerNameResolver(talker_repository),
                BillNameResolver(bill_repository),
            ],
        )
        completion_service = RagCompletionService(
            retriever=retriever,
            embedding_service=embed_service,
            synthesizer=AnswerSynthesizer(create_answer_generator()),
            metadata_filter_extractor=create_metadata_filter_extractor(
                talkers,
                bills,
                corpus_start=corpus_start,
            ),
            resolver_manager=resolver_manager,
            page_context_catalog=SQLitePageContextCatalog(database_path),
        )
        claim_search_service = ClaimSearchService(
            index=SQLiteClaimIndex(database_path),
            embedding_service=embed_service,
            reader=RuleBasedQuestionReader(talkers, corpus_start=corpus_start),
        )
        app_started = True
        yield {
            "claim_search_service": claim_search_service,
            "embed_service": embed_service,
            "rag_completion_service": completion_service,
            "speech_explorer": speech_explorer,
        }
    finally:
        if retriever is not None:
            retriever.close()
        if database_connection is not None:
            await database_connection.close()
        if app_started:
            conn = await get_db_async()
            await conn.close()


app = FastAPI(
    title="Policy Tracer API",
    lifespan=lifespan,
    docs_url="/api/docs",
    redoc_url="/api/redoc",
)


app.include_router(completion_router, prefix="/api")
app.include_router(explore_router, prefix="/api")
app.include_router(claims_router, prefix="/api")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, port=5000)
