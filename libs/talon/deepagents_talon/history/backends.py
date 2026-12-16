"""Environment-selected history Stores with owned, bounded startup lifecycles."""

from __future__ import annotations

import asyncio
import logging
import re
from contextlib import AbstractAsyncContextManager, AsyncExitStack, asynccontextmanager
from importlib.metadata import EntryPoint, entry_points
from typing import TYPE_CHECKING, cast
from urllib.parse import urlsplit

import aiosqlite
from langgraph.store.base import BaseStore, PutOp, SearchOp
from langgraph.store.sqlite.aio import AsyncSqliteStore

from deepagents_talon._errors import TalonConfigError
from deepagents_talon.history.archive import StoreConversationArchive
from deepagents_talon.history.embeddings import (
    EMBEDDING_CACHE,
    QUERY_EMBEDDING,
    open_profile,
)
from deepagents_talon.history.records import finish, load_driver, number
from deepagents_talon.history.vectors import HistoryVectorIndex

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Iterable, Iterator, Sequence
    from types import ModuleType

    from langchain_core.embeddings import Embeddings
    from langgraph.store.base import IndexConfig, Op, Result, TTLConfig
    from langgraph.store.postgres.aio import AsyncPostgresStore
    from langgraph.store.sqlite.base import SqliteIndexConfig
    from psycopg import sql

    from deepagents_talon.config import TalonConfig
    from deepagents_talon.history.profiles import EmbeddingProfile

logger = logging.getLogger(__name__)
_ERASE_BATCH = 96
_PROGRESS_SECONDS = 5
_STARTUP_TIMEOUT = 15
# Atlas index creation legitimately outlasts connection setup, so it is budgeted
# separately rather than squeezed into the shared startup deadline.
_AUTO_INDEX_TIMEOUT = 60
_MAX_HNSW_DIMS = 2000
type StoreFactory = Callable[[str], AbstractAsyncContextManager[BaseStore]]


@asynccontextmanager
async def open_history(config: TalonConfig) -> AsyncGenerator[StoreConversationArchive]:
    """Open URI-selected history, defaulting to local SQLite.

    Args:
        config: Host configuration containing the optional history URI.
    """
    uri = config.history_uri or config.checkpoint_path.as_uri()
    scheme = _backend_scheme(uri)
    if (
        config.history_vector_search
        and config.history_embedding_profile.adapter == "atlas"
        and scheme != "mongodb"
    ):
        msg = "Atlas server-side embeddings require a MongoDB history backend"
        raise TalonConfigError(msg)
    async with _history_store(config, uri, scheme) as metadata, AsyncExitStack() as stack:
        archive = StoreConversationArchive(metadata, namespace=("talon", config.assistant_id))
        try:
            generation = await prepare_generation(config, archive)
        except TalonConfigError:
            raise
        except Exception:  # noqa: BLE001  # Metadata errors may include URI credentials.
            msg = "Could not initialize history archive; check permissions and storage format"
            raise TalonConfigError(msg) from None
        profile = await stack.enter_async_context(open_profile(config))
        vectors = (
            await stack.enter_async_context(vector_backend(config, profile, generation))
            if generation is not None
            else None
        )
        archive = StoreConversationArchive(
            metadata,
            namespace=("talon", config.assistant_id),
            vector_store=vectors,
            vector_search=config.history_vector_search,
            embedding_profile=profile,
            search_visibility="unknown" if scheme == "mongodb" else "immediate",
        )
        try:
            async with asyncio.timeout(_STARTUP_TIMEOUT):
                await stack.enter_async_context(archive.open())
        except Exception:  # noqa: BLE001  # Driver errors may contain credentials.
            msg = "Could not initialize history archive; check permissions and storage format"
            raise TalonConfigError(msg) from None
        yield archive


def _metadata_plugin(uri: str, scheme: str) -> AbstractAsyncContextManager[BaseStore]:
    plugins = entry_points(group="deepagents_talon.history_backends", name=scheme)
    if len(plugins) == 1:
        return _plugin_store(next(iter(plugins)), uri)
    msg = (
        "DEEPAGENTS_TALON_HISTORY_URI requires a built-in backend or exactly one "
        "installed deepagents_talon.history_backends entry point for its scheme"
    )
    raise TalonConfigError(msg)


@asynccontextmanager
async def _plugin_store(plugin: EntryPoint, uri: str) -> AsyncGenerator[BaseStore]:
    async with AsyncExitStack() as stack:
        try:
            async with asyncio.timeout(_STARTUP_TIMEOUT):
                factory = cast("StoreFactory", plugin.load())
                store = await stack.enter_async_context(factory(uri))
        except Exception:  # noqa: BLE001  # Plugin errors may contain URI credentials.
            msg = "Could not initialize history plugin; check its installation and configuration"
            raise TalonConfigError(msg) from None
        yield store


def _validate_remote_uri(uri: str) -> None:
    parsed = urlsplit(uri)
    if not parsed.hostname or not parsed.path.strip("/"):
        msg = "DEEPAGENTS_TALON_HISTORY_URI requires a host and database name for this backend"
        raise TalonConfigError(msg)


@asynccontextmanager
async def _sqlite_store(uri: str) -> AsyncGenerator[BaseStore]:
    parsed = urlsplit(uri)
    if parsed.netloc or not parsed.path or parsed.path == "/":
        msg = "DEEPAGENTS_TALON_HISTORY_URI requires a SQLite file path without a host"
        raise TalonConfigError(msg)
    connection = "file:" + uri.split(":", 1)[1]
    async with AsyncExitStack() as stack:
        try:
            async with asyncio.timeout(_STARTUP_TIMEOUT):
                conn = aiosqlite.connect(connection, uri=True, isolation_level=None)
                # Failed __aenter__ queues shutdown without waiting for its worker.
                worker = conn._thread  # noqa: SLF001  # aiosqlite has no public join API.
                stack.push_async_callback(asyncio.to_thread, worker.join)
                await stack.enter_async_context(conn)
                store = AsyncSqliteStore(conn)
                stack.push_async_callback(_stop_dispatcher, store)
                await store.setup()
        except Exception:  # noqa: BLE001  # SQLite errors may contain sensitive connection details.
            msg = "Could not initialize SQLite history; check the URI, path, and permissions"
            raise TalonConfigError(msg) from None
        yield store


def _driver(module: str, extra: str) -> ModuleType:
    return load_driver(module, extra, "History backend requires")


@asynccontextmanager
async def _postgres_store(
    uri: str, *, index: IndexConfig | None = None, generation: str = ""
) -> AsyncGenerator[BaseStore]:
    _validate_remote_uri(uri)
    driver = _driver("langgraph.store.postgres.aio", "postgres")
    async with AsyncExitStack() as stack:
        try:
            async with asyncio.timeout(_STARTUP_TIMEOUT):
                store = await stack.enter_async_context(
                    driver.AsyncPostgresStore.from_conn_string(uri, index=index)
                )
                stack.push_async_callback(_stop_dispatcher, store)
                if index is not None and index["dims"] > _MAX_HNSW_DIMS:
                    store.index_config["ann_index_config"] = {"kind": "flat"}
                if generation:
                    await _setup_generation(store, generation)
                await store.setup()
        except Exception:  # noqa: BLE001  # Driver startup errors may contain URI credentials.
            msg = "Could not initialize PostgreSQL history; check the URI, server, and permissions"
            raise TalonConfigError(msg) from None
        yield cast("BaseStore", store)


async def _stop_dispatcher(store: BaseStore) -> None:
    # AsyncBatchedBaseStore has no public dispatcher shutdown API.
    task = getattr(store, "_task", None)
    if isinstance(task, asyncio.Task):
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


@asynccontextmanager
async def _mongodb_store(
    uri: str,
    *,
    index: IndexConfig | None = None,
    collection: str = "talon_history",
    profile: EmbeddingProfile | None = None,
) -> AsyncGenerator[BaseStore]:
    _validate_remote_uri(uri)
    driver = _driver("langgraph.store.mongodb", "mongodb")
    pymongo = _driver("pymongo", "mongodb")
    async with AsyncExitStack() as stack:
        try:
            # `finish()` deliberately runs to completion, so this deadline bounds
            # connection setup and teardown around the store build rather than
            # interrupting it; `auto_index_timeout` is what bounds the build itself.
            async with asyncio.timeout(_STARTUP_TIMEOUT + _AUTO_INDEX_TIMEOUT):
                client = pymongo.MongoClient(
                    uri,
                    connect=False,
                    serverSelectionTimeoutMS=10000,
                    connectTimeoutMS=10000,
                    socketTimeoutMS=10000,
                    readPreference="primary",
                    w="majority",
                )
                stack.push_async_callback(asyncio.to_thread, client.close)
                target = client.get_default_database()[collection]
                config = (
                    driver.create_vector_index_config(
                        embed=index["embed"],
                        dims=-1 if profile and not profile.client_side else index["dims"],
                        fields=["text"],
                        relevance_score_fn=None
                        if profile and not profile.client_side
                        else "cosine",
                        embedding_key="embedding",
                    )
                    if index is not None
                    else None
                )
                store = await finish(
                    asyncio.to_thread(
                        driver.MongoDBStore,
                        target,
                        index_config=config,
                        auto_index_timeout=_AUTO_INDEX_TIMEOUT,
                        query_model=profile.query_model or None if profile else None,
                    )
                )
                stack.push_async_callback(_stop_dispatcher, store)
        except Exception:  # noqa: BLE001  # Driver startup errors may contain URI credentials.
            msg = "Could not initialize MongoDB history; check the URI, server, and permissions"
            raise TalonConfigError(msg) from None
        yield cast("BaseStore", store)


_SCHEME_ALIASES = {"file": "sqlite", "mongodb+srv": "mongodb", "postgres": "postgresql"}


def _backend_scheme(uri: str) -> str:
    scheme = urlsplit(uri).scheme
    return _SCHEME_ALIASES.get(scheme, scheme)


def _history_store(
    config: TalonConfig,
    uri: str,
    scheme: str,
    *,
    generation: str | None = None,
    profile: EmbeddingProfile | None = None,
) -> AbstractAsyncContextManager[BaseStore]:
    """Select the metadata store for `None` or the vector store for a generation."""
    index = profile.index if profile is not None else None
    if scheme == "sqlite":
        if generation is None:
            return _sqlite_store(uri)
        return sqlite_store(config, profile=profile, generation=generation)
    if scheme == "postgresql":
        return _postgres_store(uri, index=index, generation=generation or "")
    if scheme == "mongodb":
        collection = "talon_history" if generation is None else "talon_history_vectors"
        if generation:
            collection += f"_{generation}"
        return _mongodb_store(uri, index=index, collection=collection, profile=profile)
    if generation is None:
        return _metadata_plugin(uri, scheme)
    return _plugin_vectors(uri, index, generation)


async def prepare_generation(config: TalonConfig, archive: StoreConversationArchive) -> str | None:
    """Reject incompatible indexes before opening a model or starting any indexing."""
    async with asyncio.timeout(15), archive.records.access():
        root = await archive.records.root()
        await archive.records.commit([("root", root)])
    generation = str(root.get("embedding_generation", ""))
    if generation and re.fullmatch(r"[a-f0-9]{64}", generation) is None:
        msg = "Invalid history vector generation"
        raise TalonConfigError(msg)
    if not config.history_vector_search:
        return generation if root["vectors"] else None
    fingerprint = config.history_embedding_profile.fingerprint
    if root["vectors"] and (
        root.get("embedding_fingerprint") != fingerprint or root.get("reindexing")
    ):
        if not config.history_reindex:
            msg = (
                "History embedding profile changed or is missing; restore the original profile "
                "or set DEEPAGENTS_TALON_HISTORY_REINDEX=1 to rebuild vectors "
                "without deleting transcripts"
            )
            raise TalonConfigError(msg)
        async with asyncio.timeout(15), archive.records.access():
            await archive.records.commit([("root", {**root, "reindexing": True})])
        async with vector_backend(config, None, generation) as old:
            await _erase_vectors(archive, old)
        root = await archive.records.root()
        root = {
            **root,
            "indexed": 0,
            "reindex_cursor": 0,
            "reindexing": False,
            "semantic_cleanup_end": 0,
        }
    async with asyncio.timeout(15), archive.records.access():
        await archive.records.commit(
            [
                (
                    "root",
                    {
                        **root,
                        "embedding_fingerprint": fingerprint,
                        "embedding_generation": fingerprint,
                    },
                )
            ]
        )
    return fingerprint


async def _erase_vectors(archive: StoreConversationArchive, store: BaseStore) -> None:
    records = archive.records
    # Reads run under `access()`, which replays an interrupted journal first; the
    # caller already recovers, but this function must not depend on that.
    async with records.access():
        root = await records.root()
    index = HistoryVectorIndex(archive, store, indexing=False)
    index.identity = str(root["identity"])
    cursor, last = number(root, "reindex_cursor"), number(root, "last")
    start, reported = cursor, asyncio.get_running_loop().time()
    while cursor < last:
        stop = min(cursor + _ERASE_BATCH, last)
        operations: list[PutOp] = []
        async with records.access():
            for identifier in range(cursor + 1, stop + 1):
                record = await records.get(str(identifier))
                if record is not None and record.get("kind") == "chunk":
                    owner = await records.get(str(number(record, "owner")))
                    if owner is not None:
                        scope = cast("dict[str, str]", owner["scope"])
                        namespace = index.namespace(
                            scope["talon_history_channel"], scope["talon_history_chat"]
                        )
                        operations.append(PutOp(namespace, str(identifier), None))
        if operations:
            await finish(store.abatch(operations))
        cursor = stop
        async with records.access():
            root = await records.root()
            await records.commit([("root", {**root, "reindex_cursor": cursor})])
        # This runs before the host serves anything and is O(archive), so a large
        # rebuild otherwise looks like a hang. Progress is durable in
        # `reindex_cursor`, so an interrupted rebuild resumes where it stopped.
        now = asyncio.get_running_loop().time()
        if now - reported >= _PROGRESS_SECONDS:
            reported = now
            logger.info(
                "Rebuilding history vectors: erased %d of %d records", cursor - start, last - start
            )


@asynccontextmanager
async def vector_backend(
    config: TalonConfig, profile: EmbeddingProfile | None, generation: str
) -> AsyncGenerator[BaseStore]:
    """Open vectors separately from metadata, preserving the metadata plugin contract."""
    uri = config.history_uri or config.checkpoint_path.as_uri()
    scheme = _backend_scheme(uri)
    if profile is not None and not profile.client_side and scheme != "mongodb":
        msg = "Atlas server-side embeddings require a MongoDB history backend"
        raise TalonConfigError(msg)
    async with _history_store(config, uri, scheme, generation=generation, profile=profile) as store:
        if profile is not None and profile.client_side and profile.embed is not None:
            yield PreparedVectorStore(store, profile.embed)
        else:
            yield store


@asynccontextmanager
async def _plugin_vectors(
    uri: str, index: IndexConfig | None, generation: str
) -> AsyncGenerator[BaseStore]:
    plugins = entry_points(
        group="deepagents_talon.history_vector_backends", name=urlsplit(uri).scheme
    )
    if len(plugins) != 1:
        msg = (
            "Vector history requires exactly one installed "
            "deepagents_talon.history_vector_backends entry point"
        )
        raise TalonConfigError(msg)
    async with AsyncExitStack() as stack:
        try:
            async with asyncio.timeout(15):
                factory = cast(
                    "Callable[..., AbstractAsyncContextManager[BaseStore]]",
                    next(iter(plugins)).load(),
                )
                store = await stack.enter_async_context(
                    factory(uri, index=index, generation=generation)
                )
        except Exception:  # noqa: BLE001  # Plugin errors may contain URI credentials.
            msg = (
                "Could not initialize history vector plugin; "
                "check its installation and configuration"
            )
            raise TalonConfigError(msg) from None
        yield store


class _HistorySqliteStore(AsyncSqliteStore):
    def __init__(
        self,
        conn: aiosqlite.Connection,
        *,
        index: SqliteIndexConfig | None = None,
        ttl: TTLConfig | None = None,
    ) -> None:
        super().__init__(conn, index=index, ttl=ttl)
        self._batch_lock = asyncio.Lock()

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Keep connection ownership until a cancelled transaction is cleaned up."""
        operations = list(ops)
        async with self._batch_lock:
            try:
                return await self._batch_with_recovery(operations)
            except asyncio.CancelledError:
                # Rollback must queue behind any BEGIN the SQLite worker still has to run.
                await finish(self.conn.rollback())
                raise

    async def _batch_with_recovery(self, operations: list[Op]) -> list[Result]:
        try:
            return await super().abatch(operations)
        except aiosqlite.OperationalError as exc:
            if str(exc) != "cannot start a transaction within a transaction":
                raise
            await self.conn.rollback()
        return await super().abatch(operations)

    async def _batch_search_ops(
        self,
        search_ops: Sequence[tuple[int, SearchOp]],
        results: list[Result],
        cur: aiosqlite.Cursor,
    ) -> None:
        # Upstream uses aembed_documents for search; preserve provider input_type=query.
        token = QUERY_EMBEDDING.set(True)
        try:
            await super()._batch_search_ops(search_ops, results, cur)
        finally:
            QUERY_EMBEDDING.reset(token)


@asynccontextmanager
async def sqlite_store(
    config: TalonConfig, *, profile: EmbeddingProfile | None = None, generation: str = ""
) -> AsyncGenerator[AsyncSqliteStore]:
    """Open one vector generation, including deletion without an embedding client."""
    path = config.history_generation_path(generation)
    index = profile.index if profile else None
    async with _HistorySqliteStore.from_conn_string(str(path), index=index) as store:
        try:
            await store.conn.execute("PRAGMA foreign_keys=ON")
            await store.setup()
            yield store
        finally:
            if store._task is not None:  # noqa: SLF001  # Upstream exposes no dispatcher close API.
                store._task.cancel()  # noqa: SLF001
                await asyncio.gather(store._task, return_exceptions=True)  # noqa: SLF001


async def _setup_generation(store: AsyncPostgresStore, generation: str) -> None:
    """Create owned tables before adding the extension schema to the search path."""
    from psycopg import AsyncConnection, sql  # noqa: PLC0415

    if not isinstance(store.conn, AsyncConnection):
        msg = "History vector generations require a dedicated PostgreSQL connection"
        raise TypeError(msg)
    schema = sql.Identifier("talon_history_" + generation[:40])
    await store.conn.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(schema))
    await store.conn.execute(sql.SQL("SET search_path TO {}").format(schema))
    index = store.index_config
    store.index_config = None
    try:
        await store.setup()
    finally:
        store.index_config = index
    if index is not None:
        await _vector_table(store, schema, index["dims"])
        # The pinned async Store ignores migration conditions, unlike its sync implementation.
        store.VECTOR_MIGRATIONS = [
            migration
            if migration.condition is None or migration.condition(store)
            else migration._replace(sql="SELECT 1", params=None)
            for migration in store.VECTOR_MIGRATIONS
        ]


async def _vector_table(store: AsyncPostgresStore, schema: sql.Identifier, dims: int) -> None:
    from psycopg import AsyncConnection, sql  # noqa: PLC0415

    if not isinstance(store.conn, AsyncConnection):
        msg = "History vector generations require a dedicated PostgreSQL connection"
        raise TypeError(msg)
    await store.conn.execute("CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public")
    cursor = await store.conn.execute(
        "SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid=e.extnamespace "
        "WHERE e.extname='vector'"
    )
    row = await cursor.fetchone()
    await cursor.close()
    if row is None:
        msg = "PostgreSQL vector extension is unavailable"
        raise RuntimeError(msg)
    extension = sql.Identifier(cast("dict[str, str]", row)["nspname"])
    await store.conn.execute("CREATE TABLE IF NOT EXISTS vector_migrations (v INTEGER PRIMARY KEY)")
    await store.conn.execute(
        sql.SQL(
            "CREATE TABLE IF NOT EXISTS store_vectors (prefix TEXT NOT NULL, key TEXT NOT NULL, "
            "field_name TEXT NOT NULL, embedding {}.vector({}), "
            "created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP, "
            "updated_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP, "
            "PRIMARY KEY (prefix,key,field_name), "
            "FOREIGN KEY (prefix,key) REFERENCES store(prefix,key) ON DELETE CASCADE)"
        ).format(extension, sql.Literal(dims))
    )
    await store.conn.execute(sql.SQL("SET search_path TO {}, {}").format(schema, extension))


class PreparedVectorStore(BaseStore):
    """Keep slow provider calls outside database locks while retaining Store batching."""

    def __init__(self, store: BaseStore, embed: Embeddings) -> None:
        """Wrap a caller-owned Store and its configured embedding client."""
        self.store = store
        self.embed = embed

    def batch(self, ops: Iterable[Op]) -> list[Result]:
        """Refuse synchronous operations, which would bypass vector preparation.

        Delegating would reach the inner Store with an empty cache, so embedding
        would run from its worker thread inside the database lock - the exact
        failure this wrapper exists to prevent.

        Raises:
            NotImplementedError: Always; use the async Store API.
        """
        msg = "History vectors require the async Store API; a synchronous batch cannot prepare them"
        raise NotImplementedError(msg)

    async def abatch(self, ops: Iterable[Op]) -> list[Result]:
        """Prepare complete document and query vectors before Store I/O."""
        operations = list(ops)
        documents = list(
            dict.fromkeys(
                text
                for op in operations
                if isinstance(op, PutOp) and op.value is not None and op.index is not False
                for text in _indexed(op)
            )
        )
        cache = {
            (False, text): vector
            for text, vector in zip(
                documents, await self.embed.aembed_documents(documents), strict=True
            )
        }
        for op in operations:
            if isinstance(op, SearchOp) and op.query is not None:
                vector = await self.embed.aembed_query(op.query)
                cache[True, op.query] = vector
                # Only some Stores embed a search through aembed_query; SQLite and
                # PostgreSQL route it through aembed_documents instead. Publishing the
                # query vector under the document key too keeps query prompts and
                # provider input types backend-neutral, without a second round trip.
                # A document in this same batch keeps its own vector: that one is
                # stored durably, while a query vector is used once and discarded.
                cache.setdefault((False, op.query), vector)
        token = EMBEDDING_CACHE.set(cache)
        try:
            return await self.store.abatch(operations)
        finally:
            EMBEDDING_CACHE.reset(token)


def _indexed(op: PutOp) -> Iterator[str]:
    """Yield the fields this write will embed, without assuming they are named `text`."""
    # `index=None` defers to the Store's own configuration, which is not visible from
    # here; `text` is what the archive configures. A structured path is left to the
    # Store, which then embeds it itself instead of reading a prepared vector.
    fields = op.index if isinstance(op.index, (list, tuple)) else ("text",)
    for field in fields:
        value = op.value.get(field) if op.value is not None else None
        if value is not None and not any(token in field for token in ".[$"):
            yield str(value)
