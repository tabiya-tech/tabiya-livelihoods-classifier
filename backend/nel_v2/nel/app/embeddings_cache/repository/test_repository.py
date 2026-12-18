"""Tests for EmbeddingsCacheRepository.

Vector search tests assert pipeline shape only (in-memory MongoDB doesn't
support $vectorSearch). All other operations test against real in-memory MongoDB.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from nel.app.embeddings_cache.repository.repository import (
    _ENTITY_INDEX_NAME,
    _LABEL_HITS,
    EmbeddingsCacheRepository,
    best_label_per_entity_stages,
)
from nel.app.embeddings_cache.types import CacheStatus, EmbeddingCacheStatus, EmbeddingDocument
from nel.conftest import patch_db_provider


def _make_doc(entity_type="occupation", uuid="uuid-1", embedded_text="Test Label") -> EmbeddingDocument:
    return EmbeddingDocument(
        taxonomy_model_id="tax-1",
        nel_model_id="nel-1",
        entity_type=entity_type,
        entity_uuid=uuid,
        origin_uuid=uuid,
        uuid_history=[uuid],
        preferred_label="Test Label",
        origin_uri="http://example.com",
        alt_labels=["alt1"],
        description="A description",
        embedded_text=embedded_text,
        is_preferred_label=embedded_text == "Test Label",
        embedding=[0.1] * 384,
    )


@pytest.fixture
async def repo(in_memory_mongo_server, in_memory_application_db_name, in_memory_taxonomy_db_name, in_memory_application_database, in_memory_taxonomy_database):
    r = EmbeddingsCacheRepository(
        app_db=in_memory_application_database,
        taxonomy_db=in_memory_taxonomy_database,
    )
    await r.ensure_indexes()
    return r


class TestCacheStatus:
    async def test_get_returns_none_when_not_exists(self, repo):
        # GIVEN no status exists
        # WHEN get_cache_status is called
        result = await repo.get_cache_status("tax-1", "nel-1", "occupation")
        # THEN None is returned
        assert result is None

    async def test_upsert_then_get(self, repo):
        # GIVEN a status is upserted
        status = EmbeddingCacheStatus(
            taxonomy_model_id="tax-1",
            nel_model_id="nel-1",
            entity_type="occupation",
            status=CacheStatus.generating,
        )
        await repo.upsert_cache_status(status)

        # WHEN get_cache_status is called
        result = await repo.get_cache_status("tax-1", "nel-1", "occupation")

        # THEN the correct status is returned
        assert result is not None
        assert result.status == CacheStatus.generating
        assert result.taxonomy_model_id == "tax-1"

    async def test_upsert_updates_existing(self, repo):
        # GIVEN a status is first set to generating
        status = EmbeddingCacheStatus(
            taxonomy_model_id="tax-1", nel_model_id="nel-1", entity_type="occupation",
            status=CacheStatus.generating,
        )
        await repo.upsert_cache_status(status)

        # WHEN it is updated to ready with a count
        status.status = CacheStatus.ready
        status.total_count = 42
        await repo.upsert_cache_status(status)

        # THEN the updated values are returned
        result = await repo.get_cache_status("tax-1", "nel-1", "occupation")
        assert result.status == CacheStatus.ready
        assert result.total_count == 42


class TestInsertAndDelete:
    async def test_insert_batch_and_delete(self, repo):
        # GIVEN two embedding documents
        docs = [_make_doc(uuid="uuid-1"), _make_doc(uuid="uuid-2")]

        # WHEN they are inserted
        inserted = await repo.insert_embeddings_batch("occupation", docs)
        assert inserted == 2

        # THEN they can be found in the collection
        count = await repo._embedding_col("occupation").count_documents(
            {"taxonomy_model_id": "tax-1", "nel_model_id": "nel-1"}
        )
        assert count == 2

        # WHEN they are deleted
        deleted = await repo.delete_embeddings("tax-1", "nel-1", "occupation")

        # THEN the count matches and the collection is empty
        assert deleted == 2
        count_after = await repo._embedding_col("occupation").count_documents({})
        assert count_after == 0

    async def test_insert_empty_batch_is_noop(self, repo):
        # WHEN an empty batch is inserted
        await repo.insert_embeddings_batch("occupation", [])
        # THEN nothing fails and collection is empty
        count = await repo._embedding_col("occupation").count_documents({})
        assert count == 0


class TestVectorSearchPipelineShape:
    async def test_vector_search_builds_correct_pipeline(self, repo):
        # GIVEN a mocked collection aggregate
        mock_col = MagicMock()
        mock_col.aggregate = MagicMock(return_value=_async_iter([]))

        with patch.object(repo, "_embedding_col", return_value=mock_col):
            await repo.vector_search(
                entity_type="occupation",
                query_embedding=[0.1] * 384,
                taxonomy_model_id="tax-1",
                nel_model_id="nel-1",
                top_k=5,
                min_similarity=0.5,
                index_name="nel_embedding_index_384",
            )

        # THEN aggregate was called with a $vectorSearch stage
        call_args = mock_col.aggregate.call_args
        pipeline = call_args.args[0]
        assert pipeline[0]["$vectorSearch"]["index"] == "nel_embedding_index_384"
        assert pipeline[0]["$vectorSearch"]["path"] == "embedding"
        # Label hits are fetched at a fixed count, then collapsed to one per entity and cut to top_k
        assert pipeline[0]["$vectorSearch"]["limit"] == _LABEL_HITS
        assert pipeline[0]["$vectorSearch"]["numCandidates"] >= _LABEL_HITS
        assert pipeline[2:] == best_label_per_entity_stages(5, 0.5)
        filter_ = pipeline[0]["$vectorSearch"]["filter"]
        assert filter_["taxonomy_model_id"]["$eq"] == "tax-1"
        assert filter_["nel_model_id"]["$eq"] == "nel-1"

    async def test_num_candidates_is_stable_across_top_k_values(self, repo):
        mock_col = MagicMock()
        mock_col.aggregate = MagicMock(return_value=_async_iter([]))

        # WHEN vector_search is called with different top_k values
        observed_num_candidates = []
        for top_k in [1, 3, 5, 10, 20]:
            mock_col.aggregate.reset_mock()
            mock_col.aggregate.return_value = _async_iter([])
            with patch.object(repo, "_embedding_col", return_value=mock_col):
                await repo.vector_search(
                    entity_type="occupation",
                    query_embedding=[0.1] * 384,
                    taxonomy_model_id="tax-1",
                    nel_model_id="nel-1",
                    top_k=top_k,
                    min_similarity=0.0,
                    index_name="nel_embedding_index_384",
                )
            pipeline = mock_col.aggregate.call_args.args[0]
            observed_num_candidates.append(pipeline[0]["$vectorSearch"]["numCandidates"])

        # THEN numCandidates is the same regardless of top_k
        assert len(set(observed_num_candidates)) == 1, (
            f"numCandidates varied across top_k values: {observed_num_candidates}"
        )


class TestOneDocumentPerLabel:
    async def test_stores_every_label_of_an_entity(self, repo):
        # GIVEN the preferred label and an alt label of the same occupation
        docs = [_make_doc(uuid="uuid-1"), _make_doc(uuid="uuid-1", embedded_text="Alt Label")]

        # WHEN they are inserted
        inserted = await repo.insert_embeddings_batch("occupation", docs)

        # THEN both are stored
        assert inserted == 2

    async def test_rejects_the_same_label_twice(self, repo):
        # GIVEN the same label of the same occupation twice
        docs = [_make_doc(uuid="uuid-1"), _make_doc(uuid="uuid-1")]

        # WHEN they are inserted
        inserted = await repo.insert_embeddings_batch("occupation", docs)

        # THEN the duplicate is skipped
        assert inserted == 1

    async def test_ensure_indexes_drops_the_one_document_per_entity_index(self, repo):
        # GIVEN a collection that still has the earlier unique index on entity_uuid
        col = repo._embedding_col("skill")
        await col.drop_indexes()
        await col.create_index(
            [("taxonomy_model_id", 1), ("nel_model_id", 1), ("entity_uuid", 1)], unique=True
        )

        # WHEN indexes are ensured
        await repo.ensure_indexes()

        # THEN the earlier index is gone and two labels of one skill can be stored
        assert _ENTITY_INDEX_NAME not in await col.index_information()
        docs = [_make_doc("skill", "uuid-1"), _make_doc("skill", "uuid-1", embedded_text="Alt Label")]
        assert await repo.insert_embeddings_batch("skill", docs) == 2


class TestBestLabelPerEntity:
    """The stages after $vectorSearch, run on real (in-memory) MongoDB with scores filled in."""

    async def _run(self, repo, scored_labels, top_k, min_similarity=0.0):
        col = repo._embedding_col("occupation")
        rows = []
        for uuid, label, score in scored_labels:
            row = _make_doc(uuid=uuid, embedded_text=label).model_dump()
            row["_score"] = score
            rows.append(row)
        await col.insert_many(rows)
        return [doc async for doc in col.aggregate(best_label_per_entity_stages(top_k, min_similarity))]

    async def test_keeps_each_entitys_best_label(self, repo):
        # GIVEN three label hits for occupation A and one for B
        hits = [
            ("A", "Test Label", 0.70), ("A", "chef de cocina", 0.95), ("A", "cocinero", 0.90),
            ("B", "Test Label", 0.80),
        ]

        # WHEN collapsed
        results = await self._run(repo, hits, top_k=5)

        # THEN each occupation appears once, through its best label, best first
        assert [(r["entity_uuid"], r["embedded_text"], r["_score"]) for r in results] == [
            ("A", "chef de cocina", 0.95),
            ("B", "Test Label", 0.80),
        ]

    async def test_cuts_to_top_k_entities_not_labels(self, repo):
        # GIVEN two labels each for three occupations
        hits = [
            ("A", "Test Label", 0.90), ("A", "a2", 0.89),
            ("B", "Test Label", 0.80), ("B", "b2", 0.79),
            ("C", "Test Label", 0.70), ("C", "c2", 0.69),
        ]

        # WHEN collapsed with top_k=2
        results = await self._run(repo, hits, top_k=2)

        # THEN the two best occupations are returned
        assert [r["entity_uuid"] for r in results] == ["A", "B"]

    async def test_drops_hits_below_min_similarity_and_the_vector(self, repo):
        # GIVEN one hit above and one below the threshold
        results = await self._run(repo, [("A", "Test Label", 0.9), ("B", "Test Label", 0.3)], top_k=5, min_similarity=0.5)

        # THEN only the good hit is returned, without its embedding
        assert [r["entity_uuid"] for r in results] == ["A"]
        assert "embedding" not in results[0]


def _async_iter(items):
    """Helper: return an async iterator over items."""
    async def _gen():
        for item in items:
            yield item
    return _gen()
