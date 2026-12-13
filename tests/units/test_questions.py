import pytest
from langchain_core.documents import Document

from multi_modal_retrieval.questions import HybridRetriever


class FakeVectorDB:
    def __init__(self, documents, results):
        self.documents = documents
        self.results = results
        self.call = None

    def get(self, include):
        assert include == ["documents", "metadatas"]
        return {
            "documents": [doc.page_content for doc in self.documents],
            "metadatas": [doc.metadata for doc in self.documents],
        }

    def similarity_search_with_relevance_scores(self, question, k):
        self.call = (question, k)
        return self.results


def _document(text, page, block):
    return Document(
        page_content=text,
        metadata={"document_id": "doc-1", "page_number": page, "block_uuid": block},
    )


def test_hybrid_retrieval_includes_lexical_match_and_deduplicates():
    lexical_match = _document("Finance leases changed from 2022 to 2023", 1, "b1")
    vector_match = _document("Cash dividends paid to shareholders", 2, "b2")
    unrelated = _document("Property and equipment details", 3, "b3")
    extra = _document("Revenue increased during the year", 4, "b4")
    db = FakeVectorDB(
        [lexical_match, vector_match, unrelated, extra],
        [(vector_match, 0.8), (unrelated, 0.7)],
    )

    context = HybridRetriever(db).retrieve(
        "finance leases 2022 2023", candidate_count=2
    )

    assert db.call == ("finance leases 2022 2023", 2)
    assert "block b1" in context
    assert "block b2" in context
    assert "Hybrid score" in context


def test_hybrid_fusion_deduplicates_shared_block():
    lexical_match = _document("Finance leases changed from 2022 to 2023", 1, "b1")
    vector_match = _document("Cash dividends paid to shareholders", 2, "b2")
    db = FakeVectorDB(
        [lexical_match, vector_match],
        [(vector_match, 0.8), (lexical_match, 0.7)],
    )

    context = HybridRetriever(db).retrieve(
        "finance leases 2022 2023", candidate_count=2
    )

    assert context.count("block b1") == 1


def test_hybrid_retrieval_is_empty_without_documents_or_results():
    assert HybridRetriever(FakeVectorDB([], [])).retrieve("finance leases") == ""


def test_zero_bm25_scores_do_not_add_unrelated_documents():
    unrelated = _document("Quarterly dividends", 1, "b1")

    context = HybridRetriever(FakeVectorDB([unrelated], [])).retrieve(
        "no matching terms"
    )

    assert context == ""


@pytest.mark.parametrize("candidate_count", [0, -1])
def test_retrieve_rejects_non_positive_candidate_count(candidate_count):
    db = FakeVectorDB([], [])

    with pytest.raises(ValueError, match="candidate_count"):
        HybridRetriever(db).retrieve("finance", candidate_count=candidate_count)


def test_missing_block_uuid_uses_fallback_identity():
    document = Document(
        page_content="Finance leases",
        metadata={"document_id": "doc-1", "page_number": 2},
    )
    db = FakeVectorDB([document], [(document, 0.9)])

    context = HybridRetriever(db).retrieve("finance", candidate_count=1)

    assert "Finance leases" in context
    assert "block unknown" in context


def test_missing_block_uuid_deduplicates_by_document_page_and_text():
    document = Document(
        page_content="Finance leases",
        metadata={"document_id": "doc-1", "page_number": 2},
    )
    db = FakeVectorDB([document], [(document, 0.9)])

    context = HybridRetriever(db).retrieve("finance", candidate_count=1)

    assert context.count("Finance leases") == 1
