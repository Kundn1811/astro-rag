"""Stage 6: RERANK -- second-stage reranking with Vertex AI's Ranking API.

Hybrid retrieval (Stage 5) is fast and recall-oriented, but it scores the query
and each chunk SEPARATELY -- a dense bi-encoder plus BM25. A reranker instead
reads the query and a chunk TOGETHER and returns a calibrated 0..1 relevance
score, which is far better at telling a genuinely on-point passage from one that
merely shares keywords. So we over-fetch candidates cheaply from hybrid search,
rerank them, and keep only the best top_k to feed the model.

This uses Google's Discovery Engine semantic-ranker, so it runs on the SAME GCP
project and credentials as embedding and generation (Vertex) -- no second vendor.
It does require the Discovery Engine API enabled on the project, and the service
account granted access to it.

The calibrated score is reused by Day 4's relevance guard (Step 3): if even the
top reranked chunk scores below a threshold, the question is out-of-domain and we
refuse instead of hallucinating.
"""

import os
from dataclasses import replace

from google.cloud import discoveryengine_v1 as discoveryengine

from vectorstore import SearchHit
from vertex import get_project

# semantic-ranker-512: reads up to ~512 tokens per record. Override with RANKING_MODEL.
_DEFAULT_MODEL = "semantic-ranker-512@latest"

# Ranking configs live in a location bucket (global / us / eu), separate from the
# embedding/generation region. Override with RANKING_LOCATION.
_DEFAULT_LOCATION = "global"

_client: discoveryengine.RankServiceClient | None = None


def _get_client() -> discoveryengine.RankServiceClient:
    """Return a cached Ranking client (uses the same ADC as the Vertex client)."""
    global _client
    if _client is None:
        _client = discoveryengine.RankServiceClient()
    return _client


def rerank(query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]:
    """Re-score `hits` for `query`, return the best `top_k` with calibrated scores.

    Each returned hit is the original chunk with its `score` replaced by the
    ranker's 0..1 relevance score, sorted descending. Empty input returns [].
    """
    if not hits:
        return []

    client = _get_client()
    ranking_config = client.ranking_config_path(
        project=get_project(),
        location=os.environ.get("RANKING_LOCATION", _DEFAULT_LOCATION),
        ranking_config="default_ranking_config",
    )

    # record id = index into `hits`, so we can map results back after reordering.
    records = [
        discoveryengine.RankingRecord(id=str(i), content=hit.text)
        for i, hit in enumerate(hits)
    ]
    request = discoveryengine.RankRequest(
        ranking_config=ranking_config,
        model=os.environ.get("RANKING_MODEL", _DEFAULT_MODEL),
        query=query,
        records=records,
        top_n=top_k,
    )
    response = client.rank(request=request)

    return [replace(hits[int(rec.id)], score=rec.score) for rec in response.records]
