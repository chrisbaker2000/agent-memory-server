import logging
import os
from enum import Enum
from typing import Any, Literal

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings


load_dotenv()


logger = logging.getLogger(__name__)


class ModelProvider(str, Enum):
    """Type of model provider.

    Note: This enum includes common providers for convenience, but the server
    supports ALL providers via LiteLLM. Unknown providers are mapped to OTHER.
    """

    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    AWS_BEDROCK = "aws-bedrock"
    OTHER = "other"  # Catch-all for Gemini, Ollama, Cohere, HuggingFace, etc.


class ModelConfig(BaseModel):
    """Configuration for a model"""

    provider: ModelProvider
    name: str
    max_tokens: int
    embedding_dimensions: int = 1536  # Default for OpenAI ada-002


# Model configuration mapping
MODEL_CONFIGS = {
    # OpenAI Models
    "gpt-4.1": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-4.1",
        max_tokens=128000,
        embedding_dimensions=1536,
    ),
    "gpt-4.1-mini": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-4.1-mini",
        max_tokens=128000,
        embedding_dimensions=1536,
    ),
    "gpt-3.5-turbo": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-3.5-turbo",
        max_tokens=4096,
        embedding_dimensions=1536,
    ),
    "gpt-3.5-turbo-16k": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-3.5-turbo-16k",
        max_tokens=16384,
        embedding_dimensions=1536,
    ),
    "gpt-4": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-4",
        max_tokens=8192,
        embedding_dimensions=1536,
    ),
    "gpt-4-32k": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-4-32k",
        max_tokens=32768,
        embedding_dimensions=1536,
    ),
    "gpt-4o": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-4o",
        max_tokens=128000,
        embedding_dimensions=1536,
    ),
    "gpt-4o-mini": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-4o-mini",
        max_tokens=128000,
        embedding_dimensions=1536,
    ),
    "gpt-5": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-5",
        max_tokens=128000,
        embedding_dimensions=1536,
    ),
    # Reasoning models
    "o1": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="o1",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "o1-mini": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="o1-mini",
        max_tokens=128000,
        embedding_dimensions=1536,
    ),
    "o3-mini": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="o3-mini",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    # GPT-5 family
    "gpt-5-mini": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-5-mini",
        max_tokens=400000,
        embedding_dimensions=1536,
    ),
    "gpt-5-nano": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-5-nano",
        max_tokens=400000,
        embedding_dimensions=1536,
    ),
    "gpt-5.1-chat-latest": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-5.1-chat-latest",
        max_tokens=128000,
        embedding_dimensions=1536,
    ),
    "gpt-5.2-chat-latest": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="gpt-5.2-chat-latest",
        max_tokens=128000,
        embedding_dimensions=1536,
    ),
    # Embedding models
    "text-embedding-ada-002": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="text-embedding-ada-002",
        max_tokens=8191,
        embedding_dimensions=1536,
    ),
    "text-embedding-3-small": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="text-embedding-3-small",
        max_tokens=8191,
        embedding_dimensions=1536,
    ),
    "text-embedding-3-large": ModelConfig(
        provider=ModelProvider.OPENAI,
        name="text-embedding-3-large",
        max_tokens=8191,
        embedding_dimensions=3072,
    ),
    # Anthropic Models
    "claude-3-opus-20240229": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-opus-20240229",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-3-sonnet-20240229": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-sonnet-20240229",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-3-haiku-20240307": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-haiku-20240307",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-3-5-sonnet-20240620": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-5-sonnet-20240620",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    # Claude 5.5 family (direct Anthropic API IDs; no date suffix) — the only
    # Claude models the homelab deployment uses (owner policy 2026-10-08).
    "claude-opus-5-5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-opus-5-5",
        max_tokens=1000000,
        embedding_dimensions=1536,
    ),
    "claude-sonnet-5-5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-sonnet-5-5",
        max_tokens=1000000,
        embedding_dimensions=1536,
    ),
    "claude-haiku-5-5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-haiku-5-5",
        max_tokens=1000000,
        embedding_dimensions=1536,
    ),
    # Claude 4.5 family (direct Anthropic API IDs)
    "claude-sonnet-4-5-20250929": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-sonnet-4-5-20250929",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-haiku-4-5-20251001": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-haiku-4-5-20251001",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-opus-4-5-20251101": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-opus-4-5-20251101",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    # Latest Anthropic Models (Claude 3.x family)
    "claude-3-7-sonnet-20250219": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-7-sonnet-20250219",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-3-5-sonnet-20241022": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-5-sonnet-20241022",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-3-5-haiku-20241022": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-5-haiku-20241022",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    # Convenience aliases
    "claude-3-7-sonnet-latest": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-7-sonnet-20250219",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-3-5-sonnet-latest": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-5-sonnet-20241022",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-3-5-haiku-latest": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-5-haiku-20241022",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-3-opus-latest": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-3-opus-20240229",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    # Aliases for Claude 4.5 family
    "claude-sonnet-4-5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-sonnet-4-5-20250929",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-haiku-4-5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-haiku-4-5-20251001",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-opus-4-5": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-opus-4-5-20251101",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    # Claude 4.6 family
    "claude-sonnet-4-6": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-sonnet-4-6",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    "claude-opus-4-6": ModelConfig(
        provider=ModelProvider.ANTHROPIC,
        name="claude-opus-4-6",
        max_tokens=200000,
        embedding_dimensions=1536,
    ),
    # AWS Bedrock Embedding Models (with bedrock/ prefix - recommended)
    "bedrock/amazon.titan-embed-text-v2:0": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="bedrock/amazon.titan-embed-text-v2:0",
        max_tokens=8192,
        embedding_dimensions=1024,
    ),
    "bedrock/amazon.titan-embed-text-v1": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="bedrock/amazon.titan-embed-text-v1",
        max_tokens=8192,
        embedding_dimensions=1536,
    ),
    "bedrock/cohere.embed-english-v3": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="bedrock/cohere.embed-english-v3",
        max_tokens=8192,
        embedding_dimensions=1024,
    ),
    "bedrock/cohere.embed-multilingual-v3": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="bedrock/cohere.embed-multilingual-v3",
        max_tokens=8192,
        embedding_dimensions=1024,
    ),
    # AWS Bedrock Embedding Models (legacy - without prefix, deprecated)
    "amazon.titan-embed-text-v2:0": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="amazon.titan-embed-text-v2:0",
        max_tokens=8192,
        embedding_dimensions=1024,
    ),
    "amazon.titan-embed-text-v1": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="amazon.titan-embed-text-v1",
        max_tokens=8192,
        embedding_dimensions=1536,
    ),
    "cohere.embed-english-v3": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="cohere.embed-english-v3",
        max_tokens=8192,
        embedding_dimensions=1024,
    ),
    "cohere.embed-multilingual-v3": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="cohere.embed-multilingual-v3",
        max_tokens=8192,
        embedding_dimensions=1024,
    ),
    # AWS Bedrock LLM Models
    "anthropic.claude-sonnet-4-5-20250929-v1:0": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="anthropic.claude-sonnet-4-5-20250929-v1:0",
        max_tokens=200000,
    ),
    "anthropic.claude-haiku-4-5-20251001-v1:0": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="anthropic.claude-haiku-4-5-20251001-v1:0",
        max_tokens=200000,
    ),
    "anthropic.claude-opus-4-5-20251101-v1:0": ModelConfig(
        provider=ModelProvider.AWS_BEDROCK,
        name="anthropic.claude-opus-4-5-20251101-v1:0",
        max_tokens=200000,
    ),
}


class Settings(BaseSettings):
    redis_url: str = "redis://localhost:6379"
    long_term_memory: bool = True
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    openai_api_base: str | None = None
    anthropic_api_base: str | None = None
    # Homelab deployment sets these via run-local.sh; the fallback here matches
    # the deployed GENERATION_MODEL (anthropic/claude-haiku-5-5 since 2026-10-08 —
    # owner policy: current-generation models only; $0.10/$0.50 per MTok undercuts
    # the previous gpt-4o-mini) so the fork default never silently drifts onto a
    # retired model (LAB-379) and memory operations still work if the env vars
    # fail to export.
    generation_model: str = "anthropic/claude-haiku-5-5"
    fallback_generation_model: str | None = None
    embedding_model: str = "text-embedding-3-small"

    # Cloud
    ## Cloud region
    region_name: str | None = None

    ## AWS Cloud credentials
    aws_access_key_id: str | None = None
    aws_secret_access_key: str | None = None
    aws_session_token: str | None = None

    # Model selection for query optimization. Both match the deployed FAST_MODEL /
    # SLOW_MODEL (anthropic/claude-haiku-5-5 via run-local.sh, 2026-10-08).
    slow_model: str = "anthropic/claude-haiku-5-5"
    fast_model: str = "anthropic/claude-haiku-5-5"

    # Model used for merging similar/duplicate memories during compaction.
    # Defaults to None, which resolves to generation_model at runtime.
    merge_model: str | None = None

    @property
    def resolved_merge_model(self) -> str:
        """Return the merge model, falling back to the generation model."""
        return self.merge_model or self.generation_model

    # REST API bind host. Defaults to loopback (LAB-64) — the server has no auth in the
    # homelab deployment and must not be reachable off-host. Override via the HOST env var
    # (e.g. HOST=0.0.0.0) only behind an authenticated proxy.
    host: str = "127.0.0.1"
    port: int = 8000
    mcp_host: str = "0.0.0.0"
    mcp_port: int = 9000

    # Memory vector database factory configuration
    # Python dotted path to function that returns a MemoryVectorDatabase
    # Function signature: (embeddings: LiteLLMEmbeddings) -> MemoryVectorDatabase
    # Env var: MEMORY_VECTOR_DB_FACTORY
    # Examples:
    #   - "agent_memory_server.memory_vector_db_factory.create_redis_memory_vector_db"
    #   - "my_module.create_custom_memory_db"
    #   - "my_package.adapters.create_custom_adapter"
    memory_vector_db_factory: str = (
        "agent_memory_server.memory_vector_db_factory.create_redis_memory_vector_db"
    )

    # RedisVL configuration (used by default Redis factory)
    redisvl_index_name: str = "memory_records"

    # The server indexes messages in long-term memory by default. If this
    # setting is enabled, we also extract discrete memories from message text
    # and save them as separate long-term memory records.
    enable_discrete_memory_extraction: bool = True

    # Confidence stamped on LLM-extracted memories (discrete/summary/preferences
    # strategies). Per the F0 schema convention (MEMORY-MODEL.md, LAB-395): a
    # model paraphrase of a conversation is a grounded-but-driftable claim, so it
    # is SCORED (0.7) — distinct from a first-hand statement stored directly via
    # the memory_store tool, which stays UNSCORED (None → the 2.0 sentinel that
    # passes any min_confidence floor). Confidence is an opt-in recall floor only;
    # it is NOT a ranking signal, so this does not change default recall ordering.
    # Bounded [0, 1] so a mis-set env fails LOUD at config load (the boundary)
    # rather than deep in extraction when stamped onto MemoryRecord.confidence
    # (which has the same ge/le and would raise mid-pipeline).
    extraction_confidence: float = Field(default=0.7, ge=0.0, le=1.0)

    # Topic modeling
    topic_model_source: Literal["BERT", "LLM"] = "LLM"
    # If using BERT (BERTopic), use a supported model, such as
    # "MaartenGr/BERTopic_Wikipedia"
    topic_model: str = "MaartenGr/BERTopic_Wikipedia"
    enable_topic_extraction: bool = True
    top_k_topics: int = 3

    # Named Entity Recognition (NER)
    ner_model_source: Literal["BERT", "LLM"] = "LLM"
    # If using BERT, specify a HuggingFace NER model (requires PyTorch)
    ner_model: str = "dbmdz/bert-large-cased-finetuned-conll03-english"
    enable_ner: bool = True
    index_all_messages_in_long_term_memory: bool = False

    # Vocabulary config path for entity/topic quality filtering.
    # Falls back to inline defaults when the file is missing (e.g. in tests).
    vocabulary_path: str = "~/.openclaw/config/memory-vocabulary.json"

    # Family registry JSON path for resolving source_user → display name.
    # Used by extraction strategies to replace "User" with real names.
    # Falls back to source_user as-is when the file is missing (e.g. in tests).
    family_json_path: str = "~/.openclaw/family.json"

    # RedisVL Settings
    redisvl_distance_metric: str = "COSINE"
    redisvl_vector_dimensions: int = 1536
    redisvl_index_prefix: str = "memory_idx"
    redisvl_indexing_algorithm: str = "HNSW"

    # Working Memory Index Settings
    # Used for listing sessions via Redis Search instead of sorted sets
    working_memory_index_name: str = "working_memory_idx"
    working_memory_index_prefix: str = "working_memory:"

    # Deduplication Settings (Store-Time)
    # Distance threshold for semantic similarity when deduplicating at store time.
    # Set to 0.0 to effectively disable semantic dedup (only hash-based dedup remains).
    # Previous value was 0.35. Disabled 2026-03-10 because LLM-based merge was
    # destructive, non-deterministic, and caused the mega-memory disaster.
    # Hash-based dedup (layers 1 and 2) remain active — those are safe and deterministic.
    deduplication_distance_threshold: float = 0.0

    # Master switch for semantic dedup at store time. When False, the
    # deduplicate_by_semantic_search() function returns early without searching.
    # This is separate from the threshold to make the intent explicit.
    semantic_dedup_enabled: bool = False

    # Docket settings
    docket_name: str = "memory-server"
    use_docket: bool = True

    # Authentication settings
    disable_auth: bool = True
    auth_mode: Literal["disabled", "token", "oauth2"] = "disabled"

    # OAuth2/JWT Authentication settings
    oauth2_issuer_url: str | None = None
    oauth2_audience: str | None = None
    oauth2_jwks_url: str | None = None
    oauth2_algorithms: list[str] = ["RS256"]

    # Token Authentication settings
    token_auth_enabled: bool = False

    # Auth0 Client Credentials (for testing and client applications)
    auth0_client_id: str | None = None
    auth0_client_secret: str | None = None

    # Working memory settings
    summarization_threshold: float = (
        0.7  # Fraction of context window that triggers summarization
    )

    # Message timestamp validation settings
    # If true, reject messages without created_at timestamp.
    # If false (default), auto-generate timestamp with deprecation warning.
    require_message_timestamps: bool = False
    # Maximum allowed clock skew for future timestamp validation (in seconds)
    max_future_timestamp_seconds: int = 300  # 5 minutes

    # Working memory migration settings
    # Set to True to skip backward compatibility checks for old string-format keys.
    # Use this after running 'agent-memory migrate-working-memory' or for fresh installs.
    # When True, the server assumes all working memory keys are in JSON format,
    # skipping the startup scan and per-read type checks for better performance.
    working_memory_migration_complete: bool = False

    # Long-term memory extraction settings
    # Debounce period (in seconds) for thread-aware memory extraction.
    # Prevents constant re-extraction as new messages arrive in a conversation.
    extraction_debounce_seconds: int = 30
    # Automatic retry after a failed extraction (MemoryExtractionError). Without
    # it a quiet session keeps its unextracted messages until another message
    # arrives. Delay for retry n (1-based) is base * 2**(n-1): 300s, 600s, 1200s.
    extraction_failure_max_retries: int = Field(default=3, ge=0)
    extraction_failure_retry_base_seconds: int = Field(default=300, gt=0)

    # Query optimization settings
    query_optimization_prompt_template: str = """Transform this natural language query into an optimized version for semantic search. The goal is to make it more effective for finding semantically similar content while preserving the original intent.

Guidelines:
- Keep the core meaning and intent
- Use more specific and descriptive terms
- Remove unnecessary words like "tell me", "I want to know", "can you"
- Focus on the key concepts and topics
- Make it concise but comprehensive

Original query: {query}

Optimized query:"""
    min_optimized_query_length: int = 2

    # Other Application settings
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    default_mcp_user_id: str | None = None
    default_mcp_namespace: str | None = None

    # Forgetting settings
    forgetting_enabled: bool = False
    forgetting_every_minutes: int = 60
    forgetting_max_age_days: float | None = None
    forgetting_max_inactive_days: float | None = None
    # Keep only top N most recent (by recency score) when budget is set
    forgetting_budget_keep_top_n: int | None = None
    # When True, memories whose stale_after datetime has passed are eligible
    # for deletion during the forgetting cycle (pinned memories are exempt).
    stale_after_cleanup_enabled: bool = True

    # Hybrid search settings
    # When enabled, search_memories() runs both vector (KNN) and text (BM25) searches,
    # then merges results using Reciprocal Rank Fusion (RRF). This dramatically improves
    # recall for short names, project titles, and proper nouns that embedding models
    # handle poorly. Text search uses the existing TEXT index on the `text` field.
    hybrid_search_enabled: bool = True
    hybrid_search_rrf_k: int = (
        60  # Standard RRF constant; higher = more weight to top ranks
    )
    hybrid_search_text_results_multiplier: int = (
        3  # Fetch N * limit results from each source
    )

    # HNSW query-time candidate-list size (RediSearch EF_RUNTIME) for the KNN leg
    # of search_memories(). RediSearch's default is 10 (effectively max(10, K)),
    # which on the live ~22k-record index (and a graph churned by ~68k deletions)
    # silently drops near-exact matches from unfiltered / weakly-filtered recall:
    # measured 2026-10-08, querying a record's OWN stored vector missed it 2.3% of
    # the time at K=15 (6.7% for freshly written outlier records) and 0% at 100,
    # for ~+0.2 ms p50. Selective filters (namespace/user scoped) take RediSearch's
    # brute-force path and were never affected. This was the root cause of the
    # "read-after-write race" (open item 51): not a visibility lag, an ANN miss.
    # None = use the RediSearch default.
    vector_search_ef_runtime: int | None = Field(default=100, gt=0)

    # Search-query length clamp. A pathologically long recall query (e.g. a
    # whole pasted document) is clamped to this many characters at the search
    # entry point before embedding, so it degrades to a partial semantic search
    # instead of erroring. Adapted from wfr-finley's clampSearchText
    # (MEMORY_SEARCH_TEXT_CAP). Always on.
    max_search_query_chars: int = 2000

    # Recall relevance gate (deterministic, LLM-free precision filter on the
    # weak-distance tail; see utils/relevance.py). Ships DEFAULT-OFF to protect
    # the conceptual recall this deployment values. Enable deliberately after a
    # shadow-mode evaluation.
    #   _enabled: actually drop the no-anchor weak tail.
    #   _shadow:  log/measure what WOULD drop without dropping (eval mode).
    #   _distance_floor: results at or below this vector distance are ALWAYS
    #       kept (strong semantic matches), regardless of term overlap.
    recall_relevance_gate_enabled: bool = False
    recall_relevance_gate_shadow: bool = False
    recall_relevance_gate_distance_floor: float = 0.25

    # Write-time content security (see utils/content_security.py). Ported from
    # wfr-memory-commons (further-memory) dlp.py + content_trust.py — the
    # pure-Python halves only. Applied in the universal write funnel
    # index_long_term_memories(), so every write path is covered.
    #   _sanitization: NFC-normalize + strip control/zero-width/bidi chars
    #       (removal-only, cheap, defends against obfuscated-injection storage).
    #   _secret_redaction: scrub API keys / private-key blocks / tokens to
    #       [REDACTED:<label>] before embed/store (a stored secret is a RAG
    #       re-injection/exfil target). Redact-not-reject.
    #   _injection_scan: flag (log + telemetry) instruction-shaped text; never
    #       rejects or mutates the record (flag-and-keep heuristic).
    # All default ON; sanitization + redaction are removal-only and safe.
    memory_text_sanitization_enabled: bool = True
    memory_secret_redaction_enabled: bool = True
    memory_injection_scan_enabled: bool = True

    # Reference-record write protection — trust-rank mutation guard (C1, ported
    # from wfr-memory-commons content_trust.py). When enabled, a lower-trust
    # ('agent') caller cannot supersede/delete a higher-trust ('operator')
    # record. The caller tier is derived server-side from the X-Operator-Token
    # header checked against memory_operator_token; the agent path does not hold
    # the token, so it cannot forge an OPERATOR write or escape the gate.
    #
    # DORMANT BY DEFAULT: with memory_operator_token unset, no write is ever
    # stamped OPERATOR, so the guard can never fire (record_trust_level → 'agent'
    # for every record). Set MEMORY_OPERATOR_TOKEN and have operator scripts send
    # X-Operator-Token to opt in. The _enabled flag is the kill switch for the
    # guard logic itself even when a token is configured.
    memory_reference_protection_enabled: bool = True
    memory_operator_token: str | None = None

    # Embedding-order verification (C2, ported from wfr-memory-commons
    # embed_verify.py). add_memories batch-embeds and zip(strict=True)s the
    # result onto records — strict zip catches a length mismatch but NOT a
    # silent reorder by the provider (wrong vector on wrong record, invisible at
    # the boundary). When enabled, a multi-record store re-embeds a small sample
    # and cosine-compares against the batched vectors; a confirmed reorder fails
    # the write closed (the corrupted batch is never persisted). Default OFF —
    # the hot path does not pay the extra ~3 embeds per multi-record batch unless
    # an operator opts in (e.g. to audit a provider). Single-record stores are
    # never checked (a batch of one cannot be reordered).
    memory_verify_embed_order: bool = False

    # Read/egress-side bulk-exfiltration volume guard (C5, ported from
    # wfr-memory-commons egress_dlp.py; see utils/egress_guard.py). Per-request
    # recall limit is already bounded, so the exfil vector is cross-request
    # cumulative volume — a compromised plugin or runaway loop draining the corpus
    # via repeated/offset-walking recalls. A single GLOBAL fixed-window Redis
    # counter (single-tenant; no per-consumer keying) sums records RETURNED and
    # flags when the window total exceeds the soft cap.
    #   _enabled: run the guard. DEFAULT-ON but DETECT-ONLY — it only logs +
    #       emits telemetry (memory_server.egress_guard.flagged); it NEVER blocks
    #       a recall. Fail-open on any Redis error. Observe the baseline, tune the
    #       cap, then consider enforcement in a later change.
    #   _window_seconds / _max_records: fixed-window width + soft record cap. The
    #       window is hard (not sliding), so a boundary-straddling burst can reach
    #       ~2x the cap across two adjacent windows before flagging — tune
    #       accordingly. Default 60s / 2000 records (mirrors the upstream
    #       "1500 records/min stays under every request-rate bucket" anomaly).
    memory_egress_guard_enabled: bool = True
    memory_egress_guard_window_seconds: int = 60
    memory_egress_guard_max_records: int = 2000

    # Compaction settings
    # Set to 0 to disable automatic compaction entirely.
    # Previously 10 (every 10 min). Disabled 2026-03-10 because the semantic
    # merge phase was destructive. Hash-based compaction can still be triggered
    # manually via the /compact endpoint if needed.
    compaction_every_minutes: int = 0

    # Docket task timeout for LLM-dependent tasks (in minutes)
    # This controls how long tasks like memory compaction, extraction, and summarization
    # can run before being cancelled. Should be less than the task schedule intervals.
    llm_task_timeout_minutes: int = 5

    # Progressive summarization prompt template
    progressive_summarization_prompt: str = """You are a precise summarization assistant. Your task is to progressively
summarize conversation history while maintaining critical context and accuracy.

INSTRUCTIONS:
1. Build upon the previous summary by incorporating new information chronologically
2. Preserve key details: names, technical terms, code references, and important decisions
3. Maintain the temporal sequence of events and discussions
4. For technical discussions, keep specific terms, versions, and implementation details
5. For code-related content, preserve function names, file paths, and important parameters
6. If the new content is irrelevant or doesn't add value, return "NONE"
7. Keep the summary concise but complete - aim for 2-3 sentences unless more detail is crucial
8. Use neutral, factual language

EXAMPLE
Current summary:
The user inquires about retirement investment options, specifically comparing
traditional IRAs and Roth IRAs. The assistant explains the key differences in
tax treatment, with traditional IRAs offering immediate tax deductions and Roth
IRAs providing tax-free withdrawals in retirement.

New lines of conversation:
Human: What factors should I consider when deciding between the two?
Assistant: Several key factors influence this decision: 1) Your current tax
bracket vs. expected retirement tax bracket, 2) Time horizon until retirement,
3) Current income and eligibility for Roth IRA contributions, and 4) Desire for
flexibility in retirement withdrawals. For example, if you expect to be in a
higher tax bracket during retirement, a Roth IRA might be more advantageous
since qualified withdrawals are tax-free. Additionally, Roth IRAs don't have
required minimum distributions (RMDs) during your lifetime, offering more
flexibility in estate planning.

New summary:
The discussion covers retirement investment options, comparing traditional and
Roth IRAs' tax implications, with traditional IRAs offering immediate deductions
and Roth IRAs providing tax-free withdrawals. The conversation expands to cover
decision factors including current vs. future tax brackets, retirement timeline,
income eligibility, and withdrawal flexibility, with specific emphasis on Roth
IRA advantages for those expecting higher retirement tax brackets and the
benefit of no required minimum distributions. END OF EXAMPLE

Current summary:
{prev_summary}

New lines of conversation:
{messages_joined}

New summary:
"""

    @field_validator("progressive_summarization_prompt")
    @classmethod
    def validate_progressive_summarization_prompt(cls, v: str) -> str:
        """Validate that the progressive summarization prompt contains required placeholders."""
        required_vars = ["prev_summary", "messages_joined"]
        missing_vars = [var for var in required_vars if f"{{{var}}}" not in v]

        if missing_vars:
            raise ValueError(
                f"progressive_summarization_prompt must contain the following placeholders: "
                f"{', '.join(f'{{{var}}}' for var in missing_vars)}"
            )

        return v

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"  # Ignore extra environment variables

    @property
    def generation_model_config(self) -> ModelConfig | None:
        """Get configuration for the generation model."""
        return MODEL_CONFIGS.get(self.generation_model)

    @property
    def embedding_model_config(self) -> ModelConfig | None:
        """Get configuration for the embedding model."""
        return MODEL_CONFIGS.get(self.embedding_model)

    @property
    def aws_credentials(self) -> dict[str, str]:
        """
        Get a dictionary of AWS credentials.
        """
        if not self.aws_access_key_id or not self.aws_secret_access_key:
            err_msg = "AWS access key ID and secret access key are missing. Please set them in the environment."
            logger.error(err_msg)
            raise ValueError(err_msg)

        credentials: dict[str, str] = {
            "aws_access_key_id": self.aws_access_key_id,
            "aws_secret_access_key": self.aws_secret_access_key,
        }
        if self.aws_session_token:
            # The session token is optional (only for STS).
            credentials["aws_session_token"] = self.aws_session_token

        return credentials

    @property
    def aws_region(self) -> str:
        """
        Get the AWS region.
        """
        if not self.region_name:
            raise ValueError("Missing environment variable 'REGION_NAME'.")
        return self.region_name

    def load_yaml_config(self, config_path: str) -> dict[str, Any]:
        """Load configuration from YAML file."""
        if not os.path.exists(config_path):
            return {}
        with open(config_path) as f:
            return yaml.safe_load(f) or {}


settings = Settings()


def family_registry_path() -> str:
    """The family registry file every reader uses: ``settings.family_json_path``, ``~`` expanded.

    Why one helper: two of the three registry readers used to hardcode
    ``~/.openclaw/family.json`` and ignore the setting, so a configured path (and
    the test suite's synthetic roster) only reached one of them.
    """
    return os.path.expanduser(settings.family_json_path)


def get_config():
    """Get configuration from environment and settings files."""
    config_data = {}

    # If REDIS_MEMORY_CONFIG is set, load config from file
    config_file = os.getenv("REDIS_MEMORY_CONFIG")
    if config_file:
        try:
            with open(config_file) as f:
                if config_file.endswith((".yaml", ".yml")):
                    config_data = yaml.safe_load(f) or {}
                else:
                    # Assume JSON
                    import json

                    config_data = json.load(f) or {}
        except FileNotFoundError:
            print(f"Warning: Config file {config_file} not found")
        except Exception as e:
            print(f"Warning: Error loading config file {config_file}: {e}")

    # Environment variables override file config
    for key, value in os.environ.items():
        if key.startswith("REDIS_MEMORY_"):
            config_key = key[13:].lower()  # Remove REDIS_MEMORY_ prefix
            config_data[config_key] = value

    return config_data
