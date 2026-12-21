"""
Unit tests for the LLMClient facade.

These tests use standard mocking to verify the facade's behavior
without making actual API calls.
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from agent_memory_server.llm import (
    ChatCompletionResponse,
    EmbeddingResponse,
    LLMClient,
)


class TestChatCompletionResponse:
    """Tests for ChatCompletionResponse Pydantic model."""

    def test_frozen_model(self):
        """ChatCompletionResponse should be immutable."""
        from pydantic import ValidationError

        response = ChatCompletionResponse(
            content="test",
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            model="gpt-4o",
        )
        with pytest.raises(ValidationError, match="frozen"):
            response.content = "modified"

    def test_default_raw_response(self):
        """raw_response should default to None."""
        response = ChatCompletionResponse(
            content="test",
            finish_reason="stop",
            prompt_tokens=10,
            completion_tokens=5,
            total_tokens=15,
            model="gpt-4o",
        )
        assert response.raw_response is None


class TestEmbeddingResponse:
    """Tests for EmbeddingResponse Pydantic model."""

    def test_frozen_model(self):
        """EmbeddingResponse should be immutable."""
        from pydantic import ValidationError

        response = EmbeddingResponse(
            embeddings=[[0.1, 0.2]],
            total_tokens=5,
            model="text-embedding-3-small",
        )
        with pytest.raises(ValidationError, match="frozen"):
            response.model = "modified"


# NOTE: TestLLMClientModelNameMapping was removed because LiteLLM now handles
# provider detection automatically. The MODEL_NAME_MAP and _resolve_model_name()
# method were removed as part of the LiteLLM integration simplification.
# See dev_docs/litellm_redundancy_analysis.md for details.


def _create_mock_litellm_chat_response(
    content: str = "Mock response",
    finish_reason: str = "stop",
    prompt_tokens: int = 10,
    completion_tokens: int = 5,
    model: str = "gpt-4o",
) -> MagicMock:
    """Create a mock LiteLLM chat completion response."""
    mock_response = MagicMock()
    mock_response.choices = [
        MagicMock(
            message=MagicMock(content=content),
            finish_reason=finish_reason,
        )
    ]
    mock_response.usage = MagicMock(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        total_tokens=prompt_tokens + completion_tokens,
    )
    mock_response.model = model
    return mock_response


def _create_mock_litellm_embedding_response(
    embeddings: list[list[float]] | None = None,
    total_tokens: int = 5,
    model: str = "text-embedding-3-small",
) -> MagicMock:
    """Create a mock LiteLLM embedding response."""
    if embeddings is None:
        embeddings = [[0.1, 0.2, 0.3]]
    mock_response = MagicMock()
    # LiteLLM returns data as list of dicts with "embedding" key
    mock_response.data = [{"embedding": emb} for emb in embeddings]
    mock_response.usage = MagicMock(total_tokens=total_tokens)
    mock_response.model = model
    return mock_response


class TestLLMClientChatCompletion:
    """Tests for create_chat_completion method."""

    @pytest.mark.asyncio
    async def test_basic_chat_completion(self):
        """Basic chat completion should work with mocked LiteLLM."""
        mock_response = _create_mock_litellm_chat_response()

        with patch(
            "agent_memory_server.llm.client.acompletion",
            new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_acompletion:
            response = await LLMClient.create_chat_completion(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
            )

            assert response.content == "Mock response"
            assert response.finish_reason == "stop"
            assert response.total_tokens == 15
            mock_acompletion.assert_called_once()
            call_kwargs = mock_acompletion.call_args.kwargs
            assert call_kwargs["model"] == "gpt-4o"
            assert call_kwargs["messages"] == [{"role": "user", "content": "Hello"}]

    @pytest.mark.asyncio
    async def test_chat_completion_with_parameters(self):
        """Chat completion should pass all parameters to LiteLLM."""
        mock_response = _create_mock_litellm_chat_response()

        with patch(
            "agent_memory_server.llm.client.acompletion",
            new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_acompletion:
            await LLMClient.create_chat_completion(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                temperature=0.5,
                max_tokens=100,
                response_format={"type": "json_object"},
                api_base="https://custom.api.com",
                api_key="custom-key",
            )

            call_kwargs = mock_acompletion.call_args.kwargs
            assert call_kwargs["temperature"] == 0.5
            assert call_kwargs["max_tokens"] == 100
            assert call_kwargs["response_format"] == {"type": "json_object"}
            assert call_kwargs["api_base"] == "https://custom.api.com"
            assert call_kwargs["api_key"] == "custom-key"

    @pytest.mark.asyncio
    async def test_chat_completion_kwargs_passthrough(self):
        """Extra kwargs should be passed through to LiteLLM."""
        mock_response = _create_mock_litellm_chat_response()

        with patch(
            "agent_memory_server.llm.client.acompletion",
            new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_acompletion:
            await LLMClient.create_chat_completion(
                model="gpt-4o",
                messages=[{"role": "user", "content": "Hello"}],
                tools=[{"type": "function", "function": {"name": "test"}}],
                tool_choice="auto",
            )

            call_kwargs = mock_acompletion.call_args.kwargs
            assert call_kwargs["tools"] == [
                {"type": "function", "function": {"name": "test"}}
            ]
            assert call_kwargs["tool_choice"] == "auto"


class TestLLMClientEmbedding:
    """Tests for create_embedding method."""

    @pytest.mark.asyncio
    async def test_basic_embedding(self):
        """Basic embedding should work with mocked LiteLLM."""
        mock_response = _create_mock_litellm_embedding_response()

        with patch(
            "agent_memory_server.llm.client.aembedding",
            new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_aembedding:
            response = await LLMClient.create_embedding(
                model="text-embedding-3-small",
                input_texts=["Hello world"],
            )

            assert response.embeddings == [[0.1, 0.2, 0.3]]
            assert response.total_tokens == 5
            mock_aembedding.assert_called_once()
            call_kwargs = mock_aembedding.call_args.kwargs
            assert call_kwargs["model"] == "text-embedding-3-small"
            assert call_kwargs["input"] == ["Hello world"]

    @pytest.mark.asyncio
    async def test_embedding_with_custom_endpoint(self):
        """Embedding should support custom API endpoints."""
        mock_response = _create_mock_litellm_embedding_response()

        with patch(
            "agent_memory_server.llm.client.aembedding",
            new_callable=AsyncMock,
            return_value=mock_response,
        ) as mock_aembedding:
            await LLMClient.create_embedding(
                model="text-embedding-3-small",
                input_texts=["Hello"],
                api_base="https://custom.api.com",
                api_key="custom-key",
            )

            call_kwargs = mock_aembedding.call_args.kwargs
            assert call_kwargs["api_base"] == "https://custom.api.com"
            assert call_kwargs["api_key"] == "custom-key"

    @pytest.mark.asyncio
    async def test_embedding_multiple_texts(self):
        """Embedding should handle multiple input texts."""
        mock_response = _create_mock_litellm_embedding_response(
            embeddings=[[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]],
            total_tokens=15,
        )

        with patch(
            "agent_memory_server.llm.client.aembedding",
            new_callable=AsyncMock,
            return_value=mock_response,
        ):
            response = await LLMClient.create_embedding(
                model="text-embedding-3-small",
                input_texts=["Text 1", "Text 2", "Text 3"],
            )

            assert len(response.embeddings) == 3
            assert response.total_tokens == 15


# =============================================================================
# Tests for create_embeddings and _map_provider
# =============================================================================


class TestCreateEmbeddings:
    """Tests for LLMClient.create_embeddings() factory method."""

    def test_unknown_embedding_model_returns_litellm_embeddings(self):
        """create_embeddings should return LiteLLMEmbeddings for unknown models."""
        from unittest.mock import patch

        from agent_memory_server.llm.embeddings import LiteLLMEmbeddings

        with patch("agent_memory_server.config.settings") as mock_settings:
            mock_settings.embedding_model = "unknown-embedding-model"
            mock_settings.embedding_model_config = None  # Unknown model returns None
            mock_settings.openai_api_key = None
            mock_settings.openai_api_base = None
            mock_settings.redisvl_vector_dimensions = 768

            embeddings = LLMClient.create_embeddings()

            # Should return LiteLLMEmbeddings (LiteLLM handles unknown models)
            assert isinstance(embeddings, LiteLLMEmbeddings)
            assert embeddings.model == "unknown-embedding-model"
            assert embeddings._dimensions == 768

    def test_anthropic_embedding_raises_error(self):
        """create_embeddings should raise ModelValidationError for Anthropic models."""
        from unittest.mock import MagicMock, patch

        from agent_memory_server.config import ModelProvider
        from agent_memory_server.llm.exceptions import ModelValidationError

        with patch("agent_memory_server.config.settings") as mock_settings:
            mock_config = MagicMock()
            mock_config.provider = ModelProvider.ANTHROPIC
            mock_settings.embedding_model = "claude-3-embedding"
            mock_settings.embedding_model_config = mock_config

            with pytest.raises(
                ModelValidationError,
                match="Anthropic does not provide embedding models",
            ):
                LLMClient.create_embeddings()

    def test_openai_embedding_returns_litellm_embeddings(self):
        """create_embeddings should return LiteLLMEmbeddings for OpenAI provider."""
        from unittest.mock import MagicMock, patch

        from agent_memory_server.config import ModelProvider
        from agent_memory_server.llm.embeddings import LiteLLMEmbeddings

        with patch("agent_memory_server.config.settings") as mock_settings:
            mock_config = MagicMock()
            mock_config.provider = ModelProvider.OPENAI
            mock_config.embedding_dimensions = 1536
            mock_settings.embedding_model = "text-embedding-3-small"
            mock_settings.embedding_model_config = mock_config
            mock_settings.openai_api_key = "test-key"
            mock_settings.openai_api_base = None

            embeddings = LLMClient.create_embeddings()

            # Should return LiteLLMEmbeddings
            assert isinstance(embeddings, LiteLLMEmbeddings)
            assert embeddings.model == "text-embedding-3-small"
            assert embeddings._dimensions == 1536

    def test_bedrock_embedding_adds_prefix_with_warning(self):
        """create_embeddings should add bedrock/ prefix and warn for unprefixed models."""
        import warnings
        from unittest.mock import MagicMock, patch

        from agent_memory_server.config import ModelProvider
        from agent_memory_server.llm.embeddings import LiteLLMEmbeddings

        with patch("agent_memory_server.config.settings") as mock_settings:
            mock_config = MagicMock()
            mock_config.provider = ModelProvider.AWS_BEDROCK
            mock_config.embedding_dimensions = 1024
            mock_settings.embedding_model = "amazon.titan-embed-text-v2:0"
            mock_settings.embedding_model_config = mock_config
            mock_settings.openai_api_key = None
            mock_settings.openai_api_base = None

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                embeddings = LLMClient.create_embeddings()

                # Should have emitted a deprecation warning
                assert len(w) == 1
                assert issubclass(w[0].category, DeprecationWarning)
                assert "bedrock/" in str(w[0].message)

            # Should return LiteLLMEmbeddings with prefixed model
            assert isinstance(embeddings, LiteLLMEmbeddings)
            assert embeddings.model == "bedrock/amazon.titan-embed-text-v2:0"

    def test_bedrock_embedding_with_prefix_no_warning(self):
        """create_embeddings should not warn for properly prefixed Bedrock models."""
        import warnings
        from unittest.mock import MagicMock, patch

        from agent_memory_server.config import ModelProvider
        from agent_memory_server.llm.embeddings import LiteLLMEmbeddings

        with patch("agent_memory_server.config.settings") as mock_settings:
            mock_config = MagicMock()
            mock_config.provider = ModelProvider.AWS_BEDROCK
            mock_config.embedding_dimensions = 1024
            mock_settings.embedding_model = "bedrock/amazon.titan-embed-text-v2:0"
            mock_settings.embedding_model_config = mock_config
            mock_settings.openai_api_key = None
            mock_settings.openai_api_base = None

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                embeddings = LLMClient.create_embeddings()

                # Should NOT have emitted a deprecation warning
                deprecation_warnings = [
                    x for x in w if issubclass(x.category, DeprecationWarning)
                ]
                assert len(deprecation_warnings) == 0

            # Should return LiteLLMEmbeddings with model unchanged
            assert isinstance(embeddings, LiteLLMEmbeddings)
            assert embeddings.model == "bedrock/amazon.titan-embed-text-v2:0"


class TestMapProvider:
    """Tests for LLMClient._map_provider() method."""

    def test_map_provider_openai(self):
        """_map_provider should map 'openai' to ModelProvider.OPENAI."""
        from agent_memory_server.config import ModelProvider

        result = LLMClient._map_provider("openai")
        assert result == ModelProvider.OPENAI

    def test_map_provider_anthropic(self):
        """_map_provider should map 'anthropic' to ModelProvider.ANTHROPIC."""
        from agent_memory_server.config import ModelProvider

        result = LLMClient._map_provider("anthropic")
        assert result == ModelProvider.ANTHROPIC

    def test_map_provider_bedrock(self):
        """_map_provider should map 'bedrock' to ModelProvider.AWS_BEDROCK."""
        from agent_memory_server.config import ModelProvider

        result = LLMClient._map_provider("bedrock")
        assert result == ModelProvider.AWS_BEDROCK

    def test_map_provider_azure_maps_to_openai(self):
        """_map_provider should map 'azure' to ModelProvider.OPENAI."""
        from agent_memory_server.config import ModelProvider

        result = LLMClient._map_provider("azure")
        assert result == ModelProvider.OPENAI

    def test_map_provider_unknown_returns_other(self):
        """_map_provider should return OTHER for unknown providers (Gemini, Ollama, etc.)."""
        from agent_memory_server.config import ModelProvider

        # Unknown providers should return OTHER, not raise an error
        # This allows LiteLLM to handle all providers natively
        assert LLMClient._map_provider("gemini") == ModelProvider.OTHER
        assert LLMClient._map_provider("ollama") == ModelProvider.OTHER
        assert LLMClient._map_provider("cohere") == ModelProvider.OTHER
        assert LLMClient._map_provider("vertex_ai") == ModelProvider.OTHER
        assert LLMClient._map_provider("huggingface") == ModelProvider.OTHER


# =============================================================================
# Integration Tests (require API keys)
# =============================================================================
# Run with: uv run pytest tests/test_llm_client.py --run-api-tests -v


@pytest.mark.requires_api_keys
class TestLLMClientIntegrationOpenAI:
    """Integration tests for LLMClient with real OpenAI API calls.

    These tests require OPENAI_API_KEY to be set in the environment.
    Run with: uv run pytest tests/test_llm_client.py --run-api-tests
    """

    @pytest.mark.asyncio
    async def test_openai_chat_completion(self):
        """Test real OpenAI chat completion."""
        response = await LLMClient.create_chat_completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Say 'hello' and nothing else."}],
            temperature=0.0,
            max_tokens=10,
        )

        assert response.content is not None
        assert len(response.content) > 0
        assert "hello" in response.content.lower()
        assert response.finish_reason in ("stop", "length")
        assert response.prompt_tokens > 0
        assert response.completion_tokens > 0
        assert (
            response.total_tokens == response.prompt_tokens + response.completion_tokens
        )
        assert "gpt-4o-mini" in response.model

    @pytest.mark.asyncio
    async def test_openai_chat_completion_json_mode(self):
        """Test OpenAI chat completion with JSON response format."""
        response = await LLMClient.create_chat_completion(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "user",
                    "content": "Return a JSON object with a single key 'greeting' and value 'hello'.",
                }
            ],
            temperature=0.0,
            max_tokens=50,
            response_format={"type": "json_object"},
        )

        assert response.content is not None
        # Verify it's valid JSON
        import json

        parsed = json.loads(response.content)
        assert "greeting" in parsed
        assert parsed["greeting"].lower() == "hello"

    @pytest.mark.asyncio
    async def test_openai_embedding(self):
        """Test real OpenAI embedding creation."""
        response = await LLMClient.create_embedding(
            model="text-embedding-3-small",
            input_texts=["Hello, world!", "This is a test."],
        )

        assert len(response.embeddings) == 2
        assert len(response.embeddings[0]) > 0  # Has dimensions
        assert len(response.embeddings[1]) > 0
        assert response.total_tokens > 0
        assert "text-embedding-3-small" in response.model

    @pytest.mark.asyncio
    async def test_openai_embedding_single_text(self):
        """Test OpenAI embedding with single text input."""
        response = await LLMClient.create_embedding(
            model="text-embedding-3-small",
            input_texts=["Single text for embedding"],
        )

        assert len(response.embeddings) == 1
        # text-embedding-3-small has 1536 dimensions
        assert len(response.embeddings[0]) == 1536


@pytest.mark.requires_api_keys
class TestLLMClientIntegrationModelMapping:
    """Integration tests verifying model name mapping works with real APIs."""

    @pytest.mark.asyncio
    async def test_model_name_without_prefix(self):
        """Test that model names without provider prefix work correctly."""
        # Using "gpt-4o-mini" should be mapped to "openai/gpt-4o-mini"
        response = await LLMClient.create_chat_completion(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Say 'test' only."}],
            temperature=0.0,
            max_tokens=5,
        )

        assert response.content is not None
        assert "gpt-4o-mini" in response.model

    @pytest.mark.asyncio
    async def test_model_name_with_prefix(self):
        """Test that model names with provider prefix work correctly."""
        # Using "openai/gpt-4o-mini" should pass through unchanged
        response = await LLMClient.create_chat_completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": "Say 'test' only."}],
            temperature=0.0,
            max_tokens=5,
        )

        assert response.content is not None
        assert "gpt-4o-mini" in response.model


@pytest.mark.requires_api_keys
class TestLLMClientIntegrationErrorHandling:
    """Integration tests for error handling with real API calls."""

    @pytest.mark.asyncio
    async def test_invalid_model_raises_error(self):
        """Test that invalid model names raise appropriate errors."""
        import litellm

        with pytest.raises(litellm.exceptions.NotFoundError):
            await LLMClient.create_chat_completion(
                model="openai/nonexistent-model-xyz",
                messages=[{"role": "user", "content": "Hello"}],
            )

    @pytest.mark.asyncio
    async def test_empty_messages_raises_error(self):
        """Test that empty messages list raises an error."""
        import litellm

        with pytest.raises(litellm.exceptions.BadRequestError):
            await LLMClient.create_chat_completion(
                model="gpt-4o-mini",
                messages=[],
            )


@pytest.mark.requires_api_keys
class TestLLMClientIntegrationHuggingFace:
    """Integration tests for LLMClient with HuggingFace via LiteLLM.

    These tests require HF_TOKEN to be set in the environment.
    Run with: uv run pytest tests/test_llm_client.py --run-api-tests
    """

    @pytest.mark.asyncio
    async def test_huggingface_chat_completion(self):
        """Test HuggingFace chat completion via LiteLLM serverless inference."""
        import os

        if not os.environ.get("HF_TOKEN"):
            pytest.skip("HF_TOKEN not set")

        response = await LLMClient.create_chat_completion(
            model="huggingface/meta-llama/Llama-3.3-70B-Instruct",
            messages=[{"role": "user", "content": "Say 'hello' and nothing else."}],
            temperature=0.0,
            max_tokens=10,
        )

        assert response.content is not None
        assert len(response.content) > 0
        assert response.finish_reason in ("stop", "length", "eos")
        assert response.total_tokens > 0

    @pytest.mark.asyncio
    async def test_huggingface_embedding(self):
        """Test HuggingFace embedding via LiteLLM."""
        import os

        if not os.environ.get("HF_TOKEN"):
            pytest.skip("HF_TOKEN not set")

        response = await LLMClient.create_embedding(
            model="huggingface/microsoft/codebert-base",
            input_texts=["Hello, world!", "This is a test."],
        )

        assert len(response.embeddings) == 2
        assert len(response.embeddings[0]) > 0  # Has dimensions
        assert len(response.embeddings[1]) > 0
        assert response.total_tokens >= 0  # Some providers return 0


@pytest.mark.requires_api_keys
class TestLLMClientIntegrationGemini:
    """Integration tests for LLMClient with Google Gemini via LiteLLM.

    These tests require GEMINI_API_KEY to be set in the environment.
    Run with: uv run pytest tests/test_llm_client.py --run-api-tests
    """

    @pytest.mark.asyncio
    async def test_gemini_chat_completion(self):
        """Test Gemini chat completion via LiteLLM."""
        import os

        if not os.environ.get("GEMINI_API_KEY"):
            pytest.skip("GEMINI_API_KEY not set")

        response = await LLMClient.create_chat_completion(
            model="gemini/gemini-1.5-flash",
            messages=[{"role": "user", "content": "Say 'hello' and nothing else."}],
            temperature=0.0,
            max_tokens=10,
        )

        assert response.content is not None
        assert len(response.content) > 0
        assert response.finish_reason in ("stop", "length", "STOP")
        assert response.total_tokens > 0
        assert "gemini" in response.model.lower()


class TestLLMClientFallback:
    """Tests for FALLBACK_GENERATION_MODEL local Ollama failover."""

    @pytest.mark.asyncio
    async def test_falls_back_to_ollama_when_primary_fails(self, monkeypatch):
        from agent_memory_server.config import settings

        monkeypatch.setattr(
            settings, "fallback_generation_model", "ollama_chat/gemma4:26b-a4b-it-qat"
        )
        monkeypatch.setenv("OLLAMA_API_BASE", "http://127.0.0.1:11434")
        monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)

        fallback_resp = MagicMock()
        fallback_resp.choices = [MagicMock()]
        fallback_resp.choices[0].message.content = '{"memories": []}'
        fallback_resp.choices[0].finish_reason = "stop"
        fallback_resp.usage = MagicMock(
            prompt_tokens=12, completion_tokens=6, total_tokens=18
        )
        fallback_resp.model = "ollama_chat/gemma4:26b-a4b-it-qat"

        calls: list[dict] = []

        async def _fake_acompletion(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise ConnectionError("Anthropic API unreachable")
            return fallback_resp

        with patch(
            "agent_memory_server.llm.client.acompletion", side_effect=_fake_acompletion
        ):
            res = await LLMClient.create_chat_completion(
                model="anthropic/claude-haiku-5-5",
                messages=[{"role": "user", "content": "hello"}],
                response_format={"type": "json_object"},
                api_key="cloud-key",  # pragma: allowlist secret
            )

        assert len(calls) == 2
        assert calls[0]["model"] == "anthropic/claude-haiku-5-5"
        assert calls[1]["model"] == "ollama_chat/gemma4:26b-a4b-it-qat"
        assert calls[1]["api_base"] == "http://127.0.0.1:11434"
        assert calls[1]["think"] is False
        assert calls[1]["num_ctx"] == 131072
        assert "api_key" not in calls[1]
        assert calls[1]["response_format"] == {"type": "json_object"}
        assert res.content == '{"memories": []}'
        assert res.model == "ollama_chat/gemma4:26b-a4b-it-qat"

    @pytest.mark.asyncio
    async def test_ollama_fallback_handles_empty_env_and_custom_num_ctx(
        self, monkeypatch
    ):
        from agent_memory_server.config import settings

        monkeypatch.setattr(
            settings, "fallback_generation_model", "ollama_chat/gemma4:26b-a4b-it-qat"
        )
        monkeypatch.setenv("OLLAMA_API_BASE", "")
        monkeypatch.setenv("OLLAMA_NUM_CTX", "32768")

        fallback_resp = MagicMock()
        fallback_resp.choices = [MagicMock()]
        fallback_resp.choices[0].message.content = '{"ok": true}'
        fallback_resp.choices[0].finish_reason = "stop"
        fallback_resp.usage = MagicMock(
            prompt_tokens=5, completion_tokens=3, total_tokens=8
        )
        fallback_resp.model = "ollama_chat/gemma4:26b-a4b-it-qat"

        calls: list[dict] = []

        async def _fake_acompletion(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise ConnectionError("offline")
            return fallback_resp

        with patch(
            "agent_memory_server.llm.client.acompletion", side_effect=_fake_acompletion
        ):
            await LLMClient.create_chat_completion(
                model="anthropic/claude-haiku-5-5",
                messages=[{"role": "user", "content": "hi"}],
            )

        assert calls[1]["api_base"] == "http://127.0.0.1:11434"
        assert calls[1]["num_ctx"] == 32768

    @pytest.mark.asyncio
    @pytest.mark.parametrize("bad_ctx", ["abc", "0", "-100"])
    async def test_ollama_fallback_handles_whitespace_base_and_invalid_num_ctx(
        self, monkeypatch, bad_ctx
    ):
        from agent_memory_server.config import settings

        monkeypatch.setattr(
            settings, "fallback_generation_model", "ollama_chat/gemma4:26b-a4b-it-qat"
        )
        monkeypatch.setenv("OLLAMA_API_BASE", "   ")
        monkeypatch.setenv("OLLAMA_NUM_CTX", bad_ctx)

        fallback_resp = MagicMock()
        fallback_resp.choices = [MagicMock()]
        fallback_resp.choices[0].message.content = '{"ok": true}'
        fallback_resp.choices[0].finish_reason = "stop"
        fallback_resp.usage = MagicMock(
            prompt_tokens=5, completion_tokens=3, total_tokens=8
        )
        fallback_resp.model = "ollama_chat/gemma4:26b-a4b-it-qat"

        calls: list[dict] = []

        async def _fake_acompletion(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise ConnectionError("offline")
            return fallback_resp

        with patch(
            "agent_memory_server.llm.client.acompletion", side_effect=_fake_acompletion
        ):
            await LLMClient.create_chat_completion(
                model="anthropic/claude-haiku-5-5",
                messages=[{"role": "user", "content": "hi"}],
            )

        assert calls[1]["api_base"] == "http://127.0.0.1:11434"
        assert calls[1]["num_ctx"] == 131072

    @pytest.mark.asyncio
    async def test_non_ollama_fallback_strips_primary_key_and_base(self, monkeypatch):
        from agent_memory_server.config import settings

        monkeypatch.setattr(
            settings, "fallback_generation_model", "openai/gpt-5.4-mini"
        )

        fallback_resp = MagicMock()
        fallback_resp.choices = [MagicMock()]
        fallback_resp.choices[0].message.content = '{"ok": true}'
        fallback_resp.choices[0].finish_reason = "stop"
        fallback_resp.usage = MagicMock(
            prompt_tokens=5, completion_tokens=3, total_tokens=8
        )
        fallback_resp.model = "openai/gpt-5.4-mini"

        calls: list[dict] = []

        async def _fake_acompletion(**kwargs):
            calls.append(kwargs)
            if len(calls) == 1:
                raise ConnectionError("primary down")
            return fallback_resp

        with patch(
            "agent_memory_server.llm.client.acompletion", side_effect=_fake_acompletion
        ):
            await LLMClient.create_chat_completion(
                model="anthropic/claude-haiku-5-5",
                messages=[{"role": "user", "content": "hi"}],
                api_base="https://custom-primary.example",
                api_key="primary-key",  # pragma: allowlist secret
            )

        assert len(calls) == 2
        assert calls[1]["model"] == "openai/gpt-5.4-mini"
        assert "api_key" not in calls[1]
        assert "api_base" not in calls[1]
        assert "think" not in calls[1]
        assert "num_ctx" not in calls[1]

    @pytest.mark.asyncio
    async def test_propagates_when_both_primary_and_fallback_fail(self, monkeypatch):
        from agent_memory_server.config import settings

        monkeypatch.setattr(
            settings, "fallback_generation_model", "ollama_chat/gemma4:26b-a4b-it-qat"
        )
        with patch(
            "agent_memory_server.llm.client.acompletion",
            new_callable=AsyncMock,
            side_effect=[
                ConnectionError("cloud down"),
                TimeoutError("ollama timed out"),
            ],
        ) as mock_acomp:
            with pytest.raises(TimeoutError, match="ollama timed out"):
                await LLMClient.create_chat_completion(
                    model="anthropic/claude-haiku-5-5",
                    messages=[{"role": "user", "content": "hello"}],
                )
            assert mock_acomp.await_count == 2

    @pytest.mark.asyncio
    async def test_no_fallback_when_unset_or_same_model(self, monkeypatch):
        from agent_memory_server.config import settings

        monkeypatch.setattr(settings, "fallback_generation_model", None)
        with patch(
            "agent_memory_server.llm.client.acompletion",
            new_callable=AsyncMock,
            side_effect=RuntimeError("boom"),
        ) as mock_acomp:
            with pytest.raises(RuntimeError, match="boom"):
                await LLMClient.create_chat_completion(
                    model="anthropic/claude-haiku-5-5",
                    messages=[{"role": "user", "content": "hello"}],
                )
            assert mock_acomp.await_count == 1

        monkeypatch.setattr(
            settings, "fallback_generation_model", "ollama_chat/gemma4:26b-a4b-it-qat"
        )
        with patch(
            "agent_memory_server.llm.client.acompletion",
            new_callable=AsyncMock,
            side_effect=RuntimeError("ollama down"),
        ) as mock_acomp:
            with pytest.raises(RuntimeError, match="ollama down"):
                await LLMClient.create_chat_completion(
                    model="ollama_chat/gemma4:26b-a4b-it-qat",
                    messages=[{"role": "user", "content": "hello"}],
                )
            assert mock_acomp.await_count == 1
