from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class SandboxConfig(BaseSettings):
    """Sandbox settings only, so `sandbox build|check` work without API keys."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    sandbox: Literal["docker", "off"] = "docker"
    sandbox_image: str = "research-agent-sandbox:1"
    sandbox_timeout: float = 30.0
    sandbox_memory: str = "256m"
    allowed_domains: str = ""  # comma-separated; empty = any public domain passing the URL policy
    docker_bin: str | None = None
    allowed_tools: str = "search,read_page,write_report"  # comma-separated tool allowlist


class Settings(SandboxConfig):
    # Model backends. MODEL_PROVIDER is tried first; FALLBACK_PROVIDER takes over when it fails
    # (for example a free OpenRouter model hitting its daily rate limit, HTTP 429).
    #   openrouter:  OpenRouter, needs OPENROUTER_API_KEY and OPENROUTER_MODEL (use a ":free" model)
    #   local:       any OpenAI-compatible server on this machine (Ollama, llama.cpp, LM Studio)
    #                running a model downloaded from the Hugging Face Hub; no key, no cost
    #   huggingface: Hugging Face Inference Providers, needs HF_TOKEN and HF_MODEL
    model_provider: Literal["openrouter", "local", "huggingface"] = "openrouter"
    fallback_provider: Literal["local", "huggingface", "openrouter", "none"] = "local"

    hf_token: str = ""
    hf_model: str = ""  # e.g. Qwen/Qwen2.5-72B-Instruct; must support tool calling
    hf_inference_provider: str = "auto"  # HF routes to a provider; or name one (e.g. "together")

    local_base_url: str = "http://localhost:11434/v1"  # Ollama's default
    local_model: str = "qwen3:4b"  # ~2.5 GB 4-bit, fits under 8 GB VRAM; or llama3.2:3b, hf.co/<user>/<repo>-GGUF

    openrouter_api_key: str = ""
    openrouter_model: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    # Web search. auto = Tavily when TAVILY_API_KEY is set, otherwise keyless DuckDuckGo.
    # With SEARCH_FALLBACK on, a failed Tavily search (e.g. free credits used up) retries on DuckDuckGo.
    search_provider: Literal["auto", "tavily", "duckduckgo"] = "auto"
    search_fallback: bool = True
    tavily_api_key: str = ""

    http_timeout: float = 20.0
    page_max_chars: int = 4000

    # loop controls
    max_steps: int = 25
    max_steps_multi: int = 60  # aggregate model turns across all sub-agents (--multi)
    max_subqueries: int = 3
    max_readers: int = 4
    max_pages: int = 8
    budget_usd: float = 0.50
    max_total_tokens: int = 200_000
    price_in_per_m: float | None = None
    price_out_per_m: float | None = None
    log_dir: str = "logs"

    @model_validator(mode="after")
    def _check_keys(self) -> "Settings":
        required = {
            "huggingface": ("hf_token", "hf_model"),
            "local": ("local_model",),
            "openrouter": ("openrouter_api_key", "openrouter_model"),
            "none": (),
        }
        names = required[self.model_provider] + required[self.fallback_provider]
        missing = [name.upper() for name in dict.fromkeys(names) if not getattr(self, name)]
        if self.search_provider == "tavily" and not self.tavily_api_key:
            missing.append("TAVILY_API_KEY")
        if missing:
            raise ValueError(
                f"MODEL_PROVIDER={self.model_provider} / FALLBACK_PROVIDER={self.fallback_provider} "
                f"need these set in .env: {', '.join(missing)}"
            )
        return self

    @property
    def resolved_search(self) -> Literal["tavily", "duckduckgo"]:
        if self.search_provider == "auto":
            return "tavily" if self.tavily_api_key else "duckduckgo"
        return self.search_provider
