"""Standalone script to verify Anthropic/Claude connectivity for the market expansion agent."""

from __future__ import annotations

import logging
import os
import sys

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-20241022")
TEST_PROMPT = "Reply with exactly: Claude connection successful."


class AnthropicConfigurationError(ValueError):
    """Raised when required Anthropic environment variables are missing."""


class AnthropicConnectionError(RuntimeError):
    """Raised when the Anthropic API call fails."""


def test_anthropic_connection() -> str:
    """
    Send a minimal prompt to Claude and return the model response.

    Raises:
        AnthropicConfigurationError: If ANTHROPIC_API_KEY is not set.
        AnthropicConnectionError: If the API request fails.
    """
    api_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise AnthropicConfigurationError(
            "Missing required environment variable: ANTHROPIC_API_KEY"
        )

    llm = ChatAnthropic(model=DEFAULT_MODEL, temperature=0, api_key=api_key)

    try:
        response = llm.invoke(TEST_PROMPT)
    except Exception as exc:
        raise AnthropicConnectionError(f"Anthropic request failed: {exc}") from exc

    content = getattr(response, "content", None)
    if not content or not str(content).strip():
        raise AnthropicConnectionError("Claude returned an empty response.")

    return str(content).strip()


def main() -> int:
    """Run the Anthropic connection test and print the model response."""
    logger.info("Testing Anthropic/Claude connection with model: %s", DEFAULT_MODEL)

    try:
        reply = test_anthropic_connection()
    except AnthropicConfigurationError as exc:
        logger.error("Configuration error: %s", exc)
        logger.error("Ensure .env exists and ANTHROPIC_API_KEY is set.")
        return 1
    except AnthropicConnectionError as exc:
        logger.error("Connection error: %s", exc)
        return 1
    except Exception as exc:
        logger.exception("Unexpected error during Anthropic connection test: %s", exc)
        return 1

    logger.info("Anthropic/Claude connection successful.")
    print()
    print(reply)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
