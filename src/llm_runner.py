import logging
import os

from openai import OpenAI
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)


class LLMClient:
    def __init__(
        self,
        api_key,
        model: str = "gpt-5.6-luna",
        max_retries: int = 5,
        timeout: float = 120.0,
    ):
        self.model = model

        self.client = OpenAI(
            api_key=api_key,
            max_retries=max_retries,
            timeout=timeout,
        )

    def generate(
        self,
        messages: list[dict],
        temperature: float = 0.0,
        response_format: dict | None = None,
    ) -> str:
        try:
            kwargs = {
                "model": self.model,
                "messages": messages,
            }

            if response_format is not None:
                kwargs["response_format"] = response_format

            response = self.client.chat.completions.create(**kwargs)

            content = response.choices[0].message.content

            if content is None:
                raise ValueError("Model returned an empty response.")

            return content

        except RateLimitError:
            logging.exception("OpenAI rate limit exceeded.")
            raise

        except APITimeoutError:
            logging.exception("OpenAI request timed out.")
            raise

        except APIConnectionError:
            logging.exception("Failed to connect to OpenAI.")
            raise

        except APIStatusError:
            logging.exception("OpenAI API returned an error.")
            raise

    def close(self):
        self.client.close()
