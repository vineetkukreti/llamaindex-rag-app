"""What to tell a client when a call to OpenAI fails.

OpenAI's own messages are for the server log only: they can include part of the
API key or the organisation ID.
"""

import openai

UNAVAILABLE = "OpenAI could not be reached or had an internal error. Try again shortly."


def describe(exc: openai.OpenAIError) -> tuple[int, str]:
    """HTTP status and a message that is safe to show to clients.

    503 means the same request can work later, 504 that OpenAI was too slow, and
    502 that it refused the request. None is a 4xx: the client did nothing wrong,
    and passing on OpenAI's 401 or 429 would blame the client's own access.
    """
    if isinstance(exc, openai.APITimeoutError):  # a kind of APIConnectionError
        return 504, "OpenAI took too long to answer. Try again shortly."
    if isinstance(exc, openai.RateLimitError):
        if exc.code == "insufficient_quota":  # waiting does not help
            return 503, "The server's OpenAI account has no quota left. Check its plan and billing."
        return 503, "OpenAI is limiting this server's requests. Try again in a minute."
    if isinstance(exc, (openai.APIConnectionError, openai.InternalServerError)):
        return 503, UNAVAILABLE
    if isinstance(exc, (openai.AuthenticationError, openai.PermissionDeniedError)):
        return 503, "OpenAI rejected the server's API key. Check OPENAI_API_KEY."
    if not isinstance(exc, openai.APIError):  # raised before anything is sent
        return 503, "The server could not call OpenAI. Check that OPENAI_API_KEY is set."
    return 502, "OpenAI refused the request. See the server log for the reason."
