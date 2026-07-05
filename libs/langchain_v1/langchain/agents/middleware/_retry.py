"""Shared retry utilities for agent middleware.

This module contains common constants, utilities, and logic used by both
model and tool retry middleware implementations.
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Literal, TypeVar

if TYPE_CHECKING:
    from collections.abc import Awaitable

T = TypeVar("T")

# Type aliases
RetryOn = tuple[type[Exception], ...] | Callable[[Exception], bool]
"""Type for specifying which exceptions to retry on.

Can be either:
- A tuple of exception types to retry on (based on `isinstance` checks)
- A callable that takes an exception and returns `True` if it should be retried
"""

OnFailure = Literal["error", "continue"] | Callable[[Exception], str]
"""Type for specifying failure handling behavior.

Can be either:
- A literal action string (`'error'` or `'continue'`)
    - `'error'`: Re-raise the exception, stopping agent execution.
    - `'continue'`: Inject a message with the error details, allowing the agent to continue.

        For tool retries, a `ToolMessage` with the error details will be injected.

        For model retries, an `AIMessage` with the error details will be returned.
- A callable that takes an exception and returns a string for error message content
"""


def validate_retry_params(
    max_retries: int,
    initial_delay: float,
    max_delay: float,
    backoff_factor: float,
) -> None:
    """Validate retry parameters.

    Args:
        max_retries: Maximum number of retry attempts.
        initial_delay: Initial delay in seconds before first retry.
        max_delay: Maximum delay in seconds between retries.
        backoff_factor: Multiplier for exponential backoff.

    Raises:
        ValueError: If any parameter is invalid (negative values).
    """
    if max_retries < 0:
        msg = "max_retries must be >= 0"
        raise ValueError(msg)
    if initial_delay < 0:
        msg = "initial_delay must be >= 0"
        raise ValueError(msg)
    if max_delay < 0:
        msg = "max_delay must be >= 0"
        raise ValueError(msg)
    if backoff_factor < 0:
        msg = "backoff_factor must be >= 0"
        raise ValueError(msg)


def should_retry_exception(
    exc: Exception,
    retry_on: RetryOn,
) -> bool:
    """Check if an exception should trigger a retry.

    Args:
        exc: The exception that occurred.
        retry_on: Either a tuple of exception types to retry on, or a callable
            that takes an exception and returns `True` if it should be retried.

    Returns:
        `True` if the exception should be retried, `False` otherwise.
    """
    if callable(retry_on):
        return retry_on(exc)
    return isinstance(exc, retry_on)


def calculate_delay(
    retry_number: int,
    *,
    backoff_factor: float,
    initial_delay: float,
    max_delay: float,
    jitter: bool,
) -> float:
    """Calculate delay for a retry attempt with exponential backoff and optional jitter.

    Args:
        retry_number: The retry attempt number (0-indexed).
        backoff_factor: Multiplier for exponential backoff.

            Set to `0.0` for constant delay.
        initial_delay: Initial delay in seconds before first retry.
        max_delay: Maximum delay in seconds between retries.

            Caps exponential backoff growth.
        jitter: Whether to add random jitter to delay to avoid thundering herd.

    Returns:
        Delay in seconds before next retry.
    """
    if backoff_factor == 0.0:
        delay = initial_delay
    else:
        delay = initial_delay * (backoff_factor**retry_number)

    # Cap at max_delay
    delay = min(delay, max_delay)

    if jitter and delay > 0:
        jitter_amount = delay * 0.25  # ±25% jitter
        delay += random.uniform(-jitter_amount, jitter_amount)  # noqa: S311
        # Ensure delay is not negative after jitter
        delay = max(0, delay)

    return delay


def execute_with_retry(
    func: Callable[[], T],
    *,
    max_retries: int,
    retry_on: RetryOn,
    on_failure: Callable[[Exception, int], T],
    backoff_factor: float,
    initial_delay: float,
    max_delay: float,
    jitter: bool,
) -> T:
    """Run a callable, retrying on failure with exponential backoff.

    Args:
        func: Zero-argument callable to execute. Called once per attempt.
        max_retries: Maximum number of retry attempts after the initial call.
        retry_on: Either a tuple of exception types to retry on, or a callable
            that takes an exception and returns `True` if it should be retried.
        on_failure: Callback invoked with the exception and the number of
            attempts made when retries are exhausted or the exception is not
            retryable. Its return value becomes the return value of this
            function. It may also re-raise to propagate the failure.
        backoff_factor: Multiplier for exponential backoff.
        initial_delay: Initial delay in seconds before first retry.
        max_delay: Maximum delay in seconds between retries.
        jitter: Whether to add random jitter to delay to avoid thundering herd.

    Returns:
        The result of `func` on success, or the result of `on_failure`.

    Raises:
        RuntimeError: If the retry loop completes without returning. This
            should not happen.
    """
    for attempt in range(max_retries + 1):
        try:
            return func()
        except Exception as exc:
            attempts_made = attempt + 1  # attempt is 0-indexed

            # Handle failure immediately if the exception is not retryable or
            # no retries remain.
            if not should_retry_exception(exc, retry_on) or attempt >= max_retries:
                return on_failure(exc, attempts_made)

            delay = calculate_delay(
                attempt,
                backoff_factor=backoff_factor,
                initial_delay=initial_delay,
                max_delay=max_delay,
                jitter=jitter,
            )
            if delay > 0:
                time.sleep(delay)

    # Unreachable: loop always returns via func success or on_failure
    msg = "Unexpected: retry loop completed without returning"
    raise RuntimeError(msg)


async def aexecute_with_retry(
    func: Callable[[], Awaitable[T]],
    *,
    max_retries: int,
    retry_on: RetryOn,
    on_failure: Callable[[Exception, int], T],
    backoff_factor: float,
    initial_delay: float,
    max_delay: float,
    jitter: bool,
) -> T:
    """Run an async callable, retrying on failure with exponential backoff.

    Async counterpart to `execute_with_retry`. See that function for argument
    semantics; the only difference is that `func` returns an awaitable and
    delays are awaited via `asyncio.sleep`.

    Args:
        func: Zero-argument callable returning an awaitable. Awaited once per
            attempt.
        max_retries: Maximum number of retry attempts after the initial call.
        retry_on: Either a tuple of exception types to retry on, or a callable
            that takes an exception and returns `True` if it should be retried.
        on_failure: Callback invoked with the exception and the number of
            attempts made when retries are exhausted or the exception is not
            retryable.
        backoff_factor: Multiplier for exponential backoff.
        initial_delay: Initial delay in seconds before first retry.
        max_delay: Maximum delay in seconds between retries.
        jitter: Whether to add random jitter to delay to avoid thundering herd.

    Returns:
        The result of `func` on success, or the result of `on_failure`.

    Raises:
        RuntimeError: If the retry loop completes without returning. This
            should not happen.
    """
    for attempt in range(max_retries + 1):
        try:
            return await func()
        except Exception as exc:
            attempts_made = attempt + 1  # attempt is 0-indexed

            # Handle failure immediately if the exception is not retryable or
            # no retries remain.
            if not should_retry_exception(exc, retry_on) or attempt >= max_retries:
                return on_failure(exc, attempts_made)

            delay = calculate_delay(
                attempt,
                backoff_factor=backoff_factor,
                initial_delay=initial_delay,
                max_delay=max_delay,
                jitter=jitter,
            )
            if delay > 0:
                await asyncio.sleep(delay)

    # Unreachable: loop always returns via func success or on_failure
    msg = "Unexpected: retry loop completed without returning"
    raise RuntimeError(msg)
