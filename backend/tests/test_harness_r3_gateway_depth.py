"""Review round 3 (conf9, the gateway half): a stream chunk nested too
deeply for Python's json parser is skipped like any other chunk that is
not JSON. It never raises RecursionError out of the gateway."""

from app.gateway_middleware import ChatStreamNormalizer
from app.gateway_router import error_in_event

DEEP = "[" * 200_000 + "]" * 200_000


def test_feed_sse_skips_a_deeply_nested_chunk():
    normalizer = ChatStreamNormalizer()
    assert normalizer.feed_sse(f"data: {DEEP}\n\n") == []
    assert normalizer.done is False


def test_error_in_event_reads_a_deeply_nested_first_event_as_no_error():
    assert error_in_event(f"data: {DEEP}\n\n") is None
