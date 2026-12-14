"""Review round 3 (follow-up to conf13): how a failure to START a command
on a GPU box is classified.

asyncssh's create_process opens a channel, then sends the exec request.
ChannelOpenError means the box refused the channel or the exec request,
so the command never ran: a plain WorkspaceUnavailable. Any other failure
(the link dropped while the request was in flight) may come after the box
accepted it, so for a request that changes something the outcome is
unknown. A lookup (acting=False) is still a plain failure: nothing that
changes anything was sent."""

from __future__ import annotations

import asyncssh
import pytest

from app.harness.workspace import OutcomeUnknown, WorkspaceUnavailable
from tests.harness_support import make_git_repo, remote_test_adapter


def _fail_start(conn, exc: Exception, marker: str) -> None:
    original = conn.create_process

    async def create_process(command, **kwargs):
        if marker in command:
            raise exc
        return await original(command, **kwargs)

    conn.create_process = create_process


async def _adapter(tmp_path):
    work = tmp_path / "work"
    root = make_git_repo(work / "repo", {"a.txt": "one\n"})
    return remote_test_adapter(root, work)


async def test_a_dropped_link_while_starting_a_write_is_unknown(tmp_path):
    adapter, conn = await _adapter(tmp_path)
    _fail_start(conn, ConnectionResetError("SSH connection lost"), "-I")
    with pytest.raises(OutcomeUnknown):
        await adapter.write_entries([{"path": "a.txt", "data": b"two\n", "mode": "100644"}],
                                    replace=True)


async def test_a_refused_channel_is_a_plain_failure(tmp_path):
    adapter, conn = await _adapter(tmp_path)
    _fail_start(conn, asyncssh.ChannelOpenError(2, "Session request failed"), "-I")
    with pytest.raises(WorkspaceUnavailable) as caught:
        await adapter.write_entries([{"path": "a.txt", "data": b"two\n", "mode": "100644"}],
                                    replace=True)
    assert not isinstance(caught.value, OutcomeUnknown)


async def test_a_dropped_link_while_starting_a_lookup_is_a_plain_failure(tmp_path):
    adapter, conn = await _adapter(tmp_path)
    _fail_start(conn, ConnectionResetError("SSH connection lost"), "-I")
    with pytest.raises(WorkspaceUnavailable) as caught:
        await adapter.stat_paths(["a.txt"])
    assert not isinstance(caught.value, OutcomeUnknown)
