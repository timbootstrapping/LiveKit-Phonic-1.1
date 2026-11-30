"""Offline startup checks; conversational behavior is covered by scenarios.yaml."""

import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from livekit.agents import llm

import agent


class CompletedGreeting:
    def __init__(self, replied, error):
        self.chat_items = [object()] if replied else []
        self.interrupted = False
        self.error = error
        self.awaited = False

    async def wait(self):
        self.awaited = True
        return self

    def __await__(self):
        return self.wait().__await__()

    def exception(self):
        assert self.awaited
        return self.error


@pytest.mark.parametrize(
    ("replied", "error", "message"),
    [
        (True, None, None),
        (False, None, "Phonic chose not to greet"),
        (
            False,
            llm.RealtimeError("generate_reply timed out."),
            "Phonic did not complete",
        ),
    ],
)
async def test_startup_handles_greeting_outcomes(
    monkeypatch, caplog, replied, error, message
):
    greeting = CompletedGreeting(replied, error)
    session = SimpleNamespace(
        start=AsyncMock(), generate_reply=Mock(return_value=greeting)
    )
    ctx = SimpleNamespace(room=SimpleNamespace(name="test-room"), connect=AsyncMock())
    monkeypatch.setattr(agent, "AgentSession", Mock(return_value=session))
    monkeypatch.setattr(agent.phonic.realtime, "RealtimeModel", Mock())
    monkeypatch.setattr(agent.ai_coustics, "audio_enhancement", Mock(return_value=None))

    with caplog.at_level(logging.INFO, logger="agent"):
        await agent.my_agent(ctx)

    session.start.assert_awaited_once()
    ctx.connect.assert_awaited_once()
    session.generate_reply.assert_called_once()
    assert greeting.awaited
    if message:
        assert message in caplog.text
    else:
        assert not caplog.records
