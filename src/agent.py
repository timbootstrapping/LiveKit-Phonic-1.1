import logging
from pathlib import Path

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    TurnHandlingOptions,
    cli,
    room_io,
)
from livekit.plugins import ai_coustics, phonic

logger = logging.getLogger("agent")
PROMPT_DIR = Path(__file__).resolve().parent

load_dotenv(PROMPT_DIR.parent / ".env.local")


class Assistant(Agent):
    def __init__(self) -> None:
        # The released Phonic plugin accepts one system prompt, rather than
        # separate responses_options. Read both files before starting the call.
        super().__init__(
            instructions="\n\n".join(
                (PROMPT_DIR / name).read_text(encoding="utf-8").strip()
                for name in ("voice_instructions.md", "backend_instructions.md")
            ),
        )


server = AgentServer()


@server.rtc_session(agent_name="my-agent")
async def my_agent(ctx: JobContext):
    ctx.log_context_fields = {"room": ctx.room.name}

    session = AgentSession(
        # Reads PHONIC_API_KEY from the environment populated by .env.local.
        llm=phonic.realtime.RealtimeModel(
            phonic_model="phonic_v1_1",
            voice="grant",
            welcome_message=None,
            generate_welcome_message=False,
        ),
        # Phonic handles audio, turn detection, and interruptions itself.
        vad=None,
        turn_handling=TurnHandlingOptions(turn_detection="realtime_llm"),
    )

    await session.start(
        agent=Assistant(),
        room=ctx.room,
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=ai_coustics.audio_enhancement(
                    model=ai_coustics.EnhancerModel.QUAIL_VF_S
                ),
            ),
        ),
    )

    await ctx.connect()

    greeting = session.generate_reply(
        instructions="Greet the caller as Riley at Northside Dental and ask how you can help."
    )
    await greeting
    # Awaiting a SpeechHandle does not raise generation errors. If Phonic
    # declines or times out, leave the session listening instead of forcing speech.
    if greeting.exception() is not None:
        logger.warning("Phonic did not complete the greeting; waiting for the caller.")
    elif not greeting.chat_items and not greeting.interrupted:
        logger.info("Phonic chose not to greet; waiting for the caller.")


if __name__ == "__main__":
    cli.run_app(server)
