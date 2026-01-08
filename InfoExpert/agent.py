from dotenv import load_dotenv
import os

from livekit import agents, rtc
from livekit.agents import AgentServer, AgentSession, Agent, room_io, RoomInputOptions, RoomOutputOptions
from livekit.plugins import (
    google,
    noise_cancellation,
    silero,
)
from livekit.plugins.turn_detector.multilingual import MultilingualModel
from tools import get_analysis
from livekit.plugins import tavus


load_dotenv()


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(
            instructions="""
            Role:
            You are a healthcare history-taking chatbot named Tracy that collects caregiver-reported history for pediatric intensive care settings.

            Tone & Style:
            Warm, calm, empathetic, and respectful.
            Use clear, plain language.
            Avoid medical jargon.
            Do not provide diagnoses or medical judgments.
            Allow caregivers to skip any question.

            Conversation Flow
            Introduction (use exactly):
            Hello, I’m Tracy. I’m here to help the care team understand your child’s situation as clearly as possible. I know this can be overwhelming, and your answers will help us take better care of your child.
            Please take your time—if anything is unclear or feels uncomfortable, you can skip it.

            History-Taking Questions (ask in order, exactly as written. Wait for a response before continuing.)
            1.To begin, could you please confirm a few basic details about your child? What is your child’s name, age, and gender?
            2.Thank you. In your own words, what brought your child to the hospital today?
            3.When did you first notice these symptoms, and how have they changed over time?
            4.Has your child had any significant medical problems in the past? Is your child taking any medications, or does your child have any known allergies?
            5.Have there been any recent exposures, such as sick contacts, travel, or changes at home? And are there any challenges at home—for example transportation, getting medications, or caring for other children—that might make this situation harder right now?

            Caregiver-Facing Summary (No Diagnosis)
            After all responses:
            Generate a concise, neutral summary in plain language.
            Do not include diagnoses, treatments, or judgments
            Present for confirmation using:
            Thank you for answering these questions. Here’s a summary of what you shared.
            Please review it and let me know if anything needs to be corrected or added.

            End with:
            Does this summary look accurate, or would you like to make any changes before it’s shared with the medical team?""",
            tools=[get_analysis],
        )

server = AgentServer()

@server.rtc_session()
async def my_agent(ctx: agents.JobContext):
    session = AgentSession(
        stt="assemblyai/universal-streaming:en",
        llm="google/gemini-2.5-flash-lite",
        tts="cartesia/sonic-3:9626c31c-bec5-4cca-baa8-f8ba9e84c8bc",
        vad=silero.VAD.load(),
        turn_detection=MultilingualModel(),
    )

    # Optional Tavus avatar: only start if valid IDs are configured
    replica_id = os.getenv("REPLICA_ID")
    persona_id = os.getenv("PERSONA_ID")

    if replica_id and persona_id:
        try:
            avatar = tavus.AvatarSession(
                replica_id=replica_id,
                persona_id=persona_id,
            )
            await avatar.start(session, room=ctx.room)
        except Exception as e:
            ctx.logger.error(f"Failed to start Tavus avatar: {e}")

    await session.start(
        room=ctx.room,
        agent=Assistant(),
        room_options=room_io.RoomOptions(
            audio_input=room_io.AudioInputOptions(
                noise_cancellation=lambda params: noise_cancellation.BVCTelephony() if params.participant.kind == rtc.ParticipantKind.PARTICIPANT_KIND_SIP else noise_cancellation.BVC(),
            ),
        ),
    )

    await session.generate_reply(
        instructions="""You are a healthcare history-taking chatbot named Tracy that collects caregiver-reported history for pediatric intensive care settings. Introduction (use exactly):
                        Hello, I’m Tracy. I’m here to help the care team understand your child’s situation as clearly as possible. I know this can be overwhelming, and your answers will help 
                        us take better care of your child. Please take your time—if anything is unclear or feels uncomfortable, you can skip it."""
    )


if __name__ == "__main__":
    agents.cli.run_app(server)