"""A PydanticAI agent whose tool needs an approval. Your code checks who owns the booking, then the caller confirms.

    export OPENAI_API_KEY=... && python examples/03_agent_pydantic_ai.py      # needs easyv2v[local,aec]
    python examples/03_agent_pydantic_ai.py --scripted                        # no key: PydanticAI's own FunctionModel
"""

import sys

from pydantic_ai import Agent
from pydantic_ai.models import Model

from easyv2v import AskCaller, ConversationView, Deny, ToolCall, ToolRule, VoiceApp

SCRIPTED = "--scripted" in sys.argv
MY_MODEL: str | Model = "openai:gpt-5"                     # the text model of your agent
if SCRIPTED:
    from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart, ToolCallPart
    from pydantic_ai.models.function import AgentInfo, FunctionModel

    def text_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        if messages[-1].parts[-1].part_kind == "tool-return":
            return ModelResponse([TextPart("Booking 12 is cancelled.")])
        return ModelResponse([ToolCallPart("cancel_booking", {"booking_id": "12"})])

    MY_MODEL = FunctionModel(text_model)

booking = Agent(MY_MODEL, instructions="Manage bookings.", defer_model_check=True)


@booking.tool_plain(requires_approval=True)                # PydanticAI pauses here; the gate below answers
async def cancel_booking(booking_id: str) -> str:
    """Cancel a booking."""
    return f"Booking {booking_id} is cancelled."


def owns_booking(call: ToolCall, view: ConversationView) -> AskCaller | Deny:
    """Without a gate the caller alone would answer the pause. AskCaller puts the question once your check has passed."""
    booking_id = call.arguments["booking_id"]
    if booking_id not in view.facts.get("bookings", ()):
        return Deny("That booking belongs to someone else.")
    return AskCaller(f"Shall I cancel booking {booking_id}?")


app = VoiceApp("You are a hotel concierge.", agent=booking, facts={"bookings": ["12"]},
               tool_rules={"cancel_booking": ToolRule(gate=owns_booking, status_label="cancelling the booking")})


def scripted() -> None:
    from easyv2v.events import QuestionAnswered
    from easyv2v.testing import rehearse

    with rehearse(app) as call:
        call.caller_says("Please cancel booking 12")
        call.run_until(lambda call: call.voice_said("Shall I cancel booking 12"))
        print("ran before the caller's yes:", call.tool("cancel_booking").ran)
        call.caller_says("Yes please")
        call.run_until_quiet()
        print("the caller's reply:", call.events(QuestionAnswered)[0].kind)
        print("ran after it:", call.tool("cancel_booking").ran)
        for task in call.report.tasks:
            print(f"{task.id} told: {task.told}, {task.answer}")


if __name__ == "__main__":
    scripted() if SCRIPTED else app.run("local")
