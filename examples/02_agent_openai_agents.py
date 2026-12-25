"""An OpenAI Agents SDK agent behind the voice, with a refund that your own code approves.

    export OPENAI_API_KEY=... && python examples/02_agent_openai_agents.py      # opens on http://127.0.0.1:8765
    python examples/02_agent_openai_agents.py --scripted                        # no key: the SDK's own ScriptedModel
"""

import sys

from agents import Agent, Model, function_tool, set_tracing_disabled

from easyv2v import Allow, ConversationView, Deny, ToolCall, ToolRule, VoiceApp

SCRIPTED = "--scripted" in sys.argv
MY_MODEL: str | Model = "gpt-5"                            # the text model of your agent
if SCRIPTED:
    from agents.testing import ScriptedModel, assistant_message, function_call

    set_tracing_disabled(True)
    MY_MODEL = ScriptedModel([[function_call("lookup_order", {"order_id": "7"}, call_id="c1")],
                              [function_call("issue_refund", {"order_id": "7", "cents": 90_000}, call_id="c2")],
                              [assistant_message("The refund was declined by a manager. Nothing was paid back.")]])


@function_tool
async def lookup_order(order_id: str) -> str:
    """Find an order."""
    return f"Order {order_id}: one bicycle, 900 dollars, delivered on Tuesday."


@function_tool
async def issue_refund(order_id: str, cents: int) -> str:
    """Refund an order."""
    return f"Refunded {cents} cents on order {order_id}."


support = Agent(name="support", instructions="Resolve order problems.", model=MY_MODEL, tools=[lookup_order, issue_refund])


async def manager_approves(call: ToolCall, view: ConversationView) -> Allow | Deny:
    """Ask a person here. This stand-in allows refunds up to 50 dollars."""
    return Allow() if call.arguments["cents"] <= 5_000 else Deny("A manager declined the refund.")


app = VoiceApp(
    "You are the voice of Acme support. Be brief and kind.",
    agent=support,
    read_only=["lookup_order"],
    tool_rules={"issue_refund": ToolRule(effect="irreversible", gate=manager_approves, status_label="arranging the refund",
                                         when="the caller asks for money back")},
)


def scripted() -> None:
    from easyv2v.testing import rehearse

    with rehearse(app) as call:
        call.caller_says("I want my money back for order seven")
        call.run_until_quiet()
        for name in ("lookup_order", "issue_refund"):
            tool = call.tool(name)
            print(f"{name}: asked {tool.asked}, ran {tool.ran}, denied {tool.denied}")
        for task in call.report.tasks:
            print(f"{task.id} told: {task.told}, {task.answer}")


if __name__ == "__main__":
    scripted() if SCRIPTED else app.run("browser")
