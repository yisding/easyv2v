"""Recipe, type-checked only: a Claude Agent SDK agent behind the voice. It has never been run against a live model.

The SDK drives a bundled command-line program, so the gate below is a hook that this program calls. We have not shown
offline that it always does. Keep a second check inside every tool that must not run by mistake.

    pip install claude-agent-sdk
"""

from collections.abc import AsyncIterator

from claude_agent_sdk import ClaudeAgentOptions, ClaudeSDKClient, HookContext, HookInput, HookMatcher, ResultMessage
from claude_agent_sdk.types import HookJSONOutput

from easyv2v import Allow, Answer, BrainContext, BrainEvent, BrainTask, Deny, Session, ToolRule, VoiceApp
from easyv2v.events import SessionEnded

CLIENTS: dict[str, ClaudeSDKClient] = {}                   # by session id, so that each_call() can close them


async def connect(ctx: BrainContext) -> ClaudeSDKClient:
    """One client per call. Its hooks read the context of the current run from ctx.memory."""
    async def gate(event: HookInput, tool_use_id: str | None, context: HookContext) -> HookJSONOutput:
        tools = ctx.memory["run"].tools
        if event["hook_event_name"] == "PostToolUse":
            tools.finished(event["tool_use_id"], ok=True, result=event["tool_response"])
        elif event["hook_event_name"] == "PostToolUseFailure":
            tools.finished(event["tool_use_id"], ok=False, result=event["error"])
        elif event["hook_event_name"] == "PreToolUse":     # stages, rules and confirmations; may wait for the caller
            ruling = await tools.admit(event["tool_name"], event["tool_input"], event["tool_use_id"])
            if isinstance(ruling, Allow):
                return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "allow",
                                               "updatedInput": dict(ruling.arguments or event["tool_input"])}}
            why = ruling.reason if isinstance(ruling, Deny) else f"Already done. The result was: {ruling.result}"
            return {"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                           "permissionDecisionReason": why}}
        return {}

    hooked = [HookMatcher(hooks=[gate], timeout=120, on_failure="block")]      # a hook that fails must not let a tool run
    client = ClaudeSDKClient(ClaudeAgentOptions(
        cwd="/srv/project", tools=["Read", "Grep", "Edit"],
        hooks={"PreToolUse": hooked, "PostToolUse": hooked, "PostToolUseFailure": hooked}))
    await client.connect()
    CLIENTS[ctx.call.session_id] = client
    return client


async def coder(task: BrainTask, ctx: BrainContext) -> AsyncIterator[BrainEvent]:
    ctx.memory["run"] = ctx
    if "client" not in ctx.memory:
        ctx.memory["client"] = await connect(ctx)
    client: ClaudeSDKClient = ctx.memory["client"]
    result: ResultMessage | None = None
    await client.query(task.render())
    try:
        async for message in client.receive_response():
            if isinstance(message, ResultMessage):
                result = message
    finally:
        if result is None:                                 # cancelled: stop it, and read what is left of this turn
            await client.interrupt()
            async for _ in client.receive_response():
                pass
    if result is not None:
        yield Answer(result.result or "The agent gave no answer.", status="failed" if result.is_error else "done")


app = VoiceApp("You are the voice of a coding assistant. Be brief.", agent=coder,
               agent_can=["read, search and edit the files of the project"], read_only=["Read", "Grep"],
               tool_rules={"Edit": ToolRule(confirm=lambda call: f"Shall I change the file {call.arguments['file_path']}?",
                                            status_label="editing the file")})


@app.on_session
def each_call(session: Session) -> None:
    async def close(_: SessionEnded) -> None:
        if client := CLIENTS.pop(session.id, None):
            await client.disconnect()
    session.subscribe(SessionEnded, close)


if __name__ == "__main__":
    app.run("local")
