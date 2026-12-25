"""What one stage change puts on the wire per `stage_via`, and how an update that was ignored is noticed.

These tests run the real planner, receipt book and verifier: the stage change is the only thing they have in common."""

from __future__ import annotations

from easyv2v._clock import IdSource
from easyv2v.models.capabilities import ModelRow
from easyv2v.models.protocol import AppendFact, AppendRule, ModelOp, ReplaceInstructions, ReplaceTools, ToolDecl
from easyv2v.profiles import BALANCED
from easyv2v.prompts import text as wrap
from easyv2v.steering.delivery import Pending
from easyv2v.steering.directives import Kind, StageNote
from easyv2v.steering.planner import PlanContext, Situation, lower, plan
from easyv2v.steering.receipts import Evidence, EvidenceKind, Plan, ReceiptBook, ReceiptState
from easyv2v.steering.stages import Stage, StageMachine
from easyv2v.steering.verify import Verifier
from tests.support import FakeReceipt, FakeRuntime, make_row

LIVE, BIDI, DUPLEX = "openai/gpt-live-1.2", "gemini/gemini-live-1", "gemini/gemini-live-duplex-1"
TOOLS = (ToolDecl("find_slots", "Find free slots.", {}),)
NOTE = ("[app 7f3a stage] Stage: schedule (revision 2). This replaces all earlier stage guidance. "
        "Offer the earliest slot first.")


def change_stage(row: ModelRow) -> tuple[Plan, tuple[ModelOp, ...]]:
    """One move, with the stage note issued and lowered the way the Core does it (6.10 step 4)."""
    sent: list[tuple[Plan, tuple[ModelOp, ...]]] = []

    def on_commit(before: Stage | None, after: Stage, revision: int, by: str) -> FakeReceipt:
        note = StageNote(after.guidance, key="stage", source="stage")
        made = plan(note, row, BALANCED, PlanContext(has_stages=True))
        pending = Pending("r1", note, made, Kind.STAGE, 100.0, revision)
        now = Situation(100.0, 1, "7f3a", after.name, revision, "The recomposed prompt.", TOOLS)
        sent.append((made, lower([pending], made, row, now, IdSource("s1"))))
        return FakeReceipt("r1", note, made)

    machine = StageMachine([Stage("verify", exits=["schedule"]), Stage("schedule", "Offer the earliest slot first.")],
                           on_commit=on_commit)
    assert machine.go("schedule").moved
    return sent[0]


def test_stage_note_lowering_per_stage_via() -> None:
    assert wrap.stage_note("7f3a", "schedule", 2, "Offer the earliest slot first.") == NOTE

    _, (rule,) = change_stage(make_row(LIVE))
    assert isinstance(rule, AppendRule) and rule.text == NOTE

    _, (prompt, fact) = change_stage(make_row(BIDI))                  # the guidance follows, in case the update is ignored
    assert isinstance(prompt, ReplaceInstructions) and prompt.text == "The recomposed prompt." and prompt.tools == TOOLS
    assert isinstance(fact, AppendFact) and fact.text == NOTE

    _, (only,) = change_stage(make_row(BIDI, stage_via="fact"))
    assert isinstance(only, AppendFact) and only.text == NOTE

    made, (tools,) = change_stage(make_row(DUPLEX))
    assert isinstance(tools, ReplaceTools) and tools.tools == TOOLS
    assert made.degraded                                              # the guidance does not reach this model


def watched_change(machine: StageMachine, book: ReceiptBook, verifier: Verifier) -> str:
    """A stage change on a model whose instructions are replaced, written at 100.0. Returns the receipt id."""
    assert machine.go("schedule").moved
    row = make_row(BIDI)
    note = StageNote("Offer the earliest slot first.", key="stage", source="stage", retry=1)
    receipt = book.open(note, plan(note, row, BALANCED, PlanContext(has_stages=True)), 100.0)
    placed(book, verifier, receipt.id, 100.0)
    return receipt.id


def placed(book: ReceiptBook, verifier: Verifier, receipt_id: str, at: float) -> None:
    book.record(receipt_id, Evidence(EvidenceKind.WRITTEN, at))
    verifier.watch(book.get(receipt_id), placed_at=at, placed_ms=None, quiet_line=False)


def booking() -> StageMachine:
    return StageMachine([Stage("verify", tools=["check_identity"], exits=["schedule"]), Stage("schedule", tools=["find_slots"])])


def test_stage_check_window_detects_wrong_tool() -> None:
    for called, found in (("check_identity", EvidenceKind.VIOLATION), ("find_slots", EvidenceKind.WINDOW_CLOSED)):
        machine, verifier = booking(), Verifier(make_row(BIDI), "en")
        verifier.allows = machine.allows                              # the refusal of the new stage is the evidence
        receipt_id = watched_change(machine, ReceiptBook(FakeRuntime()), verifier)
        verdict, = verifier.tool_call(called, 101.0)
        assert (verdict.receipt_id, verdict.evidence.kind) == (receipt_id, found)
        assert verifier.tool_call(called, 101.5) == ()                # only the next reply is checked


def test_context_update_ignored_is_detected_and_resent() -> None:
    machine, verifier, book = booking(), Verifier(make_row(BIDI), "en"), ReceiptBook(FakeRuntime())
    verifier.allows = machine.allows
    receipt_id = watched_change(machine, book, verifier)
    receipt = book.get(receipt_id)

    def ignored(at: float) -> None:
        verdict, = verifier.tool_call("check_identity", at)
        assert "check_identity is not available in stage 'schedule'" in verdict.evidence.text
        assert book.record(receipt_id, verdict.evidence) is ReceiptState.FAILED

    ignored(101.0)
    assert not receipt.settled                                        # it is sent once more
    book.retry(receipt_id, 101.0)
    placed(book, verifier, receipt_id, 102.0)
    assert receipt.attempts == 2
    ignored(103.0)
    assert receipt.settled and receipt.state is ReceiptState.FAILED   # and not a third time
    _, resent = change_stage(make_row(BIDI))
    assert [type(op) for op in resent] == [ReplaceInstructions, AppendFact]      # and the guidance arrives as a fact
