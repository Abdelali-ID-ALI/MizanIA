from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Family = Literal["missing","duplicate","tariff","quota","unit","late"]
Role = Literal["reconcile","cause","finance","audit","single"]
Event = Annotated[int, Field(gt=0)]


class Strict(BaseModel):
    model_config = ConfigDict(strict=True,extra="forbid")


class Selection(Strict):
    action: Literal["reconcile","cause","finance","audit","stop"]


class Diagnosis(Strict):
    cause: Literal["missing","duplicate","tariff","quota","unit","late","multiple","unknown"]
    evidence: Literal["C"]
    families: list[Family] = Field(default_factory=list,max_length=6)


class EventClaim(Strict):
    event: Event
    families: list[Family] = Field(min_length=1,max_length=6)


class OperationalDiagnosis(Strict):
    evidence: Literal["C"]
    claims: list[EventClaim] = Field(max_length=24)


class Strategy(Strict):
    action: Literal["billing","rating","both","abstain"]
    evidence: Literal["S"]


class Audit(Strict):
    verdict: Literal["accept","recheck","reject"]
    evidence: Literal["S"]


class Scope(Strict):
    incident_id: str = Field(pattern=r"^[0-9a-f]{24}$")
    events: list[Event] = Field(min_length=1,max_length=24)
    as_of: int = Field(ge=0,le=10000)


class ToolArgs(Strict):
    pass


class Proof(Strict):
    id: str
    kind: str
    data: dict


class HumanDecision(Strict):
    proposal_id: str
    version: str
    approve: bool


class Budget(Strict):
    llm: int = Field(default=10,ge=1,le=20)
    mcp: int = Field(default=20,ge=1,le=30)
    rounds: int = Field(default=7,ge=1,le=10)
    tokens: int = Field(default=9000,ge=1,le=30000)
    seconds: int = Field(default=300,ge=1,le=600)


class EvaluationIntake(Strict):
    """An explicitly scoped operational request, including screening cases without rule alerts."""
    scope: Scope
    triggers: dict[str, list[Family]]
    symptoms: list[Family]
    budget: Budget
