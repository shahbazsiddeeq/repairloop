"""Model interface for the repair loop.

Deliberately narrow: the driver only ever asks for "given these messages,
return a program and report the tokens spent". Everything provider-specific
lives behind this, so the entire loop can be exercised against a stub with
zero API cost -- which is how the driver is tested and dry-run before the
Aug 30 go/no-go releases any budget.

Token accounting is part of the interface rather than an afterthought because
cost-normalised comparison (points of correctness per 10k tokens) is one of the
paper's four research questions; a driver that could not report tokens would
make RQ4 unanswerable.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Message:
    role: str  # "system" | "user" | "assistant"
    content: str


@dataclass
class Completion:
    """One model response plus what it cost."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    #: Provider-reported stop reason, kept verbatim. A response truncated at the
    #: output limit is not a considered answer, and conflating the two would
    #: silently bias the loop's later turns.
    finish_reason: str = "stop"
    #: Who actually served this call, and as which model. A gateway routes a
    #: model id to one of several backends that may differ in quantization, so
    #: the config pins provider and precision -- but a pin is an instruction,
    #: not evidence. Recording what came back is the only way to show after the
    #: fact that the pin held for every call rather than merely being requested.
    served_by: str = ""
    served_model: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def truncated(self) -> bool:
        return self.finish_reason in {"length", "max_tokens"}


class ModelClient(ABC):
    """A named, deterministic-as-possible chat completion source."""

    name: str

    @abstractmethod
    def complete(self, messages: list[Message], *, max_tokens: int) -> Completion:
        ...

    def describe(self) -> dict:
        """Provenance recorded in the run manifest."""
        return {"name": self.name, "class": type(self).__name__}


# --------------------------------------------------------------------------
# Program extraction
# --------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)(?:```|\Z)", re.DOTALL | re.IGNORECASE)


def extract_program(text: str) -> str:
    """Pull the program out of a chat response.

    Models wrap code in fences and add prose around it. The rule is fixed and
    applied identically in every arm, because an extraction that behaved
    differently per arm would confound the comparison the study exists to make:

      * fenced blocks win; if several, the longest is taken (models often show
        a short usage example alongside the real answer)
      * with no fence, the whole response is used -- some models answer with
        bare code, and discarding those would silently drop turns
      * an unterminated fence still yields its content, since a response cut
        off at the token limit is common and its partial program is what the
        next turn would actually see
    """
    blocks = [m.group(1) for m in _FENCE.finditer(text)]
    if blocks:
        return max(blocks, key=len).strip("\n")
    return text.strip("\n")


# --------------------------------------------------------------------------
# Stub client for tests and dry runs
# --------------------------------------------------------------------------

class ScriptedModel(ModelClient):
    """Returns pre-set responses in order. No network, no cost.

    Used to exercise the full driver -- branching, gating, rollback, turn
    accounting -- deterministically, so loop logic is verified before a single
    paid token is spent.
    """

    def __init__(self, name: str, responses: list[str], *, tokens_per_call: int = 100):
        self.name = name
        self.responses = list(responses)
        self.tokens_per_call = tokens_per_call
        self.calls: list[list[Message]] = []

    def complete(self, messages: list[Message], *, max_tokens: int) -> Completion:
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError(
                f"{self.name}: driver asked for more completions than the script "
                f"provides (call {len(self.calls)})"
            )
        text = self.responses.pop(0)
        return Completion(
            text=text,
            prompt_tokens=sum(len(m.content) // 4 for m in messages),
            completion_tokens=self.tokens_per_call,
        )
