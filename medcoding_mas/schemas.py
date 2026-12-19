"""Shared data structures passed between agents."""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class Note:
    note_id: str
    text: str
    setting: str = "outpatient"          # outpatient | ed | inpatient
    gold_codes: list = field(default_factory=list)


@dataclass
class Finding:
    """One codeable clinical statement, grounded to a span of the note."""
    fid: str
    quote: str                  # verbatim text from the note
    start: int                  # char offsets into note.text (grounding)
    end: int
    concept: str                # normalised clinical term used for search
    assertion: str = "present"  # present | negated | uncertain | historical | family
    section: str = ""
    laterality: Optional[str] = None     # right | left | bilateral
    encounter: Optional[str] = None      # initial | subsequent | sequela
    attributes: list = field(default_factory=list)  # extra discriminating words (acute, closed, stage 3a ...)
    in_assessment: bool = False


@dataclass
class CodeChoice:
    code: str
    description: str
    finding_ids: list
    path: list                   # hierarchy path walked, root -> leaf
    decisiveness: float          # 0..1 margin from navigator
    used_default: bool = False   # fell back to an 'unspecified' child
    source: str = "navigator"    # navigator | guideline_rule
    rule_ids: list = field(default_factory=list)
    confidence: float = 0.0
    status: str = "proposed"     # proposed | accepted | review | rejected
    reasons: list = field(default_factory=list)
    anchor_ids: list = field(default_factory=list)   # for combined codes: the finding that names the code

    def to_dict(self):
        return asdict(self)


@dataclass
class Issue:
    code: str
    rule_id: str
    severity: str     # block | warn | info
    message: str
    citation: str = ""
    fix: Optional[dict] = None   # e.g. {"action": "drop"} or {"action": "renavigate", "hint": "..."}

    def to_dict(self):
        return asdict(self)
