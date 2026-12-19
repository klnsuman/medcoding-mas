"""Arbiter: confidence scoring and routing.

Replaces "when in doubt, exclude" with "when in doubt, route":
  accept   - grounded, rule-clean, decisive               -> goes on the claim automatically
  repair   - a fixable block (wrong side, wrong 7th char)  -> back to the Navigator with a hint
  review   - plausible but uncertain                       -> human coder queue (recall is kept)
  reject   - rule says it must not be reported             -> dropped, with the rule and citation
Chart-level: auto-finalize only when every code is accepted and nothing waits for review.
Thresholds are config; in production they are set from a calibration curve (see DESIGN.md).
"""
from __future__ import annotations

from dataclasses import dataclass

from ..schemas import CodeChoice, Finding, Issue


@dataclass
class ArbiterConfig:
    accept_threshold: float = 0.75
    review_floor: float = 0.45
    max_repair_rounds: int = 2


def confidence(ch: CodeChoice, issues: list[Issue], findings: dict[str, Finding]) -> float:
    c = 0.5 + 0.5 * ch.decisiveness
    fs = [findings[f] for f in ch.finding_ids if f in findings]
    if ch.used_default and any(f.attributes or f.laterality for f in fs):
        c -= 0.15          # note had detail, code is 'unspecified'
    if any(a.startswith("assertion_disagreement") for f in fs for a in f.attributes):
        c -= 0.15          # LLM and rule-based assertion disagree
    if ch.source == "guideline_rule":
        c = max(c, 0.8)    # deterministic combination of already-accepted parts
    c -= 0.1 * sum(1 for i in issues if i.severity == "warn")
    return round(max(0.0, min(1.0, c)), 3)


class Arbiter:
    name = "arbiter"

    def __init__(self, cfg: ArbiterConfig | None = None):
        self.cfg = cfg or ArbiterConfig()

    def decide(self, choices: list[CodeChoice], issues: list[Issue], findings: dict[str, Finding],
               critic: dict[str, dict], round_no: int, audit) -> tuple[list[CodeChoice], list[dict]]:
        by_code: dict[str, list[Issue]] = {}
        for i in issues:
            by_code.setdefault(i.code, []).append(i)
        repairs = []
        # Excludes1 pairs: keep the better-supported side
        for i in issues:
            if i.rule_id == "EXCLUDES1":
                a = next((c for c in choices if c.code == i.code), None)
                b = next((c for c in choices if c.code == (i.fix or {}).get("other")), None)
                if a and b:
                    loser = a if confidence(a, [], findings) < confidence(b, [], findings) else b
                    loser.status = "rejected"
                    loser.reasons.append(f"Excludes1 with {(b if loser is a else a).code} ({i.citation})")

        for ch in choices:
            if ch.status == "rejected":
                continue
            iss = by_code.get(ch.code, [])
            ch.confidence = confidence(ch, iss, findings)
            blocks = [i for i in iss if i.severity == "block" and i.rule_id != "EXCLUDES1"]
            drop = [i for i in blocks if (i.fix or {}).get("action") == "drop"]
            fixable = [i for i in blocks if (i.fix or {}).get("action") == "renavigate"]
            verdict = critic.get(ch.code, {})
            if drop:
                ch.status = "rejected"
                ch.reasons += [f"{i.rule_id}: {i.message} ({i.citation})" for i in drop]
            elif fixable:
                if round_no < self.cfg.max_repair_rounds:
                    ch.status = "repair"
                    repairs.append({"code": ch.code, "finding_ids": ch.finding_ids,
                                    "hint": next((i.fix.get("hint") for i in fixable if i.fix.get("hint")), None),
                                    "why": [i.rule_id for i in fixable]})
                else:
                    ch.status = "review"
                    ch.reasons += [f"unresolved after repair: {i.rule_id}" for i in fixable]
            elif verdict.get("verdict") == "reject":
                ch.status = "rejected"
                ch.reasons.append(f"critic: {verdict.get('reason')}")
            elif verdict.get("verdict") == "more_specific" and round_no < self.cfg.max_repair_rounds:
                ch.status = "repair"
                repairs.append({"code": ch.code, "finding_ids": ch.finding_ids, "hint": verdict.get("hint"),
                                "why": ["critic_more_specific"]})
            else:
                if verdict.get("verdict") == "support":
                    ch.confidence = round(min(1.0, ch.confidence + 0.2), 3)
                    ch.reasons.append(f"critic: {verdict.get('reason')}")
                warns = [i for i in iss if i.severity == "warn"]
                if ch.confidence >= self.cfg.accept_threshold and not (warns and verdict.get("verdict") != "support"):
                    ch.status = "accepted"
                else:
                    ch.status = "review"
                    ch.reasons += [f"{i.rule_id}: {i.message}" for i in warns] or [f"confidence {ch.confidence}"]
        audit.log(self.name, "decide", round=round_no,
                  decisions={c.code: (c.status, c.confidence) for c in choices}, repairs=repairs)
        return choices, repairs

    @staticmethod
    def chart_decision(choices: list[CodeChoice]) -> dict:
        live = [c for c in choices if c.status in ("accepted", "review")]
        review = [c.code for c in live if c.status == "review"]
        return {"auto_finalize": bool(live) and not review,
                "route": "auto_finalize" if live and not review else "human_review",
                "review_codes": review}
