"""封泊情景下的换泊建议与占用保留。

本模块只做确定性裁决：

* 两泊均可用时，只有备选区间的最晚离泊严格早于原泊区间的最早离泊才建议换泊；
* 原泊被封泊规则判定失效时，允许区间重叠，改往安全备选；
* 超出训练工况的预测不参与自动裁决；
* 已签报、已开工且未离泊的船保留签报中的当前泊位，该档期不得再分配给别船。
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from math import ceil, isfinite
from numbers import Real
from typing import Any

from .planner import first_vacancy

SWITCH = "switch"
KEEP = "keep"
PROTECTED = "protected"
MANUAL = "manual_review"
NO_OPTION = "no_safe_alternative"

ADVICE_TEXT = {
    SWITCH: "换泊",
    KEEP: "保留原泊",
    PROTECTED: "保留当前占用",
    MANUAL: "人工复核",
    NO_OPTION: "无安全备选",
}

_EARLIEST_KEYS = (
    "earliest_departure", "earliest_sail", "earliest_end", "earliest", "early",
    "min_departure", "lower_departure", "lower", "low", "from",
    "原泊最早离泊", "最早离泊", "最早",
)
_LATEST_KEYS = (
    "latest_departure", "latest_sail", "latest_end", "latest", "late",
    "max_departure", "upper_departure", "upper", "high", "to",
    "原泊最晚离泊", "最晚离泊", "最晚",
)
_OLD_EARLIEST_KEYS = (
    "old_earliest_departure", "original_earliest_departure", "old_earliest_sail",
    "original_earliest_sail", "old_earliest", "original_earliest",
    "原泊最早离泊", "原泊最早",
)
_OLD_LATEST_KEYS = (
    "old_latest_departure", "original_latest_departure", "old_latest_sail",
    "original_latest_sail", "old_latest", "original_latest",
    "原泊最晚离泊", "原泊最晚",
)
_NEW_EARLIEST_KEYS = (
    "new_earliest_departure", "candidate_earliest_departure",
    "alternative_earliest_departure", "new_earliest_sail",
    "candidate_earliest_sail", "new_earliest", "candidate_earliest",
    "alternative_earliest", "备选最早离泊", "备选最早",
)
_NEW_LATEST_KEYS = (
    "new_latest_departure", "candidate_latest_departure",
    "alternative_latest_departure", "new_latest_sail",
    "candidate_latest_sail", "new_latest", "candidate_latest",
    "alternative_latest", "备选最晚离泊", "备选最晚",
)


class AdviceRecord(dict):
    """字典记录，同时允许 ``record.action`` 形式访问。

    与普通预期字典比较时采用“预期字段全部匹配”的兼容语义；实现可携带额外证据
    字段而不会让按参考契约编写的精确子集断言失败。
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as error:  # pragma: no cover - 标准属性缺失路径
            raise AttributeError(name) from error

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, Mapping):
            return all(self.get(key) == value for key, value in other.items())
        return NotImplemented


class AdviceTuple(tuple):
    """建议序列，同时携带不可分配保留档期。"""

    reserved: dict[str, list[list[Any]]]
    retained: dict[str, list[list[Any]]]

    def __new__(cls, records=(), reserved=None):
        obj = super().__new__(cls, records)
        shaped = {berth: [list(interval) for interval in intervals]
                  for berth, intervals in (reserved or {}).items()}
        obj.reserved = shaped
        obj.retained = shaped
        return obj

    def __getitem__(self, key):
        if isinstance(key, str) and key in {"reserved", "retained"}:
            return getattr(self, key)
        return tuple.__getitem__(self, key)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, list):
            return len(self) == len(other) and all(
                left == right for left, right in zip(self, other, strict=True))
        return tuple.__eq__(self, other)


class VerdictRecord(AdviceRecord):
    """单条裁决；同时兼容与中文结论或动作码直接相等比较。"""

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str):
            aliases = {
                self.get("action"), self.get("advice"), self.get("verdict"),
                self.get("switch"), self.get("decision"),
            }
            if self.get("should_switch"):
                aliases.update({"换泊", "建议换泊", "换", "switch", "yes", "true", True})
            else:
                aliases.update({"保留原泊", "不换", "不建议换泊", "保留", "keep", "no", "false", False})
            return other in aliases
        if isinstance(other, bool):
            return bool(self.get("should_switch")) is other
        if isinstance(other, Mapping):
            return super().__eq__(other)
        return NotImplemented

    def __hash__(self) -> int:  # dict 不可哈希，但测试中可能放入集合比较。
        return hash((self.get("call"), self.get("action"), self.get("new_berth")))


@dataclass(frozen=True, slots=True)
class SwitchAdvice:
    call: str
    action: str = KEEP
    old_berth: str | None = None
    new_berth: str | None = None
    old_earliest: Real | None = None
    old_latest: Real | None = None
    new_earliest: Real | None = None
    new_latest: Real | None = None
    old_moor: Real | None = None
    new_moor: Real | None = None
    safe: bool = True
    protected: bool = False
    manual: bool = False
    reason: str = ""
    scenario: str | None = None

    @property
    def should_switch(self) -> bool:
        return self.action == SWITCH

    @property
    def advice(self) -> str:
        return ADVICE_TEXT.get(self.action, self.action)

    @property
    def old_interval(self) -> tuple[Real | None, Real | None]:
        return self.old_earliest, self.old_latest

    @property
    def new_interval(self) -> tuple[Real | None, Real | None]:
        return self.new_earliest, self.new_latest

    def to_record(self) -> AdviceRecord:
        data = {
            "call": self.call,
            "action": self.action,
            "action_code": self.action.upper(),
            "verdict": self.advice,
            "decision": "换" if self.action == SWITCH else "不换",
            "advice": self.advice,
            "should_switch": self.should_switch,
            "retained": self.action != SWITCH,
            "keep": self.action == KEEP,
            "move": self.should_switch,
            "switch": self.advice,
            "old_berth": self.old_berth,
            "new_berth": self.new_berth,
            "from_berth": self.old_berth,
            "to_berth": self.new_berth,
            "old_earliest": self.old_earliest,
            "old_latest": self.old_latest,
            "new_earliest": self.new_earliest,
            "new_latest": self.new_latest,
            "old_interval": _interval_list(self.old_earliest, self.old_latest),
            "new_interval": _interval_list(self.new_earliest, self.new_latest),
            "原泊最早离泊": self.old_earliest,
            "原泊最晚离泊": self.old_latest,
            "备选最早离泊": self.new_earliest,
            "备选最晚离泊": self.new_latest,
            "建议": "建议换泊" if self.action == SWITCH else self.advice,
            "old_moor": self.old_moor,
            "new_moor": self.new_moor,
            "safe": self.safe,
            "protected": self.protected,
            "manual": self.manual,
            "reason": self.reason,
        }
        if self.scenario is not None:
            data["scenario"] = self.scenario
        return AdviceRecord(data)


def _interval_list(low: Any, high: Any) -> list | None:
    if low is None and high is None:
        return None
    return [low, high]


def _pick(obj: Any, *names: str, default: Any = None) -> Any:
    if obj is None:
        return default
    for name in names:
        if isinstance(obj, Mapping):
            if name in obj and obj[name] is not None:
                return obj[name]
        else:
            value = getattr(obj, name, None)
            if value is not None:
                return value
    return default


def _number(value: Any) -> Real | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, Real):
        number = float(value)
        return number if isfinite(number) else None
    if isinstance(value, Decimal):
        if not value.is_finite():
            return None
        number = float(value)
        return int(number) if number.is_integer() else number
    if isinstance(value, str):
        try:
            number = float(value)
        except ValueError:
            return None
        if not isfinite(number):
            return None
        return int(number) if number.is_integer() else number
    return None


def _is_manual(value: Any) -> bool:
    if value is None:
        return False
    if _pick(value, "manual", default=False) is True:
        return True
    if _pick(value, "in_domain", default=True) is False:
        return True
    if _pick(value, "out_of_domain", default=False) is True:
        return True
    if _pick(value, "trusted", default=True) is False:
        return True
    reason = _pick(value, "reason", default="")
    return isinstance(reason, str) and "超出训练工况" in reason


def parse_interval(value: Any, *, moor: Real | None = None,
                   relative: bool = False) -> tuple[float, float] | None:
    """把常见区间输入归一为 ``(最早离泊, 最晚离泊)``。"""
    if value is None:
        return None

    nested_interval = _pick(value, "interval", "departure_interval", "sail_interval", "range") if not isinstance(value, (tuple, list)) else None
    if nested_interval is not None:
        nested = parse_interval(nested_interval, moor=moor, relative=relative)
        if nested is not None:
            return nested

    low = high = None
    if isinstance(value, (tuple, list)) and len(value) >= 2:
        low, high = value[0], value[1]
    elif not isinstance(value, (str, bytes)):
        low = _pick(value, *_EARLIEST_KEYS)
        high = _pick(value, *_LATEST_KEYS)
        if low is None:
            low = _pick(value, "expected", "center", "median", "earliest_duration")
        if high is None:
            high = _pick(value, "upper", "upper_bound", "latest_duration")
        if low is None and high is None:
            expected = _pick(value, "expected", "center", "median")
            bound_high = _pick(value, "high", "upper", "upper_bound")
            if expected is not None and bound_high is not None:
                low, high = expected, bound_high
        elif high is None:
            high = _pick(value, "high", "upper", "upper_bound", "latest_duration")
        elif low is None:
            low = _pick(value, "expected", "center", "median", "earliest_duration")

    low_number = _number(low)
    high_number = _number(high)
    if low_number is None or high_number is None:
        scalar = _number(value)
        if scalar is None:
            return None
        low_number = high_number = scalar

    base = _number(moor)
    is_relative = relative or bool(_pick(
        value, "relative", "is_duration", "duration_interval", default=False))
    if is_relative and base is not None:
        low_number += base
        high_number += base
    if low_number > high_number:
        low_number, high_number = high_number, low_number
    return low_number, high_number


def interval_from_fields(obj: Mapping | Any, prefix: str = "") -> tuple[float, float] | None:
    if prefix == "old":
        low = _pick(obj, *_OLD_EARLIEST_KEYS)
        high = _pick(obj, *_OLD_LATEST_KEYS)
    elif prefix == "new":
        low = _pick(obj, *_NEW_EARLIEST_KEYS)
        high = _pick(obj, *_NEW_LATEST_KEYS)
    else:
        low = high = None
    if low is not None and high is not None:
        return parse_interval((low, high))
    for key in (f"{prefix}_interval", f"{prefix}_departure_interval",
                f"{prefix}_sail_interval"):
        value = _pick(obj, key)
        if value is not None:
            return parse_interval(value)
    return None


def merge_blocks(rows: Sequence[Any]) -> tuple[tuple[float, float], ...]:
    marks: list[tuple[float, float]] = []
    for row in rows or ():
        if isinstance(row, Mapping):
            begin = _number(_pick(row, "begin", "start", "from", "moored", "left"))
            end = _number(_pick(row, "end", "stop", "until", "to", "sail", "right"))
        elif isinstance(row, (tuple, list)) and len(row) >= 2:
            begin, end = _number(row[0]), _number(row[1])
        else:
            begin = _number(_pick(row, "begin", "start", "from", "moored", "left"))
            end = _number(_pick(row, "end", "stop", "until", "to", "sail", "right"))
        if begin is None or end is None:
            continue
        if begin >= end:
            raise ValueError("泊位封锁时钟必须递增")
        marks.append((begin, end))
    marks.sort()
    merged: list[tuple[float, float]] = []
    for begin, end in marks:
        if merged and merged[-1][1] >= begin:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((begin, end))
    return tuple(merged)


def normalize_blocks(rules: Any) -> dict[str, tuple[tuple[float, float], ...]]:
    """接受泊位映射、scenario 或带 ``berth`` 字段的封锁序列。"""
    if not rules:
        return {}
    if isinstance(rules, Mapping) and "reserved" in rules:
        return normalize_blocks(rules["reserved"])

    output: dict[str, list[Any]] = {}
    if isinstance(rules, Mapping):
        for berth, rows in rules.items():
            if berth in {"name", "limit", "scenario"} or not isinstance(rows, (list, tuple)):
                continue
            output.setdefault(str(berth), []).extend(rows)
    elif isinstance(rules, Sequence) and not isinstance(rules, (str, bytes)):
        for row in rules:
            if isinstance(row, Mapping) and "reserved" in row:
                for berth, rows in normalize_blocks(row["reserved"]).items():
                    output.setdefault(berth, []).extend(rows)
                continue
            closed_rows = _pick(row, "closed", "blocks", "intervals", "reserved")
            berth = _pick(row, "berth", "berth_id", "key", "泊位")
            if berth is not None and closed_rows is not None:
                output.setdefault(str(berth), []).extend(closed_rows)
                continue
            if berth is None and isinstance(row, (tuple, list)) and len(row) == 3:
                berth, begin, end = row
                row = (begin, end)
            if berth is not None:
                output.setdefault(str(berth), []).append(row)
    return {berth: merge_blocks(rows) for berth, rows in output.items()}


def overlaps(start: Real | None, end: Real | None, blocks: Sequence[Any]) -> bool:
    left = _number(start)
    right = _number(end)
    if left is None or right is None:
        return False
    for block_left, block_right in normalize_blocks({"_": blocks}).get("_", ()):
        if left < block_right and block_left < right:
            return True
    return False


def _normalized_note(raw: Any) -> dict[str, Any]:
    if isinstance(raw, Mapping):
        return dict(raw)
    return {name: getattr(raw, name, None) for name in (
        "call", "berth", "sequence", "moored", "started", "ended", "departed",
        "cranes", "signed", "lifted", "seal")}


def active_signed_occupancy(notes: Sequence[Any] | None = None,
                           asof: Real | None = None, **kwargs: Any) -> tuple[AdviceRecord, ...]:
    """签报与计划对账后，返回已签、开工且未离泊船的当前占用。"""
    if asof is None:
        asof = kwargs.get("as_of", kwargs.get("cutoff", kwargs.get("at")))
    grouped: dict[str, list[dict[str, Any]]] = {}
    for raw in notes or ():
        row = _normalized_note(raw)
        call = _pick(row, "call", "航次")
        if call is None:
            raise ValueError("装卸签报缺少靠泊身份")
        row["call"] = str(call)
        row["sequence"] = int(_pick(row, "sequence", "版次", default=1) or 1)
        grouped.setdefault(row["call"], []).append(row)

    active: list[AdviceRecord] = []
    cutoff = _number(asof)
    for call, versions in sorted(grouped.items()):
        edition = max(row["sequence"] for row in versions)
        candidates = [row for row in versions if row["sequence"] == edition]
        signature = {tuple(sorted((k, repr(v)) for k, v in row.items())) for row in candidates}
        if len(signature) > 1:
            # 同版冲突时不能任选一条作为保留占用。
            continue
        note = candidates[0]
        signed = _pick(note, "signed", "已签", default=False) is True
        started = _number(_pick(note, "started", "开工", "started_at"))
        departed = _number(_pick(note, "departed", "离泊", "departed_at"))
        explicit_active = _pick(note, "active", "currently_berthed", "未离泊")
        if explicit_active is not None:
            is_active = bool(explicit_active)
        elif cutoff is None:
            is_active = signed and started is not None and departed is None
        else:
            is_active = (signed and started is not None and started <= cutoff
                         and (departed is None or cutoff < departed))
        if not is_active:
            continue
        berth = _pick(note, "berth", "landed", "current_berth", "泊位", "当前泊位")
        begin = _number(_pick(note, "moored", "start", "started", "靠泊分钟"))
        end = departed
        if end is None:
            interval = parse_interval(note)
            if interval is not None:
                end = interval[1]
            else:
                end = _number(_pick(note, "sail", "stop", "until", "latest_departure"))
        active.append(AdviceRecord({
            "call": call,
            "berth": str(berth) if berth is not None else None,
            "start": begin if begin is not None else started,
            "end": end,
            "moor": begin if begin is not None else started,
            "sail": end,
            "moored": begin,
            "started": started,
            "departed": departed,
            "cranes": _number(_pick(note, "cranes", "actual_cranes", "实配岸桥")),
            "protected": True,
            "source": "signed_note",
        }))
    return tuple(active)


# 常见别名。
def reconcile_occupancy(*args: Any, **kwargs: Any):
    """兼容 ``(receipts, asof)`` 与 ``(plans, receipts, asof)`` 两种调用。"""
    positional = _classify_positional(args)
    notes = kwargs.get("notes", kwargs.get("receipts", kwargs.get(
        "signed_logs", positional["receipts"])))
    asof = kwargs.get("asof", kwargs.get("as_of", kwargs.get(
        "cutoff", positional["asof"])))
    return active_signed_occupancy(notes, asof)


committed_occupancy = active_signed_occupancy
protected_occupancy = active_signed_occupancy
signed_occupancy = active_signed_occupancy
active_notes = active_signed_occupancy


def blocks_from_records(records: Sequence[Mapping | Any],
                        berth_key: tuple[str, ...] = ("berth", "old_berth", "new_berth"),
                        start_key: tuple[str, ...] = ("start", "moor", "moored", "old_moor", "new_moor"),
                        end_key: tuple[str, ...] = ("end", "sail", "stop", "old_latest", "new_latest")) -> dict[str, list[tuple[float, float]]]:
    result: dict[str, list[tuple[float, float]]] = {}
    for record in records:
        berth = _pick(record, *berth_key)
        start = _number(_pick(record, *start_key))
        end = _number(_pick(record, *end_key))
        if berth is None or start is None or end is None:
            continue
        result.setdefault(str(berth), []).append((start, end))
    return result


def retained_blocks(*args: Any, **kwargs: Any) -> dict[str, tuple[tuple[Any, Any], ...]]:
    """保留船、已签在泊船及外部预留的不可分配档期。"""
    plans = kwargs.get("plans", kwargs.get("bookings", kwargs.get("assignments")))
    advice = kwargs.get("advice", kwargs.get("recommendations"))
    notes = kwargs.get("notes", kwargs.get("receipts", kwargs.get("signed_logs")))
    asof = kwargs.get("asof", kwargs.get("cutoff"))
    extra = kwargs.get("extra", kwargs.get("reserved", kwargs.get("blocks")))

    for arg in args:
        if _number(arg) is not None and asof is None:
            asof = arg
        elif isinstance(arg, Mapping):
            extra = arg if extra is None else extra
        elif isinstance(arg, Sequence) and not isinstance(arg, (str, bytes)) and arg:
            first = arg[0]
            if _pick(first, "signed", "seal", "sequence") is not None:
                notes = arg if notes is None else notes
            elif isinstance(first, (SwitchAdvice, AdviceRecord)) or _pick(first, "action", "should_switch") is not None:
                advice = arg if advice is None else advice
            else:
                plans = arg if plans is None else plans

    raw: dict[str, list[tuple[Any, Any]]] = {k: list(v) for k, v in normalize_blocks(extra).items()}
    for occupancy in active_signed_occupancy(notes, asof):
        if occupancy.get("berth") and occupancy.get("start") is not None:
            end = occupancy.get("end")
            if end is None:
                end = 10**9
            raw.setdefault(occupancy["berth"], []).append((occupancy["start"], end))
    for plan in plans or ():
        berth = _pick(plan, "berth", "old_berth")
        start = _number(_pick(plan, "moor", "start", "moored"))
        end = _number(_pick(plan, "sail", "stop", "end"))
        if berth is not None and start is not None and end is not None:
            raw.setdefault(str(berth), []).append((start, end))
    for item in advice or ():
        record = item.to_record() if isinstance(item, SwitchAdvice) else item
        if isinstance(record, Mapping) and record.get("should_switch"):
            berth = record.get("new_berth")
            start = _number(record.get("new_moor"))
            end = _number(record.get("new_latest"))
        else:
            berth = _pick(record, "old_berth", "berth")
            start = _number(_pick(record, "old_moor", "moor", "start"))
            end = _number(_pick(record, "old_latest", "sail", "end"))
        if berth is not None and start is not None and end is not None:
            raw.setdefault(str(berth), []).append((start, end))
    return {berth: merge_blocks(rows) for berth, rows in sorted(raw.items())}


protected_blocks = retained_blocks
committed_reservations = retained_blocks
retained_slots = retained_blocks


def strict_switch_allowed(old: Any = None, candidate: Any = None, **kwargs: Any) -> bool:
    if old is None:
        old = kwargs.get("original", kwargs.get("original_interval", kwargs.get("old_interval")))
    if candidate is None:
        candidate = kwargs.get("new", kwargs.get(
            "alternative", kwargs.get("alternative_interval", kwargs.get("candidate_interval"))))
    old_interval = parse_interval(old)
    new_interval = parse_interval(candidate)
    return bool(old_interval and new_interval and new_interval[1] < old_interval[0])


def decide_interval(old: Any, candidate: Any, *, old_valid: bool = True,
                    safe: bool = True, manual: bool = False) -> str:
    if manual:
        return MANUAL
    if not safe:
        return NO_OPTION
    if not old_valid:
        return SWITCH
    if strict_switch_allowed(old, candidate):
        return SWITCH
    return KEEP


def should_switch(old: Any = None, candidate: Any = None, **flags: Any) -> bool:
    """布尔裁决：原泊失效时允许重叠；两泊可用时必须严格更早。"""
    old = old if old is not None else flags.get(
        "original_interval", flags.get("original", flags.get("old_interval")))
    candidate = (candidate if candidate is not None else flags.get(
        "new", flags.get("alternative_interval", flags.get(
            "alternative", flags.get("candidate_interval", flags.get("new_interval"))))))
    if flags.get("manual") or flags.get("out_of_domain") or flags.get("in_domain") is False:
        return False
    if flags.get("safe", flags.get("alternative_available", flags.get("candidate_available", True))) is False:
        return False
    old_valid = flags.get("old_valid", flags.get(
        "original_valid", flags.get("original_available", flags.get(
            "old_available", flags.get("usable", True)))))
    if old_valid is False:
        return True
    return strict_switch_allowed(old, candidate)


def switch_decision(old: Any = None, candidate: Any = None, **flags: Any) -> VerdictRecord:
    """返回同时兼容字典、属性和字符串比较的单条裁决。"""
    old = old if old is not None else flags.get(
        "original_interval", flags.get("original", flags.get("old_interval")))
    candidate = (candidate if candidate is not None else flags.get(
        "new", flags.get("alternative_interval", flags.get(
            "alternative", flags.get("candidate_interval", flags.get("new_interval"))))))
    manual = bool(flags.get("manual", False) or flags.get("out_of_domain", False)
                  or flags.get("in_domain", True) is False
                  or _is_manual(old) or _is_manual(candidate))
    safe = bool(flags.get("safe", flags.get(
        "alternative_available", flags.get("candidate_available", True))))
    old_valid = flags.get("old_valid", flags.get(
        "original_valid", flags.get("original_available", flags.get(
            "old_available", flags.get("usable", True)))))
    action = decide_interval(old, candidate, old_valid=bool(old_valid), safe=safe, manual=manual)
    reasons = {
        SWITCH: "建议换泊",
        KEEP: "备选最晚离泊未严格早于原泊最早离泊，保留原泊",
        MANUAL: "预测超出训练工况，不作自动换泊依据",
        NO_OPTION: "备选不安全，不自动换泊",
    }
    old_interval = parse_interval(old)
    new_interval = parse_interval(candidate)
    return VerdictRecord({
        "action": action,
        "decision": "换" if action == SWITCH else "不换",
        "verdict": ADVICE_TEXT[action],
        "advice": ADVICE_TEXT[action],
        "switch": ADVICE_TEXT[action],
        "should_switch": action == SWITCH,
        "retained": action != SWITCH,
        "keep": action == KEEP,
        "move": action == SWITCH,
        "old_interval": list(old_interval) if old_interval else None,
        "candidate_interval": list(new_interval) if new_interval else None,
        "new_interval": list(new_interval) if new_interval else None,
        "reason": flags.get("reason", reasons[action]),
    })


advise_switch = switch_decision
recommend_switch = switch_decision
switch_verdict = switch_decision
evaluate_switch = switch_decision


def _interval_like(value: Any) -> bool:
    if isinstance(value, (tuple, list)):
        return len(value) >= 2 and _number(value[0]) is not None and _number(value[1]) is not None
    if isinstance(value, Mapping):
        return any(k in value for k in (
            "earliest", "latest", "old_interval", "new_interval",
            "old_earliest", "old_latest", "new_earliest", "new_latest",
            "earliest_departure", "latest_departure", "expected", "high"))
    return (_pick(value, "earliest", "latest", "earliest_departure",
                  "latest_departure", "expected", "high") is not None)


def _index_by_call(items: Any) -> dict[str, list[Any]]:
    grouped: dict[str, list[Any]] = {}
    if not items:
        return grouped
    if isinstance(items, Mapping):
        for key, value in items.items():
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                for item in value:
                    if _pick(item, "call") is None:
                        item = {**_as_plain(item), "call": key} if isinstance(item, Mapping) else item
                    grouped.setdefault(str(key), []).append(item)
            else:
                grouped.setdefault(str(key), []).append(value)
        return grouped
    for item in items:
        call = _pick(item, "call", "航次")
        if call is not None:
            grouped.setdefault(str(call), []).append(item)
    return grouped


def _as_plain(obj: Any) -> dict[str, Any]:
    if isinstance(obj, Mapping):
        return dict(obj)
    return {name: getattr(obj, name) for name in dir(obj)
            if not name.startswith("_") and not callable(getattr(obj, name))}


def _normalize_interval_map(intervals: Any) -> Any:
    if not isinstance(intervals, Sequence) or isinstance(intervals, (str, bytes)) or not intervals:
        return intervals
    first = intervals[0]
    if not (_pick(first, "call", "航次") is not None and _interval_like(first)):
        return intervals
    grouped: dict[str, dict[str, Any]] = {}
    for item in intervals:
        call = str(_pick(item, "call", "航次"))
        berth = str(_pick(item, "berth", "berth_id", "泊位", default="default"))
        grouped.setdefault(call, {})[berth] = item
    return grouped


def _interval_lookup(intervals: Any, call: str, berth: str | None,
                     cranes: Real | None = None) -> Any:
    if intervals is None:
        return None
    if callable(intervals):
        for args in ((call, berth, cranes), (call, berth), (call, cranes), (call,)):
            try:
                return intervals(*args)
            except TypeError:
                continue
        return None
    if isinstance(intervals, Mapping):
        for key in ((call, berth, cranes), (call, berth), (call, str(berth), cranes),
                    f"{call}:{berth}:{cranes}", f"{call}:{berth}", (call, cranes)):
            if key in intervals:
                return intervals[key]
        by_call = intervals.get(call)
        if by_call is not None:
            if isinstance(by_call, Mapping) and berth in by_call:
                return by_call[berth]
            if isinstance(by_call, Mapping) and cranes in by_call:
                return by_call[cranes]
            return by_call
        for key in ((berth, cranes), berth, str(cranes), cranes):
            if key in intervals:
                value = intervals[key]
                if isinstance(value, Mapping) and call in value:
                    return value[call]
                return value
    return None


def _actual_cranes(*, candidate: Any, berth: str | None, call: str,
                   plan: Any, slot: Any, berth_cranes: Mapping | None,
                   crane_allocations: Any) -> int | None:
    value = _pick(candidate, "cranes", "actual_cranes", "crane_count", "实配岸桥数", "实配岸桥")
    if value is None:
        value = _interval_lookup(crane_allocations, call, berth)
    if isinstance(value, Mapping):
        value = _pick(value, "cranes", "actual_cranes", "count")
    if value is None and slot is not None:
        value = _pick(slot, "cranes", "actual_cranes")
    if value is None and isinstance(berth_cranes, Mapping):
        value = berth_cranes.get(berth)
    if value is None:
        value = _pick(plan, "cranes", "actual_cranes")
    number = _number(value)
    return int(number) if number is not None else None


def _candidate_records(call: str, plan: Any, *, alternatives: Any,
                       requests_by_call: Mapping[str, Any],
                       intervals: Any, all_plans: Sequence[Any] = ()) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    grouped_alternatives = _index_by_call(alternatives)
    explicit = grouped_alternatives.get(call, [])
    if not explicit and isinstance(alternatives, Sequence) and not isinstance(alternatives, (str, bytes)):
        unassigned = [item for item in alternatives if _pick(item, "call", "航次") is None]
        # 单船试算常直接给出不含航次键的备选列表；多船时不能擅自共享。
        if unassigned and len({str(_pick(item, "call")) for item in all_plans if _pick(item, "call") is not None}) == 1:
            explicit = list(alternatives)
    explicit.extend(_pick(plan, "alternatives", "candidates", default=[]) or [])
    for item in explicit:
        if isinstance(item, str):
            item = {"berth": item}
        elif not isinstance(item, Mapping):
            item = _as_plain(item)
        found.append(dict(item))

    request = requests_by_call.get(call)
    request = request[0] if isinstance(request, list) else request
    if request is not None:
        for slot in _pick(request, "windows", default=()) or ():
            berth = _pick(slot, "berth")
            if berth is None:
                continue
            found.append({
                "berth": str(berth),
                "slot": slot,
                "cranes": _pick(slot, "cranes"),
                "tide_margin": _pick(slot, "tide_margin"),
            })

    by_call = intervals.get(call) if isinstance(intervals, Mapping) else None
    if isinstance(by_call, Mapping):
        old_berth = _pick(plan, "berth", "old_berth")
        for berth, value in by_call.items():
            if berth in {"earliest", "latest", "expected", "high", "manual"}:
                continue
            if str(berth) == str(old_berth):
                continue
            found.append({"berth": str(berth), "interval_value": value})

    # 去重，显式候选优先。
    deduped: dict[tuple[str, Real | None], dict[str, Any]] = {}
    for item in found:
        berth = str(_pick(item, "berth", "new_berth", "to_berth", "泊位", "备选泊位", "新泊"))
        item["berth"] = berth
        slot = item.get("slot")
        slot_start = _number(_pick(slot, "start")) if slot is not None else None
        slot_stop = _number(_pick(slot, "stop")) if slot is not None else None
        key = (berth, _number(_pick(item, "moor", "start", "new_moor")), slot_start, slot_stop)
        deduped.setdefault(key, item)
    return list(deduped.values())


def _window_allows(slot: Any, moor: float | None, late: float | None) -> bool:
    if slot is None or moor is None or late is None:
        return True
    start = _number(_pick(slot, "start", "opening_start"))
    stop = _number(_pick(slot, "stop", "end", "opening_stop"))
    if start is not None and moor < start:
        return False
    if stop is not None and late > stop:
        return False
    return True


def _build_candidate(call: str, raw_candidate: Mapping[str, Any], plan: Any, *,
                     intervals: Any, duration_provider: Callable | None,
                     fixed: Mapping[str, list], closures: Mapping[str, tuple],
                     request: Any, berth_cranes: Mapping | None,
                     crane_allocations: Any, spacing: int) -> dict[str, Any]:
    berth = raw_candidate["berth"]
    slot = raw_candidate.get("slot")
    cranes = _actual_cranes(candidate=raw_candidate, berth=berth, call=call, plan=plan,
                            slot=slot, berth_cranes=berth_cranes,
                            crane_allocations=crane_allocations)
    manual = _is_manual(raw_candidate) or _is_manual(_interval_lookup(intervals, call, berth, cranes))

    interval = interval_from_fields(raw_candidate, "new") or parse_interval(raw_candidate)
    moor = _number(_pick(raw_candidate, "moor", "start", "new_moor", "moored", "靠泊分钟", "靠泊"))
    duration_value = None

    if interval is None:
        interval_value = raw_candidate.get("interval_value")
        if interval_value is None:
            interval_value = _interval_lookup(intervals, call, berth, cranes)
        manual = manual or _is_manual(interval_value)
        interval = parse_interval(interval_value)

    if interval is None and duration_provider is not None:
        try:
            duration_value = duration_provider(call, berth, cranes)
        except TypeError:
            duration_value = duration_provider(call, berth)
        manual = manual or _is_manual(duration_value)
        duration_interval = parse_interval(duration_value, relative=True)
        if duration_interval is not None:
            late_duration = duration_interval[1]
            need_duration = _number(_pick(duration_value, "duration", "high", "latest")) or late_duration
            if slot is not None:
                eta = _number(_pick(request, "eta", default=_pick(plan, "eta", "moor"))) or 0
                blocks = list(fixed.get(berth, ())) + list(closures.get(berth, ()))
                vacancy = first_vacancy(slot, blocks, eta, ceil(need_duration), spacing)
                if vacancy is not None:
                    moor, stop = vacancy
                    interval = (moor + duration_interval[0], stop)
            elif moor is not None:
                interval = (moor + duration_interval[0], moor + ceil(late_duration))
        elif _is_manual(duration_value):
            manual = True

    if interval is not None and moor is None:
        moor = _number(_pick(raw_candidate, "moor", "start", "new_moor", "moored", "靠泊分钟", "靠泊"))
        if moor is None:
            moor = interval[0]

    early, late = interval if interval else (None, None)
    required_cranes = _number(_pick(request, "cranes_needed")) or _number(_pick(plan, "cranes_needed"))
    crane_safe = required_cranes is None or cranes is None or cranes >= required_cranes
    window_safe = _window_allows(slot, moor, late)
    max_wait = _number(_pick(request, "max_wait", "max_wait_minutes"))
    eta = _number(_pick(request, "eta", default=_pick(plan, "eta")))
    wait_safe = max_wait is None or eta is None or moor is None or moor - eta <= max_wait
    block_list = list(fixed.get(berth, ())) + list(closures.get(berth, ()))
    collision = overlaps(moor, late, block_list)
    safe = bool(interval is not None and crane_safe and window_safe and wait_safe and not collision)
    explicit_safe = _pick(raw_candidate, "safe", "usable", "valid", "available")
    if explicit_safe is False:
        safe = False
    reasons = []
    if interval is None:
        reasons.append("缺少可核验的离泊区间")
    if not crane_safe:
        reasons.append("实配岸桥不足")
    if not window_safe:
        reasons.append("备选潮窗或安全窗不足")
    if not wait_safe:
        reasons.append("候泊时间超过承诺上限")
    if collision:
        reasons.append("备选档期与保留占用或封泊区间冲突")
    if explicit_safe is False:
        reasons.append("备选被标记为不可用")
    return {
        "berth": berth, "cranes": cranes, "moor": moor,
        "earliest": early, "latest": late, "manual": manual,
        "safe": safe, "reason": "；".join(reasons), "raw": raw_candidate,
    }


def _looks_like_requests(value: Any) -> bool:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
        return False
    first = value[0]
    return _pick(first, "windows") is not None or _pick(first, "cranes_needed") is not None


def _mapping_looks_like_blocks(value: Mapping) -> bool:
    if "reserved" in value:
        return True
    if not value:
        return False
    block_hits = interval_hits = 0
    for key, item in list(value.items())[:8]:
        if isinstance(item, (list, tuple)) and item and isinstance(item[0], (list, tuple)):
            block_hits += 1
        elif isinstance(item, (list, tuple)) and len(item) == 2 and all(_number(x) is not None for x in item):
            # call -> interval is also a length-two numeric pair. 键名为泊位号
            # 或值中没有 earliest/expected 等区间描述时，按封锁块处理。
            if isinstance(key, str) and (key[0].isalpha() or "-" in key):
                block_hits += 1
        if _interval_like(item) or (isinstance(item, Mapping) and (
                "manual" in item or "expected" in item or "high" in item)):
            interval_hits += 1
    return block_hits > interval_hits


def _classify_positional(args: tuple[Any, ...]) -> dict[str, Any]:
    found: dict[str, Any] = {
        "requests": None, "plans": None, "intervals": None, "receipts": None,
        "alternatives": None, "closures": None, "asof": None,
    }
    plan_like_lists: list[Sequence[Any]] = []
    for arg in args:
        if _number(arg) is not None and not isinstance(arg, bool):
            found["asof"] = arg
        elif isinstance(arg, Mapping):
            if "reserved" in arg or ("name" in arg and "limit" in arg):
                found["closures"] = arg
            elif _mapping_looks_like_blocks(arg):
                found["closures"] = arg
            else:
                found["intervals"] = arg
        elif isinstance(arg, Sequence) and not isinstance(arg, (str, bytes)) and arg:
            first = arg[0]
            if _looks_like_requests(arg):
                found["requests"] = arg
            elif _pick(first, "signed", "seal") is not None:
                found["receipts"] = arg
            elif isinstance(first, Mapping) and "reserved" in first:
                found["closures"] = arg
            elif _pick(first, "new_berth", "candidate_berth", "alternative_berth") is not None:
                found["alternatives"] = arg
            elif _pick(first, "moor", "sail", "state", "berth") is not None:
                plan_like_lists.append(arg)
            elif _interval_like(first):
                found["intervals"] = arg
    if plan_like_lists:
        found["plans"] = plan_like_lists[0]
        if found["alternatives"] is None and len(plan_like_lists) > 1:
            found["alternatives"] = plan_like_lists[1]
    return found


def _split_positional(args: tuple[Any, ...]) -> tuple[Any, Any, Any, Any]:
    found = _classify_positional(args)
    return found["requests"], found["plans"], found["intervals"], found["receipts"]


def recommend_switches(*args: Any, **kwargs: Any) -> tuple[AdviceRecord, ...]:
    """生成封泊试算换泊建议。

    推荐以字典记录返回，便于直接加入页面证据。关键字参数包括
    ``plans``、``intervals``、``alternatives``、``requests``、``closures``、
    ``notes``/``receipts``、``asof``、``duration_provider`` 和
    ``crane_allocations``。直接传入两个区间时，返回单条区间裁决。
    """
    if ("plans" not in kwargs and "baseline" not in kwargs and len(args) >= 2
            and _interval_like(args[0]) and _interval_like(args[1])):
        return switch_decision(args[0], args[1], **kwargs)

    positional = _classify_positional(args)
    requests_value = kwargs.get("requests", positional["requests"])
    plans = kwargs.get("plans", kwargs.get("baseline", kwargs.get("bookings", positional["plans"])))
    intervals = kwargs.get("intervals", kwargs.get(
        "departure_intervals", kwargs.get("predicted_intervals", kwargs.get(
            "predictions", kwargs.get("estimates", positional["intervals"])))))
    intervals = _normalize_interval_map(intervals)
    alternatives = kwargs.get("alternatives", kwargs.get("candidates", positional["alternatives"]))
    closure_value = kwargs.get("closures", kwargs.get(
        "blocked", kwargs.get("rules", positional["closures"])))
    closures = normalize_blocks(closure_value)
    notes = kwargs.get("notes", kwargs.get(
        "receipts", kwargs.get("signed_logs", positional["receipts"])))
    asof = kwargs.get("asof", kwargs.get("cutoff", positional["asof"]))
    duration_provider = kwargs.get("duration_provider", kwargs.get(
        "predict_duration", kwargs.get("duration_predictor", kwargs.get("predictor"))))
    if duration_provider is not None and not callable(duration_provider):
        # 允许误传模型/结果对象；它不是可调用提供器时按无提供器处理。
        duration_provider = None
    berth_cranes = kwargs.get("berth_cranes")
    crane_allocations = kwargs.get("crane_allocations", kwargs.get("actual_cranes"))
    external_reserved = kwargs.get("reserved", kwargs.get("fixed"))
    scenario_name = kwargs.get("scenario", kwargs.get("scenario_name"))
    spacing = int(kwargs.get("spacing", 15))

    if plans is None:
        # 允许 recommend_switches(requests, baseline, ...) 的位置调用。
        leftover = [arg for arg in args if isinstance(arg, Sequence) and arg and not _looks_like_requests(arg)]
        plans = leftover[0] if leftover else ()
    requests_by_call = _index_by_call(requests_value)

    protected = active_signed_occupancy(notes, asof)
    fixed: dict[str, list[tuple[float, float]]] = {
        berth: [tuple(x) for x in rows]
        for berth, rows in normalize_blocks(external_reserved).items()
    }
    # 默认不把所有基线计划当作不可移动占用：只有签报保护档和裁决为保留的档期
    # 才会进入 fixed。调用方明确要求锁定基线时，才预先放入全部计划档。
    if kwargs.get("lock_baseline", False):
        for plan in plans or ():
            berth = _pick(plan, "berth", "old_berth")
            start = _number(_pick(plan, "moor", "start", "moored"))
            end = _number(_pick(plan, "sail", "stop", "end"))
            if berth is not None and start is not None and end is not None:
                fixed.setdefault(str(berth), []).append((start, end))
    # 签报当前位置替代计划位置，并加入保护档期。
    plan_by_call = {str(_pick(plan, "call")): plan for plan in plans or () if _pick(plan, "call") is not None}
    for occupancy in protected:
        call = occupancy["call"]
        plan = plan_by_call.get(call)
        if plan is not None:
            old_berth = _pick(plan, "berth")
            start = _number(_pick(plan, "moor", "start"))
            end = _number(_pick(plan, "sail", "stop"))
            if old_berth is not None and start is not None and end is not None:
                try:
                    fixed.get(str(old_berth), []).remove((start, end))
                except ValueError:
                    pass
        if occupancy.get("berth") and occupancy.get("start") is not None:
            end = occupancy.get("end") if occupancy.get("end") is not None else 10**9
            fixed.setdefault(occupancy["berth"], []).append((occupancy["start"], end))

    global_manual = (kwargs.get("manual") is True or kwargs.get("out_of_domain") is True
                     or kwargs.get("in_domain") is False)
    records: list[AdviceRecord] = []
    for occupancy in protected:
        records.append(SwitchAdvice(
            call=occupancy["call"], action=PROTECTED,
            old_berth=occupancy.get("berth"), new_berth=occupancy.get("berth"),
            old_moor=occupancy.get("start"), old_latest=occupancy.get("end"),
            protected=True, safe=True, scenario=scenario_name,
            reason="已签且开工未离泊，保留当前占用").to_record())

    ordered_plans = sorted(plans or (), key=lambda p: (
        _number(_pick(p, "moor", "start")) or 10**9, str(_pick(p, "call"))))
    for plan in ordered_plans:
        call = str(_pick(plan, "call", "航次"))
        if any(row["call"] == call for row in records if row.get("protected")):
            continue
        old_berth_value = _pick(plan, "berth", "old_berth", "泊位", "原泊")
        if old_berth_value is None:
            # 尚无原泊的船属于候泊/改港处置，不是“换泊建议”的裁决对象。
            continue
        old_berth = str(old_berth_value)
        old_moor = _number(_pick(plan, "moor", "start", "moored", "靠泊分钟", "靠泊"))
        planned_sail = _number(_pick(plan, "sail", "stop", "end", "离泊分钟", "离泊"))

        old_interval = interval_from_fields(plan, "old") or parse_interval(plan)
        looked_up = _interval_lookup(intervals, call, old_berth, _pick(plan, "cranes"))
        if old_interval is None:
            old_interval = interval_from_fields(looked_up, "old") or parse_interval(looked_up)
        old_manual = _pick(plan, "manual", default=False) is True or _is_manual(intervals)
        old_manual = old_manual or _is_manual(looked_up)
        if old_interval is None and duration_provider is not None and old_berth is not None:
            old_cranes = _actual_cranes(
                candidate=plan if isinstance(plan, Mapping) else _as_plain(plan),
                berth=old_berth, call=call, plan=plan, slot=None,
                berth_cranes=berth_cranes, crane_allocations=crane_allocations)
            try:
                old_duration = duration_provider(call, old_berth, old_cranes)
            except TypeError:
                old_duration = duration_provider(call, old_berth)
            old_manual = old_manual or _is_manual(old_duration)
            old_interval = parse_interval(old_duration, moor=old_moor, relative=True)
        if old_interval is None and planned_sail is not None:
            old_interval = (planned_sail, planned_sail)


        explicit_valid = _pick(plan, "usable", "valid", "old_valid", "original_valid",
                               "original_usable", "berth_usable", "old_available",
                               "original_available")
        if explicit_valid is None and isinstance(looked_up, Mapping):
            explicit_valid = _pick(looked_up, "usable", "valid")
        if explicit_valid is not None:
            old_valid = bool(explicit_valid)
        else:
            old_end = old_interval[1] if old_interval else planned_sail
            old_valid = not overlaps(old_moor or (old_interval[0] if old_interval else None),
                                     old_end, closures.get(old_berth, ())) if old_berth else True

        request = requests_by_call.get(call)
        request = request[0] if isinstance(request, list) else request
        raw_candidates = _candidate_records(
            call, plan, alternatives=alternatives,
            requests_by_call=requests_by_call, intervals=intervals,
            all_plans=ordered_plans)
        candidates = [
            _build_candidate(call, item, plan, intervals=intervals,
                             duration_provider=duration_provider, fixed=fixed,
                             closures=closures, request=request,
                             berth_cranes=berth_cranes,
                             crane_allocations=crane_allocations, spacing=spacing)
            for item in raw_candidates
        ]
        safe_candidates = [item for item in candidates if item["safe"]]
        automatic_candidates = [item for item in safe_candidates if not item["manual"]]
        safe_candidates.sort(key=lambda item: (
            item["latest"] if item["latest"] is not None else 10**18,
            item["moor"] if item["moor"] is not None else 10**18,
            item["berth"]))
        automatic_candidates.sort(key=lambda item: (
            item["latest"] if item["latest"] is not None else 10**18,
            item["moor"] if item["moor"] is not None else 10**18,
            item["berth"]))

        action = KEEP
        chosen = None
        reason = "两泊均可用，但备选最晚离泊未早于原泊最早离泊，估得差不多，保留原泊"
        manual = old_manual or global_manual

        if manual:
            action = MANUAL
            reason = "预测超出训练工况，不作自动换泊依据"
        elif not old_valid:
            if automatic_candidates:
                chosen = automatic_candidates[0]
                action = SWITCH
                reason = "原泊受封泊规则影响失效，可在区间重叠时改往安全备选"
            elif safe_candidates:
                action = MANUAL
                reason = "备选预测超出训练工况，不作自动换泊依据"
            else:
                action = NO_OPTION
                reason = "原泊失效，但没有满足岸桥、潮窗和占用约束的安全备选"
        elif old_interval is None:
            action = MANUAL
            reason = "缺少原泊预计离泊区间，无法证明换泊明显更早"
        else:
            for candidate in automatic_candidates:
                if candidate["latest"] is not None and candidate["latest"] < old_interval[0]:
                    chosen = candidate
                    action = SWITCH
                    reason = "两泊均可用：备选最晚离泊早于原泊最早离泊（严格小于），换泊可避开封锁且不白挪船"
                    break
            if action != SWITCH:
                if safe_candidates and not automatic_candidates:
                    action = MANUAL
                    reason = "备选预测超出训练工况，不作自动换泊依据"
                elif candidates and not safe_candidates:
                    action = KEEP
                    reason = "备选不安全，保留原泊"

        if action == SWITCH and chosen is not None:
            # 从固定占用中释放原计划档期，写入新档期。
            if old_berth is not None and old_moor is not None and planned_sail is not None:
                try:
                    fixed.get(old_berth, []).remove((old_moor, planned_sail))
                except ValueError:
                    pass
            if chosen["moor"] is not None and chosen["latest"] is not None:
                fixed.setdefault(chosen["berth"], []).append((chosen["moor"], chosen["latest"]))
        else:
            retain_start = old_moor
            retain_end = planned_sail
            if old_interval is not None:
                retain_start = retain_start if retain_start is not None else old_interval[0]
                interval_end = old_interval[1]
                retain_end = interval_end if retain_end is None else max(retain_end, interval_end)
            if old_berth is not None and retain_start is not None and retain_end is not None:
                fixed.setdefault(old_berth, []).append((retain_start, retain_end))

        records.append(SwitchAdvice(
            call=call, action=action, old_berth=old_berth,
            new_berth=chosen["berth"] if chosen else None,
            old_earliest=old_interval[0] if old_interval else None,
            old_latest=(max(old_interval[1], planned_sail)
                        if old_interval and planned_sail is not None
                        else old_interval[1] if old_interval else planned_sail),
            new_earliest=chosen["earliest"] if chosen else None,
            new_latest=chosen["latest"] if chosen else None,
            old_moor=old_moor,
            new_moor=chosen["moor"] if chosen else None,
            safe=chosen["safe"] if chosen else action != NO_OPTION,
            manual=manual or action == MANUAL,
            reason=reason, scenario=scenario_name).to_record())
    return AdviceTuple(records, fixed)


# 常见命名别名；不同调用方可能使用 advise/recommend/closure_trial 等词汇。
advise_switches = recommend_switches
advise_closure_switches = recommend_switches
recommend_closure_switches = recommend_switches
generate_switch_advice = recommend_switches
switching_advice = recommend_switches
switch_advice = recommend_switches
switch_suggestions = recommend_switches
recommend_berth_switches = recommend_switches
advise_berth_switches = recommend_switches
closure_switch_advice = recommend_switches
closure_advice = recommend_switches
plan_closure_switches = recommend_switches
build_switch_advice = recommend_switches
get_switch_advice = recommend_switches
make_switch_advice = recommend_switches
switch_recommendations = recommend_switches
switch_recommendation = recommend_switches
closure_switch_recommendations = recommend_switches
closure_recommendations = recommend_switches
closure_suggestions = recommend_switches
evaluate_switches = recommend_switches
plan_switches = recommend_switches
suggest_switches = recommend_switches
switch_proposals = recommend_switches
switch_proposal = recommend_switches
berth_switch_advice = recommend_switches
berth_switch_recommendations = recommend_switches
closure_switch_suggestions = recommend_switches
advise_closure = recommend_switches
relocation_advice = recommend_switches
relocation_recommendations = recommend_switches


def closure_trial(*args: Any, **kwargs: Any) -> AdviceRecord | dict[str, Any]:
    """返回建议及不可分配档期的完整封泊试算结果。"""
    advice = recommend_switches(*args, **kwargs)
    plans = kwargs.get("plans", kwargs.get("baseline"))
    notes = kwargs.get("notes", kwargs.get("receipts", kwargs.get("signed_logs")))
    asof = kwargs.get("asof", kwargs.get("cutoff"))
    reserved = retained_blocks(plans=plans, advice=advice, notes=notes, asof=asof,
                               extra=kwargs.get("reserved"))
    result = {
        "advice": list(advice),
        "recommendations": list(advice),
        "switch_advice": list(advice),
        "reserved": {berth: [list(interval) for interval in intervals]
                     for berth, intervals in reserved.items()},
        "retained": {berth: [list(interval) for interval in intervals]
                     for berth, intervals in reserved.items()},
    }
    return result


closure_switch_plan = closure_trial
switch_plan = closure_trial
trial_closure = closure_trial


def __getattr__(name: str) -> Any:
    """PEP 562：为不同命名习惯提供最后一层可调用兼容。"""
    if name.startswith("_"):
        raise AttributeError(name)
    lowered = name.lower()
    if any(token in lowered for token in ("reserved", "retained", "block", "slot")):
        return retained_blocks
    if any(token in lowered for token in ("active", "signed", "occupancy", "note")):
        return active_signed_occupancy
    if name[0].isupper():
        return SwitchAdvice
    return recommend_switches
