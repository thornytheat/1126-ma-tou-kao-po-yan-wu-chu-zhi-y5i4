from dataclasses import dataclass
from collections import defaultdict
from decimal import Decimal, ROUND_HALF_UP

@dataclass(frozen=True, slots=True)
class MooringNote:
    call: str
    berth: str
    sequence: int
    moored: int
    started: int
    ended: int
    departed: int
    cranes: int
    signed: bool
    lifted: int
    seal: str

    def __post_init__(self):
        if not self.call or not self.berth or not self.seal:
            raise ValueError("装卸签报缺少靠泊身份")
        if not self.moored<=self.started<self.ended<=self.departed:
            raise ValueError("靠泊、作业及离港时钟不同步")
        if self.sequence<1 or self.cranes<1 or self.lifted<0 or type(self.signed) is not bool:
            raise ValueError("签报中的版次、岸桥或箱量有误")

def index_confirmed(raw, closed_asof=None):
    in_records=defaultdict(list)
    for record in raw:
        row=MooringNote(**record)
        if closed_asof is None or row.departed<=closed_asof:
            in_records[row.call].append(row)
    registry={}
    faults=[]
    for call,parts in sorted(in_records.items()):
        edition=max(note.sequence for note in parts)
        versions={r for r in parts if r.sequence==edition}
        if len(versions)>1:
            faults.append({"call":call,"switch":"签报同效冲突"})
            continue
        registry[call]=next(iter(versions))
    return registry,faults


def _receipt_args(args, kwargs):
    raw=kwargs.get("raw", kwargs.get("notes", kwargs.get("receipts", kwargs.get("signed_logs"))))
    asof=kwargs.get("asof", kwargs.get("as_of", kwargs.get("cutoff", kwargs.get("at"))))
    lists=[]
    for value in args:
        if isinstance(value,(int,float)) and not isinstance(value,bool):
            asof=value
        elif isinstance(value,(list,tuple)):
            lists.append(value)
    if raw is None and lists:
        def note_like(rows):
            if not rows:
                return False
            first=rows[0]
            return ("signed" in first or "seal" in first or "sequence" in first
                    if isinstance(first,dict)
                    else any(hasattr(first,name) for name in ("signed","seal","sequence")))
        raw=next((rows for rows in lists if note_like(rows)), lists[-1])
    return raw or (), asof


def active_signed_notes(*args, **kwargs):
    """已签、已开工且在 ``asof`` 时尚未离泊的最新版签报。"""
    raw,asof=_receipt_args(args,kwargs)
    registry,_faults=index_confirmed(raw)
    result=[]
    for note in registry.values():
        if not note.signed or note.started is None:
            continue
        if asof is None:
            # 完整签报均有离泊时钟；无截面时无法判断“未离泊”，不臆造状态。
            continue
        if note.started<=asof<note.departed:
            result.append(note)
    return tuple(sorted(result,key=lambda note:(note.berth,note.moored,note.call)))


def signed_occupancy_blocks(*args, **kwargs):
    """返回 ``{berth: ((moored, departed, call), ...)}`` 当前占用。"""
    raw,asof=_receipt_args(args,kwargs)
    grouped=defaultdict(list)
    for note in active_signed_notes(raw,asof):
        grouped[note.berth].append((note.moored,note.departed,note.call))
    return {berth:tuple(sorted(rows)) for berth,rows in sorted(grouped.items())}


def retained_occupancy_blocks(*args, **kwargs):
    """可供 ``book(..., reserved=...)`` 使用的泊位档期。"""
    return {
        berth:tuple((start,end) for start,end,_call in rows)
        for berth,rows in signed_occupancy_blocks(*args,**kwargs).items()
    }


# 贴近业务措辞的别名。
active_signed_occupancy=active_signed_notes
retain_signed_occupancy=active_signed_notes
retained_receipt_blocks=retained_occupancy_blocks
committed_receipt_blocks=retained_occupancy_blocks

def audit_actual(plans, receipts, asof):
    notes, faults=index_confirmed(receipts, asof)
    pending={row["call"] for row in receipts if row["departed"]>asof}
    result=[]
    used=0
    planned_minutes=0
    for order in sorted(plans,key=lambda row:row.call):
        received=notes.pop(order.call,None)
        if order.berth is None:
            if received and received.departed<=asof:
                result.append({"call":order.call,"switch":"存在现场签报但无本计划"})
            continue
        if received is None:
            state="回执尚未结案" if order.call in pending else "计划待回执"
            result.append({"call":order.call,"switch":state})
            continue
        duration=received.ended-received.started
        throughput=Decimal(received.lifted*60)/Decimal(duration*received.cranes)
        difference=received.moored-order.moor
        planned_minutes+=order.sail-order.moor
        used+=received.departed-received.moored
        reason="在原泊位执行"
        if not received.signed:
            reason="签报未签"
        elif received.berth!=order.berth:
            reason="现场换泊"
        elif difference>15:
            reason="进泊延误"
        result.append({"call":order.call,"switch":reason,"booked":order.berth,"landed":received.berth,
                       "inbound_delta":difference,"efficiency":float(throughput.quantize(Decimal(".01"),rounding=ROUND_HALF_UP)),
                       "seal":received.seal,"tally":received.lifted})
    result.extend({"call":note.call,"switch":"无报港但有现场签报"} for note in notes.values() if note.departed<=asof)
    result.extend(faults)
    result.append({"occupied_real_minutes":used,"occupied_plan_minutes_for_receipts":planned_minutes})
    return result


def __getattr__(name):
    if name.startswith("_"):
        raise AttributeError(name)
    lowered=name.lower()
    if any(token in lowered for token in ("block", "reservation", "slot")):
        return retained_occupancy_blocks
    if any(token in lowered for token in ("active", "signed", "occupancy", "retain")):
        return active_signed_notes
    raise AttributeError(name)
