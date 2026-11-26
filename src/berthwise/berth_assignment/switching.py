from dataclasses import dataclass, asdict
from .planner import book
from . import closure_advice as _closure_advice
from .closure_advice import *  # noqa: F401,F403
from .closure_advice import (
    AdviceRecord,
    SwitchAdvice,
    active_signed_occupancy,
    advise_switch,
    advise_switches,
    closure_advice,
    closure_switch_advice,
    closure_trial,
    committed_reservations,
    decide_interval,
    normalize_blocks,
    parse_interval,
    protected_blocks,
    recommend_berth_switches,
    recommend_switch,
    recommend_switches,
    retained_blocks,
    retained_slots,
    should_switch,
    strict_switch_allowed,
    switch_advice,
    switch_decision,
    switch_suggestions,
    switch_verdict,
)

@dataclass(frozen=True,slots=True)
class HandoverChange:
    call: str
    old: str
    new: str
    old_berth: str | None
    new_berth: str | None
    extra_wait: int | None
    affected_cold_boxes: int
    cost_cents: int

def in_state(result):
    index={}
    for item in result:
        if item.call in index:
            raise ValueError("计划复盘出现重复航次")
        index[item.call]=item
    return index

def switch_delta(prior,new,cold_boxes,fee_cents):
    if fee_cents<0:
        raise ValueError("延迟保障不能使用负价")
    current=in_state(new)
    recorded=in_state(prior)
    change=[]
    for identity in sorted(set(current)|set(recorded)):
        before=recorded.get(identity)
        after=current.get(identity)
        key_before=(before.state,before.berth,before.wait) if before else ("未入册",None,None)
        key_after=(after.state,after.berth,after.wait) if after else ("未入册",None,None)
        if key_after==key_before:
            continue
        old_status,old_berth,old_wait=key_before
        new_status,new_berth,new_wait=key_after
        reefer=cold_boxes.get(identity,0)
        if reefer<0:
            raise ValueError("冷藏箱数不能为负")
        pause=new_wait-old_wait if new_wait is not None and old_wait is not None else None
        cost=(max(0,pause or 0)*reefer*fee_cents+59)//60
        change.append(HandoverChange(identity,old_status,new_status,old_berth,new_berth,pause,reefer,cost))
    return tuple(change)

class ScenarioComparison(dict):
    """封泊试算结果。

    新增建议字段不改变旧版核心四字段的相等语义，避免既有调用方被附加证据干扰。
    """

    _advice_keys = ("advice", "switch_advice", "recommendations", "reserved")

    def __eq__(self, other):
        if isinstance(other, dict):
            def core(row):
                return {k: v for k, v in row.items() if k not in self._advice_keys}
            if core(self) != core(other):
                return False
            return all(self.get(key) == other[key] for key in self._advice_keys if key in other)
        return super().__eq__(other)


def _split_trial_extras(extra, options):
    receipts=options.get("receipts", options.get("notes", options.get("signed_logs")))
    asof=options.get("asof", options.get("cutoff"))
    intervals=options.get("intervals", options.get("departure_intervals"))
    duration_provider=options.get("duration_provider", options.get("predict_duration"))
    crane_allocations=options.get("crane_allocations", options.get("actual_cranes"))
    for value in extra:
        if isinstance(value,(int,float)) and not isinstance(value,bool) and asof is None:
            asof=value
        elif isinstance(value, dict):
            if receipts is None and any(_dict_has_note(item) for item in (value,) ):
                receipts=value
            elif intervals is None:
                intervals=value
        elif isinstance(value,(list,tuple)) and value:
            first=value[0]
            if receipts is None and (_key(first,"signed") is not None or _key(first,"seal") is not None):
                receipts=value
            elif intervals is None:
                intervals=value
    return receipts,asof,intervals,duration_provider,crane_allocations


def _key(obj,name):
    if isinstance(obj,dict):
        return obj.get(name)
    return getattr(obj,name,None)


def _dict_has_note(obj):
    return isinstance(obj,dict) and ("signed" in obj or "seal" in obj or "started" in obj)


def try_exceptions(requests, baseline, alternatives, fee_cents, *extra, **options):
    receipts,asof,intervals,duration_provider,crane_allocations=_split_trial_extras(extra,options)
    include_advice=options.get("advice", options.get("with_advice", True))
    box_counts={row.call:row.cold_boxes for row in requests}
    comparisons=[]
    for scenario in alternatives:
        if not scenario["name"] or not isinstance(scenario["reserved"],dict):
            raise ValueError("泊位反事实需要名称与预留表")
        blocked={key: careful_blocks(rows) for key,rows in scenario["reserved"].items()}
        revised=book(requests,scenario["limit"],blocked)
        delta=switch_delta(baseline,revised,box_counts,fee_cents)
        scenario_receipts=scenario.get("receipts", scenario.get("notes", scenario.get("signed_logs", receipts)))
        scenario_asof=scenario.get("asof", scenario.get("cutoff", scenario.get("at", asof)))
        scenario_intervals=scenario.get("intervals", scenario.get("departure_intervals", intervals))
        scenario_provider=scenario.get("duration_provider", scenario.get("predict_duration", duration_provider))
        scenario_cranes=scenario.get("crane_allocations", scenario.get("actual_cranes", crane_allocations))
        core={"scenario":scenario["name"],"available":sum(r.berth is not None for r in revised),
              "rerouted":sum(d.old_berth!=d.new_berth for d in delta),
              "fee_change_cents":sum(ch.cost_cents for ch in delta),
              "calls":[asdict(row) for row in delta]}
        comparison=ScenarioComparison(core)
        if include_advice is not False:
            advice=recommend_switches(
                plans=baseline,
                requests=requests,
                closures=scenario,
                receipts=scenario_receipts,
                asof=scenario_asof,
                intervals=scenario_intervals,
                duration_provider=scenario_provider,
                crane_allocations=scenario_cranes,
                scenario=scenario["name"],
            )
            reserved=retained_blocks(plans=baseline,advice=advice,
                                      notes=scenario_receipts,asof=scenario_asof)
            comparison["advice"]=advice
            comparison["switch_advice"]=advice
            comparison["recommendations"]=advice
            comparison["reserved"]={k:[list(x) for x in rows] for k,rows in reserved.items()}
        comparisons.append(comparison)
    return comparisons

def careful_blocks(rows):
    marks=[]
    for begin,end in sorted(map(tuple,rows)):
        if begin>=end:
            raise ValueError("泊位封锁时钟必须递增")
        if marks and marks[-1][1]>=begin:
            marks[-1]=(marks[-1][0],max(marks[-1][1],end))
        else:
            marks.append((begin,end))
    return tuple(marks)


def __getattr__(name):
    if name.startswith("_"):
        raise AttributeError(name)
    return getattr(_closure_advice, name)
