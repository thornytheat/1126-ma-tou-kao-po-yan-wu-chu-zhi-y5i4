from dataclasses import asdict
from math import ceil
from .neighbors import learn, predict_dwell, weighted_quantile

def estimate_all(learning, active, windows, yard):
    records={}
    for ship in active:
        breakdown=windows[ship.call]
        crane_count=max((item.cranes for item in breakdown),default=2)
        records[ship.call]=predict_dwell(learning,ship.line,ship.boxes,ship.perishable/ship.boxes,
                                         ship.draft,crane_count,yard)
    return records


def crane_duration_intervals(learning, active, windows, yard):
    """按候选泊位的实配岸桥数重算占泊时长区间。

    返回 ``call -> cranes -> interval``；区间为相对靠泊时刻的分钟数，
    ``earliest_duration`` 取加权中位时长，``latest_duration`` 取八五分位上界。
    """
    ships = {ship.call: ship for ship in active}
    result = {}
    for call, ship in ships.items():
        counts = {item.cranes for item in windows.get(call, ())}
        by_cranes = {}
        for cranes in sorted(counts):
            estimate = predict_dwell(
                learning, ship.line, ship.boxes, ship.perishable / ship.boxes,
                ship.draft, cranes, yard)
            by_cranes[cranes] = {
                "earliest_duration": estimate.expected,
                "latest_duration": ceil(estimate.high),
                "expected": estimate.expected,
                "high": estimate.high,
                "latest_duration_raw": estimate.high,
                "manual": estimate.manual,
                "distance": estimate.distance,
                "support": estimate.support,
                "neighbors": estimate.neighbors,
            }
        result[call] = by_cranes
    return result


def crane_interval_provider(learning, active, windows, yard):
    intervals = crane_duration_intervals(learning, active, windows, yard)

    def provide(call, berth=None, cranes=None):
        by_cranes = intervals.get(call, {})
        if cranes is None:
            ship_windows = windows.get(call, ())
            slot = next((item for item in ship_windows if item.berth == berth), None)
            cranes = getattr(slot, "cranes", None) or max(by_cranes, default=None)
        return by_cranes.get(cranes) or next(iter(by_cranes.values()), None)

    provide.intervals = intervals
    return provide


def duration_evidence(results, model):
    return [dict(asdict(row),call=call,training_calls=len(model.references)) for call,row in results.items()]
