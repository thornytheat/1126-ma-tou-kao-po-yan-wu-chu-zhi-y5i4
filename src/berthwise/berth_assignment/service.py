from math import ceil
from collections import defaultdict
from .contracts import AssignmentRequest
from .planner import book
from .closure_advice import (
    active_signed_occupancy,
    advise_switches,
    closure_trial,
    recommend_switches,
    retained_blocks,
    strict_switch_allowed,
    switch_decision,
)

__all__ = [
    "requests", "book", "committed_blocks", "active_signed_occupancy",
    "advise_switches", "closure_trial", "recommend_switches",
    "retained_blocks", "strict_switch_allowed", "switch_decision",
]

def requests(ships, estimate, risk, windows):
    output=[]
    for ship in ships:
        stay=estimate[ship.call]
        probability=risk[ship.call]
        requested=AssignmentRequest(ship.call,ship.eta,ceil(stay.high),ship.perishable,
                                    probability["urgent"],stay.manual or not probability["in_domain"],
                                    windows[ship.call],1 if ship.boxes<200 else 2,
                                    90 if ship.perishable>25 else 150)
        output.append(requested)
    return tuple(output)

def committed_blocks(bookings):
    blocks=defaultdict(list)
    for order in bookings:
        if order.berth and order.moor is not None and order.sail is not None:
            blocks[order.berth].append((order.moor,order.sail,order.call))
    return {key:tuple(sorted(lines)) for key,lines in sorted(blocks.items())}
