"""LLM registers finite mathematical nodes; local queues determine equations."""
from . import core as C, recombine
from .grammar import FUNCTIONS
from .builder import DORMANT_FUNCTIONS


def register_mechanisms(policy, registry, number):
    mapping, temporary, ids, events = {}, {}, [], []
    active_before = set(registry.graph.candidates)
    nodes_before = len(registry.nodes)
    positive_eligible = []
    wakes = policy.get('wake_dormant_operators', [])
    if not isinstance(wakes, list):
        events.append(dict(rejected='wake_dormant_operators must be a list'));wakes=[]
    normalized=[]
    for operator in wakes:
        canonical = FUNCTIONS.get(operator) if isinstance(operator,str) else None
        if canonical not in DORMANT_FUNCTIONS:
            events.append(dict(rejected='Unknown dormant operator',operator=operator));continue
        if canonical not in normalized: normalized.append(canonical)
    wake_limit = C.SETTINGS['max_wake_dormant_operators_per_round']
    if len(normalized)>wake_limit:
        events.append(dict(rejected='declared wake limit',omitted=normalized[wake_limit:]))
    ids.extend(registry.wake(normalized[:wake_limit],number))
    proposals = policy.get('new_mechanism_nodes',policy.get("new_nodes", []))
    if not isinstance(proposals, list):
        events.append(dict(rejected="new_nodes must be a list", proposal=proposals))
        proposals = []
    node_limit = C.SETTINGS['max_new_mechanism_nodes_initialization'] if number == 0 else C.SETTINGS['max_new_mechanism_nodes_per_round']
    for index, item in enumerate(proposals):
        if index >= node_limit:
            events.append(dict(index=index, rejected="declared new-node limit", proposal=item))
            continue
        try:
            mid, novel = registry.propose(item["expr"], number, item, temporary)
            alias = item.get("id", "")
            if isinstance(alias, str):
                mapping[alias] = mid
                temporary[alias] = registry.nodes[mid]["expr"]
            ids.append(mid)
            if novel:
                children = registry.connect_one_hop(mid, number)
                ids.extend(children)
                positive_eligible.extend([mid, *children])
            else:
                children = []
            events.append(dict(index=index, node=mid, novel=novel, connected_nodes=children, proposal=item))
        except (ValueError, TypeError, KeyError, SyntaxError, AttributeError) as error:
            events.append(dict(index=index, rejected=type(error).__name__, reason=str(error), proposal=item))
    active_after = set(registry.graph.candidates)
    audit = dict(raw_proposed_nodes=policy.get('new_mechanism_nodes',policy.get('new_nodes',[])),
        raw_wake_operators=policy.get('wake_dormant_operators',[]),
        new_active_nodes=len(active_after-active_before),total_active_nodes=len(active_after),
        new_dag_nodes=len(registry.nodes)-nodes_before,total_dag_nodes=len(registry.nodes),
        frozen_B0_size=len(registry.base_primitives),wake=registry.last_wake_audit,
        one_hop_max_per_seed=1+len(registry.case['coordinates'])+len(registry.base_primitives),
        recursive_connections=0)
    print(registry.case.get('id','anonymous'),'EXPANSION',number,audit,flush=True)
    return dict(mapping=mapping, ids=list(dict.fromkeys(ids)), events=events,
        woken_operators=normalized[:wake_limit],audit=audit,
        positive_eligible_ids=sorted(set(positive_eligible)&(active_after-active_before)))


def history_candidates(archive, sampled, new_ids, probes):
    queues, info = recombine.queues(archive, sampled, new_ids, probes)
    return queues, info


def positive_hits(archives, eligible_ids, prior_best, number):
    """Only last-round LLM roots/one-hop descendants with positive Val evidence."""
    candidates = {}
    eligible = set(eligible_ids)
    for field, archive in archives.items():
        frontier = {mid for state in archive.view() for mid in signature_for(state['model'])}
        for state in archive.states.values():
            if state['birth_round'] != number:
                continue
            loss = state['model']['val_mse']
            improved = loss < prior_best[field]
            for mid in eligible & set(signature_for(state['model'])):
                entered = mid in frontier
                if not (entered or improved):
                    continue
                key = (mid, field)
                row = dict(expr=archive.registry.nodes[mid]['expr'], field=field,
                    entered_frontier=entered, improved_validation=improved, val_mse=loss)
                if key not in candidates or loss < candidates[key]['val_mse']:
                    candidates[key] = row
    return sorted(candidates.values(), key=lambda row:(not row['entered_frontier'],
        row['val_mse']/max(prior_best[row['field']],1e-30),row['expr'],row['field']))[:3]


def signature_for(model):
    return tuple(term['id'] for term in model['terms'])




