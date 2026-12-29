"""Persistent expression graph and validated online mechanism registration."""

from collections import defaultdict
import copy
import re
from . import core as C
from .core import Graph, Analyzer, canonical, render, operations, read
from .builder import (DORMANT_FUNCTIONS, DORMANT_HIGH_ORDER_DERIVATIVES,
                      function_operators, incremental_unary_roots)
from .profile_rules import Profile
from .graph_normalization import normalize_snapshot, SCHEMA as AST_NORMALIZATION


class Registry:

    def __init__(self, case, snapshot=None, empty=False):
        self.case = case
        self.graph = Graph(case["fields"], case["coordinates"], case.get('allow_explicit_time', False))
        self.analyzer = Analyzer(case["fields"], case["coordinates"])
        self.infos = {}
        self.families = defaultdict(list)
        self.profile = Profile(case["fields"], case["coordinates"])
        self.probed_roots = set((snapshot or {}).get("probed_roots", []))
        self.exposed_roots = set((snapshot or {}).get("exposed_roots", []))
        self.woken_dormant = set((snapshot or {}).get("woken_dormant_operators", [])) & DORMANT_FUNCTIONS
        self.graph.wake_dormant(self.woken_dormant)
        self.provenance = []
        self.aliases = []
        self.base_primitives = tuple(case['fields']) + tuple(
            'PD('+field+','+repr(tuple(int(i == j) for i in range(len(case['coordinates']))))+')'
            for field in case['fields'] for j in range(len(case['coordinates'])))
        self.connected_seeds = set((snapshot or {}).get('connected_seeds', []))
        self.derived_node_ids = set((snapshot or {}).get('derived_node_ids', []))
        self.positive_hits = list((snapshot or {}).get('positive_hits', []))
        self.last_wake_audit = {}
        if not empty:
            z = normalize_snapshot(snapshot or C.initial_graph(case), case)
            self.connected_seeds = set(z.get('connected_seeds', []))
            self.derived_node_ids = set(z.get('derived_node_ids', []))
            self.positive_hits = list(z.get('positive_hits', []))
            self.normalization_audit = z.get('ast_normalization_audit', {})
            self.woken_dormant |= set(z.get('woken_dormant_operators', []))
            self.woken_dormant |= set(z.get('active_dormant_operators', [])) & DORMANT_FUNCTIONS
            self.graph.wake_dormant(self.woken_dormant)
            self.graph.nodes = copy.deepcopy(z["nodes"])
            self.provenance = z.get("online_provenance", [])
            self.aliases = z.get("online_aliases", [])
            self.graph.edges = {(e["parent"], e["child"]): copy.deepcopy(e) for e in z["edges"]}
            for n in self.graph.nodes:
                e = self.graph.language.parse(n["expr"])
                dormant = function_operators(e) & DORMANT_FUNCTIONS
                high_order = len(case["coordinates"]) >= 2 and e.order >= 3
                if high_order:
                    n.setdefault("dormant_categories", [])
                    if DORMANT_HIGH_ORDER_DERIVATIVES not in n["dormant_categories"]:
                        n["dormant_categories"].append(DORMANT_HIGH_ORDER_DERIVATIVES)
                if (dormant and not dormant <= self.woken_dormant) or (
                        high_order and not n.get('explicit_high_order', False)):
                    n["candidate"] = False
                    n["activation_state"] = "dormant"
                elif dormant and n.get('candidate', False):
                    n["candidate"] = True
                    n["activation_state"] = "active"
                else:
                    n.setdefault("activation_state", "active")
                self.graph.lookup[e] = n["id"]
                self.graph.expressions[n["id"]] = e
                if n["candidate"]:
                    self.graph.candidates[n["id"]] = e
        self.nodes = {n["id"]: n for n in self.graph.nodes}
        self.initial_nodes = len(self.nodes)
        self.initial_edges = len(self.graph.edges)
        for mid in self.graph.candidates:
            self.index(mid)
        self.birth = {n["id"]: n.get("birth_round", 0) for n in self.graph.nodes}

    def info(self, mid):
        if mid not in self.infos:
            self.infos[mid] = self.analyzer.analyze(
                self.graph.language.parse(self.nodes[mid]["expr"])
            )
        return self.infos[mid]

    def wake(self, operators, round_number):
        requested = set(operators or []) & DORMANT_FUNCTIONS
        newly = sorted(requested - self.woken_dormant)
        self.last_wake_audit = dict(requested=sorted(requested), first_wakes=newly,
                                    skipped_already_active=sorted(requested & self.woken_dormant), generated_roots=0)
        if not newly:
            return []
        self.graph.wake_dormant(newly)
        self.woken_dormant.update(newly)
        activated = []
        for expression in incremental_unary_roots(self.graph, newly):
            try:
                before = set(self.graph.candidates)
                mid, _ = self.propose(expression, round_number, {'kind':'incremental_operator_wake'})
                if mid not in before:
                    activated.append(mid)
            except (ValueError, TypeError, SyntaxError):
                continue  # Local domain/grammar filtering is never prompt feedback.
        self.last_wake_audit['generated_roots'] = len(activated)
        self.provenance.append({"round": round_number, "woke_dormant_operators": newly,
                                "activated_nodes": activated})
        return activated

    def connect_one_hop(self, mid, round_number):
        """Connect a genuinely novel LLM root to a frozen B0, never to descendants."""
        if mid in self.connected_seeds or mid in self.derived_node_ids:
            return []
        self.connected_seeds.add(mid)
        expression = self.nodes[mid]['expr']
        coordinates = self.case['coordinates']
        expressions = [('spatial_first_derivative', 'PD(('+expression+'),'+repr(tuple(
            int(i == j) for i in range(len(coordinates))))+')') for j in range(len(coordinates))]
        expressions += [('base_product', '('+expression+')*('+base+')') for base in self.base_primitives]
        added = []
        for operation, text in expressions:
            try:
                before = set(self.graph.candidates)
                child, _ = self.propose(text, round_number,
                    {'kind':'single_hop_connection', 'seed':mid, 'operation':operation})
                if child not in before:
                    self.derived_node_ids.add(child)
                    added.append(child)
            except (ValueError, TypeError, SyntaxError):
                continue
        return added

    def index(self, mid):
        info = self.info(mid)
        if info.value == 0:
            return
        f = self.analyzer.family(info.value, info.guards)
        self.families[f["body_key"]].append((mid, f["guards"]))

    def propose(self, text, round_number, origin=None, temporary=None):
        temporary = temporary or {}
        refs = {**{k: n["expr"] for k, n in self.nodes.items()}, **temporary}
        text = re.sub(
            "\\b(?:D\\d{6}|N\\d{6}|new\\d+)\\b",
            lambda m: "(" + refs[m.group(0)] + ")" if m.group(0) in refs else m.group(0),
            str(text),
        )
        e = canonical(self.graph.language.parse(text))
        self.profile.validate(e)
        unavailable = (function_operators(e) & DORMANT_FUNCTIONS) - self.woken_dormant
        if unavailable:
            raise ValueError("Dormant operator must be explicitly awakened first: " + ", ".join(sorted(unavailable)))
        expr = render(e)
        if operations(e) > 40 or len(expr) > 600 or e.order > 4:
            raise ValueError("Uniform expression/order budget")
        if not self.case.get('allow_explicit_time', False) and any(n.op=='Coordinate' and n.value=='t' for n in Profile._walk(e)):
            raise ValueError('Explicit RHS time is disabled')
        info = self.analyzer.analyze(e)
        if info.value == 0:
            raise ValueError("Identically zero")
        family = self.analyzer.family(info.value, info.guards)
        covering = next(
            (mid for mid, g in self.families.get(family["body_key"], []) if g <= family["guards"]),
            None,
        )
        if covering is None:
            factor, body = info.value.as_independent(*self.analyzer.physical, as_Add=False)
            if not factor.is_number and body != 1:
                core = self.analyzer.family(body, info.guards, False)
                for mid, _ in self.families.get(core["body_key"], []):
                    other = self.info(mid)
                    coef, _ = other.value.as_independent(*self.analyzer.physical, as_Add=False)
                    f = self.analyzer.family(other.value, other.guards, False)
                    if coef.is_number and coef != 0 and (f["guards"] <= core["guards"]):
                        covering = mid
                        break
        if covering:
            self._activate_explicit(covering)
            self.aliases.append(
                {
                    "round": round_number,
                    "expr": expr,
                    "target": covering,
                    "origin": origin,
                    "reason": "existing family coverage",
                }
            )
            return (covering, False)
        before = len(self.graph.nodes)
        self.graph.stage = "online"
        family = origin.get("kind", "LLM_feedback_evolution") if isinstance(origin, dict) else "LLM_feedback_evolution"
        mid = self.graph.add_expr(e, family)
        if mid is None:
            raise ValueError("No field/coordinate-dependent mechanism")
        for n in self.graph.nodes[before:]:
            n["birth_round"] = round_number
            self.nodes[n["id"]] = n
            self.birth[n["id"]] = round_number
        self.nodes[mid] = self.graph.nodes[int(mid[1:])]
        self._activate_explicit(mid)
        self.index(mid)
        # Internal DAG operands support evaluation but are not independently
        # activated. Only explicit roots and their bounded one-hop roots enter
        # the numerical pool; descendants never trigger another closure.
        self.provenance.append(
            {
                "round": round_number,
                "root": mid,
                "origin": origin,
                "added_nodes": [n["id"] for n in self.graph.nodes[before:]],
            }
        )
        return (mid, True)

    def _activate_explicit(self, mid):
        node = self.nodes[mid]
        node['candidate'] = True
        node['selectable_root'] = True
        node['activation_state'] = 'active'
        expression = self.graph.expressions[mid]
        if len(self.case['coordinates']) >= 2 and expression.order >= 3:
            node['explicit_high_order'] = True
        self.graph.candidates[mid] = expression

    def export(self):
        return {
            "nodes": self.graph.nodes,
            "edges": list(self.graph.edges.values()),
            "statistics": self.graph.stats(),
            "online_provenance": self.provenance,
            "online_aliases": self.aliases,
            "woken_dormant_operators": sorted(self.woken_dormant),
            "connected_seeds": sorted(self.connected_seeds),
            "derived_node_ids": sorted(self.derived_node_ids),
            "positive_hits": self.positive_hits,
            "base_primitives": list(self.base_primitives),
            "reference_access": False,
            "ast_normalization": AST_NORMALIZATION,
            "ast_normalization_audit": getattr(self, 'normalization_audit', {}),
        }


def signature(model):
    return tuple(sorted((t["id"] for t in model["terms"])))


def distance(a, b):
    a, b = (set(a), set(b))
    return 1 - len(a & b) / max(1, len(a | b))

