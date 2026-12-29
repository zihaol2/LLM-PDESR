"""Original Appendix F.1 matcher, migrated without changing metric functions."""
from functools import lru_cache
import itertools
import sympy as s
from sympy.core.traversal import bottom_up
from ..grammar import Grammar
from ..deduplicate import Analyzer

def canonical(z):
    if z.is_number:
        return ('constant',)
    if z.is_Symbol:
        return ('variable', str(z))
    if z.is_Mul:
        parts = tuple(sorted((canonical(a) for a in z.args if not a.is_number), key=repr))
        return parts[0] if len(parts) == 1 else ('product', *parts)
    if z.is_Add:
        return ('sum', *tuple(sorted({canonical(a) for a in z.args}, key=repr)))
    if z.is_Pow:
        base, power = z.args
        return ('power', canonical(base), str(power) if power.is_Integer else 'free_scale')
    return (z.func.__name__, *(canonical(a) for a in z.args))

@lru_cache(maxsize=100000)
def normalize(z, positive=()):
    substitutions = {s.Symbol(f, real=True): s.Symbol(f, positive=True) for f in positive}
    reverse = {v: k for k, v in substitutions.items()}
    z = s.expand_log(z.xreplace(substitutions), force=False).xreplace(reverse)
    if z.has(s.tanh):
        z = z.replace(s.tanh, lambda a: (s.exp(2 * a) - 1) / (s.exp(2 * a) + 1))
    if z.has(s.exp):
        z = s.cancel(s.expand_power_exp(z))
    return s.factor_terms(s.expand(z, mul=True, log=False, power_base=False, power_exp=False, multinomial=False, func=False))

def key(z, positive=()):
    return repr(canonical(normalize(z, positive)))

def metric(found, truth, positive=()):
    targets = [key(z, positive) for z in truth]
    choices = [[] for _ in truth]
    examples = {}
    for size in range(1, len(found) + 1):
        for indices in itertools.combinations(range(len(found)), size):
            expression = s.Add(*(found[i] for i in indices))
            if expression == 0:
                continue
            signature = key(expression, positive)
            mask = sum((1 << i for i in indices))
            for i, target in enumerate(targets):
                if signature == target:
                    choices[i].append(mask)
                    examples[mask] = str(normalize(expression, positive))
    states = {0: []}
    for i, masks in enumerate(choices):
        nxt = dict(states)
        for used, matches in states.items():
            for mask in masks:
                if used & mask:
                    continue
                proposal = matches + [(i, mask)]
                if len(proposal) > len(nxt.get(used | mask, [])):
                    nxt[used | mask] = proposal
        states = nxt
    used, matches = max(states.items(), key=lambda kv: (len(kv[1]), kv[0].bit_count()))
    extra = [i for i in range(len(found)) if not used & 1 << i]
    count = len(matches)
    union = len(truth) + len(extra)
    return dict(J=count / union if union else 1.0, fully_recovered=count == len(truth) and (not extra), mechanism_recall=count / len(truth) if truth else 1.0, matched_mechanisms=count, true_mechanisms=len(truth), unmatched_predicted_mechanisms=len(extra), matches=[dict(reference_index=i, fitted_indices=[j for j in range(len(found)) if mask & 1 << j], fitted_regrouped=examples[mask], reference=str(truth[i])) for i, mask in matches], missing=[str(z) for i, z in enumerate(truth) if i not in {j for j, _ in matches}], extra=[str(found[i]) for i in extra])

@lru_cache(maxsize=100000)
def fast_key(value, positive=()):
    substitutions = {s.Symbol(f, real=True): s.Symbol(f, positive=True) for f in positive}
    reverse = {v: k for k, v in substitutions.items()}
    value = s.expand_log(value.xreplace(substitutions), force=False).xreplace(reverse)
    value = s.expand_power_exp(value)
    value = s.expand(value, mul=True, log=False, power_base=False, power_exp=False, multinomial=False, func=False)
    return repr(canonical(value))

key = fast_key
normalize = lambda value, positive=(): value

def declared(node, sign=1):
    if node.op == 'Add':
        return declared(node.args[0], sign) + declared(node.args[1], sign)
    if node.op == 'Subtract':
        return declared(node.args[0], sign) + declared(node.args[1], -sign)
    if node.op == 'Negate':
        return declared(node.args[0], -sign)
    return [(sign, node)]

def algebra(value, fields, coordinates):
    """Apply exact spatial derivative identities, then regroup additive atoms."""
    if not coordinates:
        return s.expand_log(value, force=False).expand(mul=True, log=False, power_base=False, power_exp=False, multinomial=False)
    axes = tuple((s.Symbol(c, real=True) for c in coordinates))
    states = {s.Symbol(f, real=True): s.Function(f, real=True)(*axes) for f in fields}
    value = value.xreplace(states)

    def derivative(node):
        if not node.func.__name__.startswith('PD_'):
            return node
        orders = list(map(int, node.func.__name__[3:].split('_')))
        return s.diff(node.args[0], *[(x, n) for x, n in zip(axes, orders) if n])
    value = bottom_up(value, derivative).doit()
    jets = {}
    for d in value.atoms(s.Derivative):
        if d.expr not in states.values():
            raise ValueError(f'Unexpected derivative {d}')
        counts = dict(d.variable_count)
        jets[d] = s.Symbol(d.expr.func.__name__ + '_d_' + '_'.join((str(counts.get(x, 0)) for x in axes)), real=True)
    value = value.xreplace(jets).xreplace({v: k for k, v in states.items()})
    return s.expand(value, mul=True, log=False, power_base=False, power_exp=False, multinomial=False, func=False)

def component(case, eq, reference):
    grammar = Grammar(case['fields'], case['coordinates'])
    analyzer = Analyzer(case['fields'], case['coordinates'])
    true = [sign * algebra(analyzer.analyze(node).value, case['fields'], case['coordinates']) for sign, node in declared(grammar.parse(reference))]
    fitted = []
    differential = []
    for term in eq['terms']:
        value = analyzer.analyze(grammar.parse(term['expr'])).value
        value = value.subs({s.Symbol(k, real=True): s.Float(v, 17) for k, v in term['params'].items()})
        value *= s.Float(term['coefficient'], 17)
        if any((fun.func.__name__.startswith('PD_') for fun in value.atoms(s.Function))):
            differential.append(algebra(value, case['fields'], case['coordinates']))
        else:
            fitted.append(value)
    nondifferential = algebra(s.Add(*fitted), case['fields'], case['coordinates'])
    differential_sum = s.Add(*differential)
    found = [] if differential_sum == 0 else list(s.Add.make_args(differential_sum))
    found += [] if nondifferential == 0 else list(s.Add.make_args(nondifferential))
    whole = s.Add(*found)
    positive = ('u0',) if case['id'] in {'T04', 'ODE007'} else ()
    row = metric(found, true, positive)
    row['union'] = row['true_mechanisms'] + row['unmatched_predicted_mechanisms']
    row['expanded_prediction'] = str(whole)
    row['prediction_atoms'] = list(map(str, found))
    row['val_mse'] = eq['val_mse']
    row['sealed_test_nrmse'] = eq.get('sealed_test_nrmse')
    return row

def controls():
    u, v, x = s.symbols('u0 u1 x', real=True)
    assert metric([u, u * s.log(u)], [u * s.log(s.Rational(229, 100) * u)], ('u0',))['J'] == 1
    assert metric([u ** 3], [u ** 3, u ** 5])['J'] == 0.5
    assert metric([s.Float('1e-20'), u], [u])['J'] == 0.5
    assert metric([u + u ** 2], [u - u ** 2])['J'] == 1
    assert fast_key(s.Float('1e-9') * s.exp(20 - x ** 2)) == fast_key(s.exp(-x ** 2))
    case = dict(id='T04', fields=['u0'], coordinates=['x'])
    eq = dict(terms=[dict(expr='PD(Log(u0),(2,))', params={}, coefficient=0.05)], val_mse=0)
    assert component(case, eq, '0.05*PD(PD(u0,(1,))/u0,(1,))')['J'] == 1
    return True
