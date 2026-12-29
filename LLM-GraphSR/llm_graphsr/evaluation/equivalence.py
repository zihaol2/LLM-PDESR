"""Frozen Appendix F.2 rule; original F.1 remains separately available."""
import copy
import math
def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)

def dual(record):
    record = copy.deepcopy(record)
    record['F1'] = {k: record[k] for k in ('Case_J', 'SR', 'Exact')}
    record['paper'] = dict(record['F1'])
    decision = dict(applied=False, parameter_absolute_tolerance=0.0001, NRMSE_threshold=1e-06)
    if record['task_id'] == 'OG-PDE2':
        eq = record['equations']
        terms = eq.get('u', {}).get('terms', [])
        decision['original_terms'] = terms
        if set(eq) == {'u'} and len(terms) == 2 and finite(record['Test_NRMSE']) and (record['Test_NRMSE'] < 1e-06):
            from ..grammar import Grammar
            from ..deduplicate import Analyzer
            import sympy as s
            grammar = Grammar(['u'], ['x'])
            analyzer = Analyzer(['u'], ['x'])
            diffusion = []
            reaction = []
            for term in terms:
                value = analyzer.analyze(grammar.parse(term['expr'])).value
                value = value.subs({s.Symbol(k, real=True): s.Float(v, 17) for k, v in term['params'].items()})
                if str(value) == 'PD_2(u)':
                    diffusion.append(term)
                elif value.func == s.exp:
                    u = s.Symbol('u', real=True)
                    numerator, denominator = s.fraction(s.cancel(-value.args[0]))
                    slope = s.diff(denominator, u)
                    if numerator.is_number and slope.is_number and (slope != 0) and (not (denominator - slope * u).free_symbols):
                        a = float(numerator / slope)
                        b = float((denominator - slope * u) / slope)
                        reaction.append(dict(a=a, b=b, c=term['coefficient'], term=term))
            decision.update(diffusion_terms=diffusion, Arrhenius_terms=reaction, Test_NRMSE=record['Test_NRMSE'])
            if len(diffusion) == len(reaction) == 1:
                r = reaction[0]
                if abs(r['a'] - 100 / 9) < 0.0001 and abs(r['b'] - 10 / 3) < 0.0001:
                    decision['applied'] = True
                    record['paper'] = dict(Case_J=1.0, SR=1.0, Exact=True)
    record['F2_decision'] = decision
    for mode in ('F1', 'paper'):
        m = record[mode]
        assert m['Case_J'] <= m['SR'] + 1e-12
        assert m['Exact'] == (abs(m['Case_J'] - 1) < 1e-12 and abs(m['SR'] - 1) < 1e-12)
    return record
