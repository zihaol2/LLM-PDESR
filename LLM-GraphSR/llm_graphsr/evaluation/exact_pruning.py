"""Exact pruning of frozen additive-key subset enumeration, without metric changes.

Only enabled when every normalized predicted atom is non-additive and has a
distinct exact symbolic body. Then sums cannot cancel/combine predicted atoms;
the canonical key of a multi-atom sum is precisely ('sum', *set(atom_keys)).
A subset containing an atom key absent from every reference target sum cannot
match that target. Run the ORIGINAL metric bytecode with a combinations iterator
that omits only these proven-impossible subsets. Original disjoint DP and all
score definitions are unchanged. Unsupported inputs use the original iterator.
"""
import ast,itertools,types
import sympy as s

def candidates(found,truth,positive,original):
    key=original.__globals__['key'];normalized=[];bodies=[]
    sub={s.Symbol(f,real=True):s.Symbol(f,positive=True) for f in positive};rev={v:k for k,v in sub.items()}
    for value in found:
        z=s.expand_log(value.xreplace(sub),force=False).xreplace(rev)
        z=s.expand_power_exp(z)
        z=s.expand(z,mul=True,log=False,power_base=False,power_exp=False,multinomial=False,func=False)
        if z==0 or z.is_Add:return None
        if z.is_number:body=s.Integer(1)
        else:_,body=z.as_coeff_Mul(rational=False)
        if body in bodies:return None
        bodies.append(body);normalized.append(key(value,positive))
    by_size={};seen=set()
    for value in truth:
        target=ast.literal_eval(key(value,positive))
        allowed={repr(x) for x in target[1:]} if target[0]=='sum' else {repr(target)}
        indices=[i for i,k in enumerate(normalized) if k in allowed]
        for size in range(1,len(indices)+1):
            for combo in itertools.combinations(indices,size):
                if combo not in seen:by_size.setdefault(size,[]).append(combo);seen.add(combo)
    return {n:sorted(v) for n,v in by_size.items()}

def install(module,audits):
    original=module.metric
    def wrapper(found,truth,positive=()):
        choices=candidates(found,truth,positive,original)
        if choices is None:
            audits.append(dict(atoms=len(found),strategy='original_unpruned',unchanged_metric=True))
            return original(found,truth,positive)
        class Proxy:
            def combinations(self,values,size):
                assert list(values)==list(range(len(found)))
                return iter(choices.get(size,[]))
        env=dict(original.__globals__,itertools=Proxy())
        exact=types.FunctionType(original.__code__,env,original.__name__,original.__defaults__)
        result=exact(found,truth,positive)
        if len(found)<=12:
            expected=original(found,truth,positive)
            assert result==expected,'Exact-pruning result differs from original metric'
        audits.append(dict(atoms=len(found),strategy='original_metric_bytecode_pruned_iterator',
            candidate_subsets=sum(map(len,choices.values())),all_subsets=(1<<len(found))-1,
            original_crosscheck_passed=len(found)<=12,unchanged_metric=True))
        return result
    module.metric=wrapper
