"""v6 frontend and probe installation. Original search.run is never rewritten."""
import ast
import copy
from pathlib import Path
from .core import read, dump

OLD_SYNTAX='with total spatial order <=4. Powers and Add/Subtract/Multiply/Divide are legal.\n'

NEW_SYNTAX='''with total spatial order <=4.
Use standard infix operators +, -, *, /, ** (or ^); do not use prefix binary
function notation Add(...), Subtract(...), Multiply(...), or Divide(...).
PDE spatial derivatives must use tuple orders such as PD(u,(1,)) and PD(u,(2,));
do not write PD(u,1) or PD(u,[1]).
'''

def instructions(original):
    assert original.count(OLD_SYNTAX)==1
    return original.replace(OLD_SYNTAX,NEW_SYNTAX)

class SyntaxNormalizer(ast.NodeTransformer):
    OPERATORS={'Add':ast.Add,'Subtract':ast.Sub,'Multiply':ast.Mult,'Divide':ast.Div}

    def visit_Call(self,node):
        node=self.generic_visit(node)
        if not isinstance(node.func,ast.Name) or node.keywords:return node
        if node.func.id in self.OPERATORS and len(node.args)==2:
            return ast.copy_location(ast.BinOp(node.args[0],self.OPERATORS[node.func.id](),node.args[1]),node)
        if node.func.id=='PD' and len(node.args)==2:
            order=node.args[1]
            if isinstance(order,ast.List):
                node.args[1]=ast.copy_location(ast.Tuple(elts=order.elts,ctx=ast.Load()),order)
            elif isinstance(order,ast.Constant) and type(order.value) is int:
                node.args[1]=ast.copy_location(ast.Tuple(elts=[order],ctx=ast.Load()),order)
        return node

def normalize_expression(expression):
    if not isinstance(expression,str):raise TypeError('Expression must be a string')
    tree=ast.parse(expression.replace('^','**'),mode='eval')
    tree=SyntaxNormalizer().visit(tree);ast.fix_missing_locations(tree)
    return ast.unparse(tree.body)


HISTORY_INSTRUCTION='Do not repeat expressions in previously_proposed_mechanisms; prioritize previously untried function families and structural mechanisms.\n'


def history_expressions(folder,registry=None,before_round=None):
    folder=Path(folder);registrations=[];nodes={}
    initial=folder/'initial_graph.json'
    if initial.exists():
        snapshot=read(initial);nodes.update({n['id']:n for n in snapshot['nodes']})
        registrations.append(snapshot.get('initialization_audit',{}).get('registration',{}))
    for path in sorted((folder/'rounds').glob('*.json')):
        if before_round is not None and int(path.stem)>=before_round:continue
        registrations.append(read(path)['registration'])
    if registry is not None:nodes.update(registry.nodes)
    ordered=[];seen=set()
    for registration in registrations:
        for event in registration.get('events',[]):
            item=event.get('proposal')
            if not event.get('node') or not isinstance(item,dict) or 'expr' not in item:continue
            expression=event.get('registered_expression',nodes.get(event['node'],{}).get('expr',event.get('normalized_expression',item['expr'])))
            if expression not in seen:ordered.append(expression);seen.add(expression)
    return ordered


def install(folder,search):
    from . import hypothesis, core as C
    from .llm import expander
    from .lm_probes import D2OnlyProbes as LMProbes
    import json
    original_run=search.run
    originals=dict(instructions=expander.SEARCH_INSTRUCTIONS,pack=expander.pack,
        search_pack=search.pack,register=hypothesis.register_mechanisms,
        history=hypothesis.history_candidates,probes=search.Probes,dump=C.dump,update=search.update)
    instances=[];latest={}
    expander.SEARCH_INSTRUCTIONS=instructions(originals['instructions']).replace('Schema: ',HISTORY_INSTRUCTION+'Schema: ')
    def pack(case,archives=None,registry=None,initialization=False):
        prompt=originals['pack'](case,archives,registry,initialization)
        if initialization:return prompt
        head,separator,body=prompt.rpartition('\n');packet=json.loads(body)
        packet['previously_proposed_mechanisms']=history_expressions(folder,registry)
        return head+separator+json.dumps(packet,ensure_ascii=False,separators=(',',':'))
    expander.pack=pack;search.pack=pack
    def register(policy,registry,number):
        adapted=copy.deepcopy(policy);key='new_mechanism_nodes' if 'new_mechanism_nodes' in adapted else 'new_nodes'
        raw=policy.get(key,[]);normalization=[]
        if isinstance(raw,list):
            for index,item in enumerate(adapted.get(key,[])):
                if not isinstance(item,dict) or 'expr' not in item:continue
                expression=item['expr'];error=None
                try:item['expr']=normalize_expression(expression)
                except (SyntaxError,TypeError,ValueError) as exc:error=type(exc).__name__+': '+str(exc)
                normalization.append(dict(index=index,raw_expression=expression,normalized_expression=item['expr'],normalization_error=error))
        result=originals['register'](adapted,registry,number);lookup={r['index']:r for r in normalization}
        for event in result['events']:
            if event.get('index') in lookup:
                event.update(lookup[event['index']]);event['normalized_proposal']=event.get('proposal')
                event['proposal']=copy.deepcopy(raw[event['index']])
        result['audit']['raw_proposed_nodes']=copy.deepcopy(raw)
        result['syntax_normalization']=normalization
        for event in result['events']:
            if event.get('node'):event['registered_expression']=registry.nodes[event['node']]['expr']
        dump(Path(folder)/'syntax'/f'{number:02d}.json',dict(round=number,expressions=normalization,events=result['events']))
        return result
    hypothesis.register_mechanisms=register
    def create_probes():
        instance=LMProbes();instances.append(instance);return instance
    search.Probes=create_probes
    def candidates(archive,active,new,probes):
        with probes.target_field(archive.field):
            return originals['history'](archive,active,new,probes)
    hypothesis.history_candidates=candidates
    def update(archive,*args,**kwargs):
        result=originals['update'](archive,*args,**kwargs)
        latest[archive.field]=[copy.deepcopy(s) for s in archive.view()]
        return result
    search.update=update
    def observed_dump(path,value):
        if Path(path).parent==Path(folder)/'rounds':
            value=copy.deepcopy(value)
            value['v6_frontiers']=copy.deepcopy(latest)
            value['v6_probes']=[p.telemetry() for p in instances]
            value['v6_direct_fit_calls']=0
        return originals['dump'](path,value)
    C.dump=observed_dump
    assert search.run is original_run
    def close():
        expander.SEARCH_INSTRUCTIONS=originals['instructions'];expander.pack=originals['pack'];search.pack=originals['search_pack']
        hypothesis.register_mechanisms=originals['register'];hypothesis.history_candidates=originals['history']
        search.Probes=originals['probes'];C.dump=originals['dump'];search.update=originals['update']
        assert search.run is original_run
    return close,instances,dict(original_search_callable=True,search_source_modified=False,
        direct_fit_calls=0,syntax_source='Exact v4 pure normalization',probe_strategy='bounded_LM5_256',
        parameter_memory_between_components=False,history_instruction=HISTORY_INSTRUCTION)


from contextlib import contextmanager

@contextmanager
def installed(folder):
    """Apply the original Frontend and D2-only probe dispatch for one search."""
    from . import search
    close, instances, audit = install(folder, search)
    audit['probe_strategy'] = 'bounded_LM5_d_ge_2_only'
    dump(Path(folder) / 'runtime_adapter.json', audit)
    try:
        yield audit
    finally:
        try:
            for index, probe in enumerate(instances):
                dump(Path(folder) / f'lm5_alignment_records_{index:02d}.json',
                     dict(telemetry=probe.telemetry(), records=list(probe.records.values())))
        finally:
            close()
