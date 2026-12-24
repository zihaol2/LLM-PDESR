"""Finite task-independent constructors for 1D/2D/3D PDEs and ODEs."""
from .grammar import multi_indices

def grow_3d(graph):
    """Same compatibility recipe, all declared fields/directions, no task branch."""
    fields = graph.fields
    coords = graph.coordinates
    lang = graph.language
    dim = len(coords)

    def pd(text, j, order=1):
        alpha = [0] * dim
        alpha[j] = order
        return 'PD(' + text + ',' + repr(tuple(alpha)) + ')'
    roots = {f: graph.add(f, 'power', layer='L0') for f in fields}
    for f in fields:
        for p in range(1, 6):
            text = f + '**' + str(p)
            base = graph.add(text, 'power', [roots[f]])
            if p <= 3:
                for j in range(dim):
                    for order in range(1, 5):
                        graph.add(pd(text, j, order), 'differentiate', [base])
                if dim >= 2:
                    for alpha in multi_indices(dim, 4):
                        if sum((n > 0 for n in alpha)) < 2:
                            continue
                        mixed = text
                        for j in reversed(range(dim)):
                            if alpha[j]:
                                mixed = pd(mixed, j, alpha[j])
                        graph.add(mixed, 'mixed_differentiate', [base])
                    graph.add('Lap(' + text + ')', 'differentiate', [base])
        for fun in ('sin', 'cos', 'tanh', 'exp'):
            graph.add(f'np.{fun}(a*{f})', 'local_transform', [roots[f]])
        for denominator in (f'a+{f}', f'a+{f}**2'):
            graph.add(f'{f}/({denominator})', 'local_transform', [roots[f]])
        for other in fields:
            graph.add(f'{f}*{other}', 'power', [roots[f], roots[other]])
            for j in range(dim):
                gradient = graph.add(pd(f, j), 'differentiate', [roots[f]])
                for denominator in (other, f'{other}**2', f'a+{other}', f'1+a*{other}**2'):
                    text = f'{pd(f, j)}/({denominator})'
                    quotient = graph.add(text, 'quotient', [gradient, roots[other]])
                    graph.add(pd(text, j), 'quotient', [quotient])
                graph.add(pd(f'{f}*{pd(other, j)}', j), 'product_flux', [roots[f], roots[other]])
    for f in ['1'] + list(fields):
        for p in [1] if f == '1' else [1, 2, 3]:
            base = f'({f})**{p}'
            # Original 1D constructor uses the x direction; higher dimensions
            # repeat that same family independently on each coordinate.
            for j, coord in enumerate(coords):
                for modulation in modulations(coord):
                    text = f'({base})*({modulation})'
                    mid = graph.add(text, 'modulate')
                    if f != '1':
                        graph.add(pd(text, j), 'modulate', [mid])
    for f in fields:
        for p in range(1, 4):
            response = f'{f}*(1-a*{f}**{p})'
            rid = graph.add(response, 'power', [roots[f]])
            for j, coord in enumerate(coords):
                graph.add(pd(response, j), 'differentiate', [rid])
                for modulation in modulations(coord):
                    for factor in (modulation, f'(1-b*({modulation}))'):
                        text = f'({response})*({factor})'
                        mid = graph.add(text, 'modulate', [rid])
                        graph.add(pd(text, j), 'modulate', [mid])

def modulations(coord):
    return [f'np.sin(k*{coord})', f'np.cos(k*{coord})', f'np.tanh(k*{coord})',
        f'np.exp(-k*{coord}**2)', f'np.exp(k*{coord})']

def grow_ode(graph):
    """Zero-spatial-dimension compatibility constructor used by ODE tasks."""
    fields = graph.fields
    roots = {field: graph.add(field, 'declared_state') for field in fields}
    for field in fields:
        for power in range(1, 6):
            graph.add(f'{field}**{power}', 'ode_power', [roots[field]])
        for fun in ('Exp', 'Log', 'Sin', 'Cos', 'Tanh', 'Sqrt'):
            graph.add(f'{fun}(a*{field}+b)', 'ode_active_transform', [roots[field]])
        for denominator in (f'a+{field}', f'a+{field}**2', f'1+a*{field}**2'):
            graph.add(f'{field}/({denominator})', 'ode_saturation', [roots[field]])
        for power in (1, 2, 3):
            graph.add(f'{field}*(1-a*{field}**{power})', 'ode_reaction', [roots[field]])
    for left in fields:
        for right in fields:
            graph.add(f'{left}*{right}', 'ode_state_product', [roots[left], roots[right]])
