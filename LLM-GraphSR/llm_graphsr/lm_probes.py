"""Generic bounded LM-5 probes; no scheduler, validation or reference access."""
import copy
from collections import Counter, OrderedDict
from contextlib import contextmanager
import time
import numpy as np
from scipy.stats import qmc
from scipy.optimize import lsq_linear
from . import core as C
from .probes import Probes as OriginalProbes, parameter_probe_points

def unit(vector):
    vector=np.asarray(vector,dtype=float)
    if not np.isfinite(vector).all():return None
    scale=float(np.max(np.abs(vector)))
    if not np.isfinite(scale) or scale<=0:return None
    scaled=vector/scale;norm=float(np.linalg.norm(scaled))
    if not np.isfinite(norm) or norm<=0:return None
    return scaled/norm

def residual(vector,y):
    phi=unit(vector)
    if phi is None:return None
    return y-float(y@phi)*phi

def quality(vector,y):
    r=residual(vector,y)
    return float(r@r) if r is not None else float('inf')

def wide_points(count):
    """Exactly eight Latinized Halton rows; each dimension spans both signed endpoints."""
    points=qmc.Halton(d=count,scramble=True,seed=42).random(8)
    magnitudes=np.geomspace(.1,5.,4)
    levels=np.r_[-magnitudes[::-1],magnitudes]
    result=np.empty_like(points)
    for j in range(count):result[np.argsort(points[:,j]),j]=levels
    return result


def sampled_data(data,indices):
    """Selected entries of exactly the same weak-window objective, in any dimension."""
    grid=tuple(data.window_shape)+(len(data.t),)
    coordinates=np.unravel_index(indices,grid)
    spatial=coordinates[:-1];times=coordinates[-1]
    labels='abcdefghijk'[:data.d]
    weights=[data.phis[axis][:,spatial[axis]] for axis in range(data.d)]
    equation=','.join([labels+'q',*[letter+'q' for letter in labels]])+'->q'
    def window(raw):
        raw=np.broadcast_to(raw,data.shape)
        return np.einsum(equation,raw[...,times],*weights)
    sampled=copy.copy(data)
    if hasattr(data,'reference'):sampled.reference=copy.copy(data.reference)
    for obj in (sampled,sampled.reference) if hasattr(sampled,'reference') else (sampled,):
        obj.window=window;obj.y={field:y[indices] for field,y in data.y.items()}
        obj.feature_cache=OrderedDict();obj.featurebytes=0
        obj.rawcache=OrderedDict();obj.rawbytes=0;obj.feature_calls=0
    if hasattr(sampled,'stats'):sampled.stats=Counter()
    if hasattr(sampled,'fixed_vectors'):sampled.fixed_vectors={}
    return sampled


def lm_five(sampled,node,start,y,bounds):
    lower,upper=map(float,bounds)
    theta=np.clip(np.asarray(start,dtype=float),lower,upper)
    damping=1e-3;steps=[];calls=0;clipped=0
    def evaluate(p):
        nonlocal calls
        assert np.isfinite(p).all() and np.all(p>=lower) and np.all(p<=upper)
        calls+=1
        try:return residual(sampled.feature(node,p),y)
        except (ValueError,ArithmeticError,np.linalg.LinAlgError):return None
    r=evaluate(theta)
    if r is None:return theta,steps,calls,clipped,'invalid_initial_evaluation'
    for iteration in range(5):
        before=float(r@r);J=np.zeros((len(y),len(theta)))
        for j in range(len(theta)):
            h=1e-4*(1+abs(theta[j]));p=theta.copy();p[j]=min(upper,theta[j]+h)
            delta=p[j]-theta[j]
            derivative=evaluate(p) if delta else None
            if derivative is not None:J[:,j]=(derivative-r)/delta
            else:
                p[j]=max(lower,theta[j]-h);delta=p[j]-theta[j]
                derivative=evaluate(p) if delta else None
                if derivative is not None:J[:,j]=(derivative-r)/delta
        normal=J.T@J
        regularizer=np.diag(np.maximum(np.diag(normal),1e-12))
        # Solve the bounded LM linearization itself. Coordinate clipping or
        # scaling an unconstrained step does not solve this coupled subproblem.
        augmented=np.vstack([J,np.diag(np.sqrt(damping*np.diag(regularizer)))])
        rhs=np.r_[-r,np.zeros(len(theta))]
        try:
            linear=lsq_linear(augmented,rhs,bounds=(lower-theta,upper-theta),method='bvls',tol=1e-10)
            step=linear.x
        except (ValueError,np.linalg.LinAlgError):step=np.zeros_like(theta)
        raw=theta+step;proposal=np.clip(raw,lower,upper)
        clipped+=int(np.any(raw!=proposal))
        candidate=evaluate(proposal)
        after=float(candidate@candidate) if candidate is not None else None
        accepted=after is not None and after<before
        steps.append(dict(iteration=iteration+1,theta_before=theta.tolist(),theta_trial=proposal.tolist(),
            cost_before=before,cost_trial=after,accepted=accepted,damping=damping,
            bound_solver='bounded_linearized_LM_BVLS'))
        if accepted:theta=proposal;r=candidate;damping=max(damping/3,1e-12)
        else:damping=min(damping*10,1e12)
    return theta,steps,calls,clipped,'five_iterations_completed'


class LMProbes:
    def __init__(self):
        self.original=OriginalProbes();self.cache=OrderedDict();self.records={}
        self.contexts={};self.wide={};self.stats=Counter();self.field=None;self._bytes=0

    @property
    def bytes(self):return self._bytes+self.original.bytes

    @contextmanager
    def target_field(self,field):
        previous=self.field;self.field=field
        try:yield
        finally:self.field=previous

    def context(self,data):
        key=id(data)
        if key not in self.contexts:
            count=len(next(iter(data.y.values())))
            indices=np.linspace(0,count-1,min(256,count),dtype=np.int64)
            self.contexts[key]=(indices,sampled_data(data,indices))
        return self.contexts[key]

    def aligned(self,data,node,field,target):
        key=(id(data),field,id(target),node['expr'],tuple(node['params']))
        if key in self.cache:
            self.stats['cache_hits']+=1;self.cache.move_to_end(key)
            return self.cache[key]
        started=time.perf_counter();self.stats['parameter_nodes_aligned']+=1
        indices,sampled=self.context(data);y=unit(target);ys=unit(target[indices])
        old_vector=self.original.get(data,node,target)
        old=next(((p,v) for p,v in self.original.variants(data,node) if v is old_vector),None)
        old_error=quality(old_vector,y) if old is not None else float('inf')
        dimension=len(node['params'])
        if dimension not in self.wide:self.wide[dimension]=wide_points(dimension)
        standard=parameter_probe_points(dimension)
        points=[*standard,*[tuple(row) for row in self.wide[dimension]]]
        record=dict(id=node['id'],expr=node['expr'],field=field,params=node['params'],
            original_params=old[0] if old else None,original_full_error=old_error,
            sample_count=len(indices),wide_points=self.wide[dimension].tolist(),coarse_trials=[])
        best=None
        for index,point in enumerate(points):
            trial=dict(params=list(map(float,point)),kind='original' if index<len(standard) else 'wide_halton')
            try:
                cost=quality(sampled.feature(node,point),ys)
                trial.update(finite=bool(np.isfinite(cost)),cost=cost)
                if np.isfinite(cost) and (best is None or cost<best[0]):best=(cost,np.asarray(point,dtype=float))
            except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                trial.update(finite=False,error=type(exc).__name__)
            record['coarse_trials'].append(trial)
        final=None
        if best is None:
            record.update(theta0=None,lm_status='no_finite_start',lm_steps=[],fallback_reason='no_finite_start')
        else:
            theta,steps,calls,clipped,status=lm_five(sampled,node,best[1],ys,C.SETTINGS['nonlinear_parameter_bounds'])
            self.stats['lm_iterations']+=len(steps);self.stats['sampled_lm_feature_calls']+=calls
            self.stats['clipped_trial_steps']+=clipped
            record.update(theta0=best[1].tolist(),theta_lm=theta.tolist(),lm_status=status,lm_steps=steps,
                lm_feature_calls=calls,clipped_steps=clipped)
            try:
                vector=unit(data.feature(node,theta))
                if vector is None:raise ValueError('Invalid full vector')
                vector=np.asarray(vector,dtype=np.float32);cost=quality(vector,y)
                record['lm_full_error']=cost
                if cost<=old_error:
                    final=(dict(zip(node['params'],theta.tolist())),vector);record['fallback_reason']=None
                else:record['fallback_reason']='full_single_projection_worse'
            except (ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
                record.update(fallback_reason='invalid_full_vector',full_error=type(exc).__name__)
        if final is None:final=old
        if record['fallback_reason']:self.stats['fallbacks']+=1
        record.update(final_params=final[0] if final else None,finite_vector=final is not None,
            seconds=time.perf_counter()-started)
        lo,hi=C.SETTINGS['nonlinear_parameter_bounds']
        if final is not None:assert all(lo<=v<=hi for v in final[0].values())
        result=[final] if final else []
        self.cache[key]=result;self._bytes+=sum(v.nbytes for _,v in result)
        self.records[str((field,node['expr'],tuple(node['params'])))]=record
        while self.bytes>C.SETTINGS['probe_cache_bytes'] and self.cache:
            _,removed=self.cache.popitem(last=False);self._bytes-=sum(v.nbytes for _,v in removed)
        self.stats['alignment_seconds']+=record['seconds']
        return result

    def variants(self,data,node):
        if not node['params']:return self.original.variants(data,node)
        field=self.field or next(iter(data.y))
        return self.aligned(data,node,field,data.y[field])

    def get(self,data,node,target=None):
        if not node['params']:return self.original.get(data,node,target)
        field=self.field or next(iter(data.y))
        result=self.aligned(data,node,field,data.y[field] if target is None else target)
        return result[0][1] if result else None

    def telemetry(self):
        return dict(strategy='bounded_LM5_256_single_node',bounds=list(C.SETTINGS['nonlinear_parameter_bounds']),
            stats=dict(self.stats),cache_bytes=self.bytes,cache_entries=len(self.cache),
            parameter_memory_from_fitted_models=False)

class D2OnlyProbes(LMProbes):

    def aligned(self, data, node, field, target):
        assert len(node.get('params', [])) >= 2
        return super().aligned(data, node, field, target)

    def variants(self, data, node):
        if len(node.get('params', [])) < 2:
            return self.original.variants(data, node)
        return super().variants(data, node)

    def get(self, data, node, target=None):
        if len(node.get('params', [])) < 2:
            return self.original.get(data, node, target)
        return super().get(data, node, target)

    def telemetry(self):
        return dict(super().telemetry(), strategy='bounded_LM5_d_ge_2_only', d0_d1_static_passthrough=True)
