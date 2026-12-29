"""Offline tests: no real HTTP, historical archives, data generation or searches."""
import importlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import llm_graphsr
from llm_graphsr import core as C
from llm_graphsr.config import SearchConfig, configured
from llm_graphsr.experiment_io import PROJECT, read, dump
from llm_graphsr.lm_probes import D2OnlyProbes, lm_five, quality, sampled_data, unit, wide_points
from llm_graphsr.probes import Probes


class FeatureData:
    def __init__(self, target=None, count=301):
        self.x = np.linspace(.1, 2, count)
        self.y = {'u0': np.sin(1.3 * self.x + .2) if target is None else target}
        self.t = self.x
        self.d = 0
        self.shape = (count,)
        self.window_shape = ()
        self.phis = []
        self.window = lambda x: x

    def feature(self, node, params):
        if len(params) == 0:
            return self.window(self.x)
        if len(params) == 1:
            return self.window(np.sin(params[0] * self.x))
        return self.window(np.sin(params[0] * self.x + params[1]))


class ProbeTests(unittest.TestCase):
    def test_static_passthrough_zero_and_one_parameter(self):
        data = FeatureData()
        for names in ([], ['a']):
            node = dict(id='N', expr='test' + str(len(names)), params=names)
            actual = D2OnlyProbes().variants(data, node)
            expected = Probes().variants(data, node)
            self.assertEqual(len(actual), len(expected))
            for (pa, va), (pb, vb) in zip(actual, expected):
                self.assertEqual(pa, pb)
                np.testing.assert_array_equal(va, vb)

    def test_five_bounded_iterations_improve_single_column(self):
        data = FeatureData(count=100)
        node = dict(id='N', expr='Sin(a*x+b)', params=['a', 'b'])
        y = unit(data.y['u0'])
        theta, steps, calls, clips, status = lm_five(data, node, [.5, .5], y, [-20,20])
        self.assertEqual(len(steps), 5)
        self.assertEqual(status, 'five_iterations_completed')
        self.assertTrue(np.all(np.abs(theta) <= 20))
        self.assertLessEqual(quality(data.feature(node, theta), y), quality(data.feature(node, [.5,.5]), y))
        self.assertGreaterEqual(calls, 16)
        self.assertTrue(all(s['bound_solver'] == 'bounded_linearized_LM_BVLS' for s in steps))

    def test_alignment_single_variant_and_full_fallback_guard(self):
        data = FeatureData()
        probe = D2OnlyProbes()
        node = dict(id='N', expr='Sin(a*x+b)', params=['a','b'])
        result = probe.variants(data, node)
        self.assertEqual(len(result), 1)
        record = next(iter(probe.records.values()))
        self.assertEqual(record['sample_count'], 256)
        self.assertEqual(len(record['coarse_trials']), 14)
        if record['fallback_reason'] is None:
            self.assertLessEqual(record['lm_full_error'], record['original_full_error'])
        before = probe.stats['parameter_nodes_aligned']
        probe.variants(data, node)
        self.assertEqual(probe.stats['parameter_nodes_aligned'], before)

    def test_small_ode_uses_all_samples(self):
        probe = D2OnlyProbes()
        indices, data = probe.context(FeatureData(count=100))
        np.testing.assert_array_equal(indices, np.arange(100))

    def test_window_sample_is_same_projected_entries(self):
        class Data:
            d = 1
            t = np.linspace(0, 1, 7)
            window_shape = (3,)
            shape = (6,7)
            phis = [np.arange(18).reshape(6,3) / 20]
            y = {'u0': np.arange(21.)}
        data = Data()
        raw = np.arange(42.).reshape(data.shape)
        indices = np.array([0,3,7,14,20])
        selected = sampled_data(data, indices)
        np.testing.assert_allclose(selected.window(raw), (data.phis[0].T @ raw).ravel()[indices], atol=1e-12, rtol=0)

    def test_wide_points_deterministic_signed_levels(self):
        a, b = wide_points(3), wide_points(3)
        np.testing.assert_array_equal(a, b)
        for j in range(3):
            self.assertAlmostEqual(float(a[:,j].min()), -5)
            self.assertAlmostEqual(float(a[:,j].max()), 5)


class FrontendTests(unittest.TestCase):
    def test_normalization_rules(self):
        from llm_graphsr.discovery_runtime import normalize_expression
        import ast
        examples = {'Add(u0,Multiply(a,u0^2))': 'u0 + a*u0**2',
                    'Subtract(u0,Divide(a,u0))': 'u0-a/u0',
                    'PD(u0,[1,0])': 'PD(u0,(1,0))', 'PD(u0,1)': 'PD(u0,(1,))'}
        for raw, expected in examples.items():
            self.assertEqual(ast.dump(ast.parse(normalize_expression(raw))), ast.dump(ast.parse(expected)))
        with self.assertRaises(SyntaxError):
            normalize_expression('Exp((u0)')

    def test_history_and_install_restore(self):
        from llm_graphsr import search
        from llm_graphsr.llm import expander
        from llm_graphsr.discovery_runtime import installed, history_expressions
        case = dict(id='example', fields=['u0'], coordinates=[], prior_level='D1V1', prior='Frozen context')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dump(root / 'initial_graph.json', dict(nodes=[dict(id='A',expr='Exp(a*u0)')], initialization_audit=dict(registration=dict(events=[dict(node='A', proposal=dict(expr='Exp(a*u0)'))]))))
            dump(root / 'rounds/01.json', dict(registration=dict(events=[dict(node='A',proposal=dict(expr='duplicate')),
                 dict(node='B',proposal=dict(expr='Sin(a*u0)'),registered_expression='Sin(a*u0)'),
                 dict(proposal=dict(expr='rejected'),rejected='invalid') ])))
            self.assertEqual(history_expressions(root), ['Exp(a*u0)','Sin(a*u0)'])
            original = (search.Probes, expander.pack, expander.SEARCH_INSTRUCTIONS)
            with installed(root):
                self.assertIsInstance(search.Probes(), D2OnlyProbes)
                prompt = expander.pack(case)
                packet = json.loads(prompt.rsplit('\n',1)[1])
                self.assertEqual(packet['previously_proposed_mechanisms'], ['Exp(a*u0)','Sin(a*u0)'])
                self.assertIn('Use standard infix operators', prompt)
                self.assertIn('Do not repeat expressions in previously_proposed_mechanisms', prompt)
                init = json.loads(expander.pack(case, initialization=True).rsplit('\n',1)[1])
                self.assertNotIn('previously_proposed_mechanisms', init)
            self.assertEqual(original, (search.Probes, expander.pack, expander.SEARCH_INSTRUCTIONS))

    def test_search_guard_blocks_private_data_and_network(self):
        code = '''from llm_graphsr.experiment_worker import search_guard
from llm_graphsr.experiment_io import PROJECT
import socket
a = search_guard([], True)
for operation in (lambda: (PROJECT/'evaluation/references.json').read_text(), lambda: socket.getaddrinfo('example.invalid',443)):
    try: operation()
    except PermissionError: pass
    else: raise AssertionError('Guard failed')
assert a['blocked_private_reads']==1 and a['blocked_network']==1
'''
        completed = subprocess.run([sys.executable,'-B','-c',code], cwd=PROJECT, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)


class Response:
    def __init__(self, status=200, tokens=10, content='{"new_mechanism_nodes":[],"wake_dormant_operators":[]}'):
        self.status_code = status
        self.body = dict(model='unit-test-model', choices=[dict(finish_reason='stop', message=dict(content=content))],
                         usage=dict(prompt_tokens=4,completion_tokens=6,total_tokens=tokens,completion_tokens_details=dict(reasoning_tokens=2)))
    def json(self):
        return self.body


class TransportTests(unittest.TestCase):
    def test_retry_backoff_and_usage_no_resend(self):
        from llm_graphsr.llm.client import once
        calls, sleeps = [], []
        def transport(*args, **kwargs):
            calls.append(kwargs)
            return Response((503,429,200)[len(calls)-1])
        with tempfile.TemporaryDirectory() as temp, configured(SearchConfig(model='unit-test-model',base_url='https://example.invalid/v1'), Path(temp)/'cache'):
            policy, record = once('prompt',Path(temp),1,transport=transport,sleeper=sleeps.append)
            self.assertEqual(sleeps,[2,4])
            self.assertEqual(record['http_attempts'],3)
            self.assertEqual(record['usage']['total_tokens'],30)
            self.assertEqual(record['usage']['reasoning_tokens'],6)
            self.assertEqual(record['retry_count'],2)
            once('prompt',Path(temp),1,transport=lambda *a,**kw: self.fail('duplicate HTTP'),sleeper=self.fail)
            self.assertEqual(len(calls),3)

    def test_nontransient_failure_not_retried(self):
        from llm_graphsr.llm.client import once
        calls=[]
        def transport(*a,**kw):
            calls.append(kw); return Response(401)
        with tempfile.TemporaryDirectory() as temp, configured(SearchConfig(model='unit-test-model',base_url='https://example.invalid/v1'), Path(temp)/'cache'):
            _, record=once('prompt',Path(temp),1,transport=transport,sleeper=self.fail)
            self.assertEqual(len(calls),1)
            self.assertEqual(record['status'],'failed_no_retry')

    def test_full_retry_budget_and_missing_usage(self):
        from llm_graphsr.llm.client import once
        calls=[];sleeps=[]
        def transport(*a,**kw):
            calls.append(1); raise TimeoutError('synthetic timeout')
        with tempfile.TemporaryDirectory() as temp, configured(SearchConfig(model='unit-test-model',base_url='https://example.invalid/v1'), Path(temp)/'cache'):
            _,record=once('prompt',Path(temp),1,transport=transport,sleeper=sleeps.append)
            self.assertEqual(len(calls),4)
            self.assertEqual(sleeps,[2,4,8])
            self.assertEqual(record['usage']['usage_missing_attempts'],4)

    def test_interrupted_attempt_without_response_is_blocked(self):
        from llm_graphsr.llm.client import once, UncertainRequestError
        with tempfile.TemporaryDirectory() as temp, configured(SearchConfig(model='unit-test-model',base_url='https://example.invalid/v1'), Path(temp)/'cache'):
            dump(Path(temp)/'round01_record.json',dict(status='in_progress',attempts=[dict(index=1,status='sent_unconfirmed',usage=None)]))
            with self.assertRaises(UncertainRequestError):
                once('prompt',Path(temp),1,transport=lambda *a,**kw:self.fail('duplicate HTTP'))

    def test_hard_deadline(self):
        from llm_graphsr.llm.client import live_post
        with tempfile.TemporaryDirectory() as temp, mock.patch('subprocess.run',side_effect=subprocess.TimeoutExpired('test',60)) as call:
            result=live_post({},Path(temp)/'request.json',Path(temp)/'response.json')
            self.assertEqual(call.call_args.kwargs['timeout'],60)
            self.assertEqual(result['transport_error_type'],'HardDeadline60Seconds')

    def test_profiles(self):
        from llm_graphsr.llm.model_adapter import resolve, payload
        self.assertFalse(resolve('gpt-5-example','https://api.openai.com/v1')['send_temperature'])
        self.assertFalse(resolve('gpt-6.2-example','https://api.openai.com/v1')['send_temperature'])
        self.assertTrue(resolve('gpt-6.2-example','https://example.invalid/v1')['send_temperature'])
        self.assertEqual(resolve('proxy-model','https://example.invalid/v1')['token_parameter'],'max_tokens')
        body,_=payload(dict(model='unit-test-model',base_url='https://example.invalid/v1',temperature=.6,max_tokens=16384,api_adapter=resolve('unit-test-model','https://example.invalid/v1','reasoning')))
        self.assertNotIn('temperature',body)
        self.assertEqual(body['max_completion_tokens'],16384)
        with self.assertRaises(ValueError):
            resolve('model','https://user:password@example.invalid/v1')


class CollectionTests(unittest.TestCase):
    def write_run(self, root, task, smoke=False, metric=.5, test=None):
        folder = Path(root) / ('smoke' if smoke else 'paper') / task
        dump(folder / 'run.json', dict(task_id=task, setting='wo_llm', model='graphsr', seed=4204,
             smoke=smoke, slice='IG', family='ODE', status='completed', search_seconds=12,
             usage=dict(logical_calls=0, total_tokens=0)))
        scores = dict(Case_J=metric, SR=metric, Exact=metric == 1)
        dump(folder / 'evaluation.json', dict(F1=scores, paper=scores, Test_NRMSE=test,
             Test_valid=test is not None, valid_components=int(test is not None), equations={}))

    def test_partial_coverage_missing_test_and_smoke_are_explicit(self):
        from llm_graphsr.collect import collect
        with tempfile.TemporaryDirectory() as temp:
            self.write_run(temp, 'ODE007', metric=1, test=.2)
            self.write_run(temp, 'ODE037', metric=0, test=None)
            self.write_run(temp, 'ODE007', smoke=True, metric=0, test=.9)
            result = collect(temp)
            groups = [g for g in result['groups'] if g['slice'] == 'All-19']
            self.assertEqual(len(groups), 2)
            paper = next(g for g in groups if not g['smoke'])
            self.assertEqual(paper['F1']['J'], .5)
            self.assertEqual(paper['F1']['denominator'], 2)
            self.assertEqual(paper['expected_tasks'], 19)
            self.assertFalse(paper['complete'])
            self.assertEqual(paper['valid_test_tasks'], 1)
            self.assertEqual(paper['Test_NRMSE_mean'], .2)
            for name in ('summary.json', 'per_task_results.csv', 'group_summary.csv'):
                self.assertTrue((Path(temp) / name).is_file())

    def test_duplicate_task_cannot_bias_means(self):
        from llm_graphsr.collect import collect
        import shutil
        with tempfile.TemporaryDirectory() as temp:
            self.write_run(temp, 'ODE007')
            shutil.copytree(Path(temp) / 'paper/ODE007', Path(temp) / 'duplicate/ODE007')
            with self.assertRaisesRegex(RuntimeError, 'Duplicate task'):
                collect(temp)


class MetricTests(unittest.TestCase):
    def setUp(self):
        from llm_graphsr.evaluation import matcher
        self.matcher = importlib.reload(matcher)

    def test_original_control_cases(self):
        self.assertTrue(self.matcher.controls())

    def test_all_19_references_match_themselves(self):
        rows=read(PROJECT/'evaluation/references.json')['cases']
        self.assertEqual(len(rows),19)
        for row in rows:
            for field,reference in row['reference'].items():
                result=self.matcher.component(row,dict(terms=[dict(expr=reference,params={},coefficient=1.)],val_mse=0.),reference)
                self.assertEqual(result['J'],1.,(row['id'],field))
                self.assertTrue(result['fully_recovered'],(row['id'],field))

    def test_exact_pruning_matches_original(self):
        import sympy as s
        from llm_graphsr.evaluation.exact_pruning import install
        u,v=s.symbols('u v',real=True)
        expected=self.matcher.metric([u,u**2,v],[u-u**2,v])
        install(self.matcher,[])
        self.assertEqual(self.matcher.metric([u,u**2,v],[u-u**2,v]),expected)

    def test_f2_is_restricted_and_retains_raw_f1(self):
        from llm_graphsr.evaluation.equivalence import dual
        record=dict(task_id='OG-PDE2',Case_J=1/3,SR=.5,Exact=False,Test_NRMSE=1e-8,
                    equations={'u':dict(terms=[dict(expr='PD(u,(2,))',params={},coefficient=.05),
                      dict(expr='Exp(-a/(u+b))',params={'a':100/9,'b':10/3},coefficient=2.8)])})
        actual=dual(record)
        self.assertTrue(actual['paper']['Exact'])
        self.assertEqual(actual['F1']['Case_J'],1/3)
        record['equations']['u']['terms'].append(dict(expr='1',params={},coefficient=1e-20))
        self.assertFalse(dual(record)['F2_decision']['applied'])

    def test_discovery_defaults(self):
        cfg=SearchConfig()
        self.assertFalse(cfg.decode_roles)
        self.assertEqual(cfg.noise_sigma,0.)
        self.assertEqual((cfg.rounds,cfg.linear_fits_per_field_round,cfg.nonlinear_fits_per_field_round,cfg.reduce_fits_per_field_round),(10,50,100,40))
        with self.assertRaises(ValueError):
            SearchConfig(decode_roles=True)


if __name__ == '__main__':
    unittest.main()
