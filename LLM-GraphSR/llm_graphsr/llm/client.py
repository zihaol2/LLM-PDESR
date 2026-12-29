"""Fair19 durable HTTP protocol: 60s hard deadline, retries at 2/4/8s.

The original retry/accounting state machine is retained. Accepted requests are
never resent. An interrupted attempt without a recoverable response is blocked.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from ..experiment_io import PROJECT, read, dump, load_env
from .model_adapter import payload as build_payload

TIMEOUT_SECONDS = 60
MAX_RETRIES = 3
BACKOFF_SECONDS = (2, 4, 8)

def text_sha(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

class UncertainRequestError(RuntimeError):
    """A process stopped after dispatch; operator review is needed to avoid a duplicate charge."""

def credentials():
    from .. import core as C
    load_env()
    key = os.environ.get('LLM_GRAPHSR_API_KEY') or os.environ.get('OPENAI_API_KEY')
    if not key:
        raise RuntimeError('Set OPENAI_API_KEY or LLM_GRAPHSR_API_KEY in the environment or local .env')
    if not C.SETTINGS['model'] or not C.SETTINGS['base_url']:
        raise RuntimeError('Configure a model and an OpenAI-compatible base URL')
    build_payload(C.SETTINGS)  # Validate parameter profile before dispatch.
    return key

def live_post(payload, request_path, response_path):
    try:
        done = subprocess.run([sys.executable, '-B', '-m', 'llm_graphsr.http_attempt',
                               str(request_path.resolve()), str(response_path.resolve())],
                              cwd=PROJECT, timeout=TIMEOUT_SECONDS, capture_output=True, text=True)
    except subprocess.TimeoutExpired:
        result = read(response_path) if response_path.exists() else {}
        return dict(result, transport_error_type='HardDeadline60Seconds', deadline_exceeded=True)
    if response_path.exists():
        return read(response_path)
    return dict(transport_error_type='ChildExitedWithoutResponse', returncode=done.returncode)

class CompletionLimitError(ValueError):
    """The provider exhausted its shared reasoning/final-output budget."""

class EmptyCompletionError(ValueError):
    """No final JSON content was returned by the provider."""

def parse_completion(body):
    choice = body['choices'][0]
    if choice.get('finish_reason') == 'length':
        raise CompletionLimitError('Completion token limit reached; no partial policy accepted')
    content = choice['message'].get('content')
    if not isinstance(content, str) or not content.strip():
        raise EmptyCompletionError('Provider returned no final JSON content')
    return parse(content)

def parse(text):
    text = text.strip()
    if text.startswith('```'):
        text = text[text.find('\n') + 1:text.rfind('```')]
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        text = text[text.index('{'):]
        stack, quoted, escaped = ([], False, False)
        for c in text:
            if quoted:
                if escaped:
                    escaped = False
                elif c == '\\':
                    escaped = True
                elif c == '"':
                    quoted = False
            elif c == '"':
                quoted = True
            elif c in '{[':
                stack.append(c)
            elif c in '}]':
                expected = '{' if c == '}' else '['
                if not stack or stack.pop() != expected:
                    raise ValueError('Mismatched JSON delimiters')
        if quoted:
            raise ValueError('Truncated JSON string')
        value = json.loads(text + ''.join(('}' if c == '{' else ']' for c in reversed(stack))))
    if not isinstance(value, dict):
        raise ValueError('Expected a JSON object')
    tests = value.get('tests')
    if isinstance(tests, dict):
        for key in ('edits', 'revisions', 'new_nodes', 'reason', 'generation_reason', 'vetoes', 'lift_vetoes'):
            if key in tests and key not in value:
                value[key] = tests.pop(key)
    return value

def usage_total(attempts):
    result = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0, reasoning_tokens=0, usage_available_attempts=0, usage_missing_attempts=0)
    for attempt in attempts:
        usage = attempt.get('usage')
        if not isinstance(usage, dict):
            result['usage_missing_attempts'] += 1
            continue
        result['usage_available_attempts'] += 1
        for key in ('prompt_tokens', 'completion_tokens', 'total_tokens'):
            result[key] += usage.get(key, 0) or 0
        detail = usage.get('completion_tokens_details') or {}
        result['reasoning_tokens'] += detail.get('reasoning_tokens', usage.get('reasoning_tokens', 0)) or 0
    return result

def once(prompt, folder, number, transport=None, sleeper=time.sleep):
    from .. import core as C, compression
    
    if not C.SETTINGS.get('llm_enabled'):
        raise RuntimeError('LLM is disabled')
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    gate = None
    if transport is None:
        gate = read(folder.parent / 'inputs' / f'{number:02d}_graph.json')['compression_audit']
        if text_sha(prompt) != gate['sent_prompt_sha256']:
            raise RuntimeError('Prompt SHA mismatch')
        if compression.tokens(prompt) != gate['compressed_tokens'] or gate['compressed_tokens'] > gate['max_input_tokens']:
            raise RuntimeError('Pre-dispatch token gate failed')
        credentials()
    payload, adapter = build_payload(C.SETTINGS)
    payload['messages'] = [dict(role='user', content=prompt)]
    prefix = folder / f'round{number:02d}'
    request_path = folder / (prefix.name + '_request.json')
    record_path = folder / (prefix.name + '_record.json')
    if request_path.exists() and read(request_path) != payload:
        raise RuntimeError('Cached payload changed')
    if not request_path.exists():
        dump(request_path, payload)
    prefix.with_suffix('.txt').write_text(prompt, encoding='utf8')
    old = read(record_path) if record_path.exists() else {}
    if old.get('status') in ('accepted', 'failed_no_retry'):
        return (old.get('policy', {}), old)
    attempts = list(old.get('attempts', []))
    for attempt in attempts:
        if attempt.get('status') == 'sent_unconfirmed':
            saved = folder / f'{prefix.name}_attempt{attempt['index']:02d}_response.json'
            if saved.exists():
                wire = read(saved)
                body = wire.get('body')
                if isinstance(body, dict):
                    attempt['usage'] = body.get('usage')
                    attempt['http_status'] = wire.get('http_status')
                    if wire.get('http_status') == 200 and (not wire.get('transport_error_type')):
                        try:
                            policy = parse_completion(body)
                        except (ValueError, KeyError, TypeError):
                            pass
                        else:
                            attempt['status'] = 'accepted'
                            attempt['usage_missing'] = attempt['usage'] is None
                            old.update(status='accepted', policy=policy, local_response_recovery=True, http_attempts=len(attempts), retry_count=max(0, len(attempts) - 1), attempts=attempts, usage=usage_total(attempts), http_status=200, failed_attempts=sum((a['status'] != 'accepted' for a in attempts)))
                            dump(record_path, old)
                            return (policy, old)
            raise UncertainRequestError('Previous HTTP attempt has no recoverable response; refusing an implicit resend. Inspect the request ledger before resolving this run.')
    started = old.get('started_unix', time.time())
    record = dict(api_adapter=adapter, round=number, requested_model=C.SETTINGS['model'], max_tokens=C.SETTINGS['max_tokens'], started_unix=started, pre_dispatch_token_gate=gate, attempts=attempts, policy={}, status='in_progress', timeout_seconds=60, max_retries=3, payload_sha256=text_sha(json.dumps(payload, sort_keys=True)))
    for index in range(len(attempts), MAX_RETRIES + 1):
        if index:
            sleeper(BACKOFF_SECONDS[index - 1])
        attempt = dict(index=index + 1, status='sent_unconfirmed', started_unix=time.time(), usage=None)
        attempts.append(attempt)
        record['http_attempts'] = len(attempts)
        dump(record_path, record)
        wire_path = folder / f'{prefix.name}_attempt{index + 1:02d}_wire.json'
        response_path = folder / f'{prefix.name}_attempt{index + 1:02d}_response.json'
        dump(wire_path, dict(url=C.SETTINGS['base_url'].rstrip('/') + '/chat/completions', payload=payload))
        result = {}
        retry = True
        try:
            if transport is None:
                result = live_post(payload, wire_path, response_path)
            else:
                response = transport(C.SETTINGS['base_url'].rstrip('/') + '/chat/completions', json=payload, timeout=60, allow_redirects=False)
                result = dict(http_status=response.status_code, body=response.json())
                dump(response_path, result)
            body = result.get('body')
            attempt['http_status'] = result.get('http_status')
            if isinstance(body, dict):
                attempt['usage'] = body.get('usage')
                attempt['returned_model'] = body.get('model')
                dump(folder / (prefix.name + '_response.json'), body)
            if result.get('transport_error_type'):
                raise TimeoutError(result['transport_error_type'])
            status = result.get('http_status')
            if status != 200:
                retry = status in (408, 425, 429) or (isinstance(status, int) and status >= 500)
                raise RuntimeError('HTTP failure')
            choice = body.get('choices', [{}])[0]
            message = choice.get('message') or {}
            attempt.update(finish_reason=choice.get('finish_reason'), reasoning_chars=len(message.get('reasoning_content') or ''), content_chars=len(message.get('content') or ''))
            policy = parse_completion(body)
            attempt['status'] = 'accepted'
            record.update(policy=policy, status='accepted', http_status=200, returned_model=body.get('model'), finish_reason=choice.get('finish_reason'))
        except Exception as exc:
            attempt.update(status='failed', error_type=type(exc).__name__, error_category=result.get('transport_error_type') or ('parse_or_content' if result.get('http_status') == 200 else 'http_or_transport'))
        attempt['seconds'] = time.time() - attempt['started_unix']
        attempt['usage_missing'] = attempt.get('usage') is None
        record.update(http_attempts=len(attempts), retry_count=max(0, len(attempts) - 1), failed_attempts=sum((a['status'] != 'accepted' for a in attempts)), usage=usage_total(attempts), seconds=time.time() - started)
        if record['status'] == 'accepted':
            dump(record_path, record)
            return (record['policy'], record)
        if not retry:
            break
        dump(record_path, record)
    record['status'] = 'failed_no_retry'
    record['http_attempts'] = len(attempts)
    record['usage'] = usage_total(attempts)
    record['seconds'] = time.time() - started
    dump(record_path, record)
    return ({}, record)
