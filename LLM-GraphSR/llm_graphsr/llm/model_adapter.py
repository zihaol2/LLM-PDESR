"""Explicit Chat Completions parameter profiles; no requests or model discovery."""
import copy
import re
from urllib.parse import urlparse
from ..experiment_io import load_env


def resolve(model, base_url, profile='auto', options=None):
    options = copy.deepcopy(options or {})
    profile = options.pop('profile', profile)
    parsed = urlparse(base_url)
    if parsed.scheme not in ('https', 'http') or not parsed.netloc or parsed.username or parsed.password:
        raise ValueError('Use an HTTP(S) base URL without embedded credentials')
    if parsed.query or parsed.fragment:
        raise ValueError('Base URL must not contain query parameters or a fragment')
    if profile == 'auto':
        major = re.match(r'^gpt-(\d+)(?:[.-]|$)', model)
        reasoning_name = bool(re.match(r'^o[134](?:-|$)', model)) or bool(major and int(major[1]) >= 5)
        if parsed.hostname == 'api.openai.com' and reasoning_name:
            profile = 'reasoning'
        else:
            profile = 'openai' if parsed.hostname == 'api.openai.com' else 'paper'
    presets = {
        'paper': dict(token_parameter='max_tokens', send_temperature=True, json_mode=True),
        'openai': dict(token_parameter='max_completion_tokens', send_temperature=True, json_mode=True),
        'reasoning': dict(token_parameter='max_completion_tokens', send_temperature=False, json_mode=True),
    }
    if profile not in presets:
        raise ValueError('Unknown API profile: ' + profile)
    result = dict(profile=profile, **presets[profile])
    for key in ('token_parameter', 'send_temperature', 'json_mode'):
        if key in options:
            result[key] = options.pop(key)
    if result['token_parameter'] not in ('max_tokens', 'max_completion_tokens'):
        raise ValueError('token_parameter must be max_tokens or max_completion_tokens')
    if type(result['send_temperature']) is not bool or type(result['json_mode']) is not bool:
        raise ValueError('send_temperature and json_mode must be booleans')
    extra = options.pop('extra_body', {})
    if options or not isinstance(extra, dict):
        raise ValueError('Unsupported model configuration fields')
    if set(extra) - {'reasoning_effort', 'verbosity', 'service_tier', 'seed'}:
        raise ValueError('extra_body supports only reasoning_effort, verbosity, service_tier and seed')
    result['extra_body'] = extra
    return result


def payload(settings):
    import os
    load_env()
    adapter = settings.get('api_adapter') or resolve(settings['model'], settings['base_url'], os.environ.get('LLM_GRAPHSR_API_PROFILE', 'auto'))
    body = dict(model=settings['model'])
    body[adapter['token_parameter']] = settings['max_tokens']
    if adapter['send_temperature']:
        body['temperature'] = settings['temperature']
    if adapter['json_mode'] and settings.get('json_mode', True):
        body['response_format'] = {'type': 'json_object'}
    body.update(adapter['extra_body'])
    return body, adapter
