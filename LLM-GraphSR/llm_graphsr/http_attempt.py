"""One HTTP attempt, launched only by the durable client with a 60-second deadline."""
import os
from pathlib import Path
import sys
from .experiment_io import read, dump


def main(request_path, response_path):
    import requests
    request = read(request_path)
    key = os.environ.get('LLM_GRAPHSR_API_KEY') or os.environ.get('OPENAI_API_KEY')
    if not key:
        raise RuntimeError('Missing API key')
    try:
        response = requests.post(request['url'], headers={'Authorization': 'Bearer ' + key},
                                 json=request['payload'], timeout=(10, 55), allow_redirects=False)
        try:
            body = response.json()
        except ValueError:
            body = None
        dump(response_path, dict(http_status=response.status_code, body=body,
                                 retry_after=response.headers.get('Retry-After'), raw_text=response.text))
    except Exception as exc:
        dump(response_path, dict(transport_error_type=type(exc).__name__))


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('This helper requires request and response files')
    main(Path(sys.argv[1]), Path(sys.argv[2]))
