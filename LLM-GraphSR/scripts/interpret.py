"""Post-discovery interpretation using the existing decoder and HTTP client.

Only frozen final_result.json and declaration JSON files are read. No search,
fit, observations, Test metrics or reference equations enter this operation.
"""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from llm_graphsr import core as C
from llm_graphsr.config import SearchConfig, configured
from llm_graphsr.llm import client, decoder
from llm_graphsr.llm.expander import dispatch


def read_json(path):
    def invalid(value):
        raise ValueError("Nonfinite JSON number: " + value)
    return json.loads(Path(path).read_text(encoding="utf-8-sig"), parse_constant=invalid)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def frozen_candidates(source):
    """Use exactly the selected terms, including tiny coefficients and signs."""
    result = read_json(source)
    if type(result.get("completed_rounds")) is not int or result["completed_rounds"] < 0:
        raise ValueError("Expected a completed discovery final_result.json")
    equations = result.get("equations")
    if not isinstance(equations, dict) or not equations:
        raise ValueError("No frozen equations found")
    candidates = {}
    for field, equation in equations.items():
        if not isinstance(field, str) or not field:
            raise ValueError("Invalid field name")
        if not isinstance(equation, dict) or not isinstance(equation.get("terms"), list):
            raise ValueError("Expected selected terms for field " + field)
        for term in equation["terms"]:
            if not isinstance(term, dict) or not isinstance(term.get("expr"), str) or not term["expr"].strip():
                raise ValueError("Invalid frozen term expression")
            if not finite_number(term.get("coefficient")):
                raise ValueError("Invalid frozen term coefficient")
            params = term.get("params")
            if not isinstance(params, dict) or not all(
                isinstance(name, str) and finite_number(value) for name, value in params.items()
            ):
                raise ValueError("Invalid frozen internal parameters")
        # This is the same one-candidate packet as search.py's final decoder.
        candidate = {"terms": copy.deepcopy(equation["terms"])}
        for key in ("val_mse", "complexity"):
            if key in equation:
                if not finite_number(equation[key]):
                    raise ValueError("Invalid " + key)
                candidate[key] = equation[key]
        candidates[field] = [candidate]
    state_path = source.parent / "run.json"
    if state_path.exists() and not str(read_json(state_path).get("status", "")).startswith("completed"):
        raise ValueError("Discovery run.json does not report completion")
    seal = source.parent / "frozen_before_test.json"
    if seal.exists() and read_json(seal).get("final_result_sha256") != sha(source):
        raise ValueError("Frozen result SHA-256 does not match its seal")
    return result, candidates


def case_metadata(source, result, case_file=None):
    task = result.get("anonymous_id", source.parent.name)
    if case_file:
        value = read_json(case_file)
        if "cases" in value:
            matches = [row for row in value["cases"] if row.get("id", row.get("task_id")) == task]
            if len(matches) != 1:
                raise ValueError("--case-file must contain exactly one matching task")
            return matches[0]
        return value.get("case", value)
    if isinstance(result.get("case"), dict):
        return result["case"]
    for name, key in (("search_config.json", "case"), ("run_identity.json", "public_case"),
                      ("search_declaration.json", "case")):
        path = source.parent / name
        if path.exists():
            value = read_json(path).get(key)
            if isinstance(value, dict) and "coordinates" in value:
                return value
    return {}


def make_case(source, result, candidates, args):
    metadata = case_metadata(source, result, args.case_file)
    fields = list(candidates)
    if "fields" in metadata and metadata["fields"] != fields:
        raise ValueError("Declared field order differs from frozen equations")
    coordinates = args.coordinates if args.coordinates is not None else metadata.get("coordinates")
    if coordinates is None:
        raise ValueError("Coordinates unavailable: pass --coordinates x [y z], or --coordinates alone for ODE")
    if (not isinstance(coordinates, list) or len(coordinates) > 3
            or not all(isinstance(axis, str) and axis.isidentifier() for axis in coordinates)
            or len(set(coordinates)) != len(coordinates) or set(coordinates) & set(fields)):
        raise ValueError("Invalid coordinate declaration")
    background = args.domain_background or ""
    if args.domain_file:
        background = args.domain_file.read_text(encoding="utf-8-sig")
    supplied = bool(background.strip())
    level = args.prior_level or ("D1V1" if supplied else "D0V1")
    if level == "D0V1" and supplied:
        raise ValueError("D0V1 cannot include a domain background")
    if level == "D1V1" and not supplied:
        raise ValueError("D1V1 requires --domain-background or --domain-file")
    # Whitelist metadata. Never forward data paths, GT, Test metrics or graphs.
    return dict(id=result.get("anonymous_id", source.parent.name), fields=fields,
                coordinates=coordinates, prior=background if supplied else "None (fully anonymous)",
                prior_level=level)


def discover(path):
    path = path.expanduser().resolve()
    if path.is_file():
        if path.name != "final_result.json":
            raise ValueError("--results-dir file must be named final_result.json")
        return [path]
    if not path.is_dir():
        raise ValueError("Results directory does not exist")
    return sorted(path.rglob("final_result.json"))


@contextmanager
def exclusive(folder):
    """Fail closed after an interrupted process; never guess that it is safe."""
    lock = folder / ".interpret.lock"
    with lock.open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink()


def interpret_one(source, args, transport=None):
    source = source.resolve()
    output = args.output_dir.expanduser().resolve()
    source_hash = sha(source)
    result, candidates = frozen_candidates(source)
    case = make_case(source, result, candidates, args)
    prompt = decoder.build_prompt(case, candidates, case["prior_level"])
    from llm_graphsr.compression import tokens
    if tokens(prompt) > args.max_input_tokens:
        raise ValueError("Frozen-equation prompt exceeds input budget; nothing is truncated or sent")
    config = SearchConfig(use_llm=True, decode_roles=False, model=args.model, base_url=args.base_url,
                          temperature=args.temperature, max_tokens=args.max_tokens,
                          max_input_tokens=args.max_input_tokens, json_mode=not args.no_json_mode)
    source_id = hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:16]
    label = re.sub(r"[^A-Za-z0-9_.-]", "_", str(case["id"]))[:60] or "task"
    folder = output / (label + "-" + source_id)
    identity = dict(source=str(source), source_sha256=source_hash, case=case,
                    prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                    model=args.model, base_url=args.base_url, temperature=args.temperature,
                    max_tokens=args.max_tokens, max_input_tokens=args.max_input_tokens,
                    json_mode=not args.no_json_mode,
                    decoder_sha256=sha(Path(decoder.__file__)), client_sha256=sha(Path(client.__file__)))
    folder.mkdir(parents=True, exist_ok=True)
    with exclusive(folder):
        identity_path = folder / "identity.json"
        if identity_path.exists():
            if read_json(identity_path) != identity:
                raise ValueError("Interpretation input/config changed; choose a new --output-dir")
        elif any(path.name != ".interpret.lock" for path in folder.iterdir()):
            raise ValueError("Interpretation directory has files without a matching identity")
        C.dump(identity_path, identity)
        target = folder / "interpretation.json"
        if target.exists():
            saved = read_json(target)
            if saved.get("identity") != identity:
                raise ValueError("Saved interpretation identity mismatch")
            if saved["status"] == "accepted":
                decoder.validate_response(saved["decoded"])
            print("SKIP", case["id"], saved["status"], flush=True)
            return saved
        started = time.perf_counter()
        report = dict(identity=identity, task_id=case["id"], model=args.model,
                      original_equations=result["equations"], decoded=None,
                      status="failed", API_calls=0, usage=None, usage_missing=True,
                      new_API_calls=0, created_unix=time.time())
        try:
            with configured(config, folder / "unused_cache"):
                if transport is None:
                    client.credentials()
                api_folder = folder / "llm/interpret/api"
                record_path = api_folder / "round00_record.json"
                had_record = record_path.exists()
                caller = lambda text, where, number: client.once(text, where, number, transport=transport)
                decoded, record = dispatch(prompt, folder, "interpret", 0, caller)
            report.update(API_calls=record.get("http_attempts", 0),
                          new_API_calls=0 if had_record else record.get("http_attempts", 0),
                          API_status=record.get("status"), usage=record.get("usage"),
                          usage_missing=not isinstance(record.get("usage"), dict),
                          returned_model=record.get("returned_model"))
            if record.get("status") != "accepted":
                raise ValueError("Existing client reports " + str(record.get("status")))
            try:
                decoder.validate_response(decoded)
            except ValueError:
                report["status"] = "invalid_response"
                report["raw_decoded"] = decoded
                raise
            report.update(status="accepted", decoded=decoded)
        except Exception as exc:
            report.update(error_type=type(exc).__name__, error=str(exc))
        finally:
            if sha(source) != source_hash:
                raise RuntimeError("Source final_result.json changed during interpretation")
            report["seconds"] = time.perf_counter() - started
            C.dump(target, report)
        print("INTERPRET", case["id"], report["status"], "new_API_calls", report["new_API_calls"],
              "output", target, flush=True)
        return report


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--results-dir", type=Path, required=True,
                     help="Completed run directory, batch root, or final_result.json")
    cli.add_argument("--output-dir", type=Path, default=Path("outputs/interpretations"),
                     help="Separate interpretation directory; must not overlap the discovery tree")
    cli.add_argument("--model", default=os.environ.get("LLM_GRAPHSR_MODEL") or os.environ.get("OPENAI_MODEL"))
    cli.add_argument("--base-url", default=os.environ.get("LLM_GRAPHSR_BASE_URL")
                     or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1")
    domain = cli.add_mutually_exclusive_group()
    domain.add_argument("--domain-background", help="Domain context, without target/reference answers")
    domain.add_argument("--domain-file", type=Path, help="UTF-8 text domain context")
    cli.add_argument("--prior-level", choices=("D0V1", "D1V1"),
                     help="Default: D1V1 with background, otherwise anonymous D0V1")
    cli.add_argument("--case-file", type=Path, help="Optional declaration JSON (fields/coordinates or cases list)")
    cli.add_argument("--coordinates", nargs="*", help="Override coordinates; use the flag alone for an ODE")
    cli.add_argument("--temperature", type=float, default=.6)
    cli.add_argument("--max-tokens", type=int, default=16384)
    cli.add_argument("--max-input-tokens", type=int, default=32000)
    cli.add_argument("--no-json-mode", action="store_true", help="Omit response_format for compatible providers")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if not args.model:
        cli.error("Specify --model or set LLM_GRAPHSR_MODEL / OPENAI_MODEL")
    from urllib.parse import urlsplit
    url = urlsplit(args.base_url)
    if url.scheme not in ("http", "https") or not url.hostname or url.username or url.password or url.query or url.fragment:
        cli.error("--base-url must be an HTTP(S) URL without credentials, query or fragment")
    inputs = args.results_dir.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    input_root = inputs.parent if inputs.is_file() else inputs
    if output == input_root or output.is_relative_to(input_root) or input_root.is_relative_to(output):
        cli.error("--output-dir must be separate from, and not contain, the discovery results")
    if output == ROOT or ROOT.is_relative_to(output):
        cli.error("--output-dir must be a separate output directory")
    for name in ("llm_graphsr", "prompts", "scripts", "tests", "datasets", "configs", "evaluation"):
        if output.is_relative_to(ROOT / name):
            cli.error("--output-dir cannot be inside source/configuration directories")
    try:
        sources = discover(inputs)
    except ValueError as exc:
        cli.error(str(exc))
    if not sources:
        cli.error("No frozen final_result.json files found")
    failures = 0
    for source in sources:
        try:
            report = interpret_one(source, args)
            failures += int(report["status"] != "accepted")
        except Exception as exc:
            failures += 1
            output.mkdir(parents=True, exist_ok=True)
            with (output / "errors.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(dict(source=str(source), error_type=type(exc).__name__,
                                             error=str(exc), time=time.time()), ensure_ascii=False) + "\n")
            print("FAILED", source, type(exc).__name__, str(exc), file=sys.stderr, flush=True)
    print("FINISHED", len(sources), "results;", failures, "failed", flush=True)
    return int(failures > 0)


if __name__ == "__main__":
    raise SystemExit(main())
