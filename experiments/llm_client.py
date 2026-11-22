"""Chat calls for LILAC through any OpenAI-compatible endpoint.

The published gpt_query.infer_llm sends every model without "turbo" in its name
to the legacy Completions API, which current chat models (gpt-4o-mini,
deepseek-chat, ...) do not serve. install() swaps in a chat-only version that
builds the same messages, so the prompt LILAC sends is unchanged.

Endpoint and key come from LLM_BASE_URL / LLM_API_KEY when set, otherwise from
a key file (line 1: base URL, line 2: key): LLM_KEY_FILE if set (relative to
the repository root, e.g. kimi_key.txt), else openai_key.txt, the file LILAC
already reads.
The key is never printed or written anywhere.

Every answer is stored in results/llm_cache.jsonl, keyed by model, messages,
temperature and sample number (and LLM_EXTRA when set), so a rerun costs
nothing and replays exactly.

Optional settings for endpoints that differ from OpenAI's defaults:
  LLM_EXTRA        JSON merged into every request, e.g. '{"thinking": {"type": "disabled"}}'
  LLM_TEMPERATURE  a temperature the model insists on; replaces every requested one
  LLM_RPM          requests per minute to stay under (shared across threads)
"""
import hashlib
import json
import os
import threading
import time
from collections import Counter

import openai

from logparser.LILAC import gpt_query

HERE = os.path.dirname(os.path.abspath(__file__))
KEY_FILE = os.path.join(HERE, '..', os.environ.get('LLM_KEY_FILE', 'openai_key.txt'))
CACHE_FILE = os.path.join(HERE, 'results', 'llm_cache.jsonl')

# Per-thread overrides: temperature, sample (cache slot), last_answer.
settings = threading.local()
stats = Counter()
MODEL = None
_lock = threading.Lock()
_cache = {}
_endpoint = None
EXTRA = json.loads(os.environ.get('LLM_EXTRA', '{}'))
FORCED_TEMPERATURE = os.environ.get('LLM_TEMPERATURE')
RPM = float(os.environ.get('LLM_RPM', '0'))
_next_slot = [0.0]
_slot_lock = threading.Lock()


def _wait_for_slot():
    if not RPM:
        return
    with _slot_lock:
        now = time.time()
        start = max(now, _next_slot[0])
        _next_slot[0] = start + 60.0 / RPM
    time.sleep(max(0.0, start - now))


def _load_endpoint():
    base, key = os.environ.get('LLM_BASE_URL'), os.environ.get('LLM_API_KEY')
    if base is None:
        with open(KEY_FILE) as f:
            base, key = f.readline().strip(), f.readline().strip()
    if not base.startswith('http') or len(key or '') < 8:
        raise SystemExit(f'No usable endpoint: put the base URL on line 1 of {os.path.basename(KEY_FILE)} and the key on line 2.')
    return base, key


def _load_cache():
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE) as f:
            for line in f:
                entry = json.loads(line)
                _cache[entry['key']] = entry['answer']


def chat(messages, temperature=0.0, sample=0):
    if FORCED_TEMPERATURE is not None:
        temperature = float(FORCED_TEMPERATURE)
    parts = [MODEL, messages, temperature, sample] + ([EXTRA] if EXTRA else [])
    request = json.dumps(parts, ensure_ascii=False, sort_keys=True)
    key = hashlib.sha256(request.encode()).hexdigest()
    with _lock:
        if key in _cache:
            stats['cache_hits'] += 1
            return _cache[key]
    base, api_key = _endpoint
    attempt = limited = 0
    while attempt < 10:
        _wait_for_slot()
        try:
            response = openai.ChatCompletion.create(
                model=MODEL, messages=messages, temperature=temperature,
                api_base=base, api_key=api_key, request_timeout=120, **EXTRA,
            )
            break
        except openai.error.AuthenticationError:
            raise SystemExit(f'The endpoint rejected the key (authentication error). Check {os.path.basename(KEY_FILE)}.')
        except openai.error.InvalidRequestError as error:
            raise SystemExit(f'The endpoint rejected the request: {error}')
        except openai.error.RateLimitError as error:
            # Some endpoints report an empty balance as a rate limit; waiting will not help.
            if any(word in str(error).lower() for word in ('balance', 'quota', 'suspended', 'billing')):
                raise SystemExit(f'The endpoint stopped serving this account: {str(error)[:200]}')
            # Real rate limits only mean "wait"; they do not count as failures.
            stats['rate_limited'] += 1
            limited += 1
            time.sleep(min(60, 2 ** min(limited, 6)))
        except Exception as error:  # timeouts, 5xx
            stats['retries'] += 1
            attempt += 1
            print(f'LLM call failed ({type(error).__name__}), retry {attempt}')
            time.sleep(min(60, 2 ** attempt))
    else:
        raise SystemExit('The endpoint kept failing after 10 attempts.')
    answer = response['choices'][0]['message']['content'] or ''
    usage = response.get('usage') or {}
    with _lock:
        stats['calls'] += 1
        stats['prompt_tokens'] += usage.get('prompt_tokens', 0)
        stats['completion_tokens'] += usage.get('completion_tokens', 0)
        _cache[key] = answer
        with open(CACHE_FILE, 'a') as f:
            f.write(json.dumps({'key': key, 'model': MODEL, 'temperature': temperature,
                                'sample': sample, 'answer': answer}, ensure_ascii=False) + '\n')
    return answer


def infer_llm(instruction, exemplars, query, log_message, model=None, temperature=0.0, max_tokens=2048):
    """Same messages as the "turbo" branch of gpt_query.infer_llm."""
    messages = [{"role": "system", "content": "You are an expert of log parsing, and now you will help to do log parsing."},
                {"role": "user", "content": instruction},
                {"role": "assistant", "content": "Sure, I can help you with log parsing."}]
    for exemplar in exemplars or []:
        messages.append({"role": "user", "content": exemplar['query']})
        messages.append({"role": "assistant", "content": exemplar['answer']})
    messages.append({"role": "user", "content": query})
    answer = chat(messages, getattr(settings, 'temperature', temperature), getattr(settings, 'sample', 0))
    settings.last_answer = answer
    return answer


def install(model):
    global MODEL, _endpoint
    MODEL = model
    _endpoint = _load_endpoint()
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    _load_cache()
    gpt_query.infer_llm = infer_llm
