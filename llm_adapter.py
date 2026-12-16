"""
llm_adapter.py — Multi-provider LLM adapter for LAOSA
Supports: DeepSeek (primary), Qwen (dashscope), GPT-5.6-sol (via
third-party relay, substituted for the originally-planned GPT-4o-mini
due to lack of direct OpenAI API access), Anthropic Claude, Google
Gemini, ZhipuAI.
Priority: DEEPSEEK_API_KEY > OPENAI_API_KEY > ANTHROPIC_API_KEY >
          GOOGLE_API_KEY > DASHSCOPE_API_KEY > ZHIPU_API_KEY > simulated

Usage:
  export DEEPSEEK_API_KEY=sk-xxx        # Option 1: DeepSeek (primary)
  export OPENAI_API_KEY=sk-xxx          # Option 2: GPT-5.6-sol via relay
  export OPENAI_BASE_URL=https://api.lingshuai.cc/v1
  export PY_HTTPS_PROXY=http://127.0.0.1:7890   # WSL proxy; custom var
                                                  # name so it survives
                                                  # any env-var cleanup
                                                  # elsewhere in the codebase
  export ANTHROPIC_API_KEY=sk-xxx       # Option 3: Anthropic
  export GOOGLE_API_KEY=sk-xxx          # Option 4: Gemini
  export DASHSCOPE_API_KEY=sk-xxx       # Option 5: Qwen
  # If none set, uses simulated responses

Change log vs. the original single-file adapter:
- OpenAI-compatible branch (deepseek / openai / zhipu / dashscope) now
  uses the `openai` SDK instead of raw http.client, because
  http.client does not read system/SDK-level proxy configuration and
  the DeepSeek/Qwen calls were unaffected but the OpenAI-relay branch
  needs proxy support to reach api.lingshuai.cc from WSL.
- anthropic and gemini keep their original http.client implementations
  unchanged (their endpoints do not require the relay/proxy).
- PROVIDER_CONFIG["openai"] no longer hardcodes api.openai.com; it
  reads OPENAI_BASE_URL so the relay endpoint can be swapped without
  touching this file again.
- Proxy is passed via an httpx.Client(proxy=...) wired in through
  OpenAI(http_client=...), NOT via an OpenAI(proxy=...) kwarg, which
  does not exist in the openai SDK and will raise a TypeError if used.
- Public interface unchanged: detect_provider(), call_llm(),
  _extract_code() all keep their original signatures; callers
  (cross_llm_experiment.py, laosa.py) need no changes.
"""
import os
import json
import time

# 仅OpenAI兼容后端使用SDK；anthropic、gemini继续使用原生http.client
from openai import OpenAI
import httpx


def detect_provider():
    """Auto-detect which LLM provider is available."""
    if os.environ.get("DEEPSEEK_API_KEY"):
        return "deepseek", os.environ["DEEPSEEK_API_KEY"]
    elif os.environ.get("OPENAI_API_KEY"):
        return "openai", os.environ["OPENAI_API_KEY"]
    elif os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic", os.environ["ANTHROPIC_API_KEY"]
    elif os.environ.get("GOOGLE_API_KEY"):
        return "google", os.environ["GOOGLE_API_KEY"]
    elif os.environ.get("DASHSCOPE_API_KEY"):
        return "dashscope", os.environ["DASHSCOPE_API_KEY"]
    elif os.environ.get("ZHIPU_API_KEY"):
        return "zhipu", os.environ["ZHIPU_API_KEY"]
    else:
        return "simulated", ""


PROVIDER_CONFIG = {
    "deepseek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": os.environ.get("LAOSA_DEEPSEEK_MODEL", "deepseek-chat"),
    },
    "openai": {
        # 优先读取环境变量OPENAI_BASE_URL（第三方中转），否则回退官方地址
        "base_url": os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        # GPT-5.6-sol：原计划测试GPT-4o-mini，因为拿不到官方OpenAI直接
        # API访问权限，替换为通过第三方中转访问的GPT-5.6-sol。
        # 这个替换已经在论文补充材料Table S7 note[c]里明确披露。
        "model": "gpt-5.6-sol",
    },
    "zhipu": {
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "model": "glm-4-flash",
    },
    "dashscope": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "model": "qwen-plus-2025-07-28",
    },
}


def call_llm(prompt: str, provider: str = None, api_key: str = None,
             max_tokens: int = 1024) -> str:
    """
    Call LLM API. Auto-detects provider if not specified.
    Returns generated text or None on failure.
    """
    if provider is None:
        provider, api_key = detect_provider()

    if provider == "simulated":
        return None

    if provider == "anthropic":
        return _call_anthropic(prompt, api_key, max_tokens)
    if provider == "google":
        return _call_gemini(prompt, api_key, max_tokens)

    # OpenAI-compatible: deepseek / openai / zhipu / dashscope
    cfg = PROVIDER_CONFIG.get(provider)
    if not cfg:
        print(f"  [Unknown provider: {provider}]")
        return None

    return _call_openai_sdk(
        prompt=prompt,
        api_key=api_key,
        base_url=cfg["base_url"],
        model=cfg["model"],
        max_tokens=max_tokens
    )


def _build_http_client():
    """
    构造带代理的httpx客户端，供OpenAI(http_client=...)使用。
    注意：OpenAI()构造函数本身不接受proxy=这个参数，必须通过
    http_client=传入一个预先配置好代理的httpx.Client，否则会直接
    抛TypeError。
    """
    proxy_addr = os.environ.get("PY_HTTPS_PROXY")
    if proxy_addr:
        return httpx.Client(proxy=proxy_addr, timeout=60.0)
    return None  # 没设代理时用SDK默认的http_client，走直连


def _log_usage(model, usage, latency_s):
    """Append one JSON line per call to $LAOSA_USAGE_LOG (no-op if unset)."""
    path = os.environ.get("LAOSA_USAGE_LOG")
    if not path:
        return
    import json as _json
    rec = {"t": time.time(), "model": model, "latency_s": round(latency_s, 3),
           "tag": os.environ.get("LAOSA_RUN_TAG", "")}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        rec[k] = getattr(usage, k, None) if usage is not None else None
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(_json.dumps(rec) + "\n")
    except OSError:
        pass


def _call_openai_sdk(prompt, api_key, base_url, model, max_tokens):
    max_tokens = int(os.environ.get("LAOSA_MAX_TOKENS", max_tokens))
    _to = float(os.environ.get("LAOSA_LLM_TIMEOUT", 60))
    """
    使用OpenAI SDK调用兼容接口，支持base_url与自定义代理PY_HTTPS_PROXY。
    """
    http_client = _build_http_client()

    for attempt in range(3):
        try:
            client = OpenAI(
                api_key=api_key,
                base_url=base_url,
                http_client=http_client,
            )
            _t_call = time.time()
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.7,
                timeout=float(os.environ.get("LAOSA_LLM_TIMEOUT", 60))
            )
            text = resp.choices[0].message.content
            _log_usage(model, getattr(resp, "usage", None), time.time() - _t_call)
            return _maybe_extract(text)

        except Exception as e:
            err_str = str(e)
            print(f"  [API attempt {attempt+1} failed: {type(e).__name__}: {err_str[:150]}]")

            # 余额不足直接放弃
            if "balance" in err_str.lower() or "insufficient" in err_str.lower():
                print("  [余额不足，请充值]")
                return None
            # 限流429重试
            if "rate" in err_str.lower() or "429" in err_str:
                time.sleep(5 * (attempt + 1))
                continue
            return None
    return None


def _call_anthropic(prompt, api_key, max_tokens):
    """Call Anthropic Claude API (保留原有http.client实现)"""
    import http.client
    payload = json.dumps({
        "model": "claude-sonnet-4-5",
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
    })
    headers = {
        "x-api-key": api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    for attempt in range(3):
        try:
            conn = http.client.HTTPSConnection("api.anthropic.com", timeout=float(os.environ.get("LAOSA_LLM_TIMEOUT", 60)))
            conn.request("POST", "/v1/messages", payload, headers)
            res = conn.getresponse()
            data = json.loads(res.read())
            text = data["content"][0]["text"]
            conn.close()
            return _maybe_extract(text)
        except Exception as e:
            print(f"  [Anthropic attempt {attempt+1} failed: {type(e).__name__}: {e}]")
            continue
    return None


def _call_gemini(prompt, api_key, max_tokens):
    """
    Call Google Gemini API (保留原有http.client实现)
    Gemini的REST接口格式跟OpenAI不兼容，不能复用_call_openai_sdk。
    """
    import http.client
    model = "gemini-1.5-pro"
    path = f"/v1beta/models/{model}:generateContent?key={api_key}"
    payload = json.dumps({
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": max_tokens,
        },
    })
    headers = {"Content-Type": "application/json"}
    for attempt in range(3):
        try:
            conn = http.client.HTTPSConnection("generativelanguage.googleapis.com", timeout=float(os.environ.get("LAOSA_LLM_TIMEOUT", 60)))
            conn.request("POST", path, payload, headers)
            res = conn.getresponse()
            raw_body = res.read()
            data = json.loads(raw_body)
            if "error" in data:
                err = data["error"]
                err_msg = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                print(f"  [Gemini API error: {err_msg[:100]}]")
                if "rate" in err_msg.lower() or res.status == 429:
                    time.sleep(5 * (attempt + 1))
                    continue
                return None
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            conn.close()
            return _maybe_extract(text)
        except Exception as e:
            print(f"  [Gemini attempt {attempt+1} failed: {type(e).__name__}: {e}]")
            continue
    return None


def _maybe_extract(text):
    """LAOSA_RAW_LLM=1 -> return the full reply (all variants); otherwise the old single-block behaviour.
    Added by patch_llm_raw_output.py."""
    if text is not None and os.environ.get("LAOSA_RAW_LLM") == "1":
        return text
    return _extract_code(text)


def _extract_code(raw_text: str) -> str:
    """Extract Python function code from LLM response."""
    if "```python" in raw_text:
        code = raw_text.split("```python")[1].split("```")[0]
    elif "```" in raw_text and "def priority" in raw_text:
        code = raw_text.split("```")[1]
        if code.startswith("python"):
            code = code[6:]
        code = code.split("```")[0]
    elif "def priority" in raw_text:
        start = raw_text.index("def priority")
        code = raw_text[start:]
        lines = code.split("\n")
        func_lines = [lines[0]]
        for line in lines[1:]:
            if line.strip() and not line.startswith(" ") and not line.startswith("\t"):
                break
            func_lines.append(line)
        code = "\n".join(func_lines)
    else:
        code = raw_text
    return code.strip()


# ================================================================
# Quick test
# ================================================================
if __name__ == "__main__":
    provider, key = detect_provider()
    print(f"Detected provider: {provider}")
    if provider != "simulated":
        print(f"API key: {key[:10]}...")
        result = call_llm("Write a Python function that returns 42. Only return the code.")
        print(f"Response: {result[:200] if result else 'FAILED'}")
    else:
        print("No API key found. Set one of:")
        print("  export DEEPSEEK_API_KEY=sk-xxx")
        print("  export OPENAI_API_KEY=sk-xxx")
        print("  export OPENAI_BASE_URL=https://api.lingshuai.cc/v1")
        print("  export PY_HTTPS_PROXY=http://127.0.0.1:7890")
        print("  export ANTHROPIC_API_KEY=sk-xxx")
