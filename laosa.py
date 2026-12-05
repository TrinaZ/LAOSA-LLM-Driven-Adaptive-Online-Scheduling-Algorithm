import math
import safe_exec
"""
laosa.py — LLM-driven Adaptive Online Scheduling Algorithm (LAOSA)
Core orchestrator: detect scene change → diagnose → generate adapted algorithm → evaluate

This module provides:
  1. SceneChangeDetector: CUSUM-based performance degradation detection
  2. LLMAlgorithmAdapter: evolutionary search with up to MAX_LLM_CALLS LLM calls
  3. LAOSAExperiment: full experiment pipeline (baseline → change → adapt → evaluate)
"""
import numpy as np
import json
import time
import os
import types
import sys
import signal
import warnings
from dataclasses import dataclass, field
from typing import Optional, Callable, List, Tuple

from problems.genomic_scheduling.prob import GenomicScheduling, BASELINES
from problems.genomic_scheduling.instances import SCENES


class _CompileTimeoutError(Exception):
    """compile()执行超时时抛出，由信号处理器触发。"""
    pass


def _compile_timeout_handler(signum, frame):
    raise _CompileTimeoutError()


# ================================================================
# 0. ARCHIVE LOGGER
# ================================================================

class ArchiveLogger:
    """记录所有LLM生成的候选算法，供实验A（LAOSA-no-generation）使用。"""
    def __init__(self):
        self.entries = []

    def log(self, code: str, bottleneck_vec: list, score: float,
            scenario_id: str, change_type: str):
        self.entries.append({
            "code":           code,
            "bottleneck_vec": list(bottleneck_vec),
            "score":          float(score),
            "scenario_id":    scenario_id,
            "change_type":    change_type,
        })

    def save(self, path: str = "generated_archive.pkl"):
        import pickle
        with open(path, "wb") as f:
            pickle.dump(self.entries, f)
        print(f"[ArchiveLogger] 已保存 {len(self.entries)} 条记录到 {path}")

    @staticmethod
    def load(path: str):
        import pickle
        with open(path, "rb") as f:
            return pickle.load(f)


_global_archive_logger = None

def set_archive_logger(logger):
    global _global_archive_logger
    _global_archive_logger = logger

def save_archive(path: str = "generated_archive.pkl"):
    if _global_archive_logger is not None:
        _global_archive_logger.save(path)
    else:
        print("[ArchiveLogger] 未启用。")


# ================================================================
# 0b. MEMORY BANK (S6 消融实验：跨场景记忆检索)
# ================================================================

class MemoryBank:
    """
    记录成功的适应案例，供后续场景检索使用（S2跨场景记忆机制的真实实现）。

    诚实性说明：此前memory_experiment.py里的相似度检索接口设计良好，但
    真正的LAOSARunner.adapt()从未被实现（只有一个raise NotImplementedError
    的空壳），能跑起来的只有MockLAOSARunner——用手写公式伪造查询次数和
    成功率，从未调用过真实LLM。现在把这套接口真正接入LAOSAExperiment，
    不再是纸面设计。

    相似度向量维度说明：不使用perf_data里那几个从未被真正赋值、永远是
    硬编码默认值的cpu_util/mem_util/io_util/queue_var字段（那些字段
    4/5维都是常数，检索没有实际意义）。改用真实计算出的退化百分比和
    变化类型(one-hot)构造向量，这是run()里已经真实算出的信号。
    """
    def __init__(self):
        self.entries: List[dict] = []

    @staticmethod
    def build_vector(degradation_pct: float, change_type: str) -> np.ndarray:
        type_onehot = {
            "distributional": [1.0, 0.0, 0.0],
            "structural":     [0.0, 1.0, 0.0],
            "semantic":       [0.0, 0.0, 1.0],
        }.get(change_type, [0.0, 0.0, 0.0])
        return np.array([abs(degradation_pct) / 100.0] + type_onehot)

    def add_success(self, scenario_id: str, bottleneck_vec: np.ndarray,
                     algorithm_code: str, perf_gain: float, change_type: str):
        self.entries.append({
            "scenario_id":    scenario_id,
            "bottleneck_vec": bottleneck_vec.tolist(),
            "algorithm_code": algorithm_code,
            "perf_gain":      float(perf_gain),
            "change_type":    change_type,
        })

    def retrieve(self, query_vec: np.ndarray, k: int = 3) -> list:
        if not self.entries:
            return []
        sims = []
        qv = query_vec / (np.linalg.norm(query_vec) + 1e-9)
        for entry in self.entries:
            ev = np.array(entry["bottleneck_vec"])
            ev = ev / (np.linalg.norm(ev) + 1e-9)
            sims.append(float(np.dot(qv, ev)))
        top_indices = np.argsort(sims)[::-1][:k]
        return [self.entries[i] for i in top_indices]

    def reset(self):
        self.entries = []

    def size(self):
        return len(self.entries)


# ================================================================
# 1. SCENE CHANGE DETECTOR
# ================================================================

class SceneChangeDetector:
    """Detects performance degradation using CUSUM algorithm."""

    def __init__(self, warmup: int = 15, threshold: float = 3.0):
        self.warmup = warmup
        self.threshold = threshold
        self.history = []
        self.baseline_mean = None
        self.baseline_std = None
        self.cusum_pos = 0.0
        self.cusum_neg = 0.0

    def update(self, makespan: float) -> dict:
        self.history.append(makespan)
        n = len(self.history)

        if n < self.warmup:
            return {"detected": False, "n": n, "status": "warmup"}

        if self.baseline_mean is None:
            self.baseline_mean = np.mean(self.history[:self.warmup])
            self.baseline_std = max(np.std(self.history[:self.warmup]), 0.01)

        z = (makespan - self.baseline_mean) / self.baseline_std
        self.cusum_pos = max(0, self.cusum_pos + z - 0.5)
        self.cusum_neg = max(0, self.cusum_neg - z - 0.5)

        recent = self.history[-min(10, n):]
        degradation = (np.mean(recent) / self.baseline_mean - 1) * 100

        return {
            "detected":        self.cusum_pos > self.threshold or self.cusum_neg > self.threshold,
            "cusum_pos":       round(self.cusum_pos, 2),
            "cusum_neg":       round(self.cusum_neg, 2),
            "degradation_pct": round(degradation, 1),
            "baseline_mean":   round(self.baseline_mean, 2),
            "recent_mean":     round(np.mean(recent), 2),
            "n":               n,
        }


# ================================================================
# 2. LLM ALGORITHM ADAPTER  —  含 Evolutionary Search
# ================================================================

MAX_LLM_CALLS   = 20
N_CANDIDATES    = 5
PATIENCE        = 3
IMPROVEMENT_TAU = 0.02

# [paired-gate patch v1]
def _paired_gate(scores_new, scores_base, unpaired_passed, delta):
    """Return (passed, ucb, test). See patch_paired_gate.py."""
    test = os.environ.get("LAOSA_GATE", "paired_sup")
    if test == "unpaired":
        return unpaired_passed, None, test
    x = np.asarray(scores_new, dtype=float) / np.maximum(np.asarray(scores_base, dtype=float), 1e-9)
    n = len(x); lt = math.log(3 / delta)
    ucb = float(x.mean() + math.sqrt(2 * np.var(x, ddof=1) * lt / n) + 3 * (x.max() - x.min()) * lt / n)
    thr = 1.0 if test == "paired_sup" else 1.0 + IMPROVEMENT_TAU
    if test not in ("paired_sup", "paired_ni"):
        raise ValueError("LAOSA_GATE must be paired_sup, paired_ni or unpaired")
    return bool(ucb <= thr), ucb, test


_EOH_TEMPLATES = [
    ("def priority(task): return (task.weight ** {w}) / max(task.estimated_runtime ** {p}, 1e-6)",
     {"w": [0.5, 1.0, 1.5, 2.0], "p": [0.5, 1.0, 1.5]}),
    ("def priority(task): return task.estimated_runtime ** {p}",
     {"p": [1.0, 1.5, 2.0]}),
    ("def priority(task): return task.weight ** {w} * task.estimated_runtime ** {p}",
     {"w": [0.5, 1.0, 2.0], "p": [1.0, 1.5, 2.0]}),
    ("def priority(task): return task.estimated_runtime / max(task.weight ** {w}, 1e-6)",
     {"w": [0.5, 1.0, 2.0]}),
    ("def priority(task): return 1.0 / max(task.deadline - task.estimated_runtime, {e})",
     {"e": [0.1, 1.0, 5.0]}),
    ("def priority(task): return {a} / max(task.resource_need, 1.0) + {b} / max(task.estimated_runtime, 1e-6)",
     {"a": [0.5, 1.0, 2.0], "b": [0.5, 1.0, 2.0]}),
    ("def priority(task): return task.weight / max(task.deadline - task.estimated_runtime, {e})",
     {"e": [0.1, 1.0, 5.0]}),
    ("def priority(task): return task.weight * task.estimated_runtime",
     {"dummy": [1.0]}),
]


def _sample_eoh_seeds(rng, n):
    out = []
    for _ in range(n):
        tmpl, grid = _EOH_TEMPLATES[int(rng.integers(len(_EOH_TEMPLATES)))]
        params = {}
        for k, vals in grid.items():
            lo, hi = min(vals), max(vals)
            params[k] = float(np.exp(rng.uniform(np.log(max(lo, 1e-3)),
                                                  np.log(max(hi, 1e-3)))))
        out.append(tmpl.format(**params))
    return out


NL = chr(10)


class LLMAlgorithmAdapter:
    """
    Generates adapted scheduling algorithms via LLM-guided evolutionary search.

    搜索流程（论文 Section III-D）：
      1. 以 incumbent（当前最优）为起点
      2. 每轮向 LLM 请求 N_CANDIDATES 个变体
      3. 在 prob_after 上验证，选出最优者
      4. 若改善超过 tau，更新 incumbent
      5. 连续 PATIENCE 轮无改善或达到 MAX_LLM_CALLS 时停止
    """

    def __init__(self, use_real_api: bool = False):
        self.use_real_api = use_real_api
        self._archive_logger = None
        # Figure S3真实收敛轨迹支持：默认空列表，只有走过generate()的
        # 完整搜索循环才会被真正填充；_generate_single()那条单次调用
        # 路径不产生轨迹，保持默认值，调用方需据此判断轨迹是否可用
        self.last_trajectory = []

    def build_prompt(self, current_code: str, perf_data: dict,
                     scene_diagnosis: str, past_attempts=None, iteration: int = 1,
                     memory_context=None) -> str:
        past_section = ""
        if past_attempts:
            lines = ["## Previous Attempts (avoid repeating these approaches)"]
            for i, (code, ms) in enumerate(past_attempts[-3:], 1):
                preview = code.strip().split("\n")[0]
                lines.append(f"  Attempt {i}: {preview}  →  makespan={ms:.2f}")
            past_section = "\n".join(lines) + "\n\n"

        memory_section = ""
        if memory_context:
            lines = ["## Similar Past Adaptations (retrieved from memory bank, "
                     "for reference only, do not copy verbatim)"]
            for i, entry in enumerate(memory_context, 1):
                preview = entry["algorithm_code"].strip().split("\n")[0]
                lines.append(f"  Similar case {i} ({entry['change_type']}): "
                             f"{preview}  →  gain={entry['perf_gain']*100:.1f}%")
            memory_section = "\n".join(lines) + "\n\n"

        recent_mean = perf_data.get("recent_mean", "N/A")
        recent_str = f"{recent_mean:.2f}" if isinstance(recent_mean, float) else str(recent_mean)

        return f"""You are an expert in online scheduling algorithm design.
A genomic pipeline scheduling system detected a SCENE CHANGE.
The current scheduling algorithm's performance has degraded.
This is iteration {iteration} of an evolutionary search (max {MAX_LLM_CALLS} LLM calls total).

## Current Best Algorithm (incumbent, makespan={recent_str})
```python
{current_code}
```

## Performance Data
- Baseline average makespan: {perf_data.get('baseline_mean', 'N/A')}
- Current (degraded) makespan: {recent_str}
- Performance degradation: {perf_data.get('degradation_pct', 0):.1f}%

## Diagnosed Scene Change
{scene_diagnosis}

{memory_section}{past_section}## Your Task
Generate EXACTLY {N_CANDIDATES} DISTINCT improved priority functions.
Each must be meaningfully different from the current best and from each other.

Format your response as:
### Variant 1
```python
def priority(task):
    ...
```
### Variant 2
```python
def priority(task):
    ...
```
(continue for all {N_CANDIDATES} variants)

The function signature MUST be:
```python
def priority(task):
    # task.estimated_runtime (float): estimated remaining time
    # task.resource_need (float): CPU cores needed
    # task.weight (float): urgency weight
    # task.deadline (float): deadline
    # task.task_type (str): 'alignment', 'variant_calling', or 'sv_calling'
    # Returns: float (higher = higher priority = scheduled first)
```

Requirements:
- Return ONLY the Python functions, no explanation outside code blocks
- Use only basic Python math (no imports needed)
- Handle edge cases (zero/negative values)
- Be creative: each variant should try a fundamentally different approach
- Consider the specific scene change in your design
"""

    def _call_llm_once(self, prompt: str):
        try:
            from llm_adapter import call_llm, detect_provider
            provider, _ = detect_provider()
            if provider != "simulated":
                return call_llm(prompt, max_tokens=2048)
        except ImportError:
            pass
        return None

    def _parse_variants(self, raw_text: str):
        import re
        variants = []
        blocks = re.findall(r"```python\s*(def priority[\s\S]*?)```", raw_text)
        for block in blocks:
            code = block.strip()
            if code.startswith("def priority"):
                variants.append(code)

        if not variants:
            parts = re.split(r"(?=^def priority)", raw_text, flags=re.MULTILINE)
            for part in parts:
                part = part.strip()
                if part.startswith("def priority"):
                    code_lines = []
                    for line in part.split("\n"):
                        if line and not line[0].isspace() and not line.startswith("def") and code_lines:
                            break
                        code_lines.append(line)
                    variants.append("\n".join(code_lines).strip())

        seen = set()
        unique = []
        for v in variants:
            key = v.replace(" ", "").replace("\n", "")
            if key not in seen:
                seen.add(key)
                unique.append(v)

        return unique[:N_CANDIDATES]

    def compile(self, code: str, timeout_sec: float = 2.0) -> bool:
        """
        编译并试跑一次候选代码。

        安全性修正 v2（对抗性安全验证审计发现，S4.8节）：v1只加了
        signal.alarm超时（挡住了死循环类别），但对抗测试的
        multi_task_conflict类别（`import os`写未授权文件）仍然成功了，
        因为exec()本身在完整进程权限下运行，没有任何沙箱限制。
        现在改用safe_exec模块的两层防御：
          (1) AST静态白名单检查——exec()执行之前就静态拒绝非法import、
              dunder属性访问、open/eval/exec等危险内置函数调用；
          (2) 子进程隔离——真正的exec()+调用在独立子进程里跑，
              RLIMIT_FSIZE=0使任何非空文件写入直接失败，外加CPU硬限制、
              禁止再fork、cwd指向一次性临时目录。父进程用join(timeout)
              做超时控制，比signal.alarm更稳健（不受"只在主线程生效"
              限制），因此这里替换掉了v1的signal.alarm机制，而不是
              叠加在它上面。
        两层都通过才算校验通过；单靠AST检查已经能挡住已披露的漏洞，
        子进程隔离是防止未来出现绕过AST检查的新手法的纵深防御。
        """
        try:
            safe_exec.ast_safety_check(code)
        except safe_exec.UnsafeCodeError:
            return False
        return safe_exec.run_isolated_compile(code, timeout_sec=timeout_sec)

    def _evaluate_code(self, code: str, prob):
        eval_code = f"import math\n{code}"
        fitness = prob.evaluate(eval_code)
        if fitness is None:
            fitness = prob.evaluate(code)
        if fitness is None:
            return None
        return prob.baseline_makespan * (1 - fitness)

    def generate(self, current_code: str, perf_data: dict,
                 scene_diagnosis: str, prob_after=None, memory_context=None):
        if prob_after is None:
            return self._generate_single(current_code, perf_data, scene_diagnosis)

        incumbent_code     = current_code
        incumbent_makespan = perf_data.get("recent_mean", float("inf"))
        degraded_makespan  = incumbent_makespan
        total_llm_calls    = 0
        no_improve_count   = 0
        past_attempts      = []
        api_failure_count  = 0  # 诚实性修复：记录本次搜索过程中，LLM API调用
                                 # 本身失败（而不是搜索未能改善）的次数，
                                 # 与下面的search_failed_no_improvement区分开，
                                 # 两种失败原因不应该被混在一起、也不应该被
                                 # 静默替换成写死模板而不留痕迹
        self.last_fallback_reason = None
        self.last_api_failure_count = 0
        # Figure S3真实收敛轨迹支持：记录每一轮真实的墙钟耗时和当时的
        # incumbent makespan，不传trajectory_log时(None)完全不影响任何
        # 已有行为——这是为了修复此前Figure S3从未有过真实逐轮时间序列
        # 数据、只能靠示意曲线代替的问题
        trajectory = [(0.0, incumbent_makespan)]
        t_search_start = time.time()

        print(f"    [Evo] incumbent makespan={incumbent_makespan:.2f}, "
              f"max_calls={MAX_LLM_CALLS}, patience={PATIENCE}")

        for iteration in range(1, MAX_LLM_CALLS // N_CANDIDATES + 2):
            if total_llm_calls >= MAX_LLM_CALLS:
                print(f"    [Evo] 达到最大 LLM 调用次数 ({MAX_LLM_CALLS})，停止。")
                break
            if no_improve_count >= PATIENCE:
                print(f"    [Evo] 连续 {PATIENCE} 轮无改善，停止。")
                break

            prompt = self.build_prompt(
                incumbent_code, perf_data, scene_diagnosis,
                past_attempts=past_attempts, iteration=iteration,
                memory_context=memory_context,
            )

            print(f"    [Evo] 第 {iteration} 轮，已用 {total_llm_calls} 次调用...")
            raw = self._call_llm_once(prompt)
            total_llm_calls += 1

            if raw is None:
                api_failure_count += 1
                print(f"    [Evo] LLM API调用失败（本次搜索累计{api_failure_count}次），"
                      f"本轮候选池临时使用模板代替，继续搜索")
                candidates = [self._simulate_response(scene_diagnosis)]
            else:
                candidates = self._parse_variants(raw)
                if not candidates:
                    try:
                        from llm_adapter import _extract_code
                        single = _extract_code(raw)
                        candidates = [single] if single else []
                    except Exception:
                        candidates = []

            if not candidates:
                print(f"    [Evo] 无法解析候选算法，跳过本轮")
                no_improve_count += 1
                continue

            best_candidate_code = None
            best_candidate_ms   = incumbent_makespan
            improved_this_round = False

            for cand_code in candidates:
                if not self.compile(cand_code):
                    continue

                cand_ms = self._evaluate_code(cand_code, prob_after)
                if cand_ms is None:
                    continue

                past_attempts.append((cand_code, cand_ms))

                logger = self._archive_logger or _global_archive_logger
                if logger is not None:
                    bv = [
                        perf_data.get("cpu_util",        0.5),
                        perf_data.get("mem_util",        0.5),
                        perf_data.get("io_util",         0.3),
                        perf_data.get("queue_var",       1.0),
                        abs(perf_data.get("degradation_pct", 0)) / 100.0,
                    ]
                    logger.log(
                        code=cand_code, bottleneck_vec=bv, score=cand_ms,
                        scenario_id=perf_data.get("scene_id", "unknown"),
                        change_type=perf_data.get("change_type", "unknown"),
                    )

                if cand_ms < best_candidate_ms:
                    best_candidate_ms   = cand_ms
                    best_candidate_code = cand_code
                    improved_this_round = True

            if improved_this_round and best_candidate_code is not None:
                rel_improvement = (incumbent_makespan - best_candidate_ms) / incumbent_makespan
                print(f"    [Evo] 改善 {rel_improvement*100:.1f}%: "
                      f"{incumbent_makespan:.2f} → {best_candidate_ms:.2f}")
                incumbent_code     = best_candidate_code
                incumbent_makespan = best_candidate_ms
                no_improve_count   = 0
            else:
                no_improve_count += 1
                print(f"    [Evo] 本轮无改善 (patience={no_improve_count}/{PATIENCE})")

            trajectory.append((time.time() - t_search_start, incumbent_makespan))

        print(f"    [Evo] 搜索结束：共 {total_llm_calls} 次 LLM 调用，"
              f"最终 makespan={incumbent_makespan:.2f} "
              f"(改善 {(degraded_makespan - incumbent_makespan)/max(degraded_makespan,0.001)*100:.1f}%)")
        self.last_api_failure_count = api_failure_count
        self.last_trajectory = trajectory

        # 第二处诚实性修复：如果这次搜索的每一轮都遇到了API调用失败
        # （api_failure_count达到了total_llm_calls，即没有一次真正拿到
        # 过LLM的真实响应），即使某个临时模板候选恰好达到了改进门槛，
        # 也不能把这次结果标记为"LLM真实成功"——那只是模板赢了竞争，
        # 跟LLM的能力毫无关系。审计发现S1敏感性测试里有20/360条命中了
        # 这种情况（全部api_failure_count等于total_llm_calls）。
        all_rounds_failed = (total_llm_calls > 0 and api_failure_count >= total_llm_calls)

        final_improvement = (degraded_makespan - incumbent_makespan) / max(degraded_makespan, 0.001)
        if all_rounds_failed:
            print(f"    [Evo] 本次搜索{total_llm_calls}轮全部API调用失败，"
                  f"不管候选池里的模板表现如何，都不能算作LLM真实结果——"
                  f"如实标记为api_unavailable")
            self.last_fallback_reason = "api_unavailable_all_rounds_failed"
            return current_code, total_llm_calls
        elif final_improvement >= IMPROVEMENT_TAU and incumbent_code != current_code:
            self.last_fallback_reason = None
            return incumbent_code, total_llm_calls
        elif incumbent_code == current_code:
            # 诚实性修复记录：此前这里会静默调用_simulate_response()，
            # 用一套写死的启发式模板冒充LLM输出，且不留任何痕迹说明发生过
            # 这次替换。经审计发现wgs_matrix_8seeds.json里29%(278/960)的
            # 记录命中了这几套写死模板。现在改为：诚实标记这是一次
            # "搜索未能真正改善"的失败，而不是悄悄替换成人工模板。
            # 如需保留旧的"至少给出一个可用规则"的行为，可自行决定是否
            # 仍调用_simulate_response，但必须像下面这样如实标记来源，
            # 不能让下游数据无法区分"LLM真实生成"和"内部模板兜底"。
            print(f"    [Evo] 进化未能改善（搜索{total_llm_calls}次调用后，"
                  f"incumbent仍等于原始代码）——如实标记为search_failed，"
                  f"不再静默替换为写死模板")
            self.last_fallback_reason = "search_failed_no_improvement"
            return current_code, total_llm_calls
        else:
            self.last_fallback_reason = None
            return incumbent_code, total_llm_calls

    def _semantic_single_call(self, current_code, perf_data, scene_diagnosis, prob_after):
        NL = chr(10)
        inc_score = perf_data.get("recent_mean", 0.0)
        deg_pct = perf_data.get("degradation_pct", 0.0)
        prompt = (
            "You are an expert scheduling algorithm designer." + NL + NL
            + "## SCENE CHANGE DETECTED" + NL
            + "- Change type: semantic (objective itself changed)" + NL
            + "- Scene: " + str(perf_data.get("scene_id", "unknown")) + NL
            + "- Degradation: " + format(deg_pct, ".1f") + "%" + NL + NL
            + "IMPORTANT: The objective has changed to WEIGHTED COMPLETION TIME "
            + "(sum of weight x completion_time for each task). "
            + "High-weight tasks MUST be prioritized urgently. "
            + "task.weight is the urgency multiplier (up to 3.0 for urgent samples)." + NL + NL
            + "## Current algorithm (degraded)" + NL
            + "```python" + NL + current_code + NL + "```" + NL + NL
            + "## Available task fields" + NL
            + "- task.estimated_runtime (float)" + NL
            + "- task.resource_need (float)" + NL
            + "- task.weight (float): urgency weight" + NL
            + "- task.deadline (float)" + NL
            + "- task.task_type (str)" + NL + NL
            + "## TASK" + NL
            + "Generate EXACTLY 5 DIFFERENT priority functions." + NL
            + "Use non-trivial exponents on weight and runtime." + NL
            + "Format: ### Variant N then a fenced python block with def priority(task)." + NL
            + "Higher return value = higher priority." + NL
        )
        raw_resp = self._call_llm_once(prompt)
        if raw_resp is None:
            self.last_fallback_reason = "semantic_single_api_fail"
            self.last_api_failure_count = 1
            self.last_trajectory = []
            return current_code, 1
        candidates = self._parse_variants(raw_resp)
        best_code = current_code
        best_score = inc_score
        for c in candidates:
            if not self.compile(c):
                continue
            s = self._evaluate_code(c, prob_after)
            if s is not None and s < best_score:
                best_score = s
                best_code = c
        self.last_fallback_reason = None
        self.last_api_failure_count = 0
        self.last_trajectory = [(0.0, best_score)]
        return best_code, 1

    def _build_eoh_prompt(self, population, scores, scene_diagnosis):
        NL = chr(10)
        pop_lines = []
        for i, (c, s) in enumerate(zip(population, scores), 1):
            body = c.strip().replace(NL, ' ').replace('    ', ' ')[:180]
            pop_lines.append('### Individual ' + str(i) + ' (score=' + format(s, '.4f') + ')' + NL + body)
        pop_str = NL.join(pop_lines)
        parts = [
            'You are an expert in evolutionary computation for scheduling.',
            '',
            '## SCENE',
            scene_diagnosis,
            '',
            '## POPULATION (lower score = better)',
            pop_str,
            '',
            '## YOUR TASK',
            'Generate EXACTLY ' + str(len(population)) + ' mutated variant functions.',
            # [r2-state-patch]
            ('Format each variant as: ### Variant N, then a fenced code block with def priority(task, state): ...'
             if os.environ.get('LAOSA_STATE_AWARE') == '1'
             else 'Format each variant as: ### Variant N, then a fenced code block with def priority(task): ...'),
            '',
            'Rules:',
            '- Structurally different from corresponding individual',
            '- Higher return value = higher priority = scheduled first',
            '- No imports',
        ]
        return NL.join(parts)

    def generate_eoh(self, current_code, perf_data, scene_diagnosis, prob_after, memory_context=None):
        if prob_after is None:
            return self._generate_single(current_code, perf_data, scene_diagnosis)
        import numpy as _np
        seed_val = abs(hash(scene_diagnosis)) % (2 ** 31)
        rng = _np.random.default_rng(seed_val)
        init_codes = _sample_eoh_seeds(rng, N_CANDIDATES)
        population, scores = [], []
        for c in init_codes:
            if not self.compile(c):
                continue
            s = self._evaluate_code(c, prob_after)
            if s is not None:
                population.append(c); scores.append(s)
        if not population:
            self.last_fallback_reason = 'eoh_no_valid_init'
            self.last_api_failure_count = 0
            self.last_trajectory = []
            return current_code, 0
        pairs = sorted(zip(scores, population))
        scores = [s for s, _ in pairs][:N_CANDIDATES]
        population = [c for _, c in pairs][:N_CANDIDATES]
        best_code, best_score = population[0], scores[0]
        total_llm_calls = 0
        api_failures = 0
        no_improve = 0
        patience = PATIENCE
        trajectory = [(0.0, best_score)]
        t0 = time.time()
        self.last_fallback_reason = None
        self.last_api_failure_count = 0
        while total_llm_calls < MAX_LLM_CALLS and no_improve < patience:
            prompt = self._build_eoh_prompt(population, scores, scene_diagnosis)
            raw_resp = self._call_llm_once(prompt)
            total_llm_calls += 1
            if raw_resp is None:
                api_failures += 1
                no_improve += 1
                continue
            candidates = self._parse_variants(raw_resp)
            if not candidates:
                no_improve += 1
                continue
            new_c, new_s = [], []
            for c in candidates:
                if not self.compile(c):
                    continue
                s = self._evaluate_code(c, prob_after)
                if s is not None:
                    new_c.append(c); new_s.append(s)
            if not new_c:
                no_improve += 1
                continue
            all_pairs = sorted(zip(scores + new_s, population + new_c))
            scores = [s for s, _ in all_pairs][:N_CANDIDATES]
            population = [c for _, c in all_pairs][:N_CANDIDATES]
            if scores[0] < best_score - 1e-6:
                best_score = scores[0]
                best_code = population[0]
                no_improve = 0
                trajectory.append((time.time() - t0, best_score))
            else:
                no_improve += 1
        self.last_api_failure_count = api_failures
        self.last_trajectory = trajectory
        if api_failures >= total_llm_calls and total_llm_calls > 0:
            self.last_fallback_reason = 'api_unavailable_all_rounds_failed'
            return current_code, total_llm_calls
        if best_code == current_code:
            self.last_fallback_reason = 'eoh_no_improvement'
        return best_code, total_llm_calls

    def _generate_single(self, current_code: str, perf_data: dict, scene_diagnosis: str):
        prompt = self.build_prompt(current_code, perf_data, scene_diagnosis, iteration=1)
        result = None
        self.last_fallback_reason = None
        self.last_api_failure_count = 0
        try:
            from llm_adapter import call_llm, detect_provider
            provider, _ = detect_provider()
            if provider != "simulated":
                print(f"    Using LLM provider: {provider} (single-call mode)")
                result = call_llm(prompt, max_tokens=1500)
        except ImportError:
            pass

        if result is None:
            # 诚实性修复：此前这里静默调用_simulate_response()冒充LLM输出，
            # 且完全没有留下任何痕迹——比generate()里同类问题更彻底，因为
            # 这里连事后审计的可能性都没有。这个函数正是use_evolutionary_
            # search=False（"LLM Zero-Shot"单次调用模式）时被调用的路径，
            # 如果不修，S6消融实验里的Zero-Shot这一档会建立在同样被污染
            # 的数据上。现在改为：如实标记来源，不再悄悄替换。
            print(f"    [Single-call] LLM API调用失败，如实标记为"
                  f"api_unavailable，不再静默替换为写死模板")
            self.last_fallback_reason = "api_unavailable_single_call"
            self.last_api_failure_count = 1
            result = self._simulate_response(scene_diagnosis)

        if result:
            logger = self._archive_logger or _global_archive_logger
            if logger is not None:
                bv = [
                    perf_data.get("cpu_util",        0.5),
                    perf_data.get("mem_util",        0.5),
                    perf_data.get("io_util",         0.3),
                    perf_data.get("queue_var",       1.0),
                    abs(perf_data.get("degradation_pct", 0)) / 100.0,
                ]
                logger.log(result, bv, perf_data.get("recent_mean", 0.0),
                           perf_data.get("scene_id", "unknown"),
                           perf_data.get("change_type", "unknown"))
        return result, 1

    def _simulate_response(self, diagnosis: str) -> str:
        d = diagnosis.lower()
        if "heavy" in d or "lognormal" in d or "ffpe" in d or "runtime" in d:
            return """def priority(task):
    speed = 1.0 / max(task.estimated_runtime, 0.1)
    res_eff = 1.0 / max(task.resource_need, 1.0)
    urgency = task.weight / max(task.deadline - task.estimated_runtime, 0.1)
    return speed * 2.0 + res_eff * 1.5 + urgency * 0.5"""
        elif "resource" in d and ("drop" in d or "60" in d):
            return """def priority(task):
    small_bonus = 1.0 / max(task.resource_need, 1.0)
    speed = 1.0 / max(task.estimated_runtime, 0.1)
    return small_bonus * 3.0 + speed * 1.0"""
        elif "mix" in d or "proportion" in d or "panel" in d:
            return """def priority(task):
    type_factor = 1.8 if task.task_type == "variant_calling" else 1.0
    speed = 1.0 / max(task.estimated_runtime, 0.1)
    return type_factor * speed * task.weight"""
        elif "sv_calling" in d or "novel" in d:
            return """def priority(task):
    if task.task_type == "sv_calling":
        return -task.estimated_runtime * 0.1
    speed = 1.0 / max(task.estimated_runtime, 0.1)
    res_eff = 1.0 / max(task.resource_need, 1.0)
    return speed * 2.0 + res_eff * 1.0"""
        elif "objective" in d or "weight" in d or "urgent" in d:
            return """def priority(task):
    urgency = task.weight / max(task.estimated_runtime, 0.1)
    deadline_pressure = 1.0 / max(task.deadline - task.estimated_runtime, 0.01)
    return urgency * 2.0 + deadline_pressure * 1.0"""
        else:
            return """def priority(task):
    speed = 1.0 / max(task.estimated_runtime, 0.1)
    res_eff = 1.0 / max(task.resource_need, 1.0)
    urgency = task.weight / max(task.deadline, 0.1)
    return speed * 0.4 + res_eff * 0.3 + urgency * 0.3"""


@dataclass
class DummyTask:
    estimated_runtime: float = 10.0
    resource_need:     float = 8.0
    weight:            float = 1.0
    deadline:          float = 20.0
    task_type:         str   = "alignment"


# ================================================================
# 3. LAOSA EXPERIMENT
# ================================================================

class LAOSAExperiment:
    """Full experiment: baseline → scene change → detect → adapt → evaluate."""

    def __init__(self, baseline_algo: str = "SPT", use_real_api: bool = False,
                 cusum_warmup: int = 10, cusum_threshold: float = 2.5,
                 memory_bank: "Optional[MemoryBank]" = None):
        self.baseline_algo = baseline_algo
        self.baseline_code = BASELINES[baseline_algo]
        self.adapter = LLMAlgorithmAdapter(use_real_api)
        # S1超参数敏感性支持：允许调用方覆盖CUSUM检测器的warmup/threshold，
        # 不传时保持原有默认值(10, 2.5)，不影响任何已有实验的行为
        self.cusum_warmup = cusum_warmup
        self.cusum_threshold = cusum_threshold
        # S6消融实验支持：不传时为None，行为与此前完全一致（不使用记忆）；
        # 传入MemoryBank实例时，真正启用跨场景相似案例检索+prompt注入
        self.memory_bank = memory_bank

    def run(self, scene_before: str, scene_after: str,
            change_description: str,
            n_eval_baseline: int = 30, n_eval_change: int = 30,
            use_evolutionary_search: bool = True, seed: int = None) -> dict:
        """
        Run complete LAOSA experiment.
        use_evolutionary_search=True  → 迭代进化搜索（推荐，与论文一致）
        use_evolutionary_search=False → 单次 LLM 调用（向后兼容）
        """

        print(f"\n{'='*60}")
        print(f"  LAOSA Experiment {'[Evolutionary]' if use_evolutionary_search else '[Single-call]'}")
        print(f"  Algo: {self.baseline_algo}")
        print(f"  Scene: {scene_before} → {scene_after}")
        print(f"{'='*60}")

        # Phase 1: Baseline
        print("\n  [Phase 1] Measuring baseline performance...")
        prob_before = GenomicScheduling(scene_before, n_instances=10, n_tasks=20,
                                        seed=seed)
        baseline_fitness  = prob_before.evaluate(self.baseline_code)
        baseline_makespan = (prob_before.baseline_makespan * (1 - baseline_fitness)
                             if baseline_fitness is not None else None)

        if baseline_makespan is None:
            print("    FAILED: baseline algorithm doesn't work")
            return {"error": "baseline_failed"}

        print(f"    Baseline makespan: {baseline_makespan:.2f}")

        # Phase 2: Apply scene change
        print(f"\n  [Phase 2] Applying scene change: {scene_after}...")
        prob_after = GenomicScheduling(scene_after, n_instances=10, n_tasks=20,
                                       seed=seed)
        degraded_fitness  = prob_after.evaluate(self.baseline_code)
        degraded_makespan = (prob_after.baseline_makespan * (1 - degraded_fitness)
                             if degraded_fitness is not None else None)

        if degraded_makespan is None:
            print("    FAILED: evaluation after change failed")
            return {"error": "eval_failed"}

        degradation = (degraded_makespan / baseline_makespan - 1) * 100
        print(f"    Degraded makespan: {degraded_makespan:.2f} (degradation: {degradation:.1f}%)")

        # Phase 3: CUSUM Detection
        print(f"\n  [Phase 3] Running change detection...")
        detector = SceneChangeDetector(warmup=self.cusum_warmup,
                                        threshold=self.cusum_threshold)
        detection_step = None

        for i in range(15):
            ms = baseline_makespan + np.random.normal(0, baseline_makespan * 0.05)
            detector.update(ms)

        for i in range(20):
            ms = degraded_makespan + np.random.normal(0, degraded_makespan * 0.1)
            result = detector.update(ms)
            if result["detected"] and detection_step is None:
                detection_step = i + 1
                print(f"    Change DETECTED at step {detection_step}! CUSUM={result['cusum_pos']:.1f}")

        if detection_step is None:
            detection_step = 20
            print("    Change not detected within 20 steps (using full window)")

        perf_data = {
            "baseline_mean":   baseline_makespan,
            "recent_mean":     degraded_makespan,
            "degradation_pct": degradation,
            "scene_id":        scene_after,
            "change_type":     self._infer_change_type(scene_after),
        }

        # Phase 4: LLM Evolutionary Search
        print(f"\n  [Phase 4] LLM {'evolutionary search' if use_evolutionary_search else 'generating adapted algorithm'}...")

        # S6消融实验：如果启用了记忆库，检索最相似的历史成功案例，
        # 注入到prompt里；未启用(memory_bank=None)时memory_context恒为
        # None，行为与此前完全一致
        memory_context = None
        if self.memory_bank is not None:
            query_vec = MemoryBank.build_vector(
                degradation_pct=degradation,
                change_type=perf_data["change_type"],
            )
            memory_context = self.memory_bank.retrieve(query_vec, k=3)
            print(f"    [Memory] 检索到 {len(memory_context)} 条相似历史案例 "
                  f"(记忆库当前大小: {self.memory_bank.size()})")

        t0 = time.time()

        effective_change_type = perf_data.get('change_type', 'distributional')
        if not use_evolutionary_search:
            adapted_code, llm_calls = self.adapter.generate(
                self.baseline_code, perf_data, change_description,
                prob_after=None, memory_context=memory_context,
            )
        elif effective_change_type == 'semantic':
            print('    [Route] semantic -> semantic_single_call')
            adapted_code, llm_calls = self.adapter._semantic_single_call(
                self.baseline_code, perf_data, change_description, prob_after,
            )
        else:
            print('    [Route] ' + str(effective_change_type) + ' -> EoH')
            adapted_code, llm_calls = self.adapter.generate_eoh(
                self.baseline_code, perf_data, change_description,
                prob_after=prob_after, memory_context=memory_context,
            )
        gen_time = time.time() - t0

        if adapted_code is None:
            print("    FAILED: LLM returned nothing")
            return {"error": "llm_failed"}

        eval_code = f"import math\n{adapted_code}"
        print(f"    Total generation time: {gen_time:.1f}s")
        print(f"    Final code preview: {adapted_code.strip()[:80]}...")

        # Phase 5: Final Evaluation
        print(f"\n  [Phase 5] Evaluating adapted algorithm...")
        adapted_fitness = prob_after.evaluate(eval_code)
        if adapted_fitness is None:
            adapted_fitness = prob_after.evaluate(adapted_code)

        if adapted_fitness is None:
            print("    FAILED: adapted algorithm doesn't run")
            return {"error": "adapted_eval_failed", "adapted_code": adapted_code}

        adapted_makespan = prob_after.baseline_makespan * (1 - adapted_fitness)
        improvement = (1 - adapted_makespan / degraded_makespan) * 100
        recovery    = ((degraded_makespan - adapted_makespan) /
                        max(degraded_makespan - baseline_makespan, 0.01)) * 100

        # S6消融实验：如果这次是真正的LLM成功（不是fallback、不是API失败
        # 兜底），且启用了记忆库，把这次成功案例写回记忆库供后续场景检索
        fallback_reason = getattr(self.adapter, "last_fallback_reason", None)
        if (self.memory_bank is not None and fallback_reason is None
                and improvement > 0):
            success_vec = MemoryBank.build_vector(
                degradation_pct=degradation,
                change_type=perf_data["change_type"],
            )
            self.memory_bank.add_success(
                scenario_id=scene_after,
                bottleneck_vec=success_vec,
                algorithm_code=adapted_code,
                perf_gain=improvement / 100.0,
                change_type=perf_data["change_type"],
            )
            print(f"    [Memory] 已写入记忆库 (当前大小: {self.memory_bank.size()})")

        print(f"    Adapted makespan: {adapted_makespan:.2f}")
        print(f"    Improvement over degraded: {improvement:.1f}%")
        print(f"    Recovery toward baseline: {recovery:.1f}%")

        # Comparison with all baselines
        print(f"\n  [Comparison] All baselines on new scene:")
        best_baseline_name = None
        best_baseline_ms   = float("inf")
        for name, code in BASELINES.items():
            fit = prob_after.evaluate(code)
            if fit is not None:
                ms = prob_after.baseline_makespan * (1 - fit)
                if ms < best_baseline_ms:
                    best_baseline_ms   = ms
                    best_baseline_name = name
                marker = " ← current" if name == self.baseline_algo else ""
                print(f"    {name:20s}: makespan={ms:.2f}{marker}")

        print(f"    {'LAOSA (adapted)':20s}: makespan={adapted_makespan:.2f} ← generated")

        # ---- Proposition 2 / Eq.(5): formal fallback-guarantee gate ----
        # Re-evaluate the adapted candidate AND the best static baseline
        # (best_baseline_name/best_baseline_ms, already computed above from
        # the full BASELINES library -- this IS \hat A^\dagger) on a FRESH
        # validation instance set that was never touched during search,
        # then require a Hoeffding-margin-adjusted improvement before the
        # candidate is actually allowed to deploy. Previously there was no
        # disjoint validation set and no margin anywhere in this pipeline --
        # the search's own accept/reject check (IMPROVEMENT_TAU inside
        # LLMAlgorithmAdapter.generate) reused the same instances for both
        # scoring candidates and deciding whether to keep them.
        # n=2000 instead of a small n: prob_val.evaluate() is pure numeric
        # simulation (no LLM calls), so a much larger validation sample is
        # nearly free and shrinks the Hoeffding margin ~8x vs n=30 (which
        # produced an eps_n larger than the scores themselves, making the
        # gate nearly impossible to pass -- caught by the smoke test).
        N_VALIDATION = 2000
        DELTA_GATE = 0.05
        # Fix: pass a SMALL integer here -- GenomicScheduling.__init__
        # already does base_seed = 1000 + seed*10000 internally, so a
        # large value here gets multiplied by 10000 again and overflows
        # numpy's 2**32-1 seed limit (caught by the smoke test). 500+seed
        # (500-507 for the 8 experiment seeds) is disjoint from the
        # training seeds (0-7) and, after GenomicScheduling's own
        # transform, lands safely under the limit.
        val_seed = (500 + seed) if seed is not None else 500
        prob_val = GenomicScheduling(scene_after, n_instances=N_VALIDATION,
                                     n_tasks=20, seed=val_seed)
        best_baseline_code = BASELINES.get(best_baseline_name) if best_baseline_name else None
        gate_passed, val_new_ms, val_base_ms, eps_n = None, None, None, None
        gate_ucb, gate_test = None, os.environ.get("LAOSA_GATE", "paired_sup")
        if best_baseline_code is not None:
            val_new_ms, scores_new = prob_val.evaluate_with_scores(eval_code)
            base_eval_code = (best_baseline_code if best_baseline_code.strip().startswith("import")
                               else f"import math\n{best_baseline_code}")
            val_base_ms, scores_base = prob_val.evaluate_with_scores(base_eval_code)
            if val_new_ms is not None and val_base_ms is not None:
                # Empirical Bernstein margin (Maurer & Pontil, 2009), computed
                # from the REAL per-instance score distributions of both arms
                # rather than guessing the Hoeffding range parameter as
                # 2*mean. Conservatively pool the two arms by taking the max
                # of each arm's variance and range, since the bound must hold
                # simultaneously for both the candidate's and the baseline's
                # estimated mean. See add_evaluate_with_scores.py for why the
                # old B=2*mean approach made this gate nearly impossible to
                # pass (measured ~2.1x overstatement of the true range on
                # real data).
                var_n  = max(np.var(scores_new, ddof=1), np.var(scores_base, ddof=1))
                range_n = max(scores_new.max() - scores_new.min(),
                              scores_base.max() - scores_base.min())
                n = len(scores_new)
                log_term = math.log(3 / DELTA_GATE)
                eps_n = (math.sqrt(2 * var_n * log_term / n) + 3 * range_n * log_term / n)
                gate_passed = (val_new_ms + eps_n) <= (1 + IMPROVEMENT_TAU) * (val_base_ms - eps_n)
                gate_passed, gate_ucb, gate_test = _paired_gate(scores_new, scores_base, gate_passed, DELTA_GATE)
                print(f"    [Gate] test={gate_test} ucb={gate_ucb} passed={gate_passed}")
                print(f"    [Gate] validation(n={N_VALIDATION}, Bernstein margin): "
                      f"new={val_new_ms:.2f}+/-{eps_n:.2f}, "
                      f"baseline({best_baseline_name})={val_base_ms:.2f}+/-{eps_n:.2f}, "
                      f"passed={gate_passed}")
        if gate_passed:
            deployed_code, deployed_makespan, deployment_source = (
                adapted_code, adapted_makespan, "llm_adapted")
        elif best_baseline_code is not None:
            deployed_code, deployed_makespan, deployment_source = (
                best_baseline_code, best_baseline_ms, "fallback_best_baseline")
            print(f"    [Gate] did not clear validation gate -> falling back to "
                  f"best static baseline ({best_baseline_name}) per Prop.2")
        else:
            deployed_code, deployed_makespan, deployment_source = (
                adapted_code, adapted_makespan, "gate_unavailable_no_baseline")
        beats_best = deployed_makespan < best_baseline_ms

        return {
            "deployed_code":       deployed_code.strip() if isinstance(deployed_code, str) else deployed_code,
            "deployed_makespan":   round(deployed_makespan, 2) if deployed_makespan is not None else None,
            "deployment_source":   deployment_source,
            "gate_passed":         gate_passed,
            "gate_val_new_ms":     round(val_new_ms, 2) if val_new_ms is not None else None,
            "gate_val_base_ms":    round(val_base_ms, 2) if val_base_ms is not None else None,
            "gate_eps_n":          round(eps_n, 3) if eps_n is not None else None,
            "gate_test":           gate_test,
            "gate_ucb":            round(gate_ucb, 5) if gate_ucb is not None else None,
            "scene_before":        scene_before,
            "scene_after":         scene_after,
            "baseline_algo":       self.baseline_algo,
            "baseline_makespan":   round(baseline_makespan, 2),
            "degraded_makespan":   round(degraded_makespan, 2),
            "adapted_makespan":    round(adapted_makespan, 2),
            "degradation_pct":     round(degradation, 1),
            "improvement_pct":     round(improvement, 1),
            "recovery_pct":        round(recovery, 1),
            "detection_delay":     detection_step,
            "generation_time_sec": round(gen_time, 2),
            "llm_calls":           llm_calls,
            "best_fixed_baseline": best_baseline_name,
            "best_fixed_makespan": round(best_baseline_ms, 2),
            "beats_best_baseline": beats_best,
            "adapted_code":        adapted_code.strip(),
            # 诚实性修复：新增两个字段，明确标注这条记录是否触发过
            # fallback、以及是哪种原因。此前这两类信息完全没有被保存，
            # 导致事后无法区分"LLM真实生成"和"内部模板兜底"。
            "fallback_reason":     getattr(self.adapter, "last_fallback_reason", None),
            "api_failure_count":   getattr(self.adapter, "last_api_failure_count", 0),
            # Figure S3真实收敛轨迹支持：[(elapsed_sec, incumbent_makespan), ...]，
            # use_evolutionary_search=False时为空列表（_generate_single不产生轨迹）
            "search_trajectory":   getattr(self.adapter, "last_trajectory", []),
        }

    def run_with_probs(self, scene_before: str, scene_after: str,
                       change_description: str,
                       prob_before, prob_after,
                       baseline_ms: float, degraded_ms: float,
                       degradation_pct: float,
                       use_evolutionary_search: bool = True) -> dict:
        """
        与 run() 相同，但复用外部已建好的 prob_before/prob_after 实例，
        跳过 Phase 1/2 的重复计算，直接从 Phase 3 开始。
        供 run_experiments.py 在 NAV check 后调用，避免重复建实例。
        """
        print(f"\n{'='*60}")
        print(f"  LAOSA Experiment {'[Evolutionary]' if use_evolutionary_search else '[Single-call]'}")
        print(f"  Algo: {self.baseline_algo}")
        print(f"  Scene: {scene_before} → {scene_after}")
        print(f"{'='*60}")
        print(f"\n  [Phase 1+2 skipped] Using pre-computed values:")
        print(f"    Baseline makespan: {baseline_ms:.2f}")
        print(f"    Degraded makespan: {degraded_ms:.2f} (degradation: {degradation_pct:.1f}%)")

        # Phase 3: CUSUM
        print(f"\n  [Phase 3] Running change detection...")
        detector = SceneChangeDetector(warmup=10, threshold=2.5)
        detection_step = None
        for i in range(15):
            ms = baseline_ms + np.random.normal(0, baseline_ms * 0.05)
            detector.update(ms)
        for i in range(20):
            ms = degraded_ms + np.random.normal(0, degraded_ms * 0.1)
            result = detector.update(ms)
            if result["detected"] and detection_step is None:
                detection_step = i + 1
                print(f"    Change DETECTED at step {detection_step}! CUSUM={result['cusum_pos']:.1f}")
        if detection_step is None:
            detection_step = 20
            print("    Change not detected within 20 steps")

        perf_data = {
            "baseline_mean": baseline_ms, "recent_mean": degraded_ms,
            "degradation_pct": degradation_pct,
            "scene_id": scene_after, "change_type": self._infer_change_type(scene_after),
        }

        # Phase 4: LLM search
        print(f"\n  [Phase 4] LLM {'evolutionary search' if use_evolutionary_search else 'single-call'}...")
        t0 = time.time()
        adapted_code, llm_calls = self.adapter.generate(
            self.baseline_code, perf_data, change_description,
            prob_after=prob_after if use_evolutionary_search else None,
        )
        gen_time = time.time() - t0
        if adapted_code is None:
            return {"error": "llm_failed"}
        print(f"    Total generation time: {gen_time:.1f}s")
        print(f"    Final code preview: {adapted_code.strip()[:80]}...")

        # Phase 5: Evaluate
        print(f"\n  [Phase 5] Evaluating adapted algorithm...")
        eval_code = f"import math\n{adapted_code}"
        adapted_fitness = prob_after.evaluate(eval_code) or prob_after.evaluate(adapted_code)
        if adapted_fitness is None:
            return {"error": "adapted_eval_failed", "adapted_code": adapted_code}

        adapted_ms = prob_after.baseline_makespan * (1 - adapted_fitness)
        improvement = (1 - adapted_ms / degraded_ms) * 100
        recovery    = ((degraded_ms - adapted_ms) / max(degraded_ms - baseline_ms, 0.01)) * 100
        print(f"    Adapted makespan: {adapted_ms:.2f}")
        print(f"    Improvement over degraded: {improvement:.1f}%")
        print(f"    Recovery toward baseline: {recovery:.1f}%")

        # Comparison
        print(f"\n  [Comparison] All baselines on new scene:")
        best_fixed_name = None; best_fixed_ms = float("inf")
        for name, code in BASELINES.items():
            fit = prob_after.evaluate(code)
            if fit is not None:
                ms = prob_after.baseline_makespan * (1 - fit)
                if ms < best_fixed_ms: best_fixed_ms = ms; best_fixed_name = name
                marker = " ← current" if name == self.baseline_algo else ""
                print(f"    {name:20s}: makespan={ms:.2f}{marker}")
        print(f"    {'LAOSA (adapted)':20s}: makespan={adapted_ms:.2f} ← generated")

        return {
            "scene_before": scene_before, "scene_after": scene_after,
            "baseline_algo": self.baseline_algo,
            "baseline_makespan": round(baseline_ms, 2),
            "degraded_makespan": round(degraded_ms, 2),
            "adapted_makespan":  round(adapted_ms, 2),
            "degradation_pct":   round(degradation_pct, 1),
            "improvement_pct":   round(improvement, 1),
            "recovery_pct":      round(recovery, 1),
            "detection_delay":   detection_step,
            "generation_time_sec": round(gen_time, 2),
            "llm_calls":         llm_calls,
            "best_fixed_baseline": best_fixed_name,
            "best_fixed_makespan": round(best_fixed_ms, 2),
            "beats_best_baseline": adapted_ms < best_fixed_ms,
            "adapted_code":      adapted_code.strip(),
            "fallback_reason":   getattr(self.adapter, "last_fallback_reason", None),
            "api_failure_count": getattr(self.adapter, "last_api_failure_count", 0),
            "search_trajectory": getattr(self.adapter, "last_trajectory", []),
        }

    @staticmethod
    def _infer_change_type(scene_after: str) -> str:
        s = scene_after.lower()
        if "runtime" in s or "dist" in s or "var" in s or "corr" in s or "mix" in s:
            return "distributional"
        elif ("topology" in s or "dag" in s or "struct" in s or "chain" in s
              or "resource" in s or "novel" in s):
            return "structural"
        elif "objective" in s or "weight" in s or "fairness" in s or "pnorm" in s:
            return "semantic"
        else:
            return "distributional"
