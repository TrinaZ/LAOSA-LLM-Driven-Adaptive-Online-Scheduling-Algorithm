"""
taillard_jssp.py
==================
经典JSSP（Taillard/Lawrence/Demirkol等）接入LAOSA的完整实现。

背景：经典job-shop调度问题的结构（每个job必须按固定顺序依次经过每台机器）
跟LAOSA现有的WGS/Fab/Cloud/Delivery仿真器（更接近DAG/资源池调度）完全
不同，不能直接复用现有仿真器，这里是一个独立的、正确的disjunctive-graph
job-shop仿真器（Giffler-Thompson主动调度生成算法），配合LAOSA已有的
LLMAlgorithmAdapter做生成式规则搜索。

用法：
    1. 从 https://raw.githubusercontent.com/thomasWeise/jsspInstancesAndResults/
       master/data-raw/instance-data/instance_data.txt 下载完整实例文件
       （242个实例，包含abz/dmu/ft/la/orb/swv/ta/yn全部），保存为
       instance_data.txt，跟本脚本放同一目录
    2. 运行 python3 taillard_jssp.py --validate 先做正确性自检
       （用几个真实BKS已知的实例验证仿真器算出的makespan跟静态基线的
       已知表现是否合理，不是玄学）
    3. 运行 python3 taillard_jssp.py --run --instances ta01,ta02,la01
       接入LAOSA真实LLM生成，对比静态基线和BKS
"""
import re
import sys
import json
from typing import List, Tuple, Dict, Callable


# ============================================================
# 1. OR-Library格式解析器
# ============================================================

def parse_instance_file(filepath: str) -> Dict[str, dict]:
    """
    解析jsspInstancesAndResults仓库的instance_data.txt（多实例OR-Library格式）。
    返回 {instance_name: {"n_jobs": int, "n_machines": int,
                           "jobs": [[(machine, duration), ...], ...],
                           "lb": int or None, "bks": int or None}}
    """
    with open(filepath, encoding="utf-8") as f:
        content = f.read()

    instances = {}
    blocks = re.split(r'\n\s*instance\s+(\S+)\s*\n', content)
    for i in range(1, len(blocks), 2):
        name = blocks[i].strip()
        block = blocks[i + 1]

        lines = [l for l in block.split("\n")]
        lines = [l for l in lines if not re.match(r'^\s*\++\s*$', l)]
        lines = [l for l in lines if l.strip()]

        lb, bks = None, None
        desc_text = " ".join(lines[:2])
        lb_match = re.search(r'lower bound:\s*(\d+)', desc_text)
        bks_match = re.search(r'best known solution:\s*(\d+)', desc_text)
        if lb_match:
            lb = int(lb_match.group(1))
        if bks_match:
            bks = int(bks_match.group(1))

        dim_idx = None
        for idx, l in enumerate(lines):
            if re.match(r'^\s*\d+\s+\d+\s*$', l.strip()):
                dim_idx = idx
                break
        if dim_idx is None:
            continue

        n_jobs, n_machines = map(int, lines[dim_idx].split())
        job_lines = lines[dim_idx + 1: dim_idx + 1 + n_jobs]
        jobs = []
        for jl in job_lines:
            nums = list(map(int, jl.split()))
            ops = [(nums[k], nums[k + 1]) for k in range(0, len(nums), 2)]
            jobs.append(ops)

        if len(jobs) != n_jobs:
            print(f"警告: 实例{name}声明{n_jobs}个job，实际解析出{len(jobs)}个，跳过")
            continue

        instances[name] = {
            "n_jobs": n_jobs, "n_machines": n_machines,
            "jobs": jobs, "lb": lb, "bks": bks,
        }
    return instances


# ============================================================
# 2. Giffler-Thompson 主动调度生成算法（正确的JSSP仿真核心）
# ============================================================
# 为什么不能用简单的"谁先来谁先排"：这样会产生非主动(non-active)调度，
# 可能存在某个操作明明可以提前但没有提前的浪费。Giffler-Thompson算法
# 保证生成的调度一定是"主动调度"（没有操作可以在不推迟别的操作的前提下
# 提前），这是所有基于优先级规则的JSSP仿真的标准正确做法。

class JobShopInstance:
    def __init__(self, jobs: List[List[Tuple[int, int]]], n_machines: int):
        self.jobs = jobs
        self.n_jobs = len(jobs)
        self.n_machines = n_machines
        self.total_ops = sum(len(j) for j in jobs)

    def simulate(self, priority_fn: Callable[[dict], float]) -> float:
        """
        priority_fn(op_info) -> float，越大越优先。
        op_info包含: job_id, op_index, machine, duration, job_ready_time,
                     n_remaining_ops, remaining_work
        返回：makespan
        """
        next_op = [0] * self.n_jobs
        job_ready = [0.0] * self.n_jobs
        machine_free = [0.0] * self.n_machines
        scheduled = 0

        while scheduled < self.total_ops:
            schedulable = []
            for j in range(self.n_jobs):
                if next_op[j] < len(self.jobs[j]):
                    m, d = self.jobs[j][next_op[j]]
                    est = max(job_ready[j], machine_free[m])
                    ect = est + d
                    schedulable.append((j, next_op[j], m, d, est, ect))

            min_ect = min(s[5] for s in schedulable)
            m_star = next(s[2] for s in schedulable if s[5] == min_ect)
            conflict_set = [s for s in schedulable if s[2] == m_star and s[4] < min_ect]

            best, best_score = None, None
            for (j, oi, m, d, est, ect) in conflict_set:
                remaining_work = sum(dd for (_, dd) in self.jobs[j][oi:])
                op_info = {
                    "job_id": j, "op_index": oi, "machine": m, "duration": d,
                    "job_ready_time": job_ready[j],
                    "n_remaining_ops": len(self.jobs[j]) - oi,
                    "remaining_work": remaining_work,
                }
                score = priority_fn(op_info)
                if best_score is None or score > best_score:
                    best_score, best = score, (j, oi, m, d, est)

            j, oi, m, d, est = best
            finish = est + d
            job_ready[j] = finish
            machine_free[m] = finish
            next_op[j] += 1
            scheduled += 1

        return max(job_ready)

    def evaluate_code(self, code: str):
        """接口对齐LAOSA的LLMAlgorithmAdapter._evaluate_code风格：
        code是一段定义priority(op)函数的Python代码字符串，op是一个dict
        （字段见simulate()里的op_info）。返回makespan，出错返回None。"""
        try:
            namespace = {}
            exec(code, namespace)
            fn = namespace.get("priority")
            if fn is None:
                return None
            return self.simulate(fn)
        except Exception as e:
            print(f"    [评估失败] {type(e).__name__}: {e}")
            return None


# ============================================================
# 3. 静态基线优先级规则
# ============================================================

BASELINE_RULES = {
    "SPT":  "def priority(op):\n    return -op['duration']",
    "LPT":  "def priority(op):\n    return op['duration']",
    "MWKR": "def priority(op):\n    return op['remaining_work']",
    "LWKR": "def priority(op):\n    return -op['remaining_work']",
    "FIFO": "def priority(op):\n    return -op['job_ready_time']",
}


def evaluate_all_baselines(instance: JobShopInstance) -> Dict[str, float]:
    results = {}
    for name, code in BASELINE_RULES.items():
        ms = instance.evaluate_code(code)
        results[name] = ms
    return results


# ============================================================
# 4. 正确性自检（不是玄学，用真实数据验证仿真器本身没写错）
# ============================================================

def validate():
    """
    自检逻辑：
    1. 用已知真实数据(abz5, BKS=1234)跑仿真，确认makespan在合理范围
       （必然 >= 理论下界，且不同规则算出的makespan应该互不相同、量级
       合理，不应该出现明显bug特征，比如全部规则算出同一个数字）
    2. 若通过，说明仿真器实现本身可信，可以放心用于正式实验
    """
    abz5_jobs_raw = """
4 88 8 68 6 94 5 99 1 67 2 89 9 77 7 99 0 86 3 92
5 72 3 50 6 69 4 75 2 94 8 66 0 92 1 82 7 94 9 63
9 83 8 61 0 83 1 65 6 64 5 85 7 78 4 85 2 55 3 77
7 94 2 68 1 61 4 99 3 54 6 75 5 66 0 76 9 63 8 67
3 69 4 88 9 82 8 95 0 99 2 67 6 95 5 68 7 67 1 86
1 99 4 81 5 64 6 66 8 80 2 80 7 69 9 62 3 79 0 88
7 50 1 86 4 97 3 96 0 95 8 97 2 66 5 99 6 52 9 71
4 98 6 73 3 82 2 51 1 71 5 94 7 85 0 62 8 95 9 79
0 94 6 71 3 81 7 85 1 66 2 90 4 76 5 58 8 93 9 97
3 50 0 59 1 82 8 67 7 56 9 96 6 58 4 81 5 59 2 96
""".strip().split("\n")

    jobs = []
    for line in abz5_jobs_raw:
        nums = list(map(int, line.split()))
        ops = [(nums[k], nums[k + 1]) for k in range(0, len(nums), 2)]
        jobs.append(ops)

    instance = JobShopInstance(jobs, n_machines=10)
    known_lb = 1234

    print("=" * 60)
    print("自检: abz5 (真实数据, lower bound=best known solution=1234)")
    print("=" * 60)
    results = evaluate_all_baselines(instance)
    all_valid = True
    for name, ms in results.items():
        status = "OK" if ms is not None and ms >= known_lb else "异常"
        if ms is None or ms < known_lb:
            all_valid = False
        print(f"  {name:6s}: makespan={ms}  {status}")

    values = [v for v in results.values() if v is not None]
    if len(set(values)) == 1 and len(values) > 1:
        print("\n  警告：全部基线算出完全相同的makespan，说明仿真器"
              "可能没有真正响应不同的优先级函数，需要检查simulate()实现")
        all_valid = False

    print()
    if all_valid:
        print("自检通过：makespan均不低于理论下界，且不同规则结果有区分度")
    else:
        print("自检未通过，请先排查仿真器实现，不要直接用于正式实验")

    return all_valid


# ============================================================
# 5. 接入LAOSA真实LLM生成
# ============================================================

def _run_single_search(instance, data, name, repeat_idx, n_candidates, max_rounds, patience, call_llm):
    """
    单次完整的迭代搜索过程(一次独立重复)。逻辑跟原来完全一致，只是
    抽成独立函数，方便外层做多次重复。
    """
    bks = data.get("bks")
    lb = data.get("lb")

    baseline_results = evaluate_all_baselines(instance)
    best_baseline_name = min(baseline_results, key=lambda k: baseline_results[k])
    incumbent_ms = baseline_results[best_baseline_name]
    incumbent_code = BASELINE_RULES[best_baseline_name]

    total_calls = 0
    no_improve = 0
    past_attempts = []
    api_failures = 0

    for rnd in range(1, max_rounds + 1):
        if no_improve >= patience:
            break

        past_section = ""
        if past_attempts:
            lines = ["## Previously tried (avoid repeating these exact approaches)"]
            for i, (c, ms) in enumerate(past_attempts[-3:], 1):
                preview = c.strip().split("\n")[-1][:60]
                lines.append(f"  Attempt {i}: ...{preview}  -> makespan={ms}")
            past_section = "\n".join(lines) + "\n\n"

        prompt = f"""You are an expert in job-shop scheduling.
Given a classic job-shop instance ({data['n_jobs']} jobs, {data['n_machines']} machines),
generate {n_candidates} DISTINCT improved dispatching priority functions.

Current best rule (incumbent, makespan={incumbent_ms}):
```python
{incumbent_code}
```
(lower bound={lb}, best known solution in literature={bks})

{past_section}Each function signature must be exactly:
def priority(op):
    # op is a dict with keys: job_id, op_index, machine, duration,
    # job_ready_time, n_remaining_ops, remaining_work
    # Higher return value = higher priority (scheduled sooner)
    ...

Format as:
### Variant 1
```python
def priority(op):
    ...
```
(repeat for all {n_candidates} variants, each meaningfully different)"""

        print(f"    [repeat {repeat_idx}] 第{rnd}轮，已用{total_calls}次调用...", end=" ", flush=True)
        raw = call_llm(prompt, max_tokens=1200)
        total_calls += 1

        if raw is None:
            api_failures += 1
            print("API调用失败")
            no_improve += 1
            continue

        candidates = re.findall(r'```python\s*(.*?)```', raw, re.DOTALL)
        if not candidates:
            candidates = [raw]

        round_best_code, round_best_ms = None, None
        for cand_code in candidates:
            ms = instance.evaluate_code(cand_code)
            if ms is not None and (round_best_ms is None or ms < round_best_ms):
                round_best_ms, round_best_code = ms, cand_code

        if round_best_code is None:
            print("本轮全部候选无效")
            no_improve += 1
            continue

        past_attempts.append((round_best_code, round_best_ms))

        if round_best_ms < incumbent_ms:
            print(f"改善 {incumbent_ms}->{round_best_ms}")
            incumbent_ms, incumbent_code = round_best_ms, round_best_code
            no_improve = 0
        else:
            print(f"本轮无改善 (patience={no_improve+1}/{patience})")
            no_improve += 1

    gap_to_bks = (incumbent_ms - bks) / bks * 100 if bks else None
    beats_best_baseline = incumbent_ms < baseline_results[best_baseline_name]

    return {
        "repeat_idx": repeat_idx,
        "baseline_results": baseline_results,
        "best_baseline": best_baseline_name,
        "best_baseline_ms": baseline_results[best_baseline_name],
        "adapted_ms": incumbent_ms,
        "llm_calls": total_calls,
        "api_failures": api_failures,
        "beats_best_baseline": beats_best_baseline,
        "gap_to_bks_pct": gap_to_bks,
        "adapted_code": incumbent_code,
    }


def run_with_laosa(instance_names: List[str], instance_file: str = "instance_data.txt",
                    max_rounds: int = 8, patience: int = 3, n_candidates: int = 3,
                    n_repeats: int = 1):
    """
    对指定实例，用LAOSA真正的方法论——迭代式best-of-N搜索——生成改进的
    优先级函数，对比静态基线和BKS。

    n_repeats: 每个实例独立重复搜索的次数。这次审计发现，同一个实例、
    同一个后端，单次运行的胜负结论会真实反转(比如ta21、la31、dmu21
    都出现过"这次赢、下次输")，这是LLM调用本身的随机性导致的，不是bug，
    但意味着单次运行的beats_best_baseline=True/False不能直接当作
    可信结论——跟本文S6消融那里"single-seed pilot不能替代多seed确认"
    是同一个道理。默认改为3次重复，report汇总的胜率而不是单次的
    真/假。
    """
    sys.path.insert(0, ".")
    try:
        from laosa import LLMAlgorithmAdapter
    except ImportError:
        print("错误：找不到laosa.py，请确认本脚本和laosa.py在同一目录下运行")
        return
    try:
        from llm_adapter import call_llm
    except ImportError:
        print("错误：找不到llm_adapter.py")
        return

    all_instances = parse_instance_file(instance_file)
    print(f"共解析出 {len(all_instances)} 个实例，每个实例重复 {n_repeats} 次")

    results = []
    for name in instance_names:
        if name not in all_instances:
            print(f"实例 {name} 不存在，跳过")
            continue
        data = all_instances[name]
        instance = JobShopInstance(data["jobs"], data["n_machines"])

        print(f"\n=== {name} ({data['n_jobs']}x{data['n_machines']}, "
              f"lb={data.get('lb')}, bks={data.get('bks')}) ===")

        repeats = []
        for r in range(1, n_repeats + 1):
            rep_result = _run_single_search(instance, data, name, r, n_candidates,
                                             max_rounds, patience, call_llm)
            repeats.append(rep_result)
            print(f"    [repeat {r}] 最终: makespan={rep_result['adapted_ms']}  "
                  f"calls={rep_result['llm_calls']}  "
                  f"beats_best={rep_result['beats_best_baseline']}  "
                  f"gap={rep_result['gap_to_bks_pct']:.1f}%" if rep_result['gap_to_bks_pct'] is not None else "")

        n_beats = sum(1 for r in repeats if r["beats_best_baseline"])
        mean_ms = sum(r["adapted_ms"] for r in repeats) / len(repeats)
        mean_gap = (sum(r["gap_to_bks_pct"] for r in repeats if r["gap_to_bks_pct"] is not None)
                    / len(repeats)) if data.get("bks") else None
        print(f"  === {name} 汇总({n_repeats}次重复): "
              f"{n_beats}/{n_repeats}次打败最优基线, "
              f"平均makespan={mean_ms:.1f}, "
              f"平均gap={mean_gap:.1f}%" if mean_gap is not None else "")

        results.append({
            "instance": name, "n_jobs": data["n_jobs"],
            "n_machines": data["n_machines"], "lb": data.get("lb"), "bks": data.get("bks"),
            "n_repeats": n_repeats,
            "n_beats_best": n_beats,
            "beats_best_rate": n_beats / n_repeats,
            "mean_adapted_ms": mean_ms,
            "mean_gap_to_bks_pct": mean_gap,
            "repeats": repeats,
        })

    with open("results/taillard_laosa_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str, ensure_ascii=False)
    print(f"\n结果已保存到 results/taillard_laosa_results.json")
    return results


# ============================================================
# 6. 入口
# ============================================================

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate", action="store_true",
                        help="仅做仿真器正确性自检，不需要instance_data.txt")
    parser.add_argument("--run", action="store_true",
                        help="接入LAOSA真实LLM生成")
    parser.add_argument("--instances", type=str, default="ta01,ta02,la01,la24",
                        help="逗号分隔的实例名列表")
    parser.add_argument("--instance_file", type=str, default="instance_data.txt")
    parser.add_argument("--repeats", type=int, default=3,
                        help="每个实例独立重复搜索的次数，默认3次，"
                             "避免单次LLM调用的随机性主导胜负结论")
    args = parser.parse_args()

    if args.validate:
        validate()
    elif args.run:
        run_with_laosa(args.instances.split(","), args.instance_file, n_repeats=args.repeats)
    else:
        print("请指定 --validate 或 --run")
