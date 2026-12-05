#!/usr/bin/env python3
"""
cross_llm_experiment.py - Cross-LLM Generalization Experiment（重写版）
==========================================================================

诚实性修复记录：
  原版本有两个根本问题，不是打补丁能解决的，这次是完整重写：
  1. evaluate_generated_algorithm()完全是伪造的——用硬编码的GROUND_TRUTH
     字典加随机噪声冒充评估结果，从未真正执行或仿真过LLM生成的代码。
  2. create_laosa_prompt()要求LLM生成`def priority(task, graph_context)`
     这种带DAG图上下文方法(out_degree/critical_path_remaining等)的代码，
     但真实系统(laosa.py/GenomicScheduling)从来不支持这套接口，真实
     系统只认`def priority(task)`配合task.estimated_runtime等简单属性。
     即使评估函数是真的，这套代码格式也没法被真实仿真器评估。

  现在改为：不再自己维护一套并行的prompt+评估体系，直接复用已经过
  多轮审计、修复过的LAOSAExperiment真实流水线——四个bug（seed失效、
  WGS基线污染、_simulate_response静默替换、全轮API失败误判成功）
  都已经在laosa.py里修复，这里直接复用，不重新发明。

  论文里此前引用的"GPT-4 Turbo"实际应对应这里的gpt-4o（代码从未真正
  支持过GPT-4 Turbo这个具体型号）；"Qwen2.5-Coder-32B"此前在代码里
  完全不存在，这次新增了真实的Qwen接入(通过阿里云DashScope)。

用法：
    python3 cross_llm_experiment.py --models deepseek,gpt4o,claude,gemini,qwen

输出：
    results/cross_llm_results.json
"""
import os
import json
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Any

from run_wgs_extend_seeds import CORE_SCENES, PROJECT_AVAILABLE
from laosa import LAOSAExperiment


# ============================================================================
# 后端配置——每个后端对应一个真实存在的API环境变量
# ============================================================================

@dataclass
class LLMBackendConfig:
    name: str
    provider: str
    model_id: str
    api_key_env: str


LLM_BACKENDS = {
    'deepseek': LLMBackendConfig('DeepSeek-V3', 'deepseek', 'deepseek-chat', 'DEEPSEEK_API_KEY'),
    'gpt4o':    LLMBackendConfig('GPT-5.6-sol (third-party relay)', 'openai', 'gpt-5.6-sol', 'OPENAI_API_KEY'),
    'claude':   LLMBackendConfig('Claude Sonnet 4.5', 'anthropic', 'claude-sonnet-4-5', 'ANTHROPIC_API_KEY'),
    'gemini':   LLMBackendConfig('Gemini 1.5 Pro', 'google', 'gemini-1.5-pro', 'GOOGLE_API_KEY'),
    'qwen':     LLMBackendConfig('Qwen-Plus-2025-07-28', 'dashscope', 'qwen-plus-2025-07-28', 'DASHSCOPE_API_KEY'),
}

# 测试场景：复用WGS真实存在的场景ID，覆盖三种变化类型
# （原脚本用的S2/S3/S5，这里改成已经在其他脚本真实输出里确认存在的ID；
#  运行前务必先确认这些ID真的在你的CORE_SCENES里）
TEST_CONFIGS = [
    ('S1', 'LPT'),
    ('S2', 'WSJF'),
    ('S3', 'SPT'),
    ('D1', 'LPT'),
    ('D2', 'EDF'),
    ('Sem1', 'SPT'),
]

OUT_PATH = "results/cross_llm_results.json"


# ============================================================================
# 后端切换机制说明（已通过llm_adapter.py真实代码确认，不再是假设）
# ============================================================================
# llm_adapter.py的detect_provider()确实是按环境变量是否存在来判断用哪个
# 后端（优先级：DEEPSEEK > OPENAI > ANTHROPIC > GOOGLE > DASHSCOPE > ZHIPU）。
# 本次已经在llm_adapter.py里新增了对google(Gemini)和dashscope(Qwen)两个
# 此前完全不支持的provider的真实API调用实现。
#
# 这里的做法：每次测试一个后端前，只保留该后端对应的API key环境变量，
# 清空其他后端的，这样不管detect_provider()的优先级顺序如何，都能确保
# 探测到目标后端（因为其他候选环境变量都被清空了，不会有歧义）。


def _activate_backend(backend_key: str):
    """只保留当前要测试的后端对应的API key环境变量，其余清空。"""
    for key, cfg in LLM_BACKENDS.items():
        if key != backend_key:
            os.environ.pop(cfg.api_key_env, None)
    target_key = LLM_BACKENDS[backend_key].api_key_env
    if not os.environ.get(target_key):
        raise ValueError(f"环境变量 {target_key} 未设置，无法测试 "
                          f"{LLM_BACKENDS[backend_key].name}")


def run_one_config(backend_key: str, scenario_id: str, baseline_algo: str):
    """对指定后端+场景+基线，跑一次真实的LAOSAExperiment。"""
    sb, sa, ct, desc = CORE_SCENES[scenario_id]
    experiment = LAOSAExperiment(baseline_algo=baseline_algo, use_real_api=True)
    result = experiment.run(scene_before=sb, scene_after=sa, change_description=desc)
    result["backend"] = backend_key
    result["scenario_id"] = scenario_id
    result["change_type"] = ct
    return result


def run_backend(backend_key: str):
    """对一个后端，跑完全部TEST_CONFIGS。"""
    _activate_backend(backend_key)
    cfg = LLM_BACKENDS[backend_key]
    print(f"\n{'='*60}")
    print(f"Testing {cfg.name} (model_id={cfg.model_id})")
    print(f"{'='*60}")

    results = []
    for scenario_id, baseline_algo in TEST_CONFIGS:
        if scenario_id not in CORE_SCENES:
            print(f"  跳过 {scenario_id}·{baseline_algo}：不在CORE_SCENES里")
            continue
        print(f"  Testing {scenario_id}·{baseline_algo}...", end=' ')
        try:
            res = run_one_config(backend_key, scenario_id, baseline_algo)
            success = res.get("fallback_reason") is None and not res.get("error")
            print(f"{'✓' if success else '✗'} "
                  f"calls={res.get('llm_calls')}, "
                  f"improvement={res.get('improvement_pct')}%, "
                  f"fallback={res.get('fallback_reason')}")
            results.append(res)
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({"backend": backend_key, "scenario_id": scenario_id,
                             "baseline_algo": baseline_algo, "error": str(e)})
        time.sleep(1)  # 简单的限流保护

    return results


def summarize_backend(backend_key: str, results: List[Dict]) -> Dict:
    valid = [r for r in results if not r.get("error")]
    if not valid:
        return {"config": asdict(LLM_BACKENDS[backend_key]),
                "success_rate": "0/0", "note": "全部报错，请检查API key/网络"}

    successes = sum(1 for r in valid if r.get("fallback_reason") is None)
    avg_calls = sum(r.get("llm_calls", 0) for r in valid) / len(valid)
    improvements = [r.get("improvement_pct", 0.0) for r in valid
                    if r.get("fallback_reason") is None]
    avg_improvement = sum(improvements) / len(improvements) if improvements else 0.0

    return {
        "config": asdict(LLM_BACKENDS[backend_key]),
        "n_configs_tested": len(valid),
        "success_rate": f"{successes}/{len(valid)}",
        "success_percentage": round(100 * successes / len(valid), 1),
        "avg_llm_calls": round(avg_calls, 1),
        "avg_improvement_pct": round(avg_improvement, 1),
        "detailed_results": results,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Cross-LLM LAOSA Experiment (真实版)')
    parser.add_argument('--models', type=str, default='all',
                        help='逗号分隔: deepseek,gpt4o,claude,gemini,qwen (默认全部)')
    args = parser.parse_args()

    if not PROJECT_AVAILABLE:
        print("错误：PROJECT_AVAILABLE=False，真实仿真模块未导入，无法运行。")
        return

    models = list(LLM_BACKENDS.keys()) if args.models == 'all' \
        else [m.strip() for m in args.models.split(',')]

    print("=" * 80)
    print("LAOSA Cross-LLM Generalization Experiment（真实版）")
    print("=" * 80)
    print(f"待测后端: {', '.join(LLM_BACKENDS[m].name for m in models)}")
    print(f"每个后端测试场景数: {len(TEST_CONFIGS)}")

    print("\n检查API key...")
    for m in models:
        cfg = LLM_BACKENDS[m]
        status = "✓ 已设置" if os.getenv(cfg.api_key_env) else "✗ 缺失"
        print(f"  {cfg.name}: {cfg.api_key_env} {status}")

    all_results = {}
    for m in models:
        try:
            raw = run_backend(m)
            all_results[m] = summarize_backend(m, raw)
        except ValueError as e:
            print(f"跳过 {m}: {e}")
            continue

        os.makedirs("results", exist_ok=True)
        with open(OUT_PATH, "w") as f:
            json.dump(all_results, f, indent=2, default=str, ensure_ascii=False)

    print(f"\n结果已保存到 {OUT_PATH}")

    print("\n" + "=" * 80)
    print("CROSS-LLM COMPARISON TABLE")
    print("=" * 80)
    print(f"{'Model':<22} {'Success Rate':<15} {'Avg Impr.':<12} {'Avg Calls'}")
    print("-" * 80)
    for m, data in all_results.items():
        cfg = LLM_BACKENDS[m]
        if "success_percentage" not in data:
            print(f"{cfg.name:<22} {'N/A (全部报错)'}")
            continue
        print(f"{cfg.name:<22} {data['success_rate']:<15} "
              f"+{data['avg_improvement_pct']:.1f}%{'':<6} "
              f"{data['avg_llm_calls']}")


if __name__ == "__main__":
    main()
