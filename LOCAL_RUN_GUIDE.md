# ITOR R1：本地 LLM 实验运行说明（v2：30 个场景已实现）

**和 v1 相比的变化。** 主表的 30 个场景（D1–D10、S1–S10、Sem1–Sem10）现在都已在 `scenarios30.py` 中实现为真正的模拟机制。旧的 960 次结果只对应 5 个场景，所以主表需要用 LLM 重跑（`main30` 模式）。v1 里的 `equal_budget`、`no_diag`、`wft`、`spectrum` 四种模式针对的是旧的 5 场景世界；如果论文改用 30 场景，就**不需要再跑这四种**了。

所有脚本都已用假 LLM 测过端到端流程，但还没有真实调用过。**API key 只从环境变量读取**，脚本不会读写、打印或保存 key；检测不到 key 时会直接拒绝运行。

## 0. 放置文件并打补丁（一次性）

```bash
cd <LAOSA 仓库根目录>            # 放 laosa.py 的目录
cp <解压目录>/{scenarios30.py,run_r1_llm.py,r1_offline_eval.py,patch_llm_usage_log.py,patch_safe_exec_fields.py,test_s30_compat.py,s30_sanity.py} .

# ① 让 compile 检查接受用到新任务字段的规则（必须打，否则 LLM 生成的有用规则会全部被当成编译失败丢掉）
python3 patch_safe_exec_fields.py --file safe_exec.py            # 空跑检查
python3 patch_safe_exec_fields.py --file safe_exec.py --apply    # 写入，自动备份为 .bak_s30_fields
# ② 记录每次 LLM 调用的 token 用量
python3 patch_llm_usage_log.py --file llm_adapter.py --apply

# ③ 不调用 LLM 的自检（约 1 分钟）
python3 test_s30_compat.py . 6     # 应输出 mismatches=0：新模拟器在旧 5 个场景上和 GenomicScheduling._simulate 逐位一致
python3 s30_sanity.py 200          # 30 个场景的机制检查和静态规则表，结果写到 results_r1/s30_sanity.json

export PYTHONHASHSEED=0            # generate_eoh 用 hash() 给初始种群定种子
export DEEPSEEK_API_KEY=...        # 在你自己的终端里设置，不要写进任何文件
mkdir -p results_r1
```

## 1. 冒烟测试（每种模式 1 次试验，各约 2 次调用）

```bash
for m in main30 no_diag30 wft30; do
  LAOSA_USAGE_LOG=results_r1/usage_smoke.jsonl python3 run_r1_llm.py --mode $m --smoke
done
```
检查：`results_r1/*_smoke.jsonl` 里没有 `error` 字段，`candidates` 里出现了 `call` ≥ 1 的候选（说明 LLM 生成的规则通过了编译检查），`provider` 是 deepseek。

## 2. 全量（可以中断，重跑会自动跳过已完成的 run_id）

| 顺序 | 命令 | 试验数 | 调用数 | 估计 token | 估计时间 | 用途 |
|---|---|---|---|---|---|---|
| ① | `LAOSA_USAGE_LOG=results_r1/usage_main30.jsonl python3 run_r1_llm.py --mode main30 --Q 8` | 960 | 7,680 | ≈8.5M | ≈11 h | 主表、相同预算下的搜索代价（假设 1）、patience 3/5/8 敏感性、held-out 安全率、离线做的认证/回退/回滚消融、表 10（用 Sem1–Sem5 的目标） |
| ② | `LAOSA_USAGE_LOG=results_r1/usage_wft30.jsonl python3 run_r1_llm.py --mode wft30 --Q 8` | 320 | 2,560 | ≈2.8M | ≈3.5 h | 审稿人 2：D1–D10 的工作负载完全不变，只把目标换成加权流水时间，和 ① 的第一层试验配对比较 |
| ③ | `LAOSA_USAGE_LOG=results_r1/usage_nodiag30.jsonl python3 run_r1_llm.py --mode no_diag30 --Q 8` | 240 | 1,920 | ≈2.1M | ≈2.7 h | S2（诊断）消融：不给 LLM 任何场景描述；只用种子 0–1，和 ① 配对 |

- **token 是估算值**（每次调用约 1.1k：输入约 0.5k，含新的场景和字段说明；输出约 0.6k），实际以 usage 日志为准。费用请按运行当天的价格换算。
- **预算设置。** 所有层都走同一条 EoH 路径，预算 Q=8，并令 patience=Q（跑满预算）。patience=3 就是原设计下的 LAOSA，它的结果由离线脚本按同一份日志截断得到，不需要另跑。日志里语义层仍会打印 `[Route] semantic -> semantic_single_call`，这是原代码在调用前打印的，实际执行的是 EoH。
- **静态规则库**用 `scenarios30.BASELINES30`：原来的 5 条规则，加上 FIFO 和 MWKR。初始规则仍是 SPT/LPT/EDF/WSJF。
- **给 LLM 的场景描述** = 论文原描述 + 当前目标 + 可用任务字段（`scenarios30.description(sid)`），现在和模拟器里实际发生的变化完全对应。
- **如果算力或预算紧张**：① 可以先只跑种子 0–3（480 次），方法是临时把 `SEEDS = list(range(8))` 改成 `list(range(4))`，之后再补跑 4–7。脚本会自动跳过已完成的 run_id，所以两段数据可以直接合并，前提是其他设置都没改。

## 3. 回传给我

```
results_r1/main30_trials.jsonl  results_r1/wft30_trials.jsonl  results_r1/no_diag30_trials.jsonl
results_r1/usage_*.jsonl
```
认证、搜索代价、patience 截断、held-out 评估和消融都在离线完成（`r1_offline_eval.py --mode main30|wft30|no_diag30`，不调用 LLM），由我这边跑。

## 4. 不要做的事
- 不要把 `README_LAOSA.md` 上传到 GitHub 或补充材料（里面有明文 API key，请先在 DeepSeek 控制台作废）。
- 不要在中途修改 `scenarios30.py` 的参数。场景参数和容量都已按文件头部写明的规则固定，改了以后前后两段数据就不能合并。
