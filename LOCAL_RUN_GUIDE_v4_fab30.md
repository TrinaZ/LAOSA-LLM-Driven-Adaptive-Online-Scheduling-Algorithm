# LAOSA R1 — fab30 (second domain) local run guide (v4)

**Purpose:** reinstate a second application domain (re-entrant wafer fab) under the revised protocol, replacing the
original fab results, which can no longer be reproduced.
**When:** you can start it now, while confirm30 and pro30 are still running. It does not interfere with them: it
writes a different file, has its own usage log, and each process keeps its own environment variables.
Rules as before: API key from environment variables only; smoke test first; send back the jsonl files when done.

## 0. Put the new files in `LAOSA_260826`
`fab30.py`, `fab30_sanity.py`, `patch_safe_exec_fields_fab.py`, `run_r1_llm.py` (new version, includes fab30 and the
routing fix), `PREREGISTRATION_fab30.md`, `PREREGISTRATION_fab30.sha256`.
> Replacing `run_r1_llm.py` does not affect the confirm30/pro30 processes already running: Python has loaded the old
> file into memory. The new version contains the same routing fix, so later restarts are fine too.

## 1. Commit the pre-registration (before starting the run!)
```bash
cd /mnt/e/ForPhD/Code/创新点4/LAOSA_260826
sha256sum PREREGISTRATION_fab30.md        # must be ddcf408785b7c7c2437a8f4637af5f6500b1d3dc606325af3810709f06cd137b
cp PREREGISTRATION_fab30.* ~/laosa-repo/ && cd ~/laosa-repo
git add PREREGISTRATION_fab30.md PREREGISTRATION_fab30.sha256
git commit -m "Pre-registration fab30 (before any fab30 LLM call)" && git push
git log -1 --format='%H %cI'               # send me this line
cd -
```

## 2. Patch and self-check (no API calls)
```bash
python3 patch_safe_exec_fields_fab.py --file safe_exec.py --apply   # let rules use lot_size / qtime_limit
python3 fab30_sanity.py | head -3                                   # must show: feasibility problems: 0
```

## 3. Smoke test, then full run
```bash
export PYTHONHASHSEED=0
export LAOSA_USAGE_LOG=$PWD/results_r1/usage_fab30.jsonl
python3 run_r1_llm.py --mode fab30 --smoke        # 1 trial; look for "[Gate] test=paired_sup"
nohup python3 run_r1_llm.py --mode fab30 > results_r1/fab30.log 2>&1 &
```
- 720 trials (30 scenarios × 8 seeds × incumbents FIFO/SPT/CR), 5,760 calls.
- Estimated cost: **about ¥22 off-peak, ¥44 at peak**; time **about 12 h** (each trial also certifies on 2,000 fab
  instances, which takes 10–20 s of CPU).

## 4. Checks when it finishes
```bash
python3 -c "
import json,collections
r=[json.loads(l) for l in open('results_r1/fab30_trials.jsonl')]
print(len(r), sum('error' in x for x in r), collections.Counter(x['llm_calls_logged'] for x in r), {x.get('gate_test') for x in r})"
# expected: 720 0 Counter({8: 720}) {'paired_sup'}
```
Send back `fab30_trials.jsonl` and `usage_fab30.jsonl`. **Don't analyse it yourself before sending**, so it stays
blind for the pre-registration.
