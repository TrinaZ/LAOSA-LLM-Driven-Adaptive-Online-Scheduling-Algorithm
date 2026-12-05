# fab30 completion: the 9 trials that did not run (DEVIATIONS_fab30.md, D1)

About 72 LLM calls, under CNY 1, 5-10 minutes. Run in the LAOSA folder:

```bash
cd /mnt/e/ForPhD/Code/创新点4/LAOSA_260826
unzip -o LAOSA_R1_fab30_completion.zip            # creates llm_runs_v6_fab30_completion/
cp llm_runs_v6_fab30_completion/patch_zero_fitness.py .
python3 patch_zero_fitness.py --file laosa.py      # dry run: must print "dry run OK"
python3 patch_zero_fitness.py --file laosa.py --apply

# start from the 711 completed trials, so the driver resumes and runs only the 9 missing ones
mkdir -p results_r1/fab30_completion
grep -v '"error": "eval_failed"' results_r1/fab30_trials.jsonl > results_r1/fab30_completion/fab30_trials.jsonl
wc -l results_r1/fab30_completion/fab30_trials.jsonl   # must be 711

export PYTHONHASHSEED=0
export LAOSA_USAGE_LOG=$PWD/results_r1/fab30_completion/usage_fab30_completion.jsonl
nohup python3 run_r1_llm.py --mode fab30 --outdir results_r1/fab30_completion > results_r1/fab30_completion/run.log 2>&1 &
```

When `jobs` shows Done: `wc -l results_r1/fab30_completion/fab30_trials.jsonl` must be 720. Check that
none of the 9 has an error: `grep -c eval_failed results_r1/fab30_completion/fab30_trials.jsonl` must print 0.
Send `results_r1/fab30_completion/fab30_trials.jsonl` and `results_r1/fab30_completion/usage_fab30_completion.jsonl`
without opening them. The new key works here: the driver reads DEEPSEEK_API_KEY from the environment.
