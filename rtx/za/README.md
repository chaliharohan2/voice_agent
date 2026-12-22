# South African voice agent: load test on the RTX Pro 6000

Measures how many calls at once one RTX Pro 6000 can carry for the South African agent (isiZulu, isiXhosa, English)
within the target: first sound after the caller stops p95 at most 1.5 s (1.0 s preferred), speech-to-text p95 at most 0.4 s.
Everything runs on the one GPU next to the Qwen that is already there: SunflowerASR-51 (vLLM), Sema (Ray Serve) and the
agent. The test talks to the agent like phones: recorded caller lines in real time, five turns per call, tool calls included.

## What it needs

- The Qwen vLLM server running on this machine, with no other traffic during the test (it is only used, never changed).
- About 30 GB of free GPU memory next to Qwen; about 30 GB of disk in `STORE` (default `/mnt/nz-volume/za_load`, set in
  `settings.env`), where everything goes: models, Python environments, caches, saved test calls. Internet access for the downloads.
- Ports 8072, 8068, 8180 and 8553 not in use by another program (the script checks). Nothing needs to be opened in a firewall:
  all traffic stays inside the machine (127.0.0.1).
- A Hugging Face token whose account has accepted the terms of
  [Sunbird/SunflowerASR-51-african-languages](https://huggingface.co/Sunbird/SunflowerASR-51-african-languages)
  (open the page while logged in and accept; approval is automatic).

## Steps

From the repository folder:

```bash
cp rtx/za/settings.example.env rtx/za/settings.env
nano rtx/za/settings.env                 # STORE, Qwen's address and model name (filled in for the RTX), key if any
export HF_TOKEN=...                      # not saved anywhere by the scripts
rtx/za/setup.sh                          # once: Python environments and models, 20-40 minutes
rtx/za/run.sh                            # the test: about 1 to 1.5 hours
```

At the end it prints `results: rtx/za/results/<time>.tar.gz`. Send that file. It holds the timings, the GPU state before
and after, and the logs; no keys.

`run.sh` stops everything it started when it ends, also after an error or Ctrl+C. It touches only its own programs
(they carry the marker `STTEVAL_JOB=1`); Qwen and other services are left alone. If it stops early, send the results file
anyway: it says what went wrong.

## What it does

1. Checks: GPU, Qwen answers, ports free. Writes the GPU state.
2. Starts SunflowerASR on vLLM.
3. Finds how many copies of Sema on the GPU make the most speech per second (1, 2, 4, ...), then starts Sema with that many.
4. Starts the agent with a throwaway demo shop.
5. A smoke test with 3 calls; stops if it fails.
6. One call alone (the best case), then 10, 20, 30, 40, 50, 60 and 80 calls at once, 4 minutes each after a 1-minute
   ramp. It stops raising the number once the first-sound time is far past the target.
7. Stops everything it started, writes the GPU state again, packs the results.
