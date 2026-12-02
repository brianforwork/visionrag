# GAIVI handoff

GAIVI account work is deliberately deferred until local coding is ready. These
instructions prepare the later handoff; no access or cluster execution is assumed.

Official references checked during implementation:
- https://docs.gaivi.cse.usf.edu/doku.php?id=main:gaivi:start
- https://docs.gaivi.cse.usf.edu/doku.php?id=main:gaivi:1.manual:2.job_submission

## Access and transfer

Request access using the course process or the form linked in official docs.
Students need a USF NetID and supervisor approval. Connect to USF VPN, then:

```bash
ssh YOUR_NETID@gaivi.cse.usf.edu
```

Transfer project source, configs, scripts, and the prepared data directory using
your preferred file transfer tool. Do not copy the Mac `.venv`: create a fresh
Linux environment. Keep page images with the data; do not publish them with the
code. Check available storage before model/data downloads and keep external
backups of final evidence.

## Environment check

On the login node, inspect available Python/Conda environments. Use the
university-supported Python/CUDA combination. The tested local stack uses
PyTorch 2.5.1, Sentence Transformers 3.3.1 and Transformers 4.46.3. The default
PyPI Linux torch package can pull large CUDA dependencies. If administrators
recommend an existing CUDA-enabled torch environment, use it and record the
resolved versions rather than blindly duplicating it.

```bash
cd /YOUR/PROJECT/PATH/visionrag
bash scripts/setup.sh
source scripts/env.sh
.venv/bin/python -m visionrag doctor
sinfo
sbatch slurm/gpu_test.sbatch
squeue -u "$USER"
```

The login node need not have a GPU; the submitted GPU test must see one.
Read `visionrag-gpu-JOBID.out` and `.err`. Do not run training directly on the
login node or SSH directly into compute nodes to bypass Slurm. The scripts use
`srun` for compute steps and leave the partition unspecified so the account's
default applies. Adjust the partition only after inspecting your access.

## Pilot and full runs

First submit a smoke job, using the same resource allocation as the test or a
short batch script running `visionrag smoke --device cuda`. Then run the pilot:

```bash
VISIONRAG_CONFIG=configs/pilot.json VISIONRAG_OUTPUT=runs/pilot-validation \
  sbatch --export=ALL slurm/experiment.sbatch
```

Read pilot timings before choosing full wall time. Run the full validation suite:

```bash
sbatch slurm/experiment.sbatch
```

Defaults are `data/energy`, `configs/full.json`, and `runs/full-validation`.
Variables `VISIONRAG_DATA`, `VISIONRAG_CONFIG`, `VISIONRAG_OUTPUT`, and
`VISIONRAG_SPLIT` override those. Use the same command/output to resume compatible
work; use a new output for changed data/config/device/split. A normal interrupt
requests a checkpoint after the current optimizer step. Checkpoint recovery is
tested on CPU; validate it on your allocated GPU before long jobs. The Slurm
signal requests a checkpoint before the time limit, but code does not promise
automatic requeue on every time-limit exit. Check the queue and resubmit when
needed. Preemption behavior depends on your account/partition.

After freezing decisions, evaluate saved checkpoints on test as shown in the
README. Do not use `suite --split test` merely to re-evaluate: it would retrain
all variants in the new output directory.

## What needs your involvement

Account requests, VPN, password/MFA authentication, and supervisor approval.
Do not put passwords/tokens in project files. The subsequent environment and
experiment commands can be debugged from their logs. Installation time, queue
waits, and actual available GPUs cannot be validated locally.
