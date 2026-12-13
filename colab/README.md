# Training on a Colab GPU with the Google Colab CLI

`colab/train_on_colab.sh` runs the S1 training experiments on a Google Colab GPU with the
[Google Colab CLI](https://github.com/googlecolab/google-colab-cli). It trains every recipe
(FP32, the S1 4-bit recipe and its ablations, naive MXFP4), then runs the KV-cache and
number-format studies on the trained FP32 model. Results land in `results/colab/`.

Locally the runs were limited to a 4-layer, d=128 model for 1000 steps on a CPU. The default
here is a 6-layer, d=256 model for 3000 steps, which checks the training results at a larger
scale.

## One-time setup (on your own Linux or macOS machine)

```bash
pip install google-colab-cli      # or: uv tool install google-colab-cli
pip install torch numpy           # local side only builds the data bundle
colab sessions                    # first command: sign in
```

The first `colab` command prints a Google sign-in URL. Open it, approve, and paste the code
Google shows back into **that terminal prompt**. The CLI asks for Colab, Google Cloud and Drive
(files it creates) access on your account, and keeps the token in the OS keyring.

**Linux without a desktop keyring** (servers, containers): the CLI cannot save the token there
and would ask you to sign in on every command. Either `pip install keyrings.alt`, or use
Application Default Credentials:

```bash
gcloud auth application-default login \
  --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
export COLAB_AUTH=adc
```

## Run

```bash
SIZE=small STEPS=500 RECIPES=fp32,s1 colab/train_on_colab.sh    # quick check first (minutes)
colab/train_on_colab.sh                                          # full run: T4, medium, all recipes
GPU=A100 STEPS=5000 colab/train_on_colab.sh                      # bigger GPU, longer runs
make colab-train                                                 # same as the full run
```

| Variable | Default | Meaning |
|---|---|---|
| `GPU` | `T4` | `T4`, `L4`, `G4`, `A100`, `H100` (availability depends on your Colab tier) |
| `SIZE` | `medium` | `small` = d128×4 layers (the local config), `medium` = d256×6, `large` = d512×8 |
| `STEPS` | `3000` | training steps per recipe |
| `RECIPES` | all | `fp32,s1,s1_fp32m,s1_fp4,s1_nosr,s1_norot,mxfp4` |
| `SEED2` | `1` | also train FP32 with a second seed (run-to-run noise) |
| `STUDIES` | `1` | run the KV-cache and number-format studies after training |
| `KEEP` | `0` | `1` keeps the VM after the run (release it with `colab stop -s s1-train`) |
| `COLAB_AUTH` | – | `adc` to use Application Default Credentials |

The full run trains 8 models. I have not timed it on a Colab GPU. Expect on the order of an
hour or more on a T4, and use `colab usage` to see your compute-unit balance before a long run.

## What the script does

1. `make_bundle.py` packs `model/s1`, `model/experiments`, the job runner and the training
   corpus (the exact bytes used locally) into `build/colab/s1_bundle.tar.gz` (~1 MB).
2. `colab new --gpu $GPU` allocates the VM; `colab upload` sends the bundle.
3. `colab exec -f start.py` unpacks it and starts `remote_job.py` **in the background** on the VM,
   so a dropped connection does not kill the run.
4. Once a minute, `colab exec -f poll.py` prints the new log lines and the job status. This also
   keeps the Colab kernel active, so the VM is not reclaimed as idle.
5. When the job finishes, `colab download` fetches `s1_results.tar.gz`, unpacks it into
   `results/colab/`, and `colab stop` releases the VM (also on Ctrl-C or error).

If the local side loses contact, the VM keeps working. Re-attach with
`colab exec -s s1-train -f colab/poll.py`, then
`colab download -s s1-train s1_results.tar.gz results.tar.gz`.

## Tested so far

The VM-side job (`start.py`, `remote_job.py`, `poll.py`) and the orchestration script were run
end to end on a CPU against a stand-in for the `colab` command (bundle, background start,
polling, studies, packing, download, release). The real CLI's sign-in was checked up to its
authorization prompt. A run on actual Colab hardware needs your Google sign-in and has not
been done yet.
