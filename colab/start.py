# Executed in the Colab kernel by `colab exec -f colab/start.py --env ...`.
# Finds the uploaded bundle, unpacks it and starts the experiment job in the
# background, so the job survives a dropped connection; progress goes to
# s1_job.log next to the bundle (results are written there too, so the same
# relative path works for `colab upload` and `colab download`).
import os, shutil, subprocess, sys, tarfile

cands = [os.environ.get("S1_WORKDIR"), "/content", os.getcwd(), "/"]
work = next((d for d in cands if d and os.path.exists(os.path.join(d, "s1_bundle.tar.gz"))), None)
if work is None:
    raise SystemExit("s1_bundle.tar.gz not found in %s" % [d for d in cands if d])
with open("/tmp/s1_workdir", "w") as fh:            # tells poll.py where to look
    fh.write(work)
shutil.rmtree(os.path.join(work, "S1"), ignore_errors=True)
for f in ("s1_job.log", "s1_job.status", "s1_job.offset", "s1_results.tar.gz"):
    if os.path.exists(os.path.join(work, f)):
        os.remove(os.path.join(work, f))
with tarfile.open(os.path.join(work, "s1_bundle.tar.gz")) as tar:
    tar.extractall(work)
cmd = ("%s -u %s/S1/colab/remote_job.py > %s/s1_job.log 2>&1; echo $? > %s/s1_job.status"
       % (sys.executable, work, work, work))
subprocess.Popen(["bash", "-c", cmd], start_new_session=True, env=dict(os.environ, S1_WORKDIR=work))
print("S1 job started on the VM in %s (log: s1_job.log)" % work)
