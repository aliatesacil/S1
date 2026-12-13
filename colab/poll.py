# Executed in the Colab kernel by `colab exec -f colab/poll.py` once a minute.
# Prints the job log written since the previous poll, then one status line:
#   __S1_STATUS__ running | done | failed:<code>
import os

work = os.environ.get("S1_WORKDIR") or (open("/tmp/s1_workdir").read().strip()
                                         if os.path.exists("/tmp/s1_workdir") else "/content")
log, off_f, st_f = (os.path.join(work, f) for f in ("s1_job.log", "s1_job.offset", "s1_job.status"))
off = int(open(off_f).read()) if os.path.exists(off_f) else 0
if os.path.exists(log):
    with open(log, "rb") as fh:
        fh.seek(off)
        chunk = fh.read()
    print(chunk.decode("utf-8", "replace"), end="")
    with open(off_f, "w") as fh:
        fh.write(str(off + len(chunk)))
if os.path.exists(st_f):
    code = open(st_f).read().strip()
    print("\n__S1_STATUS__ " + ("done" if code == "0" else "failed:" + code))
else:
    print("\n__S1_STATUS__ running")
