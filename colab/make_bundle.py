"""Pack what a Colab VM needs to run the S1 experiments into one tarball.

Contents: model/s1 and model/experiments (Python only), the job runner, and
the byte-level corpus as a file (so the VM trains on exactly the data used
locally, whatever Python version it has).

Usage: python3 colab/make_bundle.py [OUT]     (default build/colab/s1_bundle.tar.gz)
"""

import io
import os
import sys
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "model", "experiments"))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "colab", "s1_bundle.tar.gz")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    os.environ.pop("S1_CORPUS", None)
    from common import corpus_bytes        # noqa: E402  (needs torch only for the import)
    corpus = corpus_bytes()
    with tarfile.open(out, "w:gz") as tar:
        for sub in ("model/s1", "model/experiments"):
            for name in sorted(os.listdir(os.path.join(ROOT, sub))):
                if name.endswith(".py"):
                    tar.add(os.path.join(ROOT, sub, name), arcname="S1/%s/%s" % (sub, name))
        tar.add(os.path.join(ROOT, "colab", "remote_job.py"), arcname="S1/colab/remote_job.py")
        info = tarfile.TarInfo("S1/data/corpus.bin")
        info.size = len(corpus)
        tar.addfile(info, io.BytesIO(corpus))
    print("bundle: %s (%.1f MB, corpus %d bytes)" % (out, os.path.getsize(out) / 1e6, len(corpus)))


if __name__ == "__main__":
    main()
