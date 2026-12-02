"""Run a notebook's code cells top to bottom without Jupyter.

    python pipeline/run_notebook.py pipeline/claude_investigation_log.ipynb
    python pipeline/run_notebook.py pipeline/trying_sams_approach.ipynb --out run_log.txt

The code cells run in one shared namespace, in order, with the working directory set to the notebook's own
folder (the notebooks use paths relative to pipeline/). Figures are not shown; matplotlib uses the Agg backend.
Needs only numpy, pandas, scipy and matplotlib. Exit code 0 means every cell ran without an exception.
"""
import argparse
import json
import os
import sys
import time
import traceback


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("notebook")
    ap.add_argument("--out", help="also write everything the notebook prints to this file")
    args = ap.parse_args()

    nb_path = os.path.abspath(args.notebook)
    os.chdir(os.path.dirname(nb_path))
    sys.path.insert(0, os.getcwd())          # like Jupyter: the notebook's folder is importable
    sys.dont_write_bytecode = True
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None

    cells = [c for c in json.load(open(nb_path))["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__", "display": lambda *a, **k: None}
    log = open(args.out, "w") if args.out else None

    class Tee:
        def write(self, s):
            sys.__stdout__.write(s)
            if log:
                log.write(s)

        def flush(self):
            sys.__stdout__.flush()

    sys.stdout = Tee()
    t0 = time.time()
    for i, c in enumerate(cells):
        src = "\n".join(l for l in "".join(c["source"]).split("\n") if not l.lstrip().startswith(("%", "!")))
        try:
            exec(compile(src, f"<code cell {i}>", "exec"), ns)
        except Exception:
            traceback.print_exc(file=sys.stdout)
            print(f"\nFAILED in code cell {i} of {len(cells)}")
            return 1
    print(f"\nran {len(cells)} code cells in {time.time() - t0:.0f} s without an exception")
    return 0


if __name__ == "__main__":
    sys.exit(main())
