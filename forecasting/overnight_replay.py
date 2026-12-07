"""Reproduce a logged M5 recipe on a selected historical window, without changing its trial log."""
import argparse
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
OUT=HERE/"overnight"
ARCHIVE = HERE.parent / "results"
WINDOWS={"first":(1857,"early"),"second":(1885,"middle"),"public":(1913,"public")}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial",type=int,help="trial number; defaults to the best public score")
    parser.add_argument("--window",choices=WINDOWS,default="public")
    args=parser.parse_args()
    import numpy as np
    from overnight_run import Run
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    trials=[json.loads(line) for line in (ARCHIVE/"trials.jsonl").read_text().splitlines()]
    if args.trial is None:
        selection=min(trials,key=lambda r:r["public"])
    else:
        candidates=[r for r in trials if r["trial"]==args.trial]
        if not candidates:parser.error("trial is absent from the experiment log")
        selection=candidates[0]
    cut,name=WINDOWS[args.window]
    run=Run()
    measured=run.metric(cut)(run.predict(selection["config"],cut))
    expected=selection[name]
    np.testing.assert_allclose(measured,expected,atol=2e-5,rtol=0)
    print(f"Trial {selection['trial']} · {args.window} · reproduced {measured:.8f} WRMSSE · logged {expected:.8f}")


if __name__=="__main__":
    main()
