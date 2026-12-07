"""Write a walkthrough and independently grade the two frozen submission blocks."""
from hashlib import sha256
import json
from zipfile import ZipFile

import numpy as np
import pandas as pd

from baseline import HERE, KEY
from final_audit import grade


def finish_report(out, rows, winner, baseline_final, alternative_final, alternative):
    proof = json.loads((out / "submission_check.json").read_text())
    assert proof["key"] == winner["key"]
    assert proof["sha256"] == sha256((out/"submission.csv").read_bytes()).hexdigest()
    submitted = pd.read_csv(out/"submission.csv").set_index("id")
    results = {}
    with ZipFile(HERE/"data/m5.zip") as archive:
        for stage, cutoff in [("validation",1913), ("evaluation",1941)]:
            days = [f"d_{i}" for i in range(1,cutoff+1)]
            with archive.open(f"sales_train_{stage}.csv") as f:
                known = pd.read_csv(f,dtype=dict.fromkeys(days,"int16"))
            with archive.open(f"sales_test_{stage}.csv") as f:
                truth = pd.read_csv(f).set_index(KEY)
            with archive.open(f"weights_{stage}.csv") as f:
                weights = pd.read_csv(f)
            levels = grade(submitted,stage,cutoff,known,truth,weights,days)
            results[stage] = {"wrmsse":float(np.mean(list(levels.values()))),"levels":levels}
            if stage=="evaluation":
                reference=grade(baseline_final,stage,cutoff,known,truth,weights,days)
                results["baseline_evaluation"]={"wrmsse":float(np.mean(list(reference.values()))),"levels":reference}
                if alternative_final is not None:
                    secondary=grade(alternative_final,stage,cutoff,known,truth,weights,days)
                    results["consistency_evaluation"]={"trial":alternative["trial"],"key":alternative["key"],
                                                      "wrmsse":float(np.mean(list(secondary.values()))),"levels":secondary}
    np.testing.assert_allclose(results["validation"]["wrmsse"],winner["public"],atol=3e-7,rtol=0)
    results["submission_sha256"] = proof["sha256"]
    (out/"audit.json").write_text(json.dumps(results,indent=2)+"\n")
    render_report(out,rows,winner,results)


def render_report(out,rows,winner,results):
    baseline = rows[0]
    family_names = {
        "enhanced":"a pooled item-level LightGBM with cross-store product sales",
        "recursive":"a pooled LightGBM rolled forward one day at a time",
        "simulation":"a recursive LightGBM averaged over simulated daily unit-sales paths",
        "product network":"a neural network jointly forecasting one product across all ten stores",
        "direct stores":"direct multi-horizon LightGBMs fitted separately for each store",
        "stores":"weekly forecasts from separate LightGBMs for the ten stores",
        "calendar":"ridge regression for weekday, SNAP, holiday and trend effects",
        "boost":"an alternative store–department LightGBM",
        "seasonal GAM":"penalized additive seasonal and trend forecasts",
        "calendar analog":"comparable historical weekdays matched on season, SNAP and holidays"
    }
    def recipe_steps(config):
        family=config["family"]
        if "members" in config:
            a,b=config["source_trials"]
            parts=[f"Combine trial {a} at {1-config['weight']:.1%} and trial {b} at {config['weight']:.1%}."]
            if family=="dev-fit blend":
                parts.append("The two earlier windows determine the blend weight.")
            for trial,child in zip((a,b),config["members"]):
                parts.append(f"Trial {trial}. "+" ".join(recipe_steps(child)))
            return parts
        parts=recipe_steps(config["source"]) if "source" in config else []
        if "base" in config:
            root=("the original item-level LightGBM" if config["base"] in ("tree","raw tree")
                  else "a blend of 75% patch transformer and 25% item-level LightGBM")
            parts.append(f"Start with {root}.")
        if "item" in config:
            comp=config["item"]
            parts.append(f"Give {family_names[comp['family']]} a {comp['mix']:.0%} weight in the item forecasts.")
            moments=comp["params"].get("expected_counts")
            if moments:
                dist="historical overdispersion" if moments=="empirical" else "a Poisson model"
                parts.append(f"Use {dist} to estimate the probability of a sale on forecast days, so fractional predictions can contribute to the expected number of selling days.")
        if "group" in config:
            comp=config["group"]
            parts.append(f"Give {family_names[comp['family']]} a {comp['mix']:.0%} weight in the store–department target.")
        if "base" in config and config.get("reconciliation",1):
            parts.append(f"Move item forecasts {config.get('reconciliation',1):.0%} toward those store–department totals.")
        if "upper" in config:
            comp=config["upper"]
            parts.append(f"Then adjust {comp['weight']:.0%} toward calendar forecasts at "
                         +", ".join(x.replace("_"," × ") for x in comp["levels"])+".")
        if "nodes" in config:
            comp=config["nodes"]
            parts.append(f"A shared LightGBM supplies a {comp['mix']:.0%} adjustment at M5 levels "
                        +", ".join(map(str,comp["levels"]))+".")
        if family=="intermittent demand":
            rule=config["method"]["method"]
            name=("TSB, which updates the probability of a sale and the average units on selling days"
                  if rule=="tsb" else "exponentially smoothed weekly demand")
            parts.append(f"Blend in {name}, with a maximum weight of {config['weight']:.0%}. "
                         f"Restore {config['preserve']:.0%} of the difference from the preceding store–department totals.")
        if family=="historical calibration":
            rules=config["calibration"]
            parts.append(f"Estimate the department adjustment from forecast errors over {rules['windows']} completed 28-day windows immediately before each origin. "
                         f"Pool at the {rules['pool']} level and shrink toward {rules['prior']:.0%}.")
        if family=="seasonal volume":
            parts.append(f"Estimate 28-day sales growth from comparable weeks in previous years, adjust for the current trend and move {config['weight']:.0%} toward this volume estimate.")
        if family=="temporal transfer" and config["margin"]=="volume":
            parts.append(f"Move {config['level']} 28-day volumes {config['weight']:.0%} toward the challenger's estimates while preserving the daily profile.")
        if family=="temporal transfer" and config["margin"]!="volume":
            parts.append(f"Transfer {config['weight']:.0%} of an alternative forecast's {config['margin']} profile at the {config['level']} level. Rebalance the four-by-seven table while holding its other time margin fixed.")
        if family=="calendar composition":
            reserve=config.get("anchor_weight",1.)
            parts.append(f"Borrow {config['weight']:.0%} of the challenger's spatial sales pattern. Reconcile {config['fixed']} daily totals and store–department {config['period']} totals against a reference weighted {reserve:.0%} toward the preceding forecast.")
        if family=="regional calendar":
            parts.append(f"Fit calendar profiles at hierarchy levels "+", ".join(map(str,config["levels"]))+f" and adjust daily forecasts toward those profiles. Preserve the {config['period']} totals at each shape adjustment.")
        if family=="historical profiles":
            rules=config["stack"]
            parts.append(f"Use completed {rules['period']} historical forecast windows to estimate calendar-model weights, pooled at the {rules['pool']} level. Keep the total forecast for each weekday fixed.")
        if family=="matched weekdays":
            parts.append(f"Fit calendar effects to historical sales differences among four matching weekdays. Move {config['weight']:.0%} toward the resulting daily allocation while preserving weekday totals.")
        if family=="upper network":
            parts.append(f"Train a network on aligned 28-day windows across the nine upper hierarchy levels, using revenue weights and scaled errors. Give its {config['shape']} adjustment a {config['weight']:.0%} weight.")
        if family=="time margins":
            rule=config["margins"]
            parts.append(f"Estimate separate weekly and weekday totals, moving {rule['week']:.0%} and {rule['weekday']:.0%} toward the calendar model respectively. Balance the resulting four-week by seven-weekday table, then adjust individual item forecasts to its daily totals.")
        if family=="daily allocation":
            parts.append(f"Adjust daily forecasts {config['weight']:.0%} toward {family_names[config['calendar']['family']]}, preserving the {config['period']} totals.")
        if family=="weighted hierarchy":
            rule=config["wls"]
            parts.append(f"Combine independently forecast hierarchy levels by weighted least squares. Use recent revenue and historical variability for the weights and retain {rule['mix']:.0%} of the fitted adjustment.")
        if family=="weekly volumes":
            rule=config["weekly"]
            parts.append(f"Move weekly totals {rule['weight']:.0%} toward a separately trained volume model at levels "+", ".join(map(str,rule["levels"]))+". Retain each group's predicted daily pattern within the week.")
        if family=="item shares":
            other=config['challenger']['item']
            parts.append(f"Preserve those store–department totals and reallocate up to {config['weight']:.0%} using the shares estimated by {family_names[other['family']]}.")
        if family=="product totals":
            parts.append(f"Use independent {config['target']['level']}-level product forecasts at {config['weight']:.0%} strength. "
                         "Alternate between product and store–department totals to keep the forecasts coherent.")
        return parts or [family+"."]
    detail=recipe_steps(winner["config"])
    family_counts = pd.Series([r["family"] for r in rows]).value_counts()
    best_dev = min(rows,key=lambda r:r["dev_mean"])
    consistent = min(rows,key=lambda r:max(r[k]/baseline[k] for k in ["early","middle","public"]))
    records = [r for i,r in enumerate(rows) if i==0 or r["public"]<rows[i-1]["best_public"]]
    comparison=next((r for r in rows if r["key"]==results.get("consistency_evaluation",{}).get("key")),None)
    def row(label,k):
        extra=f" {comparison[k]:.5f} |" if comparison else ""
        return f"| {label} | {baseline[k]:.5f} | {winner[k]:.5f} |"+extra
    extra_title=" Consistency selection |" if comparison else ""
    extra_sep="---:|" if comparison else ""
    extra_final=f" {results['consistency_evaluation']['wrmsse']:.5f} |" if comparison else ""
    recommendation=[]
    if comparison:
        value=results['consistency_evaluation']['wrmsse']
        prev=results['baseline_evaluation']['wrmsse']
        recommendation=[f"For the three-window comparison, use trial {comparison['trial']}. Its selection rule minimized the worst error relative to LightGBM across the three available windows. "
                        f"It scored {value:.5f} on the following month, compared with {prev:.5f} for the prior LightGBM. "
                        f"The {winner['public']:.5f} public result illustrates the effect of repeatedly optimizing one month.",""]
        if (out/'submission_consistent.csv').exists():
            recommendation+=["[Consistency-selected submission](submission_consistent.csv) · "
                             "[Public-optimized submission](submission.csv) · [Checksums and scoring audit](audit.json)",""]
    additional=[]
    if "consistency_evaluation" in results:
        measured=results["consistency_evaluation"]
        additional=[f"Before reading the last month, the run also froze trial {measured['trial']} under the three-window consistency rule. "
                    f"Its final-window WRMSSE was {measured['wrmsse']:.5f}. "
                    "[Frozen comparison and selection rule](consistency_selection.json)",""]
    large=json.loads((out/'full_daily_fit.json').read_text()) if (out/'full_daily_fit.json').exists() else None
    coverage=[]
    if large:
        measured=large['cutoffs']['1913']
        coverage=[f"The full-history store-specific LightGBM used {measured['labeled_rows']:,} labeled item-days "
                  f"on {measured['training_dates']:,} target dates for its public forecast. Earlier days supplied annual lag features, "
                  f"and products entered training after their first observed sale. That trial scored {large['public']:.5f} and "
                  f"took {large['seconds_three_folds']/60:.1f} minutes across the three windows. "
                  "The final refit could access all 59,181,090 historical item-days through May 22. "
                  "[Full training counts](full_daily_fit.json)",""]
    scores_file = HERE / "comparison/scores.json"
    if not scores_file.exists():
        scores_file = HERE.parent / "results/baseline_scores.json"
    previous_scores = json.loads(scores_file.read_text())["folds"][-1]["scores"]
    basic=previous_scores["four_weekdays"]["wrmsse"]
    item_tree=previous_scores["lightgbm"]["wrmsse"]
    body=[
        "# M5 retail sales forecasting","",
        f"Trial {winner['trial']} gave the lowest public-window WRMSSE, **{winner['public']:.5f}**, "
        f"a {100*(1-winner['public']/baseline['public']):.2f}% reduction from the previous LightGBM. "
        f"The frozen submission scored **{results['evaluation']['wrmsse']:.5f}** on the subsequent 28 days.","",
        *recommendation,f"Averaging the last four matching weekdays gave {basic:.5f} on the public window. "
        f"A shared item-level LightGBM reached {item_tree:.5f}, and adjusting it to separate store–department forecasts reached {baseline['public']:.5f}. "
        "[Original benchmark results](../comparison/scores.json)","",
        "![Experiment results](progress.png)","","## Public-selected model","",
        *[f"{i}. {step}" for i,step in enumerate(detail,1)],"",
        "| 28-day window | Previous LightGBM | Public selection |"+extra_title,"|---|---:|---:|"+extra_sep,
        row("Feb 29–Mar 27","early"),row("Mar 28–Apr 24","middle"),
        row("Mean of both earlier windows","dev_mean"),row("Apr 25–May 22, public tuning window","public"),
        f"| May 23–Jun 19, frozen retrospective test | {results['baseline_evaluation']['wrmsse']:.5f} | {results['evaluation']['wrmsse']:.5f} |"+extra_final,"",
        f"The search measured {len(rows)} distinct configurations on all 30,490 item–store series and "
        f"42,840 series across the 12 official levels. {len(records)-1} trials set new public bests after the baseline. "
        "Some trials reuse trained components and compare forecast blends. Repeated model selection on April 25–May 22 "
        "makes its score a tuning result. Each forecast uses only sales through its own origin. "
        "The final month was independently evaluated after the submission was frozen. These are locally reproduced scores.","",
        f"The configuration with the best mean across the two earlier windows was trial {best_dev['trial']} "
        f"at {best_dev['dev_mean']:.5f}. Its public score was {best_dev['public']:.5f}.","",
        f"Trial {consistent['trial']} had the best worst-window result relative to LightGBM across all three windows. "
        f"It scored {consistent['early']:.5f}, {consistent['middle']:.5f} and {consistent['public']:.5f} in date order. "
        "This gives a second way to discuss consistency alongside the public-score winner.","",
        *additional,*coverage,"## Experiment log","","| Family | Completed recipes |","|---|---:|",
        *[f"| {name} | {int(count)} |" for name,count in family_counts.items()],"",
        "## Leaderboard context","",
        "Kaggle displays 0.00000 at public rank one. The metric has a lower bound of zero. "
        "The organizers released public-window sales on June 1. A participant who queried the historical standings reports that team CE led on May 31 at 0.42714. "
        "The winning private score was 0.52043. "
        "[May 31 leaderboard query](https://www.kaggle.com/competitions/m5-forecasting-accuracy/discussion/160122) · "
        "[Kaggle leaderboard](https://www.kaggle.com/competitions/m5-forecasting-accuracy/leaderboard?tab=public) · "
        "[Organizers’ results paper](https://statmodeling.stat.columbia.edu/wp-content/uploads/2021/10/M5_accuracy_competition.pdf#page=7)","",
        "[Score table](trials.csv) · [All recipes and scores](trials.jsonl) · [Exact winning recipe](best.json) · [Kaggle-format submission](submission.csv) · "
        "[Independent score by level](audit.json) · [Submission checksum](submission_check.json)","",
        "## Reproduce the winning public forecast","",
        "From the m5 project directory on this Mac, run the following command. It loads the logged recipe, rebuilds its predictions from the historical inputs, and checks the score. Trained components already on disk can be reused.","",
        "```sh","python overnight_replay.py --window public","```","",
        "Pass `--trial 1` to reproduce the previous LightGBM. The `first` and `second` window options reproduce the earlier backtests.",""]
    (out/"RESULTS.md").write_text("\n".join(body))
