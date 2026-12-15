"""Build stage-specific tables without treating start states as independent fits."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

from .design import ANCHOR, NOISES, SCALES
from .experiments import read_rows, write_rows


def numeric(value):
    if not value:
        return ""
    try:
        return float(value)
    except ValueError:
        return value


def summarize(rows, groups):
    bins = defaultdict(list)
    for r in rows:
        bins[tuple(r[k] for k in groups)].append(r)
    for keys, cells in bins.items():
        row = dict(zip(groups,keys),n_seeds=len({r["seed"] for r in cells}))
        for key in cells[0]:
            if key in (*groups,"seed"):
                continue
            values = [r[key] for r in cells if isinstance(r[key],(int,float))]
            if values or all(r[key]=="" for r in cells):
                row.update({key+"_n":len(values),key+"_mean":mean(values) if values else "",
                            key+"_sd":stdev(values) if len(values)>1 else ""})
        yield row


def export(root,name,rows,groups):
    if rows:
        write_rows(root/(name+".csv"),rows)
        write_rows(root/(name+"_summary.csv"),list(summarize(rows,groups)))


def load_all(root, seeds, name):
    return [dict(r, **{k:numeric(v) for k,v in r.items()})
            for seed in seeds if (root/"seeds"/str(seed)/(name+".csv")).is_file()
            for r in read_rows(root/"seeds"/str(seed)/(name+".csv"))]


def stage_rows(data, aliases, quick):
    lookup = defaultdict(list)
    for method, entry in aliases.items():
        lookup[entry["fit"]].append((method,50 if quick else entry["cutoff"]))
    return [dict(method=method,**{k:v for k,v in row.items() if k!="fit"})
            for row in data for method,limit in lookup[row["fit"]] if row.get("step",0)<=limit]


def pair_defs(section, methods):
    labels=list(methods)
    if section=="stage2":
        return sorted({(f"c1_l{lam:g}_n{n:g}",f"c{c:g}_l{lam:g}_n{n:g}")
                       for c in (.5,.15) for lam in (0.,ANCHOR) for n in NOISES}
                      | {(f"c{c:g}_l0_n{n:g}",f"c{c:g}_l{ANCHOR:g}_n{n:g}")
                         for c in SCALES for n in NOISES}
                      | {(f"c{c:g}_l{lam:g}_n0.025",f"c{c:g}_l{lam:g}_n{n:g}")
                         for c in SCALES for lam in (0.,ANCHOR) for n in NOISES[1:]}
                      | {(f"c0.15_l0.015_n{n:g}",f"c0.15_l0.015_n{n:g}_comp") for n in NOISES})
    if section=="stage4":
        return [("A","B"),("A","C"),("C","D"),("B","D")]
    if section=="stage5":
        return [("A","F"),("E","B"),("G","B"),("E","G"),("A","E")]
    if section=="stage6_grid":
        pairs=[]
        for name in labels:
            prefix,variant=name.rsplit("_",1)
            if variant!="raw":
                pairs.append((prefix+"_raw",name))
                if variant=="restore":
                    pairs.append((prefix.replace("c0.15_","c1_")+"_raw",name))
            elif "_l0"!=prefix[prefix.index("_l"):]:
                pairs.append((prefix[:prefix.index("_l")]+"_l0_raw",name))
        return pairs
    base = "BC" if section=="stage1" else "low"
    pairs=[(base,k) for k in labels if k not in (base,"oracle","Oracle")]
    pairs += [(a,b) for a,b in (("normal","matched_channel"),("matched","matched_channel"),
                  ("matched","matched_augment"),("augment","matched_augment"),
                  ("standardize","standardize_augment"),("augment","standardize_augment"),
                  ("compensate","compensate_augment"),("augment","compensate_augment"))
              if a in labels and b in labels]
    return pairs


def differences(rows, keys, pairs):
    lookup = defaultdict(dict)
    for r in rows:
        lookup[tuple(r[k] for k in ("seed",*keys))][r["method"]]=r
    for coords, box in lookup.items():
        for a,b in pairs:
            if a not in box or b not in box:
                continue
            before,after=box[a],box[b]
            effect={}
            if "reached" in before:
                effect=dict(reached_left=before["reached"],reached_right=after["reached"],
                            both_reached=int(bool(before["reached"] and after["reached"])))
            for k in before:
                if k in ("seed","method","cutoff",*keys):
                    continue
                if isinstance(before[k],(int,float)) and isinstance(after[k],(int,float)):
                    effect[k]=after[k]-before[k]
                elif before[k]=="" or after[k]=="":
                    effect[k]=""
            yield dict(zip(("seed",*keys),coords),contrast=f"{b}-{a}",**effect)


def joint(rolls):
    left,right="rotate","reverse"
    pairs=defaultdict(dict)
    for r in rolls:
        if r["shift"] in (left,right):
            pairs[r["seed"],r["method"],r["step"]][r["shift"]]=r
    return [dict(seed=seed,method=group,step=step,success=min(s[left]["success"],s[right]["success"]),
                 processed=s[left]["processed"],train_seconds=s[left]["train_seconds"])
            for (seed,group,step),s in pairs.items()]


def thresholds(paths):
    groups=defaultdict(list)
    for r in paths:
        groups[r["seed"],r["method"]].append(r)
    for (seed,method),rows in groups.items():
        rows.sort(key=lambda r:r["step"])
        hit=next((r for r in rows if r["success"]>=.95),None)
        yield dict(seed=seed,method=method,reached=int(hit is not None),cutoff=rows[-1]["step"],
                   first_step=hit["step"] if hit else "",first_inputs=hit["processed"] if hit else "",
                   first_seconds=hit["train_seconds"] if hit else "")


def interaction(rows, base, a, b, ab):
    by_case=defaultdict(dict)
    for r in rows:
        by_case[r["seed"],r["step"]][r["method"]]=r["success"]
    return [dict(seed=seed,step=step,contrast=f"{a} x {b}",interaction=v[ab]-v[a]-v[b]+v[base])
            for (seed,step),v in by_case.items()]


def shift_differences(rows):
    matched = {(r["seed"],r["method"],r["step"],r["mode"],r["shift"]):r for r in rows}
    for (seed,method,step,mode,shift), row in matched.items():
        if shift != "id":
            reference = matched[seed,method,step,mode,"id"]
            yield dict(seed=seed,method=method,step=step,mode=mode,shift=shift,
                       **{k:row[k]-reference[k] for k in ("success","distance","arrival","first_progress")})


def run(root):
    c=json.loads((root/"configuration.json").read_text(encoding="utf-8"))
    assert c["phase"]=="formal" and (root/"complete.json").is_file()
    seeds=c["seeds"]
    roll=load_all(root,seeds,"rollouts")
    diagnostics=load_all(root,seeds,"diagnostics")
    rho=load_all(root,seeds,"rho_grid")
    stress=load_all(root,seeds,"stress")
    stress_diag=load_all(root,seeds,"stress_diagnostics")
    agreement=load_all(root,seeds,"output_agreement")
    for name,aliases in c["stages"].items():
        directory=root/"stages"/name
        directory.mkdir(parents=True,exist_ok=True)
        paths=stage_rows(roll,aliases,c["quick"])
        cf=stage_rows(diagnostics,aliases,c["quick"])
        contrasts=pair_defs(name,aliases)
        export(directory,"rollouts",paths,("method","step","shift"))
        export(directory,"diagnostics",cf,("method","step","shift"))
        export(directory,"rollouts_paired",list(differences(paths,("step","shift"),contrasts)),
               ("contrast","step","shift"))
        export(directory,"diagnostics_paired",list(differences(cf,("step","shift"),contrasts)),
               ("contrast","step","shift"))
        joint_paths=joint(paths)
        export(directory,"joint",joint_paths,("method","step"))
        hits=list(thresholds(joint_paths))
        export(directory,"thresholds",hits,("method",))
        export(directory,"thresholds_paired",list(differences(hits,(),contrasts)),("contrast",))
        if name in ("stage1","stage2"):
            grid=stage_rows(rho,aliases,c["quick"])
            export(directory,"rho_grid",grid,("method","step","mode","shift"))
            export(directory,"rho_paired",list(differences(grid,("step","mode","shift"),contrasts)),
                   ("contrast","step","mode","shift"))
        if name=="stage2":
            reference=c["stages"]["stage1"]
            frozen=stage_rows(stress,reference,c["quick"])
            export(directory,"stress",frozen,("method","step","mode","shift"))
            export(directory,"stress_paired",list(shift_differences(frozen)),("method","step","mode","shift"))
            export(directory,"stress_diagnostics",stage_rows(stress_diag,reference,c["quick"]),
                   ("method","step","shift"))
        if name=="stage6_process":
            export(directory,"output_agreement",agreement,("method","step","shift"))
        if name=="stage4":
            export(directory,"interactions",interaction(joint_paths,"A","B","C","D"),("step","contrast"))
        if name in ("stage7_no_l2","stage7_l2"):
            items=[r for a in ("matched","standardize","compensate") if a in aliases
                   for r in interaction(joint_paths,"low",a,"augment",a+"_augment")]
            export(directory,"interactions",items,("step","contrast"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    run(p.parse_args().root)


if __name__=="__main__":
    main()
