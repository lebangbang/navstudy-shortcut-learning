"""Descriptive inference whose independent model unit is a training seed."""

from collections import defaultdict
from statistics import mean, stdev

from .experiments import write_rows


def summarize(rows, keys, measures):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    critical = {2:12.706,3:4.303,4:3.182,5:2.776}
    for labels, group in grouped.items():
        summary = dict(zip(keys,labels),n_seeds=len({r["seed"] for r in group}))
        for measure in measures:
            values = [float(r[measure]) for r in group if r[measure] not in ("",None)]
            n = len(values)
            avg = mean(values) if values else ""
            sd = stdev(values) if n>1 else ""
            bound = critical[n]*sd/n**.5 if n in critical else None
            summary.update({f"{measure}_n":n,f"{measure}_mean":avg,f"{measure}_sd":sd,
                            f"{measure}_ci_low":avg-bound if bound is not None else "",
                            f"{measure}_ci_high":avg+bound if bound is not None else ""})
        yield summary


def export(out,name,rows,keys,measures):
    if rows:
        write_rows(out/f"{name}.csv",rows)
        write_rows(out/f"{name}_summary.csv",list(summarize(rows,keys,measures)))


def paired(rows, keys, labels, pairs, measures):
    grouped = defaultdict(dict)
    for row in rows:
        grouped[tuple(row[key] for key in keys)][row[labels]]=row
    for coords, group in grouped.items():
        for a,b in pairs:
            if a not in group or b not in group:
                continue
            yield dict(zip(keys,coords),contrast=f"{b}-{a}",
                       **{m:group[b][m]-group[a][m] if group[b][m]!="" and group[a][m]!="" else ""
                          for m in measures})
