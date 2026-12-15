"""Check numerical reproduction against the release without comparing wall times."""
import argparse
import csv
from pathlib import Path
import numpy as np


def compare(repeat):
    reference=Path(__file__).resolve().parents[1]/"results/stage11"
    count=0
    for orig in sorted(reference.rglob("*")):
        if orig.suffix not in (".npy",".csv") or orig.name=="runs.csv":
            continue
        target=repeat/orig.relative_to(reference)
        if orig.suffix==".npy":
            np.testing.assert_array_equal(np.load(target),np.load(orig),err_msg=str(target))
        else:
            with orig.open(encoding="utf8",newline="") as x,target.open(encoding="utf8",newline="") as y:
                if list(csv.reader(x))!=list(csv.reader(y)):
                    raise ValueError(f"Mismatch in {target}")
        count+=1
    print(count,"numerical files checked")
    if repeat.resolve()==reference.resolve():
        print("Archive self-check only. This is not an independent rerun.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    compare(p.parse_args().run)
