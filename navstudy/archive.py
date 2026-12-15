"""Import the unchanged four-channel evidence from the verified historical ZIP."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

from .experiments import dump


def import_archive(archive, out):
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    out.mkdir(parents=True,exist_ok=False)
    with ZipFile(archive) as z:
        prefix = "navigation-shortcuts/results/"
        configs = {phase:json.loads(z.read(prefix+phase+"/configuration.json"))
                   for phase in ("formal","validation")}
        fits = {phase:{name for name,spec in cfg["fits"].items() if not spec["masked"]}
                for phase,cfg in configs.items()}
        for name in z.namelist():
            if not name.startswith(prefix) or name.endswith("/"):
                continue
            r = PurePosixPath(name[len(prefix):])
            phase = r.parts[0]
            if phase=="figures":
                if r.name.startswith("09_"):
                    continue
            elif phase not in configs:
                continue
            if any(x in r.parts for x in ("stage7_mask","scene_mask1.npz","complete.json")):
                continue
            if "mask1" in r.name or r.name=="configuration.json":
                continue
            if len(r.parts)>3 and r.parts[1]=="seeds" and r.parts[3].startswith("fit_"):
                if r.parts[3] not in fits[phase]:
                    continue
            content=z.read(name)
            if len(r.parts)==4 and r.parts[1]=="seeds" and r.suffix==".csv":
                lines=content.splitlines(keepends=True)
                if lines[0].startswith(b"fit,"):
                    content=b"".join([lines[0],*(line for line in lines[1:]
                        if line.split(b",",1)[0].decode("ascii") in fits[phase])])
            dest=out/r
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(content)
        for phase,cfg in configs.items():
            cfg["fits"]={name:{k:v for k,v in spec.items() if k!="masked"}
                         for name,spec in cfg["fits"].items() if name in fits[phase]}
            cfg["stages"].pop("stage7_mask",None)
            for key in ("train_seed","test_seed","validation_seed"):
                cfg[key]=cfg[key].replace(" + 1000*masked","")
            dump(out/phase/"configuration.json",cfg)
            dump(out/phase/"complete.json",dict(fits=len(cfg["fits"])*len(cfg["seeds"]),
                                                historical_four_dimensional_subset=True))
    dump(out/"provenance.json",dict(source_filename=archive.name,source_sha256=digest,
        formal_four_dimensional_fits=len(fits["formal"])*len(configs["formal"]["seeds"]),
        notes="Original files and CSV rows from the four-dimensional configurations; no merged statistics."))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    import_archive(args.archive,args.out)


if __name__=="__main__":
    main()
