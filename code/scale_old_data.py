"""Reconstruct the original per-language web streams for the paired corpus control."""
import argparse
import json
from pathlib import Path
import random
import shutil

from locale_train import INPUTS,digest
from locale_model import LOCALES
from scale_data import write_stream


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("root","project","fresh","out"):
        cli.add_argument("--"+k,type=Path,required=True)
    args=cli.parse_args()
    for name in ("data/train.txt","data/vocab.json","data/stats.json"):
        if digest(args.root/name)!=INPUTS[name]:
            raise ValueError(f"Wrong original input {name}")
    stats=json.loads((args.root/"data/stats.json").read_text())["languages"]
    v=json.loads((args.root/"data/vocab.json").read_text())
    idx={ch:i for i,ch in enumerate(v)}
    corpus=(args.root/"data/train.txt").read_text()
    lines=corpus[1:-1].split("\n")
    perm=list(range(len(lines)))
    random.Random(0).shuffle(perm)
    ordered=[None]*len(lines)
    for i,s in zip(perm,lines):
        ordered[i]=s
    r=args.project/"results"
    new=json.loads((args.fresh/"manifest.json").read_text())
    args.out.mkdir(exist_ok=True,parents=True)
    langs={}
    pos=0
    for lang in LOCALES:
        n=stats[lang]["train_lines"]
        block=ordered[pos:pos+n]
        if sum(map(len,block))!=stats[lang]["train_chars"]:
            raise ValueError(f"Failed source reconstruction for {lang}")
        pos+=n
        source=args.fresh/f"{lang}.command.u16"
        if digest(source)!=new["languages"][lang]["command"]["sha256"]:
            raise ValueError("Command data changed")
        shutil.copyfile(source,args.out/source.name)
        langs[lang]=dict(web=write_stream(args.out/f"{lang}.web.u16",block,idx),command=new["languages"][lang]["command"])
    if pos!=len(lines):
        raise ValueError("Unassigned training lines")
    manifest=dict(new,languages=langs,original_train_sha256=INPUTS["data/train.txt"],
                  chars_per_locale=1000000,source="reconstructed original CC-100 web lines and unchanged command streams")
    content=json.dumps(manifest,sort_keys=True,indent=2)+"\n"
    (args.out/"manifest.json").write_text(content)
    (r/"scale_control_data_manifest.json").write_text(content)
    plan=json.loads((r/"scale_protocol.json").read_text())
    plan.update(additional_steps=[8655],lr_horizon_steps=129825,
                data_manifest_sha256=digest(args.out/"manifest.json"),
                evaluation="Paired corpus control on development at 8655 additional updates",
                control_design_sha256=digest(r/"scale_corpus_control_design.json"))
    (r/"scale_control_protocol.json").write_text(json.dumps(plan,indent=2)+"\n")


if __name__=="__main__":
    main()
