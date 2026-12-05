"""Independent test-only transfer to the public Multilingual Imagine AAC-style messages."""
import argparse
from array import array
from collections import Counter
import json
from pathlib import Path
import sys
from zipfile import ZipFile

import torch

from fullbudget_train import atomic_save
from hybrid import Lexicon, write_json
from locale_model import load_locale_model
from locale_train import digest
from scale_eval import load,score
from scale_mode import predict


def encode(s,index):
    seq=array("H",(index.get(c,1) for c in s))
    if sys.byteorder!="little":
        seq.byteswap()
    return seq.tobytes()


def training_matches(args, queries, index, manifest):
    original=(args.root/"data/train.txt").read_text().splitlines()
    found={encode(s,index) for s in original}&queries
    for lang,m in manifest["languages"].items():
        for source in ("web","command"):
            path=args.data/f"{lang}.{source}.u16"
            if digest(path)!=m[source]["sha256"]:
                raise ValueError("Training stream differs")
            data=path.read_bytes()
            stream=torch.frombuffer(bytearray(data),dtype=torch.int16)
            ends=(stream==0).nonzero().flatten().tolist()
            if ends[0]!=0 or ends[-1]!=len(stream)-1:
                raise ValueError("Unrecognized line boundaries")
            for a,b in zip(ends,ends[1:]):
                row=data[(a+1)*2:b*2]
                if row in queries:
                    found.add(row)
    return found


def bootstrap(rows,ids):
    langs=sorted(next(iter(rows.values()))[0])
    n=len(ids)
    sample=torch.randint(n,(2000,n),generator=torch.Generator().manual_seed(230))
    freq=torch.zeros(sample.shape,dtype=torch.float64)
    freq.scatter_add_(1,sample,torch.ones_like(sample,dtype=torch.float64))
    metrics,boot={},{}
    length=None
    for arm,records in rows.items():
        v=torch.tensor([[record[l] for l in langs] for record in records],dtype=torch.float64)
        if length is None:
            length=v[0,:,:,0]
        if (v[:,:,:,0]!=length).any():
            raise ValueError("Misaligned lengths")
        h=v[:,:,:,2].mean(0)
        by=100*v[:,:,:,2].sum(2)/length.sum(1)
        metrics[arm]=dict(top3_percent=float(by.mean()),top3_by_seed=by.mean(1).tolist(),
            top3_by_language=dict(zip(langs,by.mean(0).tolist())),
            top1_percent=float(100*(v[:,:,:,1].sum(2)/length.sum(1)).mean()),
            bos_top3_percent=float(100*v[:,:,:,3].mean()))
        boot[arm]=100*((freq@h.T)/(freq@length.T)).mean(1)
    contrasts={}
    for a,b in (("mixed","web"),("web","parent"),("command_mode","mixed"),("command_mode","command_count")):
        d=boot[a]-boot[b]
        contrasts[a+"_minus_"+b]=dict(pp=metrics[a]["top3_percent"]-metrics[b]["top3_percent"],
                                       ci95=d.quantile(d.new_tensor([.025,.975])).tolist())
    return dict(aligned_ids=n,positions=int(length.sum()),metrics=metrics,contrasts=contrasts)


@torch.inference_mode()
def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("project","root","data","imagine","archive"):
        cli.add_argument("--"+k,type=Path,required=True)
    cli.add_argument("--step",type=int,required=True)
    a=cli.parse_args()
    torch.set_num_threads(3)
    sys.path.insert(0,str(a.root.resolve()))
    from prepare_data import clean
    from prepare_massive import SOURCE_SHA256,LOCALES
    import tarfile
    res=a.project/"results"
    plan=load(res/"scale_protocol.json")
    proto=res/"scale_imagine_protocol.json"
    spec=load(proto)
    if digest(a.imagine)!=spec["archive_sha256"] or digest(a.archive)!=SOURCE_SHA256:
        raise ValueError("External corpus fingerprint mismatch")
    if digest(a.data/"manifest.json")!=plan["data_manifest_sha256"]:
        raise ValueError("Training corpus mismatch")
    manifest=load(a.data/"manifest.json")
    vocab=load(a.root/"data/vocab.json")
    index={c:i for i,c in enumerate(vocab)}
    if digest(a.root/"data/vocab.json")!=manifest["vocabulary_sha256"]:
        raise ValueError("Wrong inventory")
    aligned={}
    with ZipFile(a.imagine) as z:
        for lang,tag in spec["languages"].items():
            raw=json.loads(z.read(f"imagine/{tag}/imagine_test.json"))
            aligned[lang]={r["id"]:clean(r["text"]) for r in raw}
            if len(raw)!=len(aligned[lang]):
                raise ValueError("Repeated source ID")
    ids=list(aligned["en"])
    if len(ids)!=566 or any(set(v)!=set(ids) for v in aligned.values()):
        raise ValueError("Changed Imagine alignment")
    keys={l:{i:encode(t,index) for i,t in v.items()} for l,v in aligned.items()}
    matches=training_matches(a,{s for v in keys.values() for s in v.values()},index,manifest)
    kept=[];reasons=Counter()
    seen={l:set() for l in aligned}
    for i in ids:
        if any(not 1<=len(v[i])<=512 for v in aligned.values()):
            reasons["invalid_length"]+=1
        elif any(v[i] in matches for v in keys.values()):
            reasons["training_match"]+=1
        elif any(v[i] in seen[l] for l,v in keys.items()):
            reasons["repeated_translation"]+=1
        else:
            kept.append(i)
            for l,v in keys.items():
                seen[l].add(v[i])
    texts={l:[v[i] for i in kept] for l,v in aligned.items()}
    shared=Lexicon((a.root/"data/train.txt").read_text(),vocab)
    domains={}
    with tarfile.open(a.archive) as tar:
        for l in texts:
            with tar.extractfile(f"1.0/data/{LOCALES[l]}.jsonl") as f:
                raw=[json.loads(r) for r in f]
            utterances={int(r["id"]):clean(r["utt"]) for r in raw if r["partition"]=="train"}
            domains[l]=Lexicon("\n"+"\n".join(utterances[i] for i in manifest["command_train_aligned_ids"])+"\n",vocab)
    out=res/"scale"
    freeze=out/f"mode_frozen_{a.step}.json"
    weight=load(freeze)["neural_weight"]
    rows={arm:[] for arm in ("parent","web","mixed","command_mode","command_count")}
    rows["command_count"].append({l:score(t,l,domains[l],vocab,index,None) for l,t in texts.items()})
    for arm in ("parent","web","mixed"):
        for seed in plan["seeds"]:
            if arm=="parent":
                ck=a.project/f"checkpoints/locale/seed_{seed}.pt"
                expected=plan["parent_sha256"][str(seed)]
            else:
                ck=a.project/f"checkpoints/scale/{arm}_{seed}/{a.step}.pt"
                m=load(ck.with_suffix(".json"))
                if (m["protocol_sha256"]!=digest(res/"scale_protocol.json") or
                        (m["arm"],m["seed"],m["additional_steps"])!=(arm,seed,a.step)):
                    raise ValueError("Wrong model provenance")
                expected=m["checkpoint_sha256"]
            if digest(ck)!=expected:
                raise ValueError("Weight hash mismatch")
            model=load_locale_model(a.root,ck)
            rows[arm].append({l:score(t,l,shared,vocab,index,model) for l,t in texts.items()})
            if arm=="mixed":
                rows["command_mode"].append({l:predict(t,l,domains[l],model,vocab,[weight])[weight] for l,t in texts.items()})
            print(arm,seed,flush=True)
    summary=bootstrap(rows,kept)
    summary.update(step=a.step,source_ids=len(ids),languages=list(texts),exclusions=dict(reasons),
                   protocol_sha256=digest(proto),mode_freeze_sha256=digest(freeze),command_mode_weight=weight)
    write_json(out/f"imagine_rows_{a.step}.json",dict(ids=kept,rows=rows))
    atomic_save(out/f"imagine_summary_{a.step}.json",summary)


if __name__=="__main__":
    main()
