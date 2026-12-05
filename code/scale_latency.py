"""Time the already-fitted command-field operating point on a fixed subset of development commands."""
import argparse
import hashlib
import platform
import random
import time
from statistics import median
from pathlib import Path

import torch

from cached_replay import StreamingTransformer
from fullbudget_train import atomic_save
from hybrid import Lexicon, mix
from locale_eval import tagged_probs
from locale_model import LOCALE_IDS, load_locale_model
from locale_train import digest
from replay import percentiles
from scale_eval import corpora, load


@torch.inference_mode()
def main():
    c=argparse.ArgumentParser(description=__doc__)
    for key in ("project","root","archive","phrases"):
        c.add_argument("--"+key,type=Path,required=True)
    c.add_argument("--step",type=int,required=True)
    a=c.parse_args()
    a.stage="dev"
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    folder=a.project/"results/scale"
    freeze=folder/f"mode_frozen_{a.step}.json"
    weight=load(freeze)["neural_weight"]
    ck=a.project/f"checkpoints/scale/mixed_17/{a.step}.pt"
    if digest(ck)!=load(ck.with_suffix(".json"))["checkpoint_sha256"]:
        raise ValueError("Wrong latency model")
    model=load_locale_model(a.root,ck)
    vocab=load(a.root/"data/vocab.json")
    index={c:i for i,c in enumerate(vocab)}
    views,domain=corpora(a,load(a.project/"results/scale_data_manifest.json"),(a.root/"data/train.txt").read_text())
    ids,rows=views["massive"]
    selection=sorted(range(len(ids)),key=lambda i:hashlib.sha256(f"cs230-command-latency:{ids[i]}".encode()).digest())[:5]
    warm,*timed=selection
    caches={lang:StreamingTransformer(model.base,index,model.locale.weight[tag]) for lang,tag in LOCALE_IDS.items()}
    lex={lang:Lexicon(domain[lang],vocab) for lang in rows}

    def suggest(lang,prefix,neural_weight):
        lexical,_=lex[lang].prefix(prefix)
        if neural_weight:
            logits=caches[lang].advance(prefix)
            logits[:2]=-torch.inf
            lexical=mix(lexical,logits.softmax(-1),neural_weight)
        return lexical.topk(3).indices.tolist()

    mismatch=0
    cases=[(l,i) for l in rows for i in timed]
    for lang,i in cases:
        t=rows[lang][i]
        nn=tagged_probs(model,[t],[0],[len(t)],index,LOCALE_IDS[lang])
        ng=torch.empty_like(nn)
        lex[lang].sentence(t,ng,torch.empty((len(t),4)))
        expected=mix(ng,nn,weight).topk(3).indices.tolist()
        caches[lang].reset()
        for j in range(len(t)):
            mismatch+=set(suggest(lang,t[:j],weight))!=set(expected[j])
    if mismatch:
        raise ValueError(f"{mismatch} streamed top-three sets differ from full-prefix scoring")
    for lang in rows:
        caches[lang].reset()
        for j in range(len(rows[lang][warm])):
            suggest(lang,rows[lang][warm][:j],weight)
    rounds=[]
    for rep in range(3):
        rng=random.Random(23077+rep)
        order=cases.copy()
        rng.shuffle(order)
        timings={"count":[],"mode":[]}
        for lang,i in order:
            methods=list(timings)
            rng.shuffle(methods)
            for method in methods:
                caches[lang].reset()
                w=weight if method=="mode" else 0.
                t=rows[lang][i]
                for j in range(len(t)):
                    prefix=t[:j]
                    start=time.perf_counter_ns()
                    suggest(lang,prefix,w)
                    timings[method].append(time.perf_counter_ns()-start)
        rounds.append({name:percentiles(times) for name,times in timings.items()})
    metrics={name:{q:median(rep[name][q] for rep in rounds) for q in ("p50_ms","p95_ms")} for name in rounds[0]}
    atomic_save(folder/f"command_latency_{a.step}.json",dict(step=a.step,seed=17,neural_weight=weight,
        weight_freeze_sha256=digest(freeze),model_sha256=digest(ck),torch=str(torch.__version__),
        platform=platform.platform(),device="Mac CPU, one PyTorch thread",cases=len(cases),
        aligned_ids=[ids[i] for i in timed],warmup_id=ids[warm],positions=sum(len(rows[l][i]) for l,i in cases),
        shortlist_set_mismatches=mismatch,rounds=rounds,median_round_quantiles=metrics))


if __name__=="__main__":
    main()
