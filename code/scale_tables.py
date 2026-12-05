"""Create the report extracts and learning curve from completed matched evaluations."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def read(path):
    return json.loads(path.read_text())


def stage_text(summary):
    stage=summary["stage"]
    step=summary["additional_steps"]
    data=summary["datasets"]
    label="development" if stage=="dev" else "test"
    m=data["massive"]
    metrics=m["metrics"]
    delta=m["contrasts"]["mixed_minus_web"]
    lo,hi=delta["ci95"]
    unit=10*delta["percentage_points"]
    return (r"\textbf{Changing the training data.} " +
        f"After {step:,} additional updates per model, the three-seed mean top-three coverage on "
        f"{m['aligned_ids']:,} aligned MASSIVE {label} IDs was {metrics['parent']['top3_percent']:.2f}\\% "
        f"before continuation, {metrics['web']['top3_percent']:.2f}\\% with fresh web text, and "
        f"{metrics['mixed']['top3_percent']:.2f}\\% with the web/command mixture. "
        f"The mixed model produced {abs(unit):.1f} {'fewer' if unit>=0 else 'more'} full-grid visits per 1,000 characters "
        f"than web-only training under the replay rule (mixed minus web coverage {delta['percentage_points']:+.2f} "
        f"percentage points, paired 95\\% interval [{lo:+.2f}, {hi:+.2f}]). "
        f"On FLORES {label}, the two continuations reached {data['flores']['metrics']['web']['top3_percent']:.2f}\\% "
        f"and {data['flores']['metrics']['mixed']['top3_percent']:.2f}\\%, respectively. "
        f"The command-only 7-gram reached {metrics['command_count']['top3_percent']:.2f}\\% on the command sample. "
        r"Appendix~\ref{app:scale} reports the count baseline, seed variation and learning curves."+"\n")


def chart(devs,path):
    fig,axes=plt.subplots(1,2,figsize=(6.4,2.6),layout="constrained")
    for ax,split,title in zip(axes,("massive","flores"),("Assistant commands","FLORES sentences")):
        metrics=devs[0]["datasets"][split]["metrics"]
        for arm,color,mark in (("web","#245A81","o"),("mixed","#A94A2D","s")):
            x=[1]+[1+d["additional_steps"]/8655 for d in devs]
            series=[metrics["parent"]]+[d["datasets"][split]["metrics"][arm] for d in devs]
            for seed in range(3):
                ax.plot(x,[p["top3_by_seed"][seed] for p in series],color=color,alpha=.30,lw=.6)
            ax.plot(x,[p["top3_percent"] for p in series],marker=mark,color=color,lw=1.7,ms=4,
                    label={"web":"Web","mixed":"Web + commands"}[arm])
        ax.set_title(title,fontsize=10)
        ax.set_xscale("log",base=2)
        ticks=[1,2,5,9,16] if len(devs)>1 else [1,1.25]
        ticks=[x for x in ticks if x<=1+devs[-1]["additional_steps"]/8655]
        ax.set_xticks(ticks,labels=[f"{x:g}" for x in ticks])
        ax.minorticks_off()
        ax.set_xlabel("Total updates / original updates",fontsize=8)
        ax.grid(axis="y",alpha=.2)
        ax.spines[["right","top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    axes[0].set_ylabel("Development top-three hits (%)",fontsize=8)
    axes[0].legend(fontsize=7,frameon=False)
    fig.savefig(path)
    plt.close(fig)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--project",type=Path,required=True)
    args=cli.parse_args()
    result=args.project/"results/scale"
    report=args.project/"report"
    devs=sorted((read(p) for p in result.glob("dev_summary_*.json")),key=lambda d:d["additional_steps"])
    tests=list(result.glob("test_summary_*.json"))
    if not devs or len(tests)>1:
        raise ValueError("Expected completed dev checkpoints and at most one terminal test")
    summary=read(tests[0]) if tests else devs[-1]
    main_result=stage_text(summary)
    modefile=result/"mode_test_summary.json"
    if tests and modefile.exists():
        mode=read(modefile)["datasets"]["massive"]
        main_result+=("In a simulated assistant field with a supplied mode and locale, the development-selected "
            f"command-lexicon mixture reached {mode['metrics']['command_mode']['top3']:.2f}\\% coverage.\n")
    imagines=sorted((read(p) for p in result.glob("imagine_summary_*.json")),key=lambda d:d["step"])
    if imagines:
        aac=imagines[-1]
        stats=aac["metrics"]
        diff=aac["contrasts"]["mixed_minus_web"]["pp"]
        (report/"scale-aac-abstract.tex").write_text(
            f"At {aac['step']:,} additional updates, training on both web text and commands "
            f"{'raised' if diff>=0 else 'lowered'} top-three coverage on an independent eight-language "
            f"set of messages written for augmentative and alternative communication (AAC) research by {abs(diff):.2f} percentage points relative to web text alone.\n")
        main_result+=(f"On a separate eight-language AAC-style message test, after {aac['step']:,} extra updates "
            f"web-only training reached {stats['web']['top3_percent']:.2f}\\% and web/command training "
            f"{stats['mixed']['top3_percent']:.2f}\\% with the same shared lexicon.\n")
    bandit=result/"bandit_summary.json"
    if bandit.exists():
        change=read(bandit)["datasets"]["massive"]["contrasts"]["bandit_minus_ce"]["pp"]
        main_result+=(f"On a separate command development sample, adding a simulated shortlist reward to supervised "
            f"post-training changed coverage by {change:+.2f} points.\n")
    (report/"scale-results.tex").write_text(main_result)
    chart(devs,report/"scale-learning.pdf")
    stage=summary["stage"]
    label="terminal test" if stage=="test" else "development"
    intro=(r"\clearpage\section{Scaling the training data and budget}\label{app:scale}"+"\n"
        "The two arms start from the same locale-conditioned CUDA checkpoint for each of seeds 17, 29 and 43. "
        "Their additional web stream contains 100,000,628 positions including line boundaries. We remove "
        "normalized whole-line matches to the original corpus, evaluation texts and retained training commands, "
        "and deduplicate within each web language. Of 11,514 official MASSIVE training IDs, 9,609 survive "
        "the all-translation overlap and empty-text filter. The two paths isolate replacing a quarter of web windows with command windows. Comparison with the original parent combines new data and additional optimization. Evaluation resets the prefix at each utterance. "
        "All models use the original 4,757-entry vocabulary. The command-only baseline fits a separate "
        "7-gram and word-prefix table for each locale from exactly the retained commands.\n\n"
        "Each update uses 64 windows of 512 targets. Both arms use the same locale and random quantile "
        "per window. The mixed arm takes 16 windows from commands. The optimizer warms from "
        "$10^{-4}$ to $3\\times10^{-4}$ over 512 updates and then decays toward $3\\times10^{-5}$. "
        "The primary comparison uses the last milestone completed by all six models before the operational "
        "cutoff. Development plots include 256 hash-selected command IDs and 398 FLORES IDs. "
        "MASSIVE, FLORES and the York phrases had appeared in earlier experiments. The full command test "
        "comparison additionally drops aligned IDs with any normalized match to an original training line.\n")
    decision_path=result/"early_stop.json"
    if decision_path.exists():
        decision=read(decision_path)
        intro+=("\nTraining stopped early after review of development scores and before terminal test scoring. "
            f"The last complete three-seed comparison was at {decision['endpoint_steps']:,} updates. "
            "The only mixed-model seed evaluated at 129,825 updates improved from 78.34 to 78.68 percent "
            "on command development relative to 69,240 updates. The queued original-corpus control did not run.\n")
    table=[r"\begin{table}[htbp]\centering\small",r"\caption{Top-three coverage (\%) on the "+label+
        r" samples. Neural columns are means across three training seeds. The count column uses only the command training data. "
        r"The final column gives the paired 95\% interval for the mixed-minus-web difference in percentage points.}",
        r"\begin{tabular}{lrrrrr}\toprule Dataset & Parent & Count & Web & Mixed & Difference [95\% interval] \\ \midrule"]
    byseed=[]
    for split,d in summary["datasets"].items():
        m=d["metrics"]; est=d["contrasts"]["mixed_minus_web"]; lo,hi=est["ci95"]
        name={"massive":"MASSIVE","flores":"FLORES","york":"English typing"}[split]
        table.append(name+" & "+" & ".join(f"{m[arm]['top3_percent']:.2f}" for arm in ("parent","command_count","web","mixed"))+
            f" & {est['percentage_points']:+.2f} [{lo:+.2f}, {hi:+.2f}]"+r" \\")
        deltas=[a-b for a,b in zip(m["mixed"]["top3_by_seed"],m["web"]["top3_by_seed"])]
        byseed.append(name+" ("+", ".join(f"{v:+.2f}" for v in deltas)+")")
    table.append(r"\bottomrule\end{tabular}\end{table}")
    appendix=intro+"\n"+"\n".join(table)+"\n\nPaired coverage differences by seed (17, 29, 43) were "+", ".join(byseed)+". Intervals resample whole aligned text IDs and condition on these trained models.\n"
    appendix+=r"\begin{figure}[htbp]\centering\includegraphics[width=.94\linewidth]{scale-learning.pdf}"+ "\n"+r"\caption{Development coverage as training continues. Markers give three-seed means and thin lines show individual seeds. The horizontal axis is the total update count divided by 8,655. The two panels use independent vertical scales.}\end{figure}"+"\n"
    freeze_path=result/f"mode_frozen_{summary['additional_steps']}.json"
    if freeze_path.exists():
        frozen=read(freeze_path)
        best=frozen["neural_weight"]
        appendix+=r"\paragraph{An assistant field with a supplied input mode.} A secondary analysis pairs the adapted Transformer with the locale-specific command lexicon. It was designed after seeing the first seed's early development scores. One common neural weight is selected from $0,0.25,0.5,0.75,1$ by the three-seed MASSIVE development mean, breaking ties toward the cheaper count-only endpoint when available. "
        appendix+=(f"The selected weight was {best:g} (development coverage {frozen['dev_top3_percent'][str(best)]:.2f}\\%). ")
        if tests and modefile.exists():
            domains=read(modefile)["datasets"]
            cm=domains["massive"]["command_mode_differences"]["command_count"]
            lo,hi=cm["ci95"]
            appendix+=(f"On test commands the gain relative to the command 7-gram was {cm['pp']:+.2f} points "
                f"[{lo:+.2f}, {hi:+.2f}]. Applying command mode to general text instead of the shared lexicon "
                f"changed coverage by {domains['flores']['command_mode_differences']['shared_lexicon']['pp']:+.2f} "
                f"points on FLORES and {domains['york']['command_mode_differences']['shared_lexicon']['pp']:+.2f} "
                "on English typing phrases. No mode classifier was trained. ")
        appendix+="\n"
    timing=result/"command_latency_2164.json"
    if timing.exists():
        t=read(timing)
        times=t["median_round_quantiles"]
        appendix+=(r"\paragraph{Command-field decoder timing.} " +
            f"We replayed {t['cases']} development commands ({t['positions']} character decisions) on one M4 Pro CPU "
            f"thread using the seed-17 checkpoint after {t['step']:,} extra updates and neural weight {t['neural_weight']:.2f}. "
            f"The command-only 7-gram took {times['count']['p50_ms']:.3f} ms at the median and "
            f"{times['count']['p95_ms']:.3f} ms at the 95th percentile. The cached command mixture took "
            f"{times['mode']['p50_ms']:.3f} and {times['mode']['p95_ms']:.3f} ms. Across three randomized passes "
            "we report the median of each pass's pooled quantile. All streamed shortlists matched "
            "full-prefix inference. These measurements exclude rendering and human selections.\n")
    sensitivity=result/"test_template_overlap.json"
    if tests and sensitivity.exists():
        groups=read(sensitivity)["strata"]
        appendix+=r"\paragraph{Command wording overlap.} We compare the normalized English text of each test ID with the retained command training texts, using character four-gram Jaccard similarity. Each English ID assigns its ten translations to the same group. " + "\n"
        for level,g in groups.items():
            lo,hi=g["ci95"]
            threshold="at least 0.60" if level=="higher" else "below 0.60"
            appendix+=(f"For {g['aligned_ids']:,} aligned IDs with maximum similarity {threshold}, "
                f"the mixed-minus-web coverage difference was {g['mixed_minus_web_pp']:+.2f} points "
                f"[{lo:+.2f}, {hi:+.2f}]. ")
        appendix+="This lexical diagnostic uses the English source and does not measure semantic novelty.\n"
    if imagines:
        appendix+=r"\paragraph{Transfer to person-to-person messages.} Multilingual Imagine \cite{vertanen2026multilingual} contains crowd-authored utterances written as if using a scanning keyboard. The released English was automatically corrected and the other languages were machine translated. We used the official test split, with no Imagine training or selection. Eight supported languages coincide: Arabic, simplified Chinese, English, French, German, Japanese, Russian and Spanish. "
        first=imagines[0]
        appendix+=(f"Of {first['source_ids']} aligned IDs, {first['aligned_ids']} survived length, exact encoded training-line overlap, "
            f"and within-test duplicate filters, leaving {first['positions']:,} character positions. ")
        for r in imagines:
            d=r["contrasts"]["mixed_minus_web"]
            lo,hi=d["ci95"]
            m=r["metrics"]
            appendix+=(f"At {r['step']:,} additional steps the mixed-minus-web difference was {d['pp']:+.2f} "
                f"points [{lo:+.2f}, {hi:+.2f}]. With the lexicon and weight selected for assistant commands, "
                f"coverage on these messages was {m['command_mode']['top3_percent']:.2f}\\%; the command count model alone "
                f"reached {m['command_count']['top3_percent']:.2f}\\%. ")
        appendix+="These offline comparisons assess text transfer; no participant operated a keyboard in this experiment.\n"
    if bandit.exists():
        post=read(bandit)["datasets"]
        appendix+=r"\paragraph{Reward-based post-training.} Starting from each 34,620-update mixed continuation, we compared supervised fine-tuning (CE) with CE plus a REINFORCE term \cite{williams1992reinforce}. Both updated all model parameters for 512 steps at learning rate $2\times10^{-5}$ on the same 16,384 command-training prefixes per seed. We drew four independent ordered three-character lists without replacement from the shared-lexicon mixture. A list earned one unit of reward when it contained the observed target, with the other three draws providing a leave-one-out baseline. We weighted the policy loss by 0.5. The next prefix was supplied by the corpus. At evaluation, all methods displayed the deterministic top three. "
        for split,label in (("massive","512 previously unscored aligned command development IDs"),("flores","398 FLORES development IDs")):
            d=post[split]
            m=d["metrics"]
            dx=d["contrasts"]["bandit_minus_ce"]
            lo,hi=dx["ci95"]
            appendix+=(f"On {label}, parent, CE and CE+reward coverage was {m['parent']['top3_percent']:.2f}, "
                f"{m['ce']['top3_percent']:.2f} and {m['bandit']['top3_percent']:.2f}\\%, respectively "
                f"(reward increment {dx['pp']:+.2f} points [{lo:+.2f}, {hi:+.2f}]). ")
        appendix+="The binary reward models shortlist membership; it contains no human preference, correction-time or eye-movement signal.\n"
    control=result/"control_summary.json"
    if control.exists():
        data=read(control)["datasets"]
        appendix+=r"\paragraph{Matched web-corpus control.} At exactly 8,655 additional updates, we compare the original per-locale CC-100 lines with the larger fresh corpus, holding learning-rate schedule, window construction and command mixture constant. "
        for split,label in (("massive","MASSIVE"),("flores","FLORES")):
            m=data[split]["top3_percent"]
            appendix+=(f"On {label} development, changing the web corpus from original to fresh moved "
                f"coverage from {m['orig_web']:.2f} to {m['fresh_web']:.2f}\\% for web-only training "
                f"and from {m['orig_mixed']:.2f} to {m['fresh_mixed']:.2f}\\% with command mixing. ")
        appendix+="The corpus contrast includes differences in diversity, filtering and size.\n"
    (report/"scale-appendix.tex").write_text(appendix)


if __name__=="__main__":
    main()
