"""Build the 30-by-20-inch CS230 research poster and its five-minute speaking guide.

Run from any directory: python build_poster.py
Requires reportlab. Input measurements are resolved relative to this file.
"""
import argparse
import json
import math
from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
W, H = 30 * 72, 20 * 72
INK = "#152E32"
TEAL = "#006F6B"
PALE = "#DDEFE8"
STONE = "#FBFAF5"
MUTED = "#486165"
RULE = "#C5D5CE"
AMBER = "#A64F21"
WHITE = "#FFFFFF"
LANGS = {"ar": "Arabic", "de": "German", "en": "English", "es": "Spanish",
         "fr": "French", "hi": "Hindi", "ja": "Japanese", "ko": "Korean",
         "ru": "Russian", "zh-Hans": "Simplified Chinese"}


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fonts():
    # Embed fonts when available and keep standard PDF faces as portable fallbacks.
    available = [
        (Path("/System/Library/Fonts/Supplemental"),
         ("Arial.ttf", "Arial Bold.ttf", "Georgia.ttf")),
        (Path("/usr/share/fonts/truetype/liberation2"),
         ("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf", "LiberationSerif-Regular.ttf")),
        (Path("/usr/share/fonts/truetype/dejavu"),
         ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "DejaVuSerif.ttf")),
    ]
    for root, names in available:
        if all((root / name).is_file() for name in names):
            for alias, filename in zip(("Body", "Bold", "Serif"), names):
                pdfmetrics.registerFont(TTFont(alias, str(root / filename)))
            return "Body", "Bold", "Serif"
    return "Helvetica", "Helvetica-Bold", "Times-Roman"


BODY, BOLD, SERIF = fonts()


class Page:
    def __init__(self, output):
        self.pdf = Canvas(str(output), pagesize=(W, H), pageCompression=1)
        self.pdf.setTitle("Three Guesses, Ten Languages")
        self.pdf.setSubject("CS230 final project poster on multilingual next-character prediction")
        self.pdf.setAuthor("Taoyang Jia")
        self.rect(0, 0, W, H, STONE)

    def rect(self, x, y, w, h, fill, radius=0):
        self.pdf.setFillColor(HexColor(fill))
        if radius:
            self.pdf.roundRect(x, H - y - h, w, h, radius, fill=1, stroke=0)
        else:
            self.pdf.rect(x, H - y - h, w, h, fill=1, stroke=0)

    def line(self, x1, y1, x2, y2, color=RULE, weight=1.4):
        self.pdf.setStrokeColor(HexColor(color))
        self.pdf.setLineWidth(weight)
        self.pdf.line(x1, H-y1, x2, H-y2)

    def text(self, x, baseline, value, size=26, face=BODY, color=INK, align="left"):
        self.pdf.setFont(face, size)
        self.pdf.setFillColor(HexColor(color))
        draw = {"left": self.pdf.drawString, "right": self.pdf.drawRightString,
                "center": self.pdf.drawCentredString}[align]
        draw(x, H - baseline, str(value))

    def para(self, x, y, value, width, size=25, leading=31, color=INK, face=BODY):
        lines = simpleSplit(value, face, size, width)
        for i, s in enumerate(lines):
            self.text(x, y + i * leading, s, size, face, color)
        return y + len(lines) * leading

    def done(self):
        self.pdf.showPage()
        self.pdf.save()


DOMAINS = (
    ("flores_devtest", "FLORES-200", "10 languages · parallel sentences"),
    ("massive", "MASSIVE", "10 languages · assistant commands"),
    ("english_typing", "English typing", "500 published typing phrases"),
)


def tick_range(values):
    lo = min(0, min(values))
    hi = max(0, max(values))
    span = max(hi - lo, 0.1)
    exponent = 10 ** math.floor(math.log10(span / 4))
    step = next(mult * exponent for mult in (1, 2, 2.5, 5, 10) if mult * exponent >= span / 4)
    first = math.floor((lo - 0.035*span) / step)
    last = math.ceil((hi + 0.035*span) / step)
    return [i*step for i in range(first, last+1)]


def chart(p, data):
    x, right = 70, 1090
    p.text(x, 292, "What does the keyboard language add?", 42, SERIF)
    y = p.para(x, 338,
               "Both models mix a Transformer (75%) and a 7-gram (25%). One Transformer also "
               "receives the keyboard’s language setting at every position.",
               right-x, size=25, leading=32)
    assert y <= 405, "Locale introduction overlaps chart"
    p.text(x, 442, "Top-three misses avoided per 1,000 characters", 29, BOLD, TEAL)
    p.text(x, 482, "Dots show the three-seed mean. Bars show paired 95% text intervals.", 23)
    rows = data["domains"]
    ticks = tick_range([v for d in rows for v in (d["lo"],d["hi"],d["gain"])])
    start, end = 400, 865
    def pos(v):
        return start + (v-ticks[0])*(end-start)/(ticks[-1]-ticks[0])
    chart_top, chart_bottom = 552, 771
    p.text(x, 535, "EVALUATION TEXT", 17, BOLD, MUTED)
    p.text(right, 535, "MEAN [95% CI]", 17, BOLD, MUTED, "right")
    for t in ticks:
        xt = pos(t)
        p.line(xt, chart_top, xt, chart_bottom, MUTED if t==0 else RULE, 2 if t==0 else 1)
        p.text(xt, chart_bottom+30, f"{t:g}", 19, BODY, MUTED, "center")
    for i,d in enumerate(rows):
        y = 580 + i*80
        p.text(x, y, d["label"], 26, BOLD)
        p.text(x, y+28, d["context"], 20, BODY, MUTED)
        center = pos(d["gain"])
        xlo,xhi=pos(d["lo"]),pos(d["hi"])
        p.line(xlo, y+2, xhi, y+2, TEAL, 3.5)
        for xx in (xlo,xhi):
            p.line(xx,y-6,xx,y+10,TEAL,2)
        p.pdf.setFillColor(HexColor(TEAL))
        p.pdf.circle(center, H-(y+2), 6, fill=1, stroke=0)
        p.text(right, y+8, f"{d['gain']:+.2f}", 29, BOLD, TEAL if d["gain"]>=0 else AMBER, "right")
        p.text(right, y+34, f"[{d['lo']:+.2f}, {d['hi']:+.2f}]", 18, BODY, MUTED, "right")
    p.text(x, 840, "Positive values mean the mixture misses less often with the keyboard language.", 21, BODY, MUTED)


def first_character_panel(p, data):
    x, right = 70, 1090
    p.line(x, 877, right, 877)
    p.text(x, 940, "At the first keystroke", 41, SERIF)
    y = p.para(x, 980,
               "First-character top-three hit rate. The start-count control offers the three "
               "most frequent starting characters in training text of the selected language.",
               right-x, size=23, leading=30)
    assert y <= 1050
    centers=(573,823,1080)
    p.text(x, 1083, "EVALUATION TEXT", 17, BOLD, MUTED)
    for col,h in zip(centers,("UNTAGGED","START COUNTS","TAGGED")):
        p.text(col,1083,h,17,BOLD,MUTED,"right")
    p.line(x,1097,right,1097,MUTED,1.5)
    for i,d in enumerate(data["domains"]):
        yy=1131+i*43
        p.text(x,yy,d["label"],23,BODY)
        keys=("native_bos","count_bos","tagged_bos")
        best=max(round(d[key]*100,1) for key in keys)
        for xx,key in zip(centers,keys):
            leading=round(d[key]*100,1)==best
            p.text(xx, yy, f"{d[key]:.1%}", 24, BOLD if leading else BODY, TEAL if leading else INK, "right")
    p.line(x,1238,right,1238)
    y=p.para(x,1280,
           "Three matched CUDA pairs saw 283.6M targets per model. Each tagged arm added 2,560 weights. "
           f"On nine non-English MASSIVE locales, the correct setting gave {direction(data['correct_tag_gain'])} "
           "relative to forcing the English tag.",
           right-x, size=23, leading=29)
    assert y <= 1372, "Training detail exceeds poster body"


def keyboard_example(p, data, probe):
    x, right = 1164, 2090
    p.text(x,292,"A request for water",42,SERIF)
    p.text(x,336,"In this interface, a miss opens the full character grid.",24)
    p.rect(x,367,right-x,258,INK,12)
    p.text(x+32,411,"TEXT ENTERED",17,BOLD,"#ACD7C7")
    p.text(x+32,473,"Can I have some wa",47,SERIF,WHITE)
    caret=x+35+pdfmetrics.stringWidth("Can I have some wa",SERIF,47)
    p.line(caret,434,caret,476,"#A5DBC8",3)
    p.text(right-31,466,"Next character: t",23,BODY,"#DDEFE8","right")
    example=next(v for v in probe["languages"]["en"]["examples"] if v["message"]=="Can I have some water?")
    row=next(v for v in example["positions"] if v["prefix"]=="Can I have some wa")
    assert row["target"]=="t"
    for i,(model,label) in enumerate((("ngram","7-gram"),("cascade","Cascade"))):
        yy=528+i*60
        p.text(x+32,yy,label,24,BOLD,WHITE)
        for j,char in enumerate(row["candidates"][model]):
            xx=x+285+j*120
            hit=char==row["target"]
            p.rect(xx,yy-32,98,46,"#B6E7CB" if hit else "#324D4F",7)
            p.text(xx+49, yy, char, 30, BOLD, INK if hit else WHITE,"center")
        in_set=row["target"] in row["candidates"][model]
        p.text(right-31,yy,"Available" if in_set else "Open grid",22,BOLD,"#B6E7CB" if in_set else "#E3DBCA","right")
    assert row["target"] not in row["candidates"]["ngram"] and row["target"] in row["candidates"]["cascade"]
    y=p.para(x,669,
             f"In the original untagged study, the cascade avoided {data['flores_gain']:.1f} "
             f"misses per 1,000 English FLORES characters versus the 7-gram. On the typing "
             f"phrases it avoided {data['typing_gain']:.1f}, and it missed all {data['typing_n']} first characters.",
             right-x,size=23,leading=30)
    assert y <= 778


def latency(p, data):
    x,right=1164,2090
    p.line(x,803,right,803)
    p.text(x,865,"What did a skipped call save?",41,SERIF)
    y=p.para(x,905,
             "Original untagged systems. FLORES error and calls average ten languages. "
             "Cached response times come from the M4 Pro CPU replay.",
             right-x,size=23,leading=29)
    assert y <= 971
    heads=("METHOD","TOP-3 ERROR","NEURAL CALLS","p50 (ms)","p95 (ms)")
    cols=(x,1579,1768,1919,right)
    for i,(xx,h) in enumerate(zip(cols,heads)):
        p.text(xx,1006,h,17,BOLD,MUTED,"left" if i==0 else "right")
    p.line(x,1021,right,1021,MUTED,1.5)
    for i,m in enumerate(data["timed"]):
        yy=1057+i*41
        if m["key"]=="cascade":p.rect(x-8,yy-30,right-x+16,40,PALE,3)
        face=BOLD if m["key"]=="cascade" else BODY
        color=TEAL if m["key"]=="cascade" else INK
        p.text(x,yy,m["label"],23,face,color)
        calls=f"{m['calls']:.1%}" if 0<m["calls"]<1 else f"{m['calls']:.0%}"
        for xx,value in zip(cols[1:],(f"{m['error']:.2%}",calls,f"{m['p50']:.2f}",f"{m['p95']:.2f}")):
            p.text(xx,yy,value,23,face,color,"right")
    y=p.para(x,1247,
            f"The cascade processed {data['cache_fraction']:.1%} of input positions because skipped "
            "characters entered the cache on its next call. The fixed mixture had a lower "
            "95th-percentile delay across all three timing passes.",
            right-x,size=23,leading=29)
    assert y<=1369


def build(data, probe, output):
    p=Page(output)
    p.rect(0,0,W,13,TEAL)
    p.text(70,67,"STANFORD UNIVERSITY   /   CS230 DEEP LEARNING",20,BOLD,TEAL)
    p.text(70,153,"Three Guesses, Ten Languages",84,SERIF)
    p.text(72,211,"Multilingual character prediction with keyboard locale and selective neural inference",32)
    p.text(2090,110,"Taoyang Jia",32,BOLD,INK,"right")
    p.text(2090,148,"toberjia@stanford.edu",23,BODY,MUTED,"right")
    p.line(70,238,2090,238,MUTED,1.6)
    p.line(1127,279,1127,1346,RULE,1.3)
    chart(p,data)
    first_character_panel(p,data)
    keyboard_example(p,data,probe)
    latency(p,data)
    p.line(70,1377,2090,1377,MUTED,1.6)
    p.text(70,1411,"Data   CC-100 · FLORES-200 · MASSIVE (FitzGerald et al., 2023) · English typing phrases (MacKenzie & Soukoreff, 2003)",19,BODY,MUTED)
    p.done()


def direction(effect):
    """Give a signed improvement a readable unit and direction."""
    return f"{abs(effect):.2f} {'fewer' if effect >= 0 else 'more'} misses per 1,000 characters"


def speaking_guide(data):
    flores, commands, phrases = data["domains"]
    timed={r["key"]:r for r in data["timed"]}
    fixed,cascade=timed["fixed"],timed["cascade"]
    bos = commands["bos_increment"]
    return f"""# Five-minute poster presentation

## 0:00–0:45 · Walk through one keystroke

Begin at the request for water. Before entering the next “t”, the 7-gram suggests “s”, “y” and “r”. The original cascade suggests “s”, “t” and “y”. Under the illustrated keyboard rule, a correct suggestion keeps the user in the three-choice interface. We score a potential visit to the full grid each time the target is absent. Actual typing speed would require observing people using the interface.

## 0:45–1:30 · Explain the language setting

At the beginning of a message there is no typed prefix. Without a language setting, the model must offer the same three starting characters across all ten languages. A multilingual keyboard can already know its selected language. We gave one shared Transformer a zero-initialized, learned 256-dimensional vector for each of ten locales. We reconstructed the source language for each CC-100 training line using the original shuffle and checked the per-language line and character counts. Each tagged model and its untagged counterpart shared the initial backbone, input windows, random seed and 8,655 optimizer updates on the same GPU. We evaluated three seed pairs. The primary comparison uses the frozen 75% neural and 25% count mixture in both arms.

## 1:30–2:40 · Compare three text-entry settings

Read the chart from top to bottom. All intervals use the signed chart axis, where positive means the tagged model makes fewer misses. On FLORES-200, giving the mixture the selected language yielded {direction(flores['gain'])}, with a paired 95% text interval of [{flores['lo']:.2f}, {flores['hi']:.2f}]. That test contains {flores['n']:,} aligned IDs in {flores['nlang']} languages. On the independently held-out MASSIVE virtual-assistant utterances, the result was {direction(commands['gain'])} [{commands['lo']:.2f}, {commands['hi']:.2f}] across {commands['n']:,} aligned IDs in {commands['nlang']} languages. The English typing study covered {phrases['n']:,} phrases and gave {direction(phrases['gain'])} [{phrases['lo']:.2f}, {phrases['hi']:.2f}].

The MASSIVE comparison retains aligned IDs with no exact training-line match in any of the ten locales. All three effects compare the same pair of systems within each text. The chart averages effects over the three matched seeds. For multilingual test sets, each language has equal weight. Bootstrap intervals resample texts together across systems and fitted seed pairs. They reflect text sampling at those fitted weights. MASSIVE contains virtual-assistant utterance text. We evaluated those text sequences offline.

## 2:40–3:30 · Test a simpler first-character explanation

For the first position, count how often each character begins the training lines of the known language. Offer its three most frequent starts there and use the untagged system afterwards. On MASSIVE the first-character hit rates were {commands['native_bos']:.1%} untagged, {commands['count_bos']:.1%} with start counts and {commands['tagged_bos']:.1%} with the tagged mixture. Across all MASSIVE positions, the tagged mixture produced {direction(bos['mean'])} relative to this count-corrected system, with interval [{bos['paired_text_ci95'][0]:.2f}, {bos['paired_text_ci95'][1]:.2f}]. On MASSIVE characters after the first five targets, the tagged-versus-untagged effect was {direction(commands['later_gain'])}. Use these contrasts to explain where the observed change arises.

## 3:30–4:30 · Compare coverage and response time

Return to the original routing experiment on the right. The fixed mixture missed {fixed['error']:.2%} of FLORES targets. The cascade missed {cascade['error']:.2%} and used the neural model on {cascade['calls']:.1%} of positions averaged across languages. The separate full-budget study obtained mean cascade error {data['full_error']:.2%} with a between-seed sample SD of {data['full_sd']*100:.3f} percentage points.

In batch-one cached replay on 4,279 dev keystrokes, the fixed mixture had median/p95 latency {fixed['p50']:.2f}/{fixed['p95']:.2f} ms. The cascade had {cascade['p50']:.2f}/{cascade['p95']:.2f} ms. When its next call catches up on intervening characters, it has to process {data['cache_fraction']:.1%} of the input positions. These times apply to the original untagged checkpoints on one M4 Pro CPU thread. Use your own judgment to explain how the worst waits and extra grid selections would matter in this interface.

## 4:30–5:00 · Give your deployment choice

On the nine non-English command locales, we also ran the same learned weights with the English tag. The correct setting yielded {direction(data['correct_tag_gain'])} relative to forcing English. This tests a known wrong choice at inference time. Revisit the language selector. Describe an interface you would try with a user and how you would handle an incorrect language setting or a switch mid-message. State what you would measure beyond these offline shortlist and decoder timings.
"""


def load_measurements(result_dir):
    summary=json_file(result_dir/"locale_eval_summary.json")
    prior=json_file(result_dir/"locale_training_protocol.json")
    assert prior["seeds"]==[17,29,43] and prior["added_parameters"]==2560
    assert prior["budget"]["targets_per_seed"]==283607040
    primary="tagged_fixed_vs_untagged_fixed"
    rows=[]
    for split,label,context in DOMAINS:
        sample=summary["datasets"][split]
        all_positions=sample["strata"]["all"]
        first=sample["strata"]["bos"]["methods"]
        diff=all_positions["contrasts"][primary]
        untag=all_positions["methods"]["untagged_fixed"]["mean"]
        tag=all_positions["methods"]["tagged_fixed"]["mean"]
        gain=diff["mean"]
        assert math.isclose(gain,1000*(untag-tag),abs_tol=1e-8)
        lo,hi=diff["paired_text_ci95"]
        assert lo<=hi and all(math.isfinite(val) for val in (gain,lo,hi))
        counts=sample["n_aligned_ids"]
        nlang=len(sample["languages"])
        native_bos=1-first["untagged_fixed"]["mean"]
        count_bos=1-first["bos_only_fixed"]["mean"]
        tagged_bos=1-first["tagged_fixed"]["mean"]
        assert all(0<=v<=1 for v in (native_bos,count_bos,tagged_bos))
        rows.append(dict(label=label,context=context,gain=gain,lo=lo,hi=hi,n=counts,nlang=nlang,
                         native_bos=native_bos,count_bos=count_bos,tagged_bos=tagged_bos,
                         later_gain=sample["strata"]["later"]["contrasts"][primary]["mean"],
                         bos_increment=all_positions["contrasts"]["tagged_fixed_vs_bos_only_fixed"]))
    mismatch=summary["datasets"]["massive_wrong_locale_nonenglish"]["strata"]["all"]
    correct_tag_gain=mismatch["contrasts"]["tagged_fixed_vs_english_tag_fixed"]["mean"]
    assert [d["nlang"] for d in rows]==[10,10,1] and rows[0]["n"]==1012 and rows[2]["n"]==500

    evidence=json_file(result_dir/"evidence.json")
    timing=json_file(result_dir/"cached_replay.json")
    transfer=json_file(result_dir/"typing_transfer.json")
    rep=json_file(result_dir/"fullbudget_eval_summary.json")["replica_top3_error"]["flores_devtest"]["cascade"]
    assert len(timing["rounds"])==3 and all(r["fixed"]["p95_ms"]<r["cascade"]["p95_ms"] for r in timing["rounds"])
    cache=timing["methods"]["cascade"]
    cache_fraction=cache["transformer_input_positions"]/cache["positions"]
    timed=[]
    for key,label in (("ngram","7-gram + prefix"),("transformer","Transformer"),("fixed","Fixed mixture"),("cascade","Cascade")):
        method=evidence["methods"][key]
        measured=timing["methods"][key]
        timed.append(dict(key=key,label=label,error=method["macro_top3_error"],
                          calls=method["macro_neural_call_rate"],p50=measured["p50_ms"],p95=measured["p95_ms"]))
    assert transfer["strata"]["phrase_initial"]["methods"]["cascade"]["hits3"]==0
    return dict(domains=rows,timed=timed,cache_fraction=cache_fraction,correct_tag_gain=correct_tag_gain,
                full_error=rep["mean"],full_sd=rep["sample_sd"],
                flores_gain=evidence["comparisons"]["cascade_vs_ngram"]["languages"]["en"]["fewer_fallbacks_per_1000"],
                typing_gain=transfer["overall"]["comparisons"]["cascade_vs_ngram"]["fewer_misses_per_1000"],
                typing_n=transfer["dataset"]["primary_phrases"])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results",type=Path,default=PROJECT/"results")
    parser.add_argument("--output",type=Path,default=HERE/"poster.pdf")
    parser.add_argument("--guide",type=Path,default=HERE/"speaking-guide.md")
    args=parser.parse_args()
    data=load_measurements(args.results)
    build(data,json_file(args.results/"everyday_final.json"),args.output)
    args.guide.write_text(speaking_guide(data),encoding="utf-8")


if __name__=="__main__":
    main()
