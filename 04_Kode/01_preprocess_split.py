"""Python 3.11+, standard library. Run from any directory."""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import combinations
import csv, hashlib, json, random, re, unicodedata, sys

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "03_Dataset/train.csv"
OUT = ROOT / "03_Dataset/splits_145"
SEED = 42
PARTS = ("train","validation","test")
SHA = "013813fc408fae24cb5157fa4555721c325287f8020ac10b9bafc61b7190ef65"
# Keep translations and close equivalents in one partition.
ALIASES = {"cloud computing":"komputasi awan","cybersecurity":"keamanan siber",
           "keamanan internet":"keamanan siber","e-commerce":"perdagangan elektronik",
           "digitalisasi pendidikan":"peran teknologi dalam pendidikan",
           "Sejarah Pemetaan Kartografi Dunia":"Kartografi Pemetaan Bumi"}

def clean(s):
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[\u200b\ufeff\u00ad]", "", s)
    s = re.sub(r"\[\s*\d+\s*\]", " ", s)
    s = re.sub(r"[*\x60]+", "", s)
    return " ".join(s.split())

def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w",encoding="utf-8-sig",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=fields,extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

def load():
    assert hashlib.sha256(SOURCE.read_bytes()).hexdigest()==SHA
    with SOURCE.open(encoding="utf-8-sig",newline="") as stream:
        raw=list(csv.DictReader(stream))
    labels=defaultdict(set)
    for r in raw:
        labels[r["topic"]].add(r["label"])
    rows=[]
    for i,r in enumerate(raw,1):
        t=r["topic"]
        if labels[t]!={"0","1"}:
            continue
        text=clean(r["text"])
        assert text and r["label"] in ("0","1")
        rows.append(dict(id=i,text=text,label=r["label"],topic=t,
                    group=ALIASES.get(t,t),generator=r["model"] or "Wikipedia",
                    changed=int(text!=r["text"]),stars=int("*" in r["text"])))
    assert len(rows)==2199 and len({r["topic"] for r in rows})==145
    assert len({r["text"] for r in rows})==len(rows)
    return rows,Counter(r["topic"] for r in raw if len(labels[r["topic"]])==1)

def cross(rows):
    # Minimize deviations from desired class and generator counts, not model scores.
    groups=defaultdict(list)
    for r in rows:
        groups[r["group"]].append(r)
    keys=sorted(groups)
    strata=sorted({r["generator"] for r in rows})
    counts=[tuple(Counter(r["generator"] for r in groups[k])[s] for s in strata) for k in keys]
    target=[round(.15*sum(v)) for v in zip(*counts)]
    rng=random.Random(SEED)
    best=float("inf")
    for trial in range(60000):
        order=rng.sample(range(len(keys)),2*round(.15*len(keys)))
        n=len(order)//2
        parts=[order[:n],order[n:]]
        score=0
        for part in parts:
            nums=[sum(v) for v in zip(*(counts[j] for j in part))]
            score+=10*(sum(nums)-330)**2+sum((a-b)**2 for a,b in zip(nums,target))
        if score<best:
            best=score
            chosen=[sorted(set(range(len(keys)))-set(order))]+parts
            if score==0:
                break
    return [[r for j in part for r in groups[keys[j]]] for part in chosen]

def matched_random(rows,reference):
    # Random within each stratum, match the cross-topic split exactly.
    rng=random.Random(SEED)
    out=[[],[],[]]
    for s in sorted({r["generator"] for r in rows}):
        pool=[r for r in rows if r["generator"]==s]
        rng.shuffle(pool)
        for i,part in enumerate(reference):
            n=sum(r["generator"]==s for r in part)
            out[i].extend(pool[:n])
            del pool[:n]
        assert not pool
    return out

def main():
    rows,excluded=load()
    ref=cross(rows)
    summary=[]
    manifest={r["id"]:r.copy() for r in rows}
    for mode,parts in [("random",matched_random(rows,ref)),("cross_topic",ref)]:
        assert sorted(r["id"] for part in parts for r in part)==sorted(manifest)
        if mode=="cross_topic":
            for a,b in combinations(parts,2):
                for key in ("topic","group"):
                    assert not {r[key] for r in a} & {r[key] for r in b}
        for i,(name,part) in enumerate(zip(PARTS,parts)):
            assert Counter(r["generator"] for r in part)==Counter(r["generator"] for r in ref[i])
            random.Random(SEED+i).shuffle(part)
            for r in part:
                manifest[r["id"]][mode]=name
            path=OUT/mode/(name+".csv")
            write(path,["id","text","label"],part)
            with path.open(encoding="utf-8-sig",newline="") as h:
                assert list(csv.DictReader(h))==[{k:str(r[k]) for k in ("id","text","label")} for r in part]
            topics={r["topic"] for r in part}
            summary.append(dict(mode=mode,split=name,total=len(part),
                wikipedia=sum(r["label"]=="0" for r in part),ai=sum(r["label"]=="1" for r in part),
                gemma26=sum("26b" in r["generator"] for r in part),gemma31=sum("31b" in r["generator"] for r in part),
                topics=len(topics),groups=len({r["group"] for r in part}),
                topics_shared_with_train=len(topics & {r["topic"] for r in parts[0]}) if i else "-"))
    write(OUT/"summary.csv",list(summary[0]),summary)
    write(OUT/"manifest.csv",["id","topic","group","label","generator","random","cross_topic"],manifest.values())
    info=dict(seed=SEED,python=sys.version,source_sha256=SHA,excluded=excluded,aliases=ALIASES,
              removed_star_docs=sum(r["stars"] for r in rows),rows=len(rows),unique_clean_texts=len(rows),
              files={str(f.relative_to(OUT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(OUT.glob("**/*.csv"))})
    (OUT/"audit.json").write_text(json.dumps(info,indent=2),encoding="utf8")
    print((OUT/"summary.csv").read_text(encoding="utf-8-sig"),info["removed_star_docs"])
if __name__=="__main__":
    main()
