"""Audit final test predictions exported from Colab. Python standard library only."""
from pathlib import Path
from collections import Counter
import argparse, csv, math, json

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results', type=Path, default=ROOT/'05_Hasil'/'final',
                    help='Directory containing the extracted evaluation ZIP')
OUT = parser.parse_args().results
if not __debug__:
    raise RuntimeError('Run without -O so all audit checks are active.')
if not (OUT/'test_predictions.csv').is_file():
    parser.error('Extract Anggun_Evaluation_145.zip first and pass --results with the extraction directory.')
DATA = ROOT/'03_Dataset'/'splits_145'
def read(f):
    with f.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))
def write(name,rows):
    with (OUT/name).open('w',encoding='utf-8',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
modes=('random','cross_topic')
models=('lr','cnn','bilstm','hybrid')
pred=read(OUT/'test_predictions.csv')
metrics=read(OUT/'test_metrics.csv')
assert len(pred)==658 and len(metrics)==8
manifest={r['id']:r for r in read(DATA/'manifest.csv')}
errors=[]
comparison=[]
sources=[]
ablations=[]
for m in modes:
    ts={r['id']:r for r in read(DATA/m/'test.csv')}
    part=[r for r in pred if r['mode']==m]
    assert len(part)==len(ts)==329 and set(ts)=={r['id'] for r in part}
    for r in part:
        ident=r['id']
        assert manifest[ident][m]=='test' and r['label']==ts[ident]['label']
        assert manifest[ident]['topic']==r['topic']
        for model in models:
            p=float(r[model+'_prob'])
            assert 0<=p<=1 and int(p>=.5)==int(r[model])
        if r['hybrid']!=r['label']:
            text=ts[ident]['text']
            errors.append(dict(mode=m,id=ident,topic=r['topic'],source=r['source'],
                               truth=r['label'],prediction=r['hybrid'],p_ai=r['hybrid_prob'],
                               failed_models=','.join(k for k in models if r[k]!=r['label']),
                               words=len(text.split()),digits=sum(ch.isdigit() for ch in text),
                               parentheses=text.count('('),text=text))
    scores={}
    for k in models:
        row=next(r for r in metrics if r['mode']==m and r['model']==k)
        cm=Counter(r['label']+r[k] for r in part)
        a,b,c,d=[cm[x] for x in ['00','01','10','11']]
        assert [a,b,c,d]==[int(row[x]) for x in ['tn','fp','fn','tp']]
        scores[k]=a/(2*a+b+c)+d/(2*d+b+c)
        for key,val in dict(accuracy=(a+d)/329,precision_macro=(a/(a+c)+d/(b+d))/2,
                            recall_macro=(a/(a+b)+d/(c+d))/2,f1_macro=scores[k]).items():
            assert math.isclose(float(row[key]),val,abs_tol=1e-8)
        if k!='lr':
            hist=read(OUT/(k+'_'+m+'_history.csv'))
            assert int(min(hist,key=lambda r:float(r['val_loss']))['epoch'])==int(float(row['best_epoch']))
        for src in sorted({r['source'] for r in part}):
            group=[r for r in part if r['source']==src]
            n=sum(r['label']!=r[k] for r in group)
            sources.append(dict(mode=m,model=k,source=src,total=len(group),wrong=n,error_pct=100*n/len(group)))
        if k!='hybrid':
            wins=sum(r['hybrid']==r['label']!=r[k] for r in part)
            losses=sum(r[k]==r['label']!=r['hybrid'] for r in part)
            comparison.append(dict(mode=m,against=k,hybrid_only_correct=wins,other_only_correct=losses))
    ablations.append(dict(mode=m,cnn_added_to_bilstm_pp=100*(scores['hybrid']-scores['bilstm']),
                          bilstm_added_to_cnn_pp=100*(scores['hybrid']-scores['cnn']),
                          hybrid_vs_lr_pp=100*(scores['hybrid']-scores['lr'])))
write('hybrid_errors_private.csv',errors)
write('paired_comparison.csv',comparison)
write('by_source.csv',sources)
write('ablation.csv',ablations)
print('Verified eight evaluations.',len(errors),'hybrid errors across two tests.')
print(ablations)
