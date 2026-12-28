from pathlib import Path
import csv,re,collections as c,statistics as st,hashlib
p=Path(__file__).resolve().parent
f=p/'train.csv'
D=list(csv.DictReader(f.open(encoding='utf-8-sig',newline='')))
T=c.defaultdict(c.Counter)
for r in D:T[r['topic']][r['label']]+=1
M={k:c.Counter(r['model'] for r in D if r['topic']==k and r['model']) for k in T}
print(c.Counter(tuple(sorted(v)) for v in M.values()))
for m in sorted(set(r['model'] for r in D)):
 x=[r['text'] for r in D if r['model']==m];print(m,len(x),sum('**' in t for t in x),sum(t.startswith('**') for t in x))
print('order',sum(a['label']!=b['label'] for a,b in zip(D,D[1:])))
idx=c.defaultdict(list);pairs=[]
for i,r in enumerate(D):
 words=re.findall(r'\w+',r['text'].lower());s=set(zip(words,words[1:],words[2:]))
 hits=c.Counter(j for g in s for j in idx[g])
 for j,h in hits.items():
  sim=h/(len(s)+D[j]['size']-h)
  if sim>=.5:pairs.append((round(sim,3),i,j,r['topic']==D[j]['topic']))
 r['size']=len(s)
 for g in s:idx[g].append(i)
print(len(pairs),sorted(pairs,reverse=True)[:5])
with (p/'distribusi_topik.csv').open('w',encoding='utf-8-sig',newline='') as h:
 out=csv.writer(h);out.writerow(['topik','wikipedia','AI','gemma_31b','gemma_26b','total'])
 for k in sorted(T,key=str.lower):
  v=T[k];out.writerow([k,v['0'],v['1'],M[k]['models/gemma-4-31b-it'],M[k]['models/gemma-4-26b-a4b-it'],sum(v.values())])
lines=['# Audit DETECTAI Indonesia','[Sumber versi data](https://huggingface.co/datasets/shouwiku/detectai-indonesian/tree/7ba07fffc32ec81b0d6e660a1ebfea9ec9400fc0)','SHA-256 '+hashlib.sha256(f.read_bytes()).hexdigest(),'','| Kelas | Teks | Min | Median | Rerata | Maks | Mengandung * | Awalan ** | Angka | Kurung buka |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for l,n in [('0','Wikipedia'),('1','Gemma 4')]:
 a=[r for r in D if r['label']==l];x=[r['text'] for r in a];z=[len(t.split()) for t in x]
 assert all(len(r['text'].split())==int(r['word_count']) for r in a)
 lines.append('| '+' | '.join(map(str,[n,len(x),min(z),st.median(z),round(st.mean(z),2),max(z),sum('*' in t for t in x),sum(t.startswith('**') for t in x),sum(bool(re.search(r'\d',t)) for t in x),sum('(' in t for t in x)]))+' |')
lines+=['','Panjang dihitung dalam kata berdasarkan spasi dan cocok dengan word_count. Kolom angka dan tanda baca menghitung dokumen.','',f'{len(D)} baris, {len(set(r["text"] for r in D))} teks unik, {len(T)} topik. Jumlah pasangan dengan kemiripan Jaccard trigram kata minimal 0,50 = {len(pairs)}. Pemeriksaan ini tidak mendeteksi semua parafrasa.','',f'Kedua varian Gemma terdapat di {sum(len(v)==2 for v in M.values())} topik. Lihat distribusi_topik.csv.','', 'Topik satu kelas']+[f'- {k} ({sum(v.values())} AI)' for k,v in T.items() if len(v)==1]+['','## Rekomendasi','Gunakan hanya text sebagai masukan dan label sebagai target. Hapus penanda Markdown secara konsisten. Jangan gunakan source, model atau page_title sebagai fitur.','Pertahankan seluruh data mentah. Untuk perbandingan utama gunakan topik dengan kedua kelas pada kedua skenario. Cek keseimbangan kelas dan varian generator per bagian. Pisahkan topik latih, validasi dan uji pada skenario lintas topik.','Label merujuk pada sumber menurut penyusun. Hasil tidak berlaku otomatis untuk tugas mahasiswa atau keluarga LLM lain.']
(p/'Analisis_Dataset.md').write_text('\n'.join(lines),encoding='utf8')
print(len((p/'distribusi_topik.csv').read_text(encoding='utf-8-sig').splitlines()),list(q.name for q in p.iterdir()))