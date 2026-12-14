from pathlib import Path
from statistics import mean
import csv
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib
def read(p):
    with open(p,newline='') as f:return list(csv.DictReader(f))
def summarize():
    firsts=[]
    for p in ('first-uf20-91.csv','first-random-12.csv','first-counts.csv'):
        rows=read(p)
        n=128 if 'random' in p else 1000
        assert len(rows)==n*3
        assert set((int(r['seed']),int(r['index'])) for r in rows)==set((s,i) for s in (11,23,47) for i in range(n))
        if p.startswith('first-uf'):uf={(r['seed'],r['index']):float(r['learned_order']) for r in rows}
        if p.startswith('first-counts'):
            assert max(abs(uf[(r['seed'],r['index'])]-float(r['learned_risk'])) for r in rows)<1e-5
        for k in rows[0]:
            if k in ('panel','seed','index'):continue
            values=[mean(float(r[k]) for r in rows if int(r['seed'])==s) for s in (11,23,47)]
            firsts.append([p,k,*values,mean(values)])
            print(k,*(f'{q:.2%}' for q in values),f'mean={mean(values):.2%}')
    with open('initial-results.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['source','measure','seed11','seed23','seed47','mean'])
        w.writerows(firsts)
def pack():
    root=Path('.')
    sources='domains net fit run measure hard controls first counts coverage_sat split_check filtered replay audit summary figures pack'.split()
    filenames='README.md design.md inputs.sha256 split-check.csv split-check.txt split-index.csv filtered-sudoku.csv replay.csv train-sat.csv eval.json controls.csv controls.txt audit.txt run-check.txt table.txt results.csv results-by-seed.csv curves.csv held-out.svg learning.svg first-uf20-91.csv first-random-12.csv first-counts.csv initial-results.csv first.txt counts.txt'.split()
    files=[Path(name+'.py') for name in sources]+[Path(p) for p in filenames]
    for pat,count in [('grids-*.npy',4),('runs/*.csv',27),('runs/*.pt',189),('runs/*.log',27),('scores/*.csv',171)]:
        matches=sorted(root.glob(pat))
        assert len(matches)==count,(pat,len(matches))
        files.extend(matches)
    assert len(set(files))==len(files) and all(p.is_file() and p.stat().st_size>0 for p in files)
    with ZipFile('evidence.zip','w',compression=ZIP_DEFLATED,compresslevel=6) as archive:
        for p in files:archive.write(p)
    with ZipFile('evidence.zip') as archive:
        assert archive.testzip() is None
        for p in files:assert archive.read(str(p))==p.read_bytes()
    print(len(files),'verified files, archive size',Path('evidence.zip').stat().st_size)
    print('SHA256',hashlib.sha256(Path('evidence.zip').read_bytes()).hexdigest())
if __name__=='__main__':summarize();pack()
