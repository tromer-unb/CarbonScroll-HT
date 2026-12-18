import csv,pathlib,collections
C=pathlib.Path('results/curated');O=C/'electronic_dense'
assert not O.exists()
r=list(csv.DictReader(open(C/'manifest_R6_paired.csv')));assert len(r)==2464
O.mkdir();(O/'systems').mkdir()
b=[[] for _ in range(8)];c=[0]*8
for x in sorted(r,key=lambda a:int(a['natoms']),reverse=True):
    i=min(range(8),key=lambda j:c[j]);b[i].append(x['id']);c[i]+=int(x['natoms'])**3
assert len({i for a in b for i in a})==sum(map(len,b))==2464
for i,a in enumerate(b):
    (O/f'ids_{i}.txt').write_text('\n'.join(sorted(a,key=int))+'\n')
    print('PART',i,len(a),'N^3',c[i])

