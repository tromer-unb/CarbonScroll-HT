import pathlib,hashlib,json,shutil,csv,numpy as np
R=pathlib.Path.cwd();C=R/'results/curated';O=C/'DFT_graphene_siesta'
assert not O.exists(),O
r=next(r for r in csv.DictReader(open(C/'manifest_R6_paired.csv')) if r['id']=='694')
xyz=(R.parent/r['initial']).parent/'mace_d3'/'relaxed.xyz'
assert hashlib.sha256(xyz.read_bytes()).hexdigest()==r['relaxed_sha256']
from ase.io import read
from ase.neighborlist import neighbor_list
a=read(xyz);assert len(a)==110 and list(a.pbc)==[False,False,True]
coord=np.bincount(neighbor_list('i',a,1.85),minlength=len(a))
edges=np.where(coord==2)[0]+1
assert len(edges)==2 and np.all((coord==2)|(coord==3)),coord
pp=pathlib.Path.home()/'transiesta/graphene/precision/electrode/C.psf'
assert pp.read_text().splitlines()[0].split()[1]=='pb'
O.mkdir();shutil.copy2(xyz,O/'relaxed_reference.xyz');shutil.copy2(pp,O/'C.psf')
meta=dict(id=694,CIF=r['CIF'],axis='a',natoms=len(a),geometry_sha256=r['relaxed_sha256'],pseudopotential_source=str(pp),pseudopotential_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),edge_indices=edges.tolist(),cell_A=a.cell.array.tolist(),xc='GGA PBE',basis='DZP',energy_shift_Ry=.01,mesh_cutoff_Ry=300,scf_k=[24,48],bands_k_full=256,spin_seeds=['AF','FM'],geometry_fixed=True)
(O/'metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
for mode in ['AF','FM']:
 for nk in [24,48]:
  d=O/mode/f'k{nk}';d.mkdir(parents=True);shutil.copy2(pp,d/'C.psf')
  lines=f"""SystemName Graphene nanoscroll R6 A {mode} k{nk}
SystemLabel scroll
NumberOfAtoms 110
NumberOfSpecies 1
%block ChemicalSpeciesLabel
1 6 C
%endblock ChemicalSpeciesLabel
LatticeConstant 1.0 Ang
%block LatticeVectors
""".splitlines()
  lines += [' '.join(f'{v:.14f}' for v in row) for row in a.cell.array]
  lines += ['%endblock LatticeVectors','AtomicCoordinatesFormat Ang','%block AtomicCoordinatesAndAtomicSpecies']
  lines += [' '.join(f'{v:.10f}' for v in row)+' 1' for row in a.positions]
  lines += f"""%endblock AtomicCoordinatesAndAtomicSpecies
XC.functional GGA
XC.authors PBE
PAO.BasisSize DZP
PAO.EnergyShift 0.01 Ry
MeshCutoff 300 Ry
Spin polarized
%block DM.InitSpin
{edges[0]} 1.0
{edges[1]} {'-1.0' if mode=='AF' else '1.0'}
%endblock DM.InitSpin
%block kgrid.MonkhorstPack
1 0 0 0.0
0 1 0 0.0
0 0 {nk} 0.5
%endblock kgrid.MonkhorstPack
SolutionMethod diagon
ElectronicTemperature 300 K
MaxSCFIterations 300
SCF.MustConverge true
SCF.Mix Hamiltonian
SCF.Mixer.Method Pulay
SCF.Mixer.Weight 0.08
SCF.Mixer.History 8
SCF.DM.Tolerance 1.e-5
SCF.H.Tolerance 1.e-4 eV
DM.UseSaveDM true
Write.DM true
MD.TypeOfRun CG
MD.NumCGsteps 0
WriteEigenvalues true
WriteKpoints true
WriteMullikenPop 1
BandLinesScale ReciprocalLatticeVectors
%block BandLines
1 0.0 0.0 0.0 Gamma
128 0.0 0.0 0.5 X
%endblock BandLines
""".splitlines()
  (d/'scroll.fdf').write_text('\n'.join(lines)+'\n')
print('PREPARED',json.dumps(meta),flush=True)

