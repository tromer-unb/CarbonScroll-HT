#!/usr/bin/env python3
"""Generate publication figures from frozen data; vector PDF and 600 dpi PNG."""
from pathlib import Path
import json, re, sys
benchmark_only = "--benchmark-only" in sys.argv
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from scipy.stats import spearmanr
from sklearn.metrics import precision_recall_curve
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from ase.io import read
from ase.build import nanotube
from ase.neighborlist import neighbor_list
R=Path(__file__).resolve().parents[1]; D=R/'data'; F=R/'figures'; O=R/'outputs'; F.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'font.weight':'bold','axes.labelweight':'bold','axes.titleweight':'bold','axes.titlesize':11,'axes.labelsize':10.5,'xtick.labelsize':9.5,'ytick.labelsize':9.5,'axes.linewidth':1.0,'lines.linewidth':1.5,'legend.fontsize':9,'legend.frameon':False,'pdf.fonttype':42,'ps.fonttype':42,'savefig.dpi':600,'mathtext.default':'regular','axes.spines.top':False,'axes.spines.right':False})
A='#185d91'; B='#c4662c'; C='#136f63'; DARK='#263544'; GRAY='#a6a9ad'; PURPLE='#854ea2'
d=pd.read_csv(D/'manifest_R6_paired_k256.csv').sort_values('id').reset_index(drop=True); ind=pd.read_csv(D/'structures_index.csv').set_index('id'); p=d.pivot(index='CIF',columns='axis')
e='mace_energy_per_atom_eV'; g='huckell_k256_sampled_gap_eV'; sg='huckell_k256_sampled_indirect_gap_signed_eV'; de=(p[e]['a']-p[e]['b'])*1000; dg=p[g]['a']-p[g]['b']; gap=d[g].to_numpy()
def label(ax,s):ax.text(-.13,1.06,'('+s+')',transform=ax.transAxes,ha='left',va='bottom',fontweight='bold',fontsize=13,clip_on=False)
def save(fig,name):
 fig.savefig(F/(name+'.pdf'),bbox_inches='tight',pad_inches=.06)
 fig.savefig(F/(name+'.png'),dpi=600,bbox_inches='tight',pad_inches=.06)
 plt.close(fig);print('SAVED',name,flush=True)
def spec(i):
 with np.load(D/'electronic_dense/systems'/str(i)/'spectrum.npz') as q:return {k:q[k] for k in q.files}
def atoms(i):return read(D/ind.loc[i,'relaxed_cif'])
def dft(which):
 sub={'AF':'k24','FM':'k24'}[which]
 f=D/'DFT_graphene_siesta'/which/sub/'scroll.bands'
 with f.open() as fp:
  ef=float(fp.readline());kl=list(map(float,fp.readline().split()));fp.readline();nb,ns,nk=map(int,fp.readline().split()); n=(1+nb*ns)*nk; z=np.array(fp.read().split()[:n],float).reshape(nk,1+nb*ns)
 k=z[:,0]/z[-1,0]*.5; E=z[:,1:].reshape(nk,ns,nb)-ef
 return k,E,ef
def dos_dft(E,n,sigma=.05):
 grid=np.linspace(-1.0,1.0,401); w=np.full(len(E),2.);w[[0,-1]]=1.;dos=np.zeros(len(grid))
 for j,ek in enumerate(E):
  v=ek.ravel();v=v[abs(v)<1.0+8*sigma]
  dos+=w[j]*np.exp(-.5*((grid[:,None]-v)/sigma)**2).sum(axis=1)
 return grid,dos/(w.sum()*n*sigma*np.sqrt(2*np.pi))
def bands(ax,k,E,color,lim=.7):
 if E.ndim==2:E=E[:,None,:]
 for si in range(E.shape[1]):
  ee=E[:,si,:]; keep=(ee.min(axis=0)<lim)&(ee.max(axis=0)>-lim)
  ax.plot(k,ee[:,keep],color=color if si==0 else PURPLE,alpha=.85,lw=.85,ls='-' if si==0 else '--')
 ax.axhline(0,color=GRAY,lw=.9,ls=':');ax.set_xlim(0,.5);ax.set_ylim(-lim,lim);ax.set_xticks([0,.5],[r'$\Gamma$','X'])
def draw_structure(ax,a,mode='end',color=DARK):
 a=a.copy(); a.pbc=(False,False,False)
 r=a.positions
 if mode=='sheet': xy=r[:,:2]
 elif mode=='end':xy=r[:,:2]
 else:xy=np.column_stack([r[:,0]+.24*r[:,2],r[:,1]+.18*r[:,2]])
 i,j=neighbor_list('ij',a,1.78,self_interaction=False); keep=i<j
 if len(i):ax.add_collection(LineCollection(np.stack([xy[i[keep]],xy[j[keep]]],axis=1),colors=color,linewidths=.45,alpha=.72))
 ax.scatter(*xy.T,s=5,c=color,linewidths=0,alpha=.87)
 ax.autoscale();ax.set_aspect('equal');ax.axis('off')
# Figure 1: identical graphene scroll; all three electronic spectra.
z=spec(694); k=z['k_fraction']; E=z['eigenvalues_eV']-float(z['fermi_eV']); kd,Ed,ef=dft('AF'); kf,Ef,eff=dft('FM')
def total_dft(which):
 sub={'AF':'k24','FM':'k24'}[which]
 f=D/'DFT_graphene_siesta'/which/sub/'scroll.out'
 vals=re.findall(r'siesta:\s+Total\s*=\s*([-+]?[0-9.]+)',f.read_text(errors='replace'))
 assert vals
 return float(vals[-1])
et_af=total_dft('AF');et_fm=total_dft('FM')
def crossing_bands(ee):
 if ee.ndim==2:ee=ee[:,None,:]
 return [int(((ee[:,i,:].min(axis=0)<0)&(ee[:,i,:].max(axis=0)>0)).sum()) for i in range(ee.shape[1])]
vbm=float(Ed[Ed<=0].max());cbm=float(Ed[Ed>0].min());afgap=cbm-vbm
dc=(et_fm-et_af)*1000
benchmark={'id':694,'natoms':110,'AF_total_energy_eV':et_af,'FM_total_energy_eV':et_fm,'FM_minus_AF_meV_cell':dc,'FM_minus_AF_meV_atom':dc/110,'AF_fundamental_gap_eV':afgap,'AF_crossing_bands_by_spin':crossing_bands(Ed),'FM_crossing_bands_by_spin':crossing_bands(Ef),'EHT_crossing_bands':crossing_bands(E),'EHT_signed_indirect_separation_eV':float(d.loc[d.id==694,sg].iloc[0]),'scf_k':24,'band_path_k_nonnegative':129}
(O/'benchmark_graphene.json').write_text(json.dumps(benchmark,indent=2)+'\n')
fig=plt.figure(figsize=(7.4,5.9),layout='constrained'); gs=fig.add_gridspec(2,6,height_ratios=[1,1.15])
a=fig.add_subplot(gs[0,:3]); b=fig.add_subplot(gs[0,3:]); c=fig.add_subplot(gs[1,:2]); da=fig.add_subplot(gs[1,2:4],sharey=c); ea=fig.add_subplot(gs[1,4:],sharey=c)
a.axis('off');label(a,'a')
parent=read(D/'CIFs_parent'/'191-1-2-r6VSgraphene.cif').repeat((5,5,1)); tube=nanotube(10,10,length=2,bond=1.42); scroll=atoms(694)
for (x,aa,title) in [(0,parent,'Sheet'),(.35,tube,'Tube'),(.70,scroll,'Scroll')]:
 ins=a.inset_axes([x,.24,.30,.66]);draw_structure(ins,aa,'end');ins.set_title(title,pad=1)
a.text(.5,.14,'CIF  →  MACE-D3  →  RACE / EHT',ha='center',transform=a.transAxes,fontsize=9.5)
a.text(.5,.025,rf'$\Delta E_{{\rm FM-AF}}$ = {dc:.2f} meV/cell (DFT)',ha='center',transform=a.transAxes,fontsize=9.5,color=DARK)
b.plot(z['energy_minus_fermi_eV'],z['dos_sigma050_states_eV_atom'],c=A,label='EHT',lw=1.8)
xx,yy=dos_dft(Ed,110);b.plot(xx,yy,c=B,label='SIESTA AF',lw=1.8)
xx,yy=dos_dft(Ef,110);b.plot(xx,yy,c=C,label='SIESTA FM',lw=1.8,ls='--')
b.axvline(0,c=GRAY,ls=':');b.set(ylim=(0,.30),xlim=(-.7,.7),xlabel=r'$E-E_F$ (eV)',ylabel=r'DOS (states eV$^{-1}$ atom$^{-1}$)');b.legend(loc='upper right',fontsize=9);label(b,'b')
bands(c,k,E,A);c.set(ylabel=r'$E-E_F$ (eV)',title='Extended Hückel');label(c,'c')
da.axhspan(vbm,cbm,color=B,alpha=.10,zorder=0);bands(da,kd,Ed,B);da.set_title('SIESTA AF');da.tick_params(labelleft=False)
da.text(.035,.16,f'{afgap:.3f} eV',fontsize=9,color=B,fontweight='bold');label(da,'d')
bands(ea,kf,Ef,C);ea.set_title('SIESTA FM');ea.tick_params(labelleft=False);label(ea,'e')
ea.legend(handles=[Line2D([],[],c=DARK,label='Spin 1'),Line2D([],[],c=PURPLE,ls='--',label='Spin 2')],loc='upper left',fontsize=8.5)
save(fig,'fig1_method')
if not benchmark_only:
 # Figure 2: energetics, paired comparison, D3 and size control.
 fig,ax=plt.subplots(2,2,figsize=(7.4,5.75),layout='constrained');a,b,c,dd=ax.ravel()
 a.scatter(p[e]['a'],p[e]['b'],s=9,c=A,alpha=.35,lw=0,rasterized=True);mn=min(d[e]);mx=max(d[e]);a.plot([mn,mx],[mn,mx],c=GRAY,ls='--');a.set(xlabel=r'$e_A$ (eV atom$^{-1}$)',ylabel=r'$e_B$ (eV atom$^{-1}$)',xlim=(mn-.03,mx+.03),ylim=(mn-.03,mx+.03));label(a,'a')
 vals=np.sort(abs(de));b.step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',c=C);b.set_xscale('symlog',linthresh=.5);b.set_xticks([0,1,10,100],['0','1','10','100']);b.axvline(5,color=B,ls='--');b.axvline(50,color=GRAY,ls=':');b.set(xlabel=r'$|e_A-e_B|$ (meV atom$^{-1}$)',ylabel='Cumulative fraction',ylim=(0,1.03));label(b,'b')
 vd=d.mace_d3_eV/d.natoms
 for axis,color in [('a',A),('b',B)]:
  m=d.axis==axis;c.scatter(vd[m],d.loc[m,e],s=8,alpha=.3,c=color,lw=0,label=axis.upper(),rasterized=True)
 c.set(xlabel=r'$e_{D3}$ (eV atom$^{-1}$)',ylabel=r'$e$ (eV atom$^{-1}$)');c.legend(markerscale=2);label(c,'c')
 ratio=np.log2(p['natoms']['a']/p['natoms']['b']);dd.scatter(ratio,de,s=9,color=C,lw=0,alpha=.35,rasterized=True);dd.axhline(0,c=GRAY,ls=':');dd.axvline(0,c=GRAY,ls=':');dd.set(xlabel=r'$\log_2(N_A/N_B)$',ylabel=r'$e_A-e_B$ (meV atom$^{-1}$)');label(dd,'d');save(fig,'fig2_energy')
 # Figure 3: signed gaps, direction switching (threshold exploratory), energetic tradeoffs.
 fig,ax=plt.subplots(2,2,figsize=(7.4,5.75),layout='constrained');a,b,c,dd=ax.ravel()
 bins=np.linspace(d[sg].min(),d[sg].max(),60)
 for axis,color in [('a',A),('b',B)]:
  a.hist(d.loc[d.axis==axis,sg],bins=bins,histtype='step',lw=1.8,color=color,label=axis.upper())
 a.axvline(0,c=GRAY,ls=':');a.set(xlabel='Signed indirect separation (eV)',ylabel='Count');a.legend();label(a,'a')
 b.scatter(p[g]['a'],p[g]['b'],s=15,alpha=.5,c=A,lw=0,rasterized=True);b.plot([0,.68],[0,.68],c=GRAY,ls='--');b.axhline(.05,c=B,ls=':');b.axvline(.05,c=B,ls=':');b.set(xlabel=r'$E_{g,A}$ (eV)',ylabel=r'$E_{g,B}$ (eV)',xlim=(-.015,.68),ylim=(-.015,.68));label(b,'b')
 ga=p[g]['a']>.05;gb=p[g]['b']>.05; ct=[int((~ga&~gb).sum()),int((ga&~gb).sum()),int((~ga&gb).sum()),int((ga&gb).sum())]
 bars=c.bar(['Neither','A only','B only','Both'],ct,color=[GRAY,A,B,C]);c.set_yscale('log');c.set_ylim(1,2500);c.set_ylabel('Parent allotropes');c.bar_label(bars,padding=3,fontsize=10);label(c,'c')
 dd.scatter(de,dg,s=9,c=GRAY,alpha=.4,lw=0,rasterized=True); dd.scatter(de[ga^gb],dg[ga^gb],s=18,c=C,lw=0,label='Threshold crossed');dd.axhline(0,c=GRAY,ls=':');dd.axvline(0,c=GRAY,ls=':');dd.set(xlabel=r'$e_A-e_B$ (meV atom$^{-1}$)',ylabel=r'$E_{g,A}-E_{g,B}$ (eV)');dd.legend(loc='best');label(dd,'d');save(fig,'fig3_electronic')
 # Figure 4: two selected exact paired cases. Insets with individual band/DOS axes.
 fig=plt.figure(figsize=(7.4,7.3),layout='constrained');outer=fig.add_gridspec(2,2)
 for i,idx in enumerate([1582,1583,1970,1971]):
  row=d.loc[d.id==idx].iloc[0]; zz=spec(idx); sub=outer[i//2,i%2].subgridspec(2,2,height_ratios=[.85,1.15],width_ratios=[1.6,1])
  geom=fig.add_subplot(sub[0,:]);draw_structure(geom,atoms(idx),'end',A if row.axis=='a' else B);geom.set_title(f"({chr(97+i)})  {row.axis.upper()} | gap {row[g]:.3f} eV",pad=4)
  ba=fig.add_subplot(sub[1,0]);do=fig.add_subplot(sub[1,1],sharey=ba)
  bands(ba,zz['k_fraction'],zz['eigenvalues_eV']-float(zz['fermi_eV']),A if row.axis=='a' else B,.55);ba.set_ylabel(r'$E-E_F$ (eV)')
  do.plot(zz['dos_sigma050_states_eV_atom'],zz['energy_minus_fermi_eV'],color=A if row.axis=='a' else B);do.axhline(0,c=GRAY,ls=':');do.set_ylim(-.55,.55);do.set_xlabel('DOS');do.tick_params(labelleft=False);do.set_title('DOS',fontsize=9,pad=2)
 save(fig,'fig4_cases')
 # Fig 5: four learners plus honest baseline.
 m=pd.read_csv(O/'ml_metrics.csv');o=pd.read_csv(O/'ml_oof_predictions.csv');names=['CART','RF','ExtraTrees','XGBoost'];colors=[GRAY,A,C,B]
 fig,ax=plt.subplots(2,2,figsize=(7.4,5.75),layout='constrained');a,b,c,dd=ax.ravel()
 for axes,tar,metric,sc,yl in [(a,'energy','MAE',1000,'Energy MAE (meV/atom)'),(b,'signed_gap','MAE',1000,'Separation MAE (meV)'),(c,'gap_class','AP',1,'Average precision')]:
  sub=m[(m.target==tar)&(m.fold=='pooled')].set_index('model');v=sub.loc[names,metric].to_numpy()*sc
  axes.bar(range(4),v,color=colors,width=.66);axes.axhline(sub.loc['Dummy',metric]*sc,c=DARK,ls='--',lw=1.1,label='Dummy')
  for j,n in enumerate(names):
   ff=m[(m.target==tar)&(m.model==n)&(m.fold!='pooled')][metric]*sc
   axes.scatter(np.linspace(j-.12,j+.12,len(ff)),ff,s=13,c='black',zorder=3,lw=0)
  axes.set_xticks(range(4),names,rotation=18);axes.set_ylabel(yl);axes.legend(loc='best',fontsize=8)
 for axx,s in zip([a,b,c,dd],'abcd'):label(axx,s)
 dd.scatter(o.energy_true,o.energy_XGBoost,s=8,c=B,alpha=.3,lw=0,rasterized=True);dd.plot([mn,mx],[mn,mx],c=GRAY,ls='--');dd.set(xlabel='MACE-D3 energy (eV/atom)',ylabel='OOF prediction (eV/atom)',xlim=(mn-.03,mx+.03),ylim=(mn-.03,mx+.03));save(fig,'fig5_ml')
 # Fig 6: OOF TreeSHAP; exact per-fold contributions with held-out examples only.
 sh=np.load(O/'tree_shap_oof.npz');features=list(sh['features']); assert np.array_equal(sh['ids'],d.id)
 rad=np.linspace(1,4.5,16);ang=np.linspace(0,180,16)
 def fmtfeat(f):
  parts=f.split('_');kind,agg,idx=parts[1],parts[2],int(parts[3]); ag='μ' if agg=='mean' else 'σ'
  if kind=='rdf':return f'RDF {ag} · {rad[idx]:.2f} Å'
  if kind=='adf':return f'ADF {ag} · {ang[idx]:.0f}°'
  rr,tt=divmod(idx,16);return f'Joint {ag} · {rad[rr]:.2f} Å/{ang[tt]:.0f}°'
 fig,ax=plt.subplots(2,2,figsize=(7.4,6.15),layout='constrained');a,b,c,dd=ax.ravel()
 rng=np.random.default_rng(2026)
 for axes,tar,scale,unit in [(a,'energy',1000,'SHAP (meV/atom)'),(b,'signed_gap',1000,'SHAP (meV)'),(c,'gap_class',1,'SHAP (log-odds)')]:
  v=sh[tar]*scale;imp=np.mean(abs(v),axis=0);top=np.argsort(imp)[-6:]
  for j,kj in enumerate(top):
   col=d[features[kj]].to_numpy();lo,hi=np.quantile(col,[.05,.95]);cc=np.clip((col-lo)/(hi-lo+1e-15),0,1)
   ix=rng.permutation(len(col)); axes.scatter(v[ix,kj],j+rng.uniform(-.20,.20,len(ix)),c=cc[ix],cmap='coolwarm',vmin=0,vmax=1,s=5,alpha=.5,lw=0,rasterized=True)
  axes.set_yticks(range(len(top)),[fmtfeat(features[j]) for j in top],fontsize=8.5);axes.axvline(0,c=GRAY,lw=1);axes.set_xlabel(unit)
 sm=plt.cm.ScalarMappable(cmap='coolwarm',norm=Normalize(0,1)); fig.colorbar(sm,ax=[a,b,c],orientation='horizontal',fraction=.035,pad=.06,aspect=35,ticks=[0,1],label='Feature value (5th–95th percentile)').ax.set_xticklabels(['Low','High'])
 rat=[]
 for tar,metric in [('energy','MAE'),('signed_gap','MAE'),('gap_class','AP')]:
  u=m[(m.target==tar)&(m.fold=='pooled')].set_index('model')[metric]; rat.append((1-u['XGBoost']/u['XGB_RDF_ADF'])*100 if metric=='MAE' else (u['XGBoost']/u['XGB_RDF_ADF']-1)*100)
 dd.barh(['Energy','Separation','Gap class'],rat,color=[B if x>0 else A for x in rat]);dd.axvline(0,c=GRAY,lw=1);dd.set_xlabel('Joint-block gain (%)')
 for axx,s in zip([a,b,c,dd],'abcd'):label(axx,s)
 save(fig,'fig6_shap')
# Supporting Figure S1: k-mesh sampling only; all spin spectra now appear in Figure 1.
fig,ax=plt.subplots(1,2,figsize=(7.4,3.15),layout='constrained');a,b=ax
for kfield,lab,col in [('huckell_k256_delta_signed_gap_128_256_eV','Separation',A),('huckell_k256_delta_fermi_128_256_eV','Fermi energy',B)]:
 vv=np.maximum(d[kfield].to_numpy(),1e-9);a.step(np.sort(vv),np.arange(1,len(vv)+1)/len(vv),where='post',color=col,label=lab)
a.set_xscale('log');a.axvline(.01,c=GRAY,ls=':');a.set(xlabel='128–256 absolute difference (eV)',ylabel='Cumulative fraction');a.legend(loc='lower right')
d8=d.huckell_sampled_gap_eV; b.scatter(d8,d[g],c=A,s=9,alpha=.3,lw=0,rasterized=True); b.plot([0,max(d8.max(),gap.max())],[0,max(d8.max(),gap.max())],c=GRAY,ls='--');b.set(xlabel='8-point gap (eV)',ylabel='256-point gap (eV)')
label(a,'a');label(b,'b');save(fig,'figS1_convergence')
if benchmark_only:
 sys.exit(0)
# Supporting Figure S2: PR and grouped RACE structure landscape (exploratory PCA).
fig,ax=plt.subplots(1,2,figsize=(7.4,3.1),layout='constrained');a,b=ax
for n,col in zip(names,colors):
 precision,recall,_=precision_recall_curve(o.gap_class_true,o['gap_class_'+n]);a.plot(recall,precision,c=col,label=n)
a.axhline(o.gap_class_true.mean(),c=DARK,ls='--');a.set(xlabel='Recall',ylabel='Precision',ylim=(0,1.02));a.legend(fontsize=8)
X=d[features].to_numpy();keep=np.std(X,axis=0)>1e-12;pc=PCA(n_components=2,random_state=2026).fit_transform(StandardScaler().fit_transform(X[:,keep]));im=b.scatter(pc[:,0],pc[:,1],c=d[e],cmap='viridis',s=9,lw=0,rasterized=True);b.set(xlabel='PC 1',ylabel='PC 2');fig.colorbar(im,ax=b,label='Energy (eV/atom)')
label(a,'a');label(b,'b');save(fig,'figS2_ml')
summary={'n_scrolls':len(d),'n_pairs':len(p),'natoms_min':int(d.natoms.min()),'natoms_max':int(d.natoms.max()),'energy_min':float(d[e].min()),'energy_max':float(d[e].max()),'energy_delta_median_abs_meV':float(np.median(abs(de))),'energy_delta_gt_50_meV':int((abs(de)>50).sum()),'direction_counts_5meV':[int((de< -5).sum()),int((abs(de)<=5).sum()),int((de>5).sum())],'zero_gap':int((gap==0).sum()),'positive_gap':int((gap>0).sum()),'gap_max':float(gap.max()),'gap_gt_50meV':int((gap>.05).sum()),'pair_gap_classes':ct,'d3_energy_spearman':float(spearmanr(vd,d[e]).statistic),'size_delta_spearman':float(spearmanr(ratio,de).statistic),'flagged_refine_ids':d.loc[d.huckell_k256_needs_k_refinement.astype(str).str.lower()=='true','id'].astype(int).tolist(),'gap_refine_delta_max_eV':float(d.huckell_k256_delta_gap_128_256_eV.max()),'signed_refine_delta_max_eV':float(d.huckell_k256_delta_signed_gap_128_256_eV.max()),'fermi_refine_delta_max_eV':float(d.huckell_k256_delta_fermi_128_256_eV.max()),'graphene_EHT_signed_gap_eV':float(d.loc[d.id==694,sg].iloc[0]),'AF_gap_eV':float(Ed[Ed>0].min()-Ed[Ed<=0].max()),'AF_Ef_eV':ef}
(O/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps(summary,indent=2),flush=True)
# ACS table-of-contents graphic, 3.25 x 1.75 inch, actual paired case ID 1970/1971.
fig=plt.figure(figsize=(3.25,1.75),facecolor='white')
left=fig.add_axes([.01,.20,.28,.66]);mid1=fig.add_axes([.33,.48,.31,.45]);mid2=fig.add_axes([.33,.03,.31,.45]);right=fig.add_axes([.73,.13,.25,.78])
parent=read(D/'CIFs_parent'/'55-9-36-r468-2.cif');draw_structure(left,parent.repeat((2,2,1)),'sheet',DARK)
draw_structure(mid1,atoms(1970),'end',A);draw_structure(mid2,atoms(1971),'end',B)
fig.text(.15,.90,'2D parent',ha='center',fontsize=8.5,fontweight='bold')
fig.text(.31,.50,'→',ha='center',fontsize=13,fontweight='bold')
fig.text(.65,.71,'A',color=A,fontsize=9,fontweight='bold');fig.text(.65,.26,'B',color=B,fontsize=9,fontweight='bold')
right.bar([0,1],[.16729555,0],color=[A,B],width=.64);right.scatter([1],[0],c=B,s=12,zorder=3)
right.set_xticks([0,1],['A','B'],fontsize=8);right.set_yticks([0,.1,.2],['0','0.1','0.2'],fontsize=7.5);right.set_ylim(0,.205);right.set_title('EHT gap',fontsize=8.5,pad=2);right.set_ylabel('eV',fontsize=8,labelpad=1)
for ext in ['pdf','png']:fig.savefig(F/('toc_graphic.'+ext),dpi=600)
plt.close(fig)
