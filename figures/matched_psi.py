"""Draw the matched-flow S2 results (Figure 6)."""
import gzip,json
from pathlib import Path
from statistics import median
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
B=Path(__file__).resolve().parent
dest=B.parent/'build'/'figures'
dest.mkdir(parents=True, exist_ok=True)
dsets={'tls_year22':'TLS-Year22','quicext25':'QUICEXT-25','quic22':'QUIC22'}
cats={'packet_size_volume':'Packet size/volume','timing_interarrival':'Timing/inter-arrival','transport_state':'Transport/state'}
s=json.loads(gzip.decompress((B.parent/'evidence/matched_psi/summary.json.gz').read_bytes()))
def index(name):return {(r['dataset'],r['category'],r['panel'],r['support'],tuple(r['key'])):r for r in s[name]}
ix=index('rho');dx=index('paired_fitted_correct_minus_variant')
P=('transformed','legacy',10,'reestimated','correct')
def fmt(x):return 'NA' if x is None else f'{x:.2f}'
plt.rcParams.update({'font.size':8,'pdf.fonttype':42,'font.family':'DejaVu Sans'})
f,axes=plt.subplots(3,1,figsize=(3.4,3.95))
f.subplots_adjust(left=.34,right=.98,bottom=.17,top=.94,hspace=.61)
cmap=plt.get_cmap('RdBu_r').reversed().copy();cmap.set_bad('#eeeeee')
for ax,(d,name) in zip(axes,dsets.items()):
    vals=np.array([[ix[d,c,'primary',t,P]['median'] for t in (1,10,20,50)] for c in cats],float)
    im=ax.pcolormesh(np.arange(5)-.5,np.arange(4)-.5,np.ma.masked_invalid(vals),
                     vmin=-1,vmax=1,cmap=cmap,shading='flat',rasterized=False)
    ax.set_ylim(2.5,-.5)
    for (i,j),v in np.ndenumerate(vals):
        ax.text(j,i,fmt(v) if np.isfinite(v) else 'NA',ha='center',va='center',fontsize=8,
                color='white' if abs(v)>.56 else '#222222')
    ax.set_yticks(range(3),cats.values(),fontsize=7);ax.set_xticks(range(4),['1','10','20','50'])
    ax.tick_params(length=0,pad=3);ax.set_title(name,loc='left',weight='bold',fontsize=8,pad=3)
    for spine in ax.spines.values():spine.set_visible(False)
    if ax!=axes[-1]:ax.tick_params(labelbottom=False)
axes[-1].set_xlabel('Minimum correct flows per endpoint',fontsize=7)
cb=f.colorbar(im,cax=f.add_axes([.37,.046,.55,.020]),orientation='horizontal',ticks=[-1,0,1])
cb.solids.set_rasterized(False)
cb.ax.text(-.06,.5,r'$\rho$',ha='right',va='center',transform=cb.ax.transAxes,fontsize=8)
cb.ax.tick_params(length=2,labelsize=6)
f.savefig(dest/'Figure_6.pdf',metadata={'CreationDate':None});plt.close(f)
