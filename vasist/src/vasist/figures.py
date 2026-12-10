"""All paper figures: original schematics and plots from saved inference arrays.

Missing inputs produce missing plots, never simulated look-alike posteriors.
"""
from pathlib import Path
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .settings import LABELS, NAMES, ROOT, physical

def save(fig,path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    for suffix in ['.png','.pdf']: fig.savefig(path.with_suffix(suffix),dpi=180,bbox_inches='tight')
    plt.close(fig)

def bands(ax,x,samples,horizontal=False):
    for probability in [.997,.955,.683]:
        lo,hi=np.quantile(samples,[(1-probability)/2,(1+probability)/2],axis=0)
        if horizontal: ax.fill_betweenx(x,lo,hi,color='C0',alpha=.23,linewidth=0)
        else: ax.fill_between(x,lo,hi,color='C0',alpha=.23,linewidth=0)

def schematics(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(11,5)); ax.set(xlim=(0,11),ylim=(0,5)); ax.axis('off')
    boxes=[(1.3,3.7,'Prior\n'+r'$\theta\sim p(\theta)$'),
           (4.1,3.7,'petitRADTRANS\n'+r'$f(\theta)$' + ' + Gaussian noise'),
           (8.5,3.7,'Simulation pairs\n90 / 9 / 1 % splits'),
           (8.5,1.3,'ResMLP: 379 → 64\n3 conditional NAF transforms'),
           (4.1,1.3,'New observation x\nPosterior samples '+r'$\theta\sim q_\phi(\theta|x)$')]
    for x,y,text in boxes:
        ax.text(x,y,text,ha='center',va='center',bbox=dict(boxstyle='round,pad=.6',fc='#e9f0fb',ec='#44628c'))
    for start,end in [((2.4,3.7),(2.9,3.7)),((5.6,3.7),(7.1,3.7)),
                      ((8.5,3.1),(8.5,2.0)),((7.0,1.3),(5.7,1.3))]:
        ax.annotate('',xy=end,xytext=start,arrowprops=dict(arrowstyle='->',lw=1.5))
    ax.text(5.5,.1,'Figure 1: conceptual reconstruction of the amortized inference pipeline',ha='center',fontsize=10)
    benchmark=ROOT/'results/preparation/benchmark.npz'
    if benchmark.exists():
        b=np.load(benchmark); inset=ax.inset_axes([.02,.04,.17,.32])
        inset.plot(b['wavelength_um'],b['flux']*1e16,lw=.8)
        inset.set(title='pRT3 benchmark',xlabel='µm',ylabel=r'$10^{-16}$ flux'); inset.tick_params(labelsize=7)
    save(fig,out/'fig01_pipeline')
    z=np.linspace(-3,3,1000); theta=z+.3*z**3; density=np.exp(-z*z/2)/np.sqrt(2*np.pi)
    q=density/(1+.9*z*z)
    fig,axes=plt.subplots(1,3,figsize=(12,3.6))
    axes[0].plot(z,density); axes[0].set(xlabel='z',ylabel='p(z)',title='Base normal density')
    axes[1].plot(z,theta); axes[1].set(xlabel='z',ylabel=r'$g(z)=z+0.3z^3$',title='Invertible transformation')
    axes[2].plot(theta,q); axes[2].set(xlabel=r'$\theta$',ylabel=r'$q(\theta)=p(z)/|g^\prime(z)|$',title='Transformed density')
    fig.suptitle('Figure A.1: change of variables (illustrative analytic example)')
    fig.tight_layout(); save(fig,out/'figA01_change_of_variables')

def plot_results(results):
    results=Path(results); figures=results/'figures'; tables=results/'tables'
    figures.mkdir(parents=True,exist_ok=True); tables.mkdir(parents=True,exist_ok=True)
    p=np.load(results/'posterior.npz')
    theta=physical(p['theta']); truth=physical(p['truth'])
    labels=LABELS.copy(); labels[11:14]=[r'$T_3$ (K)',r'$T_2$ (K)',r'$T_1$ (K)']; labels[15]=r'$\log\delta$'
    with (tables/'posterior_summary.csv').open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n'); writer.writerow(['parameter','truth','q0.0015','q0.0225','q0.1585','median','q0.8415','q0.9775','q0.9985'])
        for i,name in enumerate(NAMES):
            writer.writerow([name,truth[i],*np.quantile(theta[:,i],[.0015,.0225,.1585,.5,.8415,.9775,.9985])])
    import corner
    # Include full 16-dimensional posterior, retaining paper's physical T parameter convention.
    bounds=[]
    for i in range(16):
        lo,hi=np.quantile(theta[:,i],[.001,.999]); span=max(hi-lo,1e-8)
        bounds.append((min(lo,truth[i])-.05*span,max(hi,truth[i])+.05*span))
    fig=corner.corner(theta,labels=labels,truths=truth,color='C0',bins=35,smooth=1,
                      range=bounds,plot_datapoints=False,levels=[.393,.865,.989],quiet=True)
    mn=results/'multinest.npz'
    if mn.exists():
        corner.corner(physical(np.load(mn)['theta']),fig=fig,color='C1',bins=35,smooth=1,
                      range=bounds,plot_datapoints=False,levels=[.393,.865,.989],quiet=True)
    metadata=json.loads((results/'evaluation.json').read_text()) if (results/'evaluation.json').exists() else {}
    count=metadata.get('data_identity',{}).get('samples',0)
    run_label=f' — PILOT (N={count:,})' if metadata.get('compact') or count<12000000 else ' — pRT3 reproduction'
    valid_note=(f"Predictive bands use {metadata.get('predictive_valid','?')}/{metadata.get('predictive_requested','?')} valid draws; "
                f"posterior outside prior: {metadata.get('out_of_prior_fraction',0):.1%}. See evaluation.json.")
    title='pRT3 reproduction: blue=NPE'+('; orange=MultiNest' if mn.exists() else '; MultiNest not yet run')
    title += run_label
    fig.suptitle(title,fontsize=14,y=.998)
    predictive=results/'predictive.npz'
    if predictive.exists():
        v=np.load(predictive)
        inset=fig.add_axes([.69,.70,.24,.22])
        bands(inset,v['pressure_bar'],v['temperature'],horizontal=True)
        inset.plot(v['temperature_truth'],v['pressure_bar'],'k--',lw=1)
        inset.set(yscale='log',ylim=(10,.01),xlabel='Temperature (K)',ylabel='Pressure (bar)')
    save(fig,figures/'fig02_corner_and_PT')
    if predictive.exists():
        v=np.load(predictive); w=p['wavelength_um']; truth_flux=p['flux_truth']; sigma=float(p['sigma'])
        fig,axes=plt.subplots(2,1,sharex=True,figsize=(8,6),gridspec_kw={'height_ratios':[3,1]})
        bands(axes[0],w,v['cloudy']*1e16); axes[0].plot(w,truth_flux*1e16,'k',lw=1,label='Noiseless benchmark')
        axes[0].set(ylabel=r'Flux ($10^{-16}$ W m$^{-2}$ µm$^{-1}$)',title='Figure 3: cloudy posterior predictive'+run_label); axes[0].legend()
        bands(axes[1],w,(v['cloudy']-truth_flux)/sigma); axes[1].axhline(0,color='k',lw=.7)
        axes[1].set(xlabel='Wavelength (µm)',ylabel='Residual / σ')
        fig.tight_layout(); fig.text(.5,-.025,valid_note,ha='center',fontsize=8)
        save(fig,figures/'fig03_posterior_predictive')
        fig,ax=plt.subplots(figsize=(8,4))
        bands(ax,w,v['cloudless']*1e16); ax.plot(w,truth_flux*1e16,'k',label='Cloudy benchmark')
        ax.set(xlabel='Wavelength (µm)',ylabel=r'Flux ($10^{-16}$ W m$^{-2}$ µm$^{-1}$)',
               title='Figure 4: cloud scaling set to −10'+run_label); ax.legend()
        fig.text(.5,-.07,valid_note,ha='center',fontsize=8)
        save(fig,figures/'fig04_cloudless_counterfactual')
        # Numerical spectral quantiles, not just pictures.
        for name in ['cloudy','cloudless']:
            qq=np.quantile(v[name],[.0015,.0225,.1585,.5,.8415,.9775,.9985],axis=0)
            np.savetxt(tables/f'{name}_spectral_quantiles.csv',np.column_stack([w,truth_flux,qq.T]),
                       delimiter=',',header='wavelength_um,truth,q0015,q0225,q1585,median,q8415,q9775,q9985',comments='')
    coverage=results/'coverage.npz'
    if coverage.exists():
        c=np.load(coverage); fig,ax=plt.subplots(figsize=(5.5,5.5))
        ax.plot([0,1],[0,1],'k--',label='Calibrated'); ax.plot(c['levels'],c['coverage'],label=f"NPE ({len(c['ranks'])} held-out cases)")
        ax.fill_between(c['levels'],c['lower'],c['upper'],alpha=.2,label='Pointwise 95% Wilson interval')
        ax.set(xlabel='Credibility level',ylabel='Expected coverage',xlim=(0,1),ylim=(0,1),title='Figure 5: joint HPD coverage'+run_label); ax.legend(fontsize=8)
        save(fig,figures/'fig05_coverage')
        np.savetxt(tables/'coverage.csv',np.column_stack([c['levels'],c['coverage'],c['lower'],c['upper']]),
                   delimiter=',',header='credibility,coverage,lower95,upper95',comments='')
