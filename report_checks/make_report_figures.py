"""Redraws Figures 2, 3, 4, 6 and 8 of the report from the saved results, plus one overview figure of the baselines (not in the report).
Figures 1 and 5: make_image_figures.py. Figure 7: make_cv_figure.py.
Run: python make_report_figures.py     (needs numpy, pandas, matplotlib, scikit-learn, pillow)"""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.metrics import confusion_matrix
HERE = Path(__file__).parent; DATA = HERE/"data"; RES = HERE.parent/"results"; OUT = HERE/"figures"; OUT.mkdir(exist_ok=True)
runs = pd.read_csv(RES/"all_runs_metrics.csv"); expo = pd.read_csv(RES/"table_exposure_by_radiograph.csv"); rob = pd.read_csv(RES/"robustness_all_runs.csv")
NAMES = {"cnn": "cnn_radiograph", "base": "resnet18_radiograph", "best": "resnet18_radiograph_lr1e-03"}
P = {(k, s): pd.read_csv(DATA/"predictions"/f"{n}_seed{s}.csv") for k, n in NAMES.items() for s in (42, 123, 456)}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight", "axes.titlelocation": "left"})
def panel_letter(ax, t, dx=-.18, dy=1.02): ax.text(dx, dy, t, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")
B,O,G,K,V='#1F4E8C','#C65D00','#2E8B77','#6B6B6B','#8E5AA8'
W=6.27
def done(f,n): f.savefig(OUT/f'{n}.png'); print(n)
# 1 pipeline
f,a=plt.subplots(figsize=(W*1.2,2.1));a.set_xlim(-.6,100.6);a.set_ylim(0,30);a.axis('off')
def box(x,y,w,h,t,c='#EEF2F8',e=B): a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=1',fc=c,ec=e,lw=.9)); a.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=7,linespacing=1.3)
def arr(x0,y0,x1,y1): a.annotate('',(x1,y1),(x0,y0),arrowprops=dict(arrowstyle='-|>',lw=.9,color=K,shrinkA=0,shrinkB=0))
box(0,9,17,12,'RIAWELC\n24,407 patches\n29 radiographs'); box(21,9,16,12,'Audit, MD5\ndeduplication\n21,964 patches')
box(41,17.5,21,11.5,'Radiograph split\n15 / 8 / 6 films\nno film shared','#E9F4F1',G); box(41,1,21,11.5,'Patch split\nsame class counts\nfilms shared','#FBEFE5',O)
box(66,17.5,15.5,11.5,'3 baselines +\n7 ResNet18\nvariants'); box(66,1,15.5,11.5,'3 baselines')
box(85.5,9,14.5,12,'Select on\nvalidation,\nthen test')
arr(17,15,21,15);arr(37,17,41,22);arr(37,13,41,8);arr(62,23.2,66,23.2);arr(62,6.8,66,6.8);arr(81.5,22,85.5,18);arr(81.5,8,85.5,12)
done(f,'fig_pipeline')
# 2 baselines
f,a=plt.subplots(figsize=(W*.97,2.0)); 
sets=[('Patch split, test','patch','test',O,'s'),('Radiograph split, validation','radiograph','val',G,'^'),('Radiograph split, test','radiograph','test',B,'o')]
ms=[('cnn','Small CNN'),('resnet18_scratch','ResNet18, from scratch'),('resnet18','ResNet18, pretrained')]
for i,(m,l) in enumerate(ms):
    for j,(sl,sp,su,c,mk) in enumerate(sets):
        v=runs[(runs.config==f'{m}_{sp}')&(runs.subset==su)].macro_f1.to_numpy(); y=2-i+(1-j)*.22
        a.plot(v,[y]*3,mk,ms=4.5,mfc=c,mec='white',mew=.4,color=c,label=sl if i==0 else None); a.plot([v.mean()]*2,[y-.1,y+.1],color=c,lw=1.8)
        a.text(min(v)-.008 if j==1 else max(v)+.008,y,f'{v.mean():.3f}',va='center',ha='right' if j==1 else 'left',fontsize=7,color='#222')
a.set_yticks([2,1,0]);a.set_yticklabels([l for _,l in ms]);a.set_xlim(.68,1.035);a.set_ylim(-.5,2.5);a.set_xlabel('macro-F1 (points: 3 seeds, tick: mean)');a.grid(axis='x',color='#e3e3e3',lw=.6);a.set_axisbelow(True)
f.legend(loc='upper center',ncol=3,bbox_to_anchor=(.55,1.06),handletextpad=.2,columnspacing=1.4)
done(f,'fig_baselines')
# 3 curves
H=json.load(open(DATA/'validation_curves_seed123.json')); f,ax=plt.subplots(1,2,figsize=(W*1.08,2.1),sharey=True)
L=[('cnn_patch','Small CNN, patch split',O,'--'),('resnet18_patch','ResNet18 pretrained, patch split',O,'-'),('cnn_radiograph','Small CNN, radiograph split',B,'--'),('resnet18_scratch_radiograph','ResNet18 scratch, radiograph split',G,':'),('resnet18_radiograph','ResNet18 pretrained, radiograph split',B,'-')]
R=[('resnet18_radiograph_lr1e-03','fine-tuning lr $10^{-3}$',O,'-'),('resnet18_radiograph','lr $10^{-4}$ (baseline)',B,'-'),('resnet18_radiograph_lr1e-05','lr $10^{-5}$',G,'--'),('resnet18_radiograph_frozen','frozen backbone',K,':')]
for x,S in zip(ax,(L,R)):
    for n,l,c,s in S:
        h=np.array(H[n+'_seed123']);x.plot(h[:,0],h[:,2],s,color=c,lw=1.3,label=l)
    x.set_xlabel('epoch');x.grid(axis='y',color='#e8e8e8',lw=.6);x.set_xlim(0,51);x.legend(fontsize=7,loc='upper center',bbox_to_anchor=(.5,-.24),ncol=1 if x is ax[0] else 2,handlelength=2.4,labelspacing=.25,columnspacing=1)
ax[0].set_ylabel('validation macro-F1');ax[0].set_ylim(.2,1.02);panel_letter(ax[0],'a',dx=-.12);panel_letter(ax[1],'b',dx=-.06);f.subplots_adjust(wspace=.08)
done(f,'fig_curves')
# 4 confusion
ordr=[0,2,1,3];C=np.array(['LP','PO','CR','ND'])[ordr]
f,ax=plt.subplots(1,3,figsize=(W*1.1,2.3))
for x,(k,t) in zip(ax,[('cnn','Small CNN'),('base','ResNet18 baseline (lr $10^{-4}$)'),('best','ResNet18 selected (lr $10^{-3}$)')]):
    m=sum(confusion_matrix(P[k,s].true_label,P[k,s].pred_label) for s in (42,123,456))[np.ix_(ordr,ordr)];n=m/m.sum(1,keepdims=True)
    x.imshow(n,cmap='Blues',vmin=0,vmax=1)
    for i in range(4):
        for j in range(4): x.text(j,i,f'{n[i,j]:.2f}',ha='center',va='center',fontsize=7,color='white' if n[i,j]>.55 else '#222')
    x.add_patch(plt.Rectangle((-.5,-.5),2,2,fill=False,ec=O,lw=1.6));x.set_xticks(range(4),C);x.set_yticks(range(4),C);x.set_title(t,fontsize=8);x.set_xlabel('predicted');x.tick_params(length=0)
    for s in x.spines.values(): s.set_visible(False)
ax[0].set_ylabel('true');f.subplots_adjust(wspace=.22);done(f,'fig_confusion')
# 5 exposure
f,ax=plt.subplots(1,2,figsize=(W*1.1,2.55),gridspec_kw=dict(width_ratios=[1.12,1])); a=ax[0];e=expo.copy();e.columns=['s','r','c','n','g','acc']
for y0,c,mk,cl in [('LP','LP','o',B),('CR','CR','^',O)]:
    d=e[e.c==c]
    for s,fc in [('val','white'),('test',cl)]:
        q=d[d.s==s];a.plot(q.g,q.acc,mk,ms=6,mfc=fc,mec=cl,mew=1.2,ls='none',label=f'{c}, '+{'val':'validation','test':'test'}[s])
for c,cl,y in [('LP',B,-.06),('CR',O,-.13)]:
    d=e[(e.c==c)&(e.s=='train')];a.plot([d.g.min(),d.g.max()],[y,y],color=cl,lw=2.5,alpha=.55,solid_capstyle='butt');a.text(d.g.min()-2,y,f'{c} train',ha='right',va='center',fontsize=7,color=cl)
for r,c,dx,dy,ha in [('RRT-30R','LP',-5,-.01,'right'),('RRT-22R','LP',4.5,-.01,'left'),('RRT-29R','CR',5,0,'left'),('bam5','CR',5,0,'left'),('RRT-90R','CR',5,0,'left'),('RRT-42R','CR',-5,0,'right')]:
    q=e[(e.r==r)&(e.c==c)].iloc[0];a.text(q.g+dx,q.acc+dy,r,fontsize=7,ha=ha,va='center')
a.set_xlim(28,228);a.set_ylim(-.18,1.06);a.set_xlabel('mean gray value of the film’s patches');a.set_ylabel('accuracy (ResNet18 baseline)');a.legend(fontsize=7,loc='center left',bbox_to_anchor=(0,.46),handletextpad=.1)
b=ax[1]
for c,l,cl,mk,ls in [('resnet18_radiograph','baseline',B,'o','-'),('resnet18_radiograph_clahe','CLAHE',O,'s','-'),('resnet18_radiograph_aug','augmentation',G,'^','--'),('resnet18_radiograph_clahe_aug','both',V,'D',':')]:
    g=rob[(rob.config==c)&(rob.change=='brightness')].groupby('factor').macro_f1.agg(['mean','std']);b.errorbar(g.index,g['mean'],yerr=g['std'],marker=mk,ls=ls,color=cl,ms=4,lw=1.3,capsize=2,elinewidth=.8,label=l)
b.set_xlabel('brightness factor on test patches');b.set_ylabel('test macro-F1');b.set_xticks([.7,.85,1,1.15,1.3]);b.legend(fontsize=7,loc='lower left');b.set_ylim(.55,.87);b.grid(axis='y',color='#e8e8e8',lw=.6)
panel_letter(a,'a',dx=-.17);panel_letter(b,'b',dx=-.2);f.subplots_adjust(wspace=.33);done(f,'fig_exposure')

# gradcam reassembled from the notebook figure
from PIL import Image
im=np.array(Image.open(DATA/'gradcam_examples_notebook.png').convert('RGB'));g=im.max(2)
def runs_(m):
    r=[];st=None
    for i,v in enumerate(m):
        if v and st is None: st=i
        if not v and st is not None: r.append((st,i));st=None
    if st is not None:r.append((st,len(m)))
    return r
h,w=g.shape;dark=g<60
# frame rows / columns: long dark lines
rows=[r for r in runs_((dark.mean(1)>.6))];cols=[c for c in runs_((dark.mean(0)>.6))]
rb=[(rows[2*i][1],rows[2*i+1][0]) for i in range(len(rows)//2)];cb=[(cols[2*i][1],cols[2*i+1][0]) for i in range(len(cols)//2)]
assert len(rb)==3 and len(cb)==7
t=['LP correct','PO correct','CR correct','ND correct','CR called LP','LP called CR','CR called ND'];rd=['RRT-22R','RRT-98R','RRT-42R','RRT-42R','RRT-29R','RRT-30R','RRT-90R']
f,ax=plt.subplots(3,7,figsize=(W*1.03,2.95))
for i in range(3):
    for j in range(7):
        a=ax[i,j];a.imshow(im[rb[i][0]:rb[i][1],cb[j][0]:cb[j][1]]);a.set_xticks([]);a.set_yticks([])
        for q in a.spines.values(): q.set_visible(False)
        if i==0:a.set_title(t[j]+'\n'+rd[j],fontsize=7,loc='center',pad=3,color='#222' if j<4 else '#9A4200')
for a,l in zip(ax[:,0],['input','baseline\n(lr $10^{-4}$)','selected\n(lr $10^{-3}$)']): a.set_ylabel(l,fontsize=7)
f.subplots_adjust(wspace=.05,hspace=.05);done(f,'fig_gradcam')
