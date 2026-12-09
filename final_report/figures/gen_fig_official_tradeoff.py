"""Slide-inspired success/latency figure from the completed official evaluation."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
R=Path(__file__).resolve().parents[1]
d=json.loads((R/'ref/official_results.json').read_text())
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,ax=plt.subplots(figsize=(8.4,3.15))
settings={
 'rs-imle':('RS-IMLE', '#008567', 'o', (7,83.7)),
 'rgb-fm':('RGB FM', '#0072B2', 'o', (1,74.0)),
 'act-jepa':('ACT-JEPA', '#9461A8', 'o', (25,82.3)),
 'td-mpc':('TD-MPC', '#BA5B13', 'o', (21,70.5)),
 'smwm-fm':('SMWM FM', '#667A8C', 'o', (34,76.8)),
}
for key,(label,color,marker,pos) in settings.items():
 r=d[key];x=r['mean_latency_ms'];y=100*r['success_count']/r['episodes']
 ax.scatter(x,y,s=75,marker=marker,color=color,edgecolor='white',linewidth=1.1,zorder=4)
 if key=='rs-imle':ax.scatter(x,y,s=300,color=color,alpha=.10,zorder=3)
 ax.annotate(f'{label}\n{y:.1f}% · {x:.2f} ms',xy=(x,y),xytext=pos,textcoords='data',
             fontsize=10,color=color,weight='bold' if key=='rs-imle' else 'normal',
             arrowprops=dict(arrowstyle='-',color=color,alpha=.65,lw=.9),va='center')
ax.set(xlim=(-1,45),ylim=(68,87),xlabel='Mean decision latency (ms/block) ↓',ylabel='Full-tower success ↑')
ax.yaxis.set_major_formatter(PercentFormatter());ax.set_yticks([70,75,80,85])
ax.set_facecolor('#F7F9FB');ax.grid(axis='y',color='#DEE5EB',lw=.7)
ax.spines[['top','right']].set_visible(False)
ax.spines[['left','bottom']].set_color('#ACB9C4')
ax.text(.02,.96,'Higher and further left is better',transform=ax.transAxes,va='top',fontsize=9,color='#667A8C')
fig.tight_layout(pad=.8)
for ext in ['pdf','png','svg']:fig.savefig(R/'figures'/f'official_tradeoff.{ext}',dpi=300)
