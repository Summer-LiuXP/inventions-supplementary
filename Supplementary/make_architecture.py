"""Render the supervised cloud-edge payload protocol without crossing box text."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch
def main():
 root=Path(__file__).resolve().parent/'figures';root.mkdir(exist_ok=True)
 fig,ax=plt.subplots(figsize=(10,7.1));ax.set(xlim=(0,10),ylim=(0,7.1));ax.axis('off')
 boxes={
 'stream':(1.65,5.25,'Transformer stream\nmeasured variables and time'),
 'edge':(4.8,5.25,'Edge observer\n24 h window; fixed RPA\ngated 24 h forecast'),
 'out':(7.95,5.25,'Local forecast\nraw measured history\nremains at the edge'),
 'queue':(1.65,2.5,'Delayed sample release\nlabels become usable\nafter the 24 h horizon'),
 'monitor':(4.8,2.5,'PH monitor and guards\nreleased-sample residuals\ncooldown; periodic guard'),
 'cloud':(7.95,2.5,'Simulated cloud refresh\nembeddings + released targets\nsupervised update')}
 width=2.65;height=1.08
 for x,y,label in boxes.values():
  ax.add_patch(FancyBboxPatch((x-width/2,y-height/2),width,height,boxstyle='round,pad=0.02',linewidth=1.2,edgecolor='black',facecolor='white'))
  ax.text(x,y,label,ha='center',va='center',fontsize=10,linespacing=1.45)
 def arr(a,b,label='',labelpos=None):
  ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=12,lw=1.2,color='black'))
  if label:ax.text(*(labelpos or ((a[0]+b[0])/2,(a[1]+b[1])/2+.2)),label,ha='center',va='center',fontsize=8.5)
 arr((2.995,5.25),(3.455,5.25),'window',(3.225,5.65))
 arr((6.145,5.25),(6.605,5.25),'forecast',(6.375,5.65))
 ax.plot([7.95,7.95,1.65],[4.69,3.95,3.95],color='black',lw=1.2)
 arr((1.65,3.95),(1.65,3.06),'delayed feature–target pairs',(4.75,4.14))
 arr((2.995,2.5),(3.455,2.5),'released\nsamples',(3.225,1.62))
 arr((6.145,2.5),(6.605,2.5),'trigger\nand replay',(6.375,1.62))
 ax.plot([9.295,9.65,9.65,4.8],[2.5,2.5,6.45,6.45],color='black',lw=1.2)
 arr((4.8,6.45),(4.8,5.81),'returned adapter parameters',(7.2,6.68))
 ax.text(5,.8,'Supervised replay contains released labels; the experiment simulates this protocol in one process.',ha='center',fontsize=9)
 fig.subplots_adjust(0,0,1,1)
 fig.savefig(root/'architecture.png',dpi=300)
 fig.savefig(root/'architecture.pdf');plt.close(fig)
if __name__=='__main__':main()
