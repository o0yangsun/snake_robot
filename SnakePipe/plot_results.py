"""Optional plotting with Python and Matplotlib."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

out = Path(__file__).parent/'results'
report = json.loads((out/'summary.json').read_text())
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                     'text.color':'#18364c','axes.labelcolor':'#31526a','ytick.color':'#31526a',
                     'xtick.color':'#31526a','axes.spines.top':False,'axes.spines.right':False})
fig = plt.figure(figsize=(12,8),facecolor='#f4f7f9')
fig.text(.065,.924,'蛇形机器人  /  36 关节目标角',fontsize=22,weight='bold')
fig.text(.065,.877,'Inazawa 等，2021    ·    图 10 A–D    /    自设移位速度 40 mm/s    /    每步不超过 0.5 mm',fontsize=11)
for i,(name,label) in enumerate(zip(['junction3','shear3','blockage3','diameter3'],
                                    ['A    90° 分岔','B    100 mm 错位','C    局部堵塞','D    变径 290 → 194 mm'])):
    a = fig.add_axes([.075+.485*(i%2),.56-.34*(i//2),.38,.22])
    arr = np.loadtxt(out/(name+'.csv'),skiprows=1,delimiter=',')
    p = report[name]
    im = a.imshow(arr[:,7:].T,aspect='auto',extent=[0,arr[-1,0],36.5,.5],cmap='RdBu_r',vmin=-90,vmax=90)
    a.set_yticks([1,12,24,36])
    a.set_ylabel('关节编号')
    a.xaxis.set_major_locator(MultipleLocator(750))
    a.set_title(label,loc='left',fontsize=12,pad=10,weight='bold')
    a.set_title('峰值 %.2f°'%p['peak_deg'],loc='right',fontsize=11,pad=10)
    a.scatter([p['shift_mm']],[p['joint']],s=65,facecolors='none',edgecolors='#101c2b',linewidths=1.5)
    if i>1: a.set_xlabel('移位量 (mm)')
fig.colorbar(im,cax=fig.add_axes([.075,.092,.38,.018]),orientation='horizontal',ticks=[-90,-45,0,45,90],format='%d°')
fig.text(.56,.1,'黑圈标出绝对值峰值。变径采用轴向滑移模型。',fontsize=10)
fig.text(.56,.062,'颜色表示目标角，未计入管壁接触和负载。',fontsize=10)
fig.savefig(out/'angles.png',dpi=155)
fig.savefig(out/'preview.png',dpi=65)
