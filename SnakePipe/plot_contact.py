from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
out = Path(__file__).parent/'results'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
fig,ax = plt.subplots(figsize=(10,5.6))
fig.subplots_adjust(left=.11,right=.96,bottom=.17,top=.82)
fig.text(.11,.91,'水平直管内的轴向位移',weight='bold',fontsize=18,color='#163855')
fig.text(.11,.85,'管内径 194 mm    /    预加载 2 秒后开始计时    /    位移以机器人质心为准',color='#425c74')
for name,label,col,style in [('positive','正转','#137b86','-'),('fine','正转加密','#24335f','--'),('hold','静止','#617888','-'),('smooth','无摩擦正转','#925bb2','--'),('negative','反转','#ce552a','-')]:
    a=np.loadtxt(out/('contact_'+name+'.csv'),delimiter=',',skiprows=1)
    a=a[a[:,0]>=2]
    y=a[:,1]-a[0,1]
    ax.plot(a[:,0]-2,y,style,color=col,lw=2,label=f'{label}   {y[-1]:+.2f} mm')
ax.grid(alpha=.18)
ax.set(xlim=(0,8),xlabel='驱动时间 (s)',ylabel='轴向位移 (mm)')
ax.legend(loc='lower left',frameon=False,fontsize=9)
fig.savefig(out/'contact.png',dpi=160)
