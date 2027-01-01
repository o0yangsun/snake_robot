"""Plot the recorded traces with Python."""
from pathlib import Path
import sys,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).parent/'results'/'phase1'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
                     'grid.alpha':.18,'text.color':'#14304b','axes.labelcolor':'#14304b'})
colors=['#067b86','#e4773c','#526790']
def plot(path):
    a=np.loadtxt(path/'trace.csv',skiprows=1,delimiter=',')
    meta=json.loads((path/'metrics.json').read_text())
    t=a[:,0]
    turn='shift_mm' in meta
    fig,axes=plt.subplots(2,2,figsize=(13,7.6),layout='constrained')
    fig.suptitle('40 关节蛇形机器人  /  '+('90° 分岔' if turn else '水平直管')+'     '+path.name,fontsize=17,weight='bold')
    ax=axes[0,0]
    for i,key in enumerate(['头部','中段','尾部']):
        j=4+i*3
        if turn: ax.plot(a[:,j],a[:,j+1],label=key,color=colors[i])
        else: ax.plot(t,a[:,j]-a[0,j],label=key,color=colors[i])
    if turn:
        ax.set(xlabel='X (mm)',ylabel='Y (mm)')
        ax.axhline(0,color='k',lw=.6,ls=':')
        ax.axvline(0,color='k',lw=.6,ls=':')
        ax.set_aspect('equal',adjustable='datalim')
    else: ax.set(xlabel='时间 (s)',ylabel='轴向位移 (mm)')
    ax.legend(ncol=3,fontsize=8)
    ax=axes[0,1]
    for i,key in enumerate(['指令','实际']):
        ax.plot(t,np.degrees(a[:,19+i*40]),label=key,color=colors[i],lw=1.1)
    ax.set(xlabel='时间 (s)',ylabel='第 1 关节角度 (°)')
    ax.legend(ncol=2)
    ax=axes[1,0]
    ax.plot(t,a[:,18],lw=.9,color=colors[0])
    ax.axhline(3,ls='--',lw=1,color=colors[1])
    ax.set(xlabel='时间 (s)',ylabel='管壁接触穿透 (mm)',title='每步峰值 %.2f mm    P95 %.2f mm'%(meta['peak_mm'],meta['p95_mm']))
    ax=axes[1,1]
    ax.plot(t,np.abs(a[:,99:139]).max(1),color=colors[2],lw=.9)
    ax.axhline(6,ls='--',lw=1,color=colors[1])
    ax.set(xlabel='时间 (s)',ylabel='最大绝对扭矩 (N·m)',title='扭矩峰值 %.2f N·m    跟踪均方根误差 %.2f°'%(meta['peak_Nm'],meta['tracking_rms_deg']))
    fig.savefig(path/'overview.png',dpi=135)
    plt.close(fig)
    if turn and len(list(path.glob('stage_*.png')))>=5:
        stages=sorted(path.glob('stage_*.png'))
        fig=plt.figure(figsize=(14,7.2),facecolor='#091925')
        fig.text(.04,.91,'40 关节蛇形机器人    /    90° 分岔试验',color='white',size=21,weight='bold')
        fig.text(.04,.853,'MuJoCo 动力学截帧     ·     194 mm 内径     ·     橙色为头部     ·     相邻刻度 100 mm     ·     '+path.name,color='#abd4dd',size=12)
        for i,j in enumerate([1,2,4]):
            img=plt.imread(stages[j])
            ax=fig.add_axes([.036+.315*i,.372,.302,.38])
            ax.imshow(img)
            ax.axis('off')
            label=['进入分支','中段转弯','结束姿态'][i] if meta['reason']=='cleared' else ['前段','中段','结束姿态'][i]
            fig.text(.039+.315*i,.77,'%s   /   %.2f s'%(label,float(stages[j].stem.split('_')[-1][:-1])),size=13,color='white')
        for i,(k,v) in enumerate([('关节峰值','%.2f°'%meta['max_deg']),('扭矩峰值','%.2f N·m'%meta['peak_Nm']),('穿透峰值','%.3f mm'%meta['peak_mm']),('穿透 P95','%.3f mm'%meta['p95_mm'])]):
            fig.text(.04+.235*i,.29,k,color='#abd4dd',size=12)
            fig.text(.04+.235*i,.205,v,color='#ffbd79' if i==3 and meta['p95_mm']>=1 else 'white',size=21,weight='bold')
        if (path/'audit.json').exists():
            au=json.loads((path/'audit.json').read_text())
            note=('整机离开交界区后，质心继续前进 %.1f mm。'%au['post_exit_mm'] if au['crossed'] else '未达到整机通过后继续推进 300 mm 的要求。')
            note+=('  全部数值门槛通过。' if au['accepted'] else '  尚未满足全部验收要求。')
            fig.text(.04,.087,note,color='#f2f7fa',size=14)
        fig.savefig(path/'sequence.png',dpi=115)
        plt.close(fig)
if __name__=='__main__':
    for name in sys.argv[1:]: plot(root/name)
