"""Plot the recorded traces with Python."""
from pathlib import Path
import sys,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).parent/'results'/'phase3'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,
                     'grid.alpha':.18,'text.color':'#14304b','axes.labelcolor':'#14304b'})
colors=['#067b86','#e4773c','#526790']
def plot(path):
    a=np.loadtxt(path/'trace.csv',skiprows=1,delimiter=',')
    meta=json.loads((path/'metrics.json').read_text())
    t=a[:,0]
    turn=True
    fig,axes=plt.subplots(2,2,figsize=(13,7.6),layout='constrained')
    fig.suptitle('40 关节蛇形机器人  /  '+('%g mm 半管挡板'%meta['plate_mm'])+'     '+path.name,fontsize=17,weight='bold')
    ax=axes[0,0]
    for i,key in enumerate(['头部','中段','尾部']):
        j=4+i*3
        if turn: ax.plot(a[:,j],a[:,j+1],label=key,color=colors[i])
        else: ax.plot(t,a[:,j]-a[0,j],label=key,color=colors[i])
    if turn:
        ax.set(xlabel='X (mm)',ylabel='Y (mm)')
        ax.axhline(0,color='k',lw=.6,ls=':')
        ax.plot([0,0],[-97,0],lw=4,color='#d84c25',label='挡板')
        ax.set_title('平面轨迹（纵向放大）')
    else: ax.set(xlabel='时间 (s)',ylabel='轴向位移 (mm)')
    ax.legend(ncol=3,fontsize=8)
    ax=axes[0,1]
    for i,key in enumerate(['指令','实际']):
        ax.plot(t,np.degrees(a[:,19+i*40]),label=key,color=colors[i],lw=1.1)
    ax.set(xlabel='时间 (s)',ylabel='第 1 关节角度 (°)')
    ax.legend(ncol=2)
    ax=axes[1,0]
    depth=np.load(path/'states.npz')['depth']
    ax.plot(np.arange(1,len(depth)+1)*.001,depth,lw=.7,color=colors[0])
    ax.axhline(3,ls='--',lw=1,color=colors[1])
    ax.set(xlabel='时间 (s)',ylabel='环境接触穿透 (mm)',title='每步峰值 %.2f mm    P95 %.2f mm'%(meta['peak_mm'],meta['p95_mm']))
    ax=axes[1,1]
    ax.plot(t,np.abs(a[:,99:139]).max(1),color=colors[2],lw=.9)
    ax.axhline(6,ls='--',lw=1,color=colors[1])
    ax.set(xlabel='时间 (s)',ylabel='最大绝对扭矩 (N·m)',title='扭矩峰值 %.2f N·m    跟踪均方根误差 %.2f°'%(meta['peak_Nm'],meta['tracking_rms_deg']))
    fig.savefig(path/'overview.png',dpi=135)
    plt.close(fig)
    times=json.loads((path/'times.json').read_text())
    check=json.loads((path/'audit.json').read_text())
    fig=plt.figure(figsize=(13,8.3),facecolor='#0b2131')
    fig.text(.04,.92,'40 关节蛇形机器人    /    %g mm 半管挡板'%meta['plate_mm'],fontsize=20,weight='bold',color='white')
    fig.text(.04,.87,'MuJoCo   ·   '+path.name+'   /   红色为挡板，蛇头沿 +X 运动。左侧全景，右侧为挡板特写。',fontsize=12,color='#aad5dd')
    for i in range(3):
        for j,key in enumerate(['stage','rim']):
            ax=fig.add_axes([.04+.476*j,.635-i*.221,.45,.202])
            ax.imshow(plt.imread(path/(key+str(i+1)+'.png')))
            ax.axis('off')
            if not j: ax.text(.02,.83,'%.2f s'%times[i+1],transform=ax.transAxes,color='white',fontsize=11)
    fig.text(.04,.116,'峰值关节角 %.2f°      峰值扭矩 %.2f N·m      穿透峰值 %.3f mm      穿透 P95 %.3f mm'%(meta['max_deg'],meta['peak_Nm'],meta['peak_mm'],meta['p95_mm']),color='white',fontsize=14)
    msg='整机通过 %.2f s    /    通过后推进 %.1f mm'%(check['exit_s'],check['post_mm']) if check['crossed'] else '未满足整机通过判据'
    fig.text(.04,.05,msg+('    /    验收通过' if check['accepted'] else '    /    未通过验收'),color='#8fe0cc' if check['accepted'] else '#fdb577',fontsize=14)
    fig.savefig(path/'sequence.png',dpi=115)
    plt.close(fig)
if __name__=='__main__':
    for name in sys.argv[1:]: plot(root/name)
