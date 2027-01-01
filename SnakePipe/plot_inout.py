from pathlib import Path
import sys,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
root=Path(__file__).parent/'results'/'phase5'
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,
    'axes.spines.top':False,'axes.spines.right':False})
for name in sys.argv[1:]:
    path=root/name
    meta=json.loads((path/'metrics.json').read_text())
    a=json.loads((path/'audit.json').read_text())
    t=json.loads((path/'times.json').read_text())
    fig=plt.figure(figsize=(12,8.1),facecolor='#0b2131')
    isf=meta['case']=='F'
    note='外壁缠绕' if a['transfer'] else '管口受阻，穿透超限停机'
    title='图 10'+meta['case']+'    /    40 关节蛇形机器人      '+note
    fig.text(.04,.929,title,fontsize=20,weight='bold',color='white')
    fig.text(.04,.88,'MuJoCo   ·   '+name+'     橙色蛇头，金色管口标记。左侧为全景，右侧为斜视特写。',fontsize=12,color='#aad5dd')
    for i in range(3):
        for j,key in enumerate(['wide','close']):
            ax=fig.add_axes([.038+.47*j,.64-i*.221,.452,.205])
            ax.imshow(plt.imread(path/(key+str(i)+'.png')))
            ax.axis('off')
            if not j: ax.text(.018,.84,'%.2f s'%t[i],transform=ax.transAxes,color='white',fontsize=11)
    fig.text(.04,.13,'最大关节角 {max_deg:.2f}°     扭矩峰值 {peak_Nm:.2f} N·m     接触穿透峰值 {peak_mm:.3f} mm     P95 {p95_mm:.3f} mm'.format(**meta),color='white',fontsize=13)
    msg='末帧缠绕 {turns:.2f} 圈    /    持续 {hold_s:.2f} 秒'.format(**a) if a['transfer'] else '未完成外翻，未观察到整机掉落'
    fig.text(.04,.06,msg+('    /    通过仿真验收' if a['accepted'] else '    /    未通过数值验收'),color='#8fe0cc' if a['accepted'] else '#fdb577',fontsize=14)
    fig.savefig(path/'sequence.png',dpi=110)
    plt.close(fig)
    b=np.loadtxt(path/'wrap.csv',delimiter=',',skiprows=1)
    r=np.loadtxt(path/'trace.csv',delimiter=',',skiprows=1)
    dep=np.load(path/'states.npz')['depth']
    fig,axes=plt.subplots(2,2,figsize=(12,7),layout='constrained')
    fig.suptitle(title+'     '+name,fontsize=17,weight='bold')
    for ax in axes.flat:
        ax.grid(alpha=.18)
        ax.set_xlabel('仿真时间 (s)')
    ax=axes[0,0]
    ax.plot(b[:,0],b[:,1],label='管内')
    ax.plot(b[:,0],b[:,3],label='外壁附近')
    ax.legend()
    ax.set_ylabel('刚体原点数')
    ax=axes[0,1]
    ax.plot(b[:,0],b[:,4],color='#087e8b')
    ax.set_ylabel('外壁净缠绕圈数')
    ax=axes[1,0]
    ax.plot(r[:,0],np.degrees(abs(r[:,59:99]).max(1)))
    ax.axhline(90,ls='--',color='#d86830')
    ax.set_ylabel('最大关节角 (°)')
    ax=axes[1,1]
    ax.plot(np.arange(1,len(dep)+1)/1000,dep,color='#087e8b')
    ax.axhline(3,ls='--',color='#d86830')
    ax.set_ylabel('环境接触穿透 (mm)')
    fig.savefig(path/'overview.png',dpi=115)
    plt.close(fig)
