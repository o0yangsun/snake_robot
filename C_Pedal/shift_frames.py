"""Save actual MuJoCo frames even in environments without Pillow."""
import struct
import zlib
import mujoco as mj

def save_png(path,pixels):
    def chunk(tag,data):
        return struct.pack('>I',len(data))+tag+data+struct.pack('>I',zlib.crc32(tag+data))
    h,w,c=pixels.shape
    assert c==3
    stream=b''.join(b'\x00'+row.tobytes() for row in pixels)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',w,h,8,2,0,0,0))+
                     chunk(b'IDAT',zlib.compress(stream))+chunk(b'IEND',b''))

def frames(m,poses,origin,folder):
    d=mj.MjData(m)
    cam=mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    m.vis.global_.offwidth=1400
    m.vis.global_.offheight=640
    opt=mj.MjvOption()
    opt.sitegroup[:]=0
    with mj.Renderer(m,height=640,width=1400) as r:
        for name,q in poses.items():
            d.qpos[:]=q
            mj.mj_forward(m,d)
            cam.lookat[:]=origin+[-.18,0,-.02]
            cam.distance=1.05
            cam.azimuth=68
            cam.elevation=-18
            r.update_scene(d,camera=cam,scene_option=opt)
            save_png(folder/(name+'.png'),r.render())
        cam.lookat[:]=d.subtree_com[0]
        cam.distance=2.18
        cam.azimuth=80
        cam.elevation=-22
        r.update_scene(d,camera=cam,scene_option=opt)
        save_png(folder/'full.png',r.render())
