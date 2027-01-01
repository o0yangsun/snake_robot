"""PyCharm: Run to replay. --solve reruns a saved setup in a new folder."""
from presets import preset
from phase3 import ROOT,verify,audit,capture,charts,replay,read,run
import argparse
from datetime import datetime
if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--preset',default=read(preset(ROOT/'best.json'))['name'])
    ap.add_argument('--solve',action='store_true')
    ap.add_argument('--headless',action='store_true')
    ap.add_argument('--video',action='store_true')
    args=ap.parse_args()
    name=args.preset
    if args.solve:
        verify()
        p=read(preset(ROOT/name/'metrics.json'))
        fields='w width scale lead fade steer gain mode offset bias guard'.split()
        name=datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_block'
        run(name,**{k:p[k] for k in fields if k in p})
        audit(name)
        capture(name)
        charts([name])
    if args.video:
        from movie_block import movie
        movie(name)
    if not args.headless: replay(name)
