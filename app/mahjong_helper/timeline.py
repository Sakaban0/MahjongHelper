"""Bounded session history. Only explicit Quick Debug exports reach disk."""
from collections import deque
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import copy
import json
import time

import cv2

from . import __version__
from .core import write_image
from .scoring import recognition_settings


class Timeline:
    def __init__(self, seconds=10, limit=24, max_bytes=96*1024**2):
        self.seconds, self.limit, self.max_bytes = seconds, limit, max_bytes
        self.serial = 0
        self.clear()

    def clear(self):
        self.frames = deque()
        self.events = deque(maxlen=256)
        self.size = 0
        self.dropped = 0
        self.clicked = []

    def add(self, image, result, settings, kind='認識', **detail):
        # Captures and analysis images are not subsequently drawn on.
        now = time.monotonic()
        if image.nbytes > self.max_bytes:
            self.dropped += 1
            return
        self.serial += 1
        data = None
        if result is not None:
            data = dict(tiles=[copy.deepcopy(vars(t)) for t in result.tiles],
                        pairs=list(result.pairs), elapsed_ms=result.elapsed_ms,
                        certified=result.certified, face_size=result.face_size,
                        recognition_settings=copy.deepcopy(recognition_settings(settings)))
            if settings.speed_details:
                data['performance'] = dict(getattr(result,'performance',{}))
            if settings.plan_debug and hasattr(result,'plan_info'):
                data['lookahead'] = result.plan_info
        self.frames.append((self.serial, now, image, data, kind))
        self.size += image.nbytes
        while (self.size > self.max_bytes or len(self.frames)>self.limit
               or (kind != '保存時の盤面' and now-self.frames[0][1] > self.seconds)):
            self.size -= self.frames.popleft()[2].nbytes
            self.dropped += 1
        while self.events and self.events[0]['frame'] < self.frames[0][0]:
            self.events.popleft()
        self.note(kind, **detail)
        if kind == '認識' and result is not None and self.clicked:
            from .planner import matches
            for click, faces in self.clicked:
                remaining = [[t.index for t in result.tiles if matches(sig,t)] for sig in faces]
                self.note('クリック後の照合',click_frame=click,remaining=remaining,
                          observation='両方とも同位置に検出' if all(remaining) else
                          '片方だけ同位置に検出' if any(remaining) else '両方とも同位置で未検出')
            self.clicked.clear()
        return self.serial

    def submitted(self, tiles):
        from .planner import signature
        if self.frames:
            self.clicked.append((self.frames[-1][0],tuple(signature(t) for t in tiles)))
            self.clicked = self.clicked[-self.limit:]

    def note(self, event, **detail):
        if self.frames:
            self.events.append(dict(at=time.monotonic(),frame=self.frames[-1][0],
                                    event=event,**copy.deepcopy(detail)))

    def snapshot(self, settings):
        flags = ('ignored_regions','stock_regions','lookahead','reserve_chain','endgame','search_depth','endgame_tiles','search_ms',
                 'failure_wait','check_failure','exclude_failure','failure_limit','pair_click_interval',
                 'batch_pair_interval','board_history','differential','gap_check','pair_ranks',
                 'pair_count','stable_frames','interval_ms','disjoint_pairs')
        return (tuple(self.frames),tuple(self.events),self.dropped,
                {k:copy.deepcopy(getattr(settings,k)) for k in flags})


def export(target, snapshot, number):
    frames, events, dropped, settings = snapshot
    if not frames:
        return
    start = frames[0][1]
    report = dict(version=1, app_version=__version__, saved=datetime.now().isoformat(timespec='seconds'),
                  quick_debug=number, dropped=dropped, settings=settings, frames=[],events=[])
    previous = None
    with TemporaryDirectory(dir=target.parent) as tmp:
        folder = Path(tmp)/'history'
        folder.mkdir()
        for i,(serial,at,image,data,kind) in enumerate(frames,1):
            name = f'board{i}.png'
            write_image(folder/name,image)
            change = None
            if previous is not None and previous.shape == image.shape:
                delta = cv2.absdiff(previous,image)
                mask = cv2.inRange(delta,(0,0,0),(12,12,12))
                if settings.get('ignored_regions'):
                    from .core import region_slices
                    for region in region_slices(settings['ignored_regions'],
                                                image.shape[1],image.shape[0]):
                        mask[region] = 255
                change = cv2.boundingRect(cv2.bitwise_not(mask))
            previous = image
            row = dict(id=serial,ms=round((at-start)*1000),kind=kind,image=name,change=change)
            if data is not None:
                row['result'] = f'frame{i}.json'
                (folder/row['result']).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
                row['tiles'] = [[t['index'],t['rect'],t['state'],t['pattern']] for t in data['tiles']]
                row['pairs'] = data['pairs']
            report['frames'].append(row)
        for item in events:
            event = dict(item)
            event['ms'] = round((event.pop('at')-start)*1000)
            report['events'].append(event)
        content = json.dumps(report,ensure_ascii=False,indent=2)
        (folder/'timeline.json').write_text(content,encoding='utf8')
        (folder/'index.html').write_text(VIEWER.replace('%%DATA%%',content.replace('<',r'\u003c')),encoding='utf8')
        folder.rename(target)


VIEWER = """<!doctype html><html lang="ja"><meta charset="utf-8">
<title>上海ヘルパー｜時系列デバッグ</title>
<style>
body{margin:2vh 3vw;background:#111a22;color:#eef5f7;font:15px system-ui}
header,nav{display:flex;gap:12px;align-items:center;flex-wrap:wrap;margin-bottom:12px}
strong{font-size:20px}button,a{background:#213445;color:#fff;padding:7px 12px;border:1px solid #406075;border-radius:6px;cursor:pointer}
main{display:grid;grid-template-columns:minmax(0,1fr) 320px;gap:16px}
canvas{width:100%;max-height:74vh;object-fit:contain}input[type=range]{flex:1}
aside{max-height:75vh;overflow:auto}aside button{display:block;text-align:left;width:100%;margin-bottom:4px}
.active,button:hover{background:#136958}small{color:#97e8db}pre{white-space:pre-wrap;overflow-wrap:anywhere}
@media(max-width:800px){main{display:block}aside{max-height:32vh}}
</style>
<header><strong>上海ヘルパー　時系列デバッグ</strong><span id="title"></span>
<label><input id="boxes" type="checkbox" checked>牌の枠</label>
<label><input id="changes" type="checkbox">変化範囲</label><a id="file">判定JSON</a></header>
<nav><button id="prev">前へ</button><button id="play">再生</button><button id="next">次へ</button>
<input id="slider" type="range" min="0" value="0" aria-label="時系列の位置"></nav>
<main><section><canvas id="board"></canvas><pre id="detail"></pre></section><aside id="events"></aside></main>
<script>
const log=%%DATA%%;
const el=id=>document.getElementById(id), rows=log.events, slider=el('slider'), canvas=el('board'), ctx=canvas.getContext('2d');
let pos=0,timer,version=0;
slider.max=rows.length-1;
function stop(){clearTimeout(timer);timer=null;el('play').textContent='再生'}
function show(i){
 pos=Math.min(rows.length-1,Math.max(0,i));slider.value=pos;
 const e=rows[pos], f=log.frames.find(x=>x.id===e.frame), img=new Image(), n=++version;
 el('title').textContent='+'+e.ms+' ms　'+e.event+'　'+f.image;
 el('detail').textContent=JSON.stringify(e,null,2);
 el('file').hidden=!f.result;el('file').href=f.result||'#';
 Array.from(el('events').children).forEach((b,j)=>b.classList.toggle('active',j===pos));
 el('events').children[pos].scrollIntoView({block:'nearest'});
 img.onload=()=>{
 if(n!==version)return;
 canvas.width=img.width;canvas.height=img.height;ctx.drawImage(img,0,0);
 ctx.lineWidth=3;ctx.font='bold 15px system-ui';
 if(el('boxes').checked)for(const [id,r,state] of f.tiles||[]){
 ctx.strokeStyle=ctx.fillStyle=state==='取れる'?'#67ff70':'#ffd166';
 ctx.strokeRect(...r);ctx.fillText('#'+id,r[0],Math.max(15,r[1]-3))}
 if(el('changes').checked&&f.change){ctx.strokeStyle='#ff709d';ctx.strokeRect(...f.change)}
 const map=new Map((f.tiles||[]).map(t=>[t[0],t[1]]));
 const pairs=e.route||f.pairs||[];
 if(el('boxes').checked)pairs.forEach(([a,b],j)=>{
 if(!map.has(a)||!map.has(b))return;ctx.strokeStyle=e.route&&j?'#df8dff':'#00e5ff';
 ctx.setLineDash(e.route&&j?[8,6]:[]);ctx.beginPath();
 for(const id of [a,b]){const [x,y,w,h]=map.get(id);ctx.lineTo(x+w/2,y+h/2)}ctx.stroke()});
 ctx.setLineDash([]);ctx.strokeStyle='#ff625a';
 for(const [x,y] of e.centers||[]){ctx.beginPath();ctx.arc(x,y,14,0,Math.PI*2);ctx.stroke()}
 };
 img.src=f.image;
}
function go(i){stop();show(i)}
rows.forEach((e,i)=>{const b=document.createElement('button');b.textContent='+'+e.ms+' ms　'+e.event;b.onclick=()=>go(i);el('events').append(b)});
function tick(){if(pos===rows.length-1){stop();return}
 timer=setTimeout(()=>{show(pos+1);tick()},Math.max(140,Math.min(2000,rows[pos+1].ms-rows[pos].ms)))}
el('play').onclick=()=>{if(timer){stop();return}if(pos===rows.length-1)show(0);el('play').textContent='停止';tick()};
el('prev').onclick=()=>go(pos-1);el('next').onclick=()=>go(pos+1);
slider.oninput=()=>go(+slider.value);
el('boxes').onchange=el('changes').onchange=()=>show(pos);show(0);
</script></html>"""
