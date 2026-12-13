"""Review, compare and tune without changing the running board."""
import json
from hashlib import sha256
from dataclasses import replace
from PySide6.QtCore import Qt, QRectF
from PySide6.QtGui import QPainter,QPen,QColor,QPixmap
from PySide6.QtWidgets import (QApplication,QDialog,QVBoxLayout,QHBoxLayout,QLabel,
    QPushButton,QTableWidget,QTableWidgetItem,QAbstractItemView,QScrollArea,QMessageBox)
from . import improve
from .core import Tile,Result,read_image


def panel(parent,title):
    d = QDialog(parent)
    d.setWindowTitle(title)
    size = d.screen().availableGeometry()
    d.resize(min(960,int(size.width()*.88)),min(580,int(size.height()*.82)))
    box = QVBoxLayout(d)
    note = QLabel()
    note.setWordWrap(True)
    note.setTextFormat(Qt.TextFormat.PlainText)
    box.addWidget(note)
    return d,box,note


def grid(box,headers,rows):
    table = QTableWidget(len(rows),len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    for i,row in enumerate(rows):
        for j,value in enumerate(row):
            table.setItem(i,j,QTableWidgetItem(str(value)))
    table.resizeColumnsToContents()
    box.addWidget(table,1)
    return table


def review_case(parent,path,data):
    from .ui import Canvas
    d,box,note = panel(parent,'未確認の盤面に正解を指定')
    note.setText('Q 取れる　W 取れない　E 誤検出　数字 段数　F 柄　R 検出漏れ　右クリックでも指定できます。')
    d.settings = replace(parent.options,**data['recognition_settings'])
    d.base = parent.base
    canvas = Canvas()
    scroll = QScrollArea()
    scroll.setWidget(canvas)
    box.addWidget(scroll,1)
    canvas.review_enabled = canvas.all_tiles = True
    canvas.result = Result([Tile(**t) for t in data['tiles']], [tuple(p) for p in data['pairs']],
                           face_size=data.get('face_size',()))
    canvas.set_image(read_image(path/'board.png'))
    save = QPushButton('指定した正解を採点対象に追加')
    save.setAutoDefault(False)
    box.addWidget(save)
    def commit():
        missing = [dict(index=t.index,rect=t.rect,user_missing=True) for t in canvas.missing.values()]
        if not (missing or canvas.review_marks or canvas.review_layers or canvas.expected_patterns):
            note.setText('少なくとも1枚に正解を指定してください。')
            return
        out = dict(data,user_missing_tiles=missing,tiles=[dict(t) for t in data['tiles']])
        for t in out['tiles']+missing:
            for key,labels in [('user_expected',canvas.review_marks),('user_expected_layer',canvas.review_layers),
                               ('user_expected_pattern',canvas.expected_patterns)]:
                if t['index'] in labels:
                    t[key] = labels[t['index']]
        try:
            with (path/'result.json').open('x',encoding='utf8') as f:
                json.dump(out,f,ensure_ascii=False,indent=2)
        except OSError as e:
            QMessageBox.warning(d,'保存できません',str(e))
            return
        d.accept()
    save.clicked.connect(commit)
    QApplication.instance().installEventFilter(canvas)
    try:
        return d.exec()
    finally:
        QApplication.instance().removeEventFilter(canvas)
        d.deleteLater()


def cases(parent):
    d,box,note = panel(parent,'自動収集した候補')
    paths = sorted(parent.root.glob('review/case-*/candidate.json'),reverse=True)
    pending = []
    rows = []
    for p in paths:
        if (p.parent/'result.json').exists():
            continue
        try:
            data = json.loads(p.read_text(encoding='utf8'))
            rows.append((p.parent.name[5:20],'・'.join(data['reasons']),len(data['tiles'])))
            pending.append(p)
        except (OSError,ValueError,KeyError):
            continue
    note.setText(f'未確認 {len(rows)}件　保存先 {parent.root / "review"}　正解を保存した盤面だけが採点対象になります。')
    table = grid(box,['日時','収集理由','検出枚数'],rows)
    button = QPushButton('選択した盤面を確認')
    box.addWidget(button)
    def show():
        i = table.currentRow()
        if i<0:
            return
        p = pending[i]
        try:
            if review_case(parent,p.parent,json.loads(p.read_text(encoding='utf8'))):
                table.removeRow(i)
                pending.pop(i)
                note.setText(f'正解を保存しました。残り {len(pending)}件。一括採点で反映されます。')
        except Exception as e:
            QMessageBox.warning(d,'候補を開けません',str(e))
    table.cellDoubleClicked.connect(lambda *_:show())
    button.clicked.connect(show)
    d.exec()
    d.deleteLater()


def statistics(parent):
    d,box,note = panel(parent,'苦手な配置のランキング')
    items = improve.weaknesses(parent.report)
    note.setText('正解指定のある全項目の厳密な誤り率順です。横位置は同じ高さの枠、重なりは最大の交差面積から推定。柄は指定がない場合、保存時の認識名です。少数例は参考値です。'
                 if items else '新しく一括採点すると集計されます。')
    grid(box,['分類','条件','指定数','誤り','正解率','誤取得','取り逃し'],
         [(a,b,n,w,f'{1-w/n:.1%}',fp,fn) for a,b,n,w,fp,fn in items])
    d.exec()
    d.deleteLater()


def detail(parent,b,r):
    path = (parent.root/b['image']).resolve()
    if not path.is_relative_to(parent.root.resolve()) or not path.is_file() or sha256(path.read_bytes()).hexdigest()!=b['hash']:
        QMessageBox.warning(parent,'表示不可','元画像が見つからないか、採点後に変更されています。')
        return
    image = QPixmap(str(path))
    d,box,note = panel(parent,'判定の比較')
    note.setText(f"{b['image']}　正解 {r['expected']}　青は指定枠、赤は認識した枠です。旧記録で座標がない場合は青枠のみ表示します。")
    line = QHBoxLayout()
    box.addLayout(line)
    x,y,w,h = r['rect']
    for title,value,rect in [('前回',r.get('previous','記録なし'),r.get('previous_rect')),
                             ('今回',r['actual'],r.get('detected_rect'))]:
        col = QVBoxLayout()
        line.addLayout(col)
        col.addWidget(QLabel(f'{title}　{value}'))
        view = image.copy()
        painter = QPainter(view)
        painter.setPen(QPen(QColor('#0088ff'),5))
        painter.drawRect(QRectF(x,y,w,h))
        if rect:
            painter.setPen(QPen(QColor('#ef3340'),2))
            painter.drawRect(QRectF(*rect))
        painter.end()
        shot = QLabel()
        crop = view.copy(int(max(0,x-w)),int(max(0,y-h)),int(w*3),int(h*3))
        shot.setPixmap(crop.scaled(d.width()//2-35,d.height()-125,Qt.AspectRatioMode.KeepAspectRatio))
        col.addWidget(shot)
    d.exec()
    d.deleteLater()


def history(parent):
    d,box,note = panel(parent,'採点履歴とバージョン比較')
    note.setText('直近30回の取得可否の実用精度（緑）と厳密精度（青）。対象の違う回も含みます。行を選ぶと共通項目だけを最新の採点と比較できます。')
    records = []
    for p in sorted((parent.root/'scores').glob('score-*.json'),reverse=True)[:30]:
        try:
            r = json.loads(p.read_text(encoding='utf8'))
            s = r['access_stats']
            records.append((p,r['created'],r['version'],len(r['boards']),s['実用精度']['total'],
                            s['実用精度']['rate'],s['厳密精度']['rate']))
        except (ValueError,OSError,KeyError,TypeError):
            continue
    plot = QPixmap(700,120)
    plot.fill(QApplication.palette().base().color())
    painter = QPainter(plot)
    for j,color in [(5,QApplication.palette().highlight().color()),(6,QApplication.palette().brightText().color())]:
        last = None
        painter.setPen(QPen(QColor(color),2))
        for i,row in enumerate(reversed(records)):
            if row[j] is None:
                last = None
                continue
            pt = (10+int(i*680/max(1,len(records)-1)),110-round(100*row[j]))
            if last:
                painter.drawLine(*last,*pt)
            painter.drawEllipse(pt[0]-2,pt[1]-2,4,4)
            last = pt
    painter.end()
    graph = QLabel()
    graph.setPixmap(plot)
    graph.setScaledContents(True)
    graph.setMaximumHeight(120)
    graph.setMinimumSize(1,40)
    box.addWidget(graph)
    def rate(x):
        return '―' if x is None else f'{x:.1%}'
    table = grid(box,['日時（新しい順）','版','画像数','可否指定数','実用','厳密'],
                 [(*r[1:5],rate(r[5]),rate(r[6])) for r in records])
    button = QPushButton('選択した回を基準に最新回と比較')
    box.addWidget(button)
    def choose():
        from .scoring import compare,enrich,latest
        i = table.currentRow()
        if i<0:
            return
        try:
            prior = json.loads(records[i][0].read_text(encoding='utf8'))
            report = latest(parent.root)
            if not report:
                return
            for b in report['boards']:
                b.pop('previous_ms',None)
                b.pop('delta_ms',None)
                for row in b['rows']:
                    for k in ('change','previous','previous_rect','practical_change'):
                        row.pop(k,None)
            compare(report,prior)
            report['previous'] = f"{prior['created']} v{prior['version']}"
            parent.show_report(enrich(report))
            d.accept()
        except (OSError,ValueError,KeyError) as e:
            QMessageBox.warning(d,'比較不可',str(e))
    button.clicked.connect(choose)
    d.exec()
    d.deleteLater()


def successes(parent):
    from . import success
    try:
        entries = success.recent(parent.root)
    except Exception as e:
        QMessageBox.warning(parent,'取得記録を開けません',str(e))
        return
    d,box,note = panel(parent,'取得成功候補（参考記録）')
    note.setText(f'直近 {len(entries)} 組（最大200組）。取得前後の画像を照合した推定です。採点・自動探索には使いません。')
    table = grid(box,['記録日時','操作','1枚目','2枚目','照合まで','位置一致'],
                 [(r['recorded'].replace('T',' '),r['source'],*[f['pattern'] for f in r['faces']],
                   f"{r['elapsed_ms']} ms",r['anchors']) for _,r in entries])
    line = QHBoxLayout()
    box.addLayout(line)
    pictures = []
    for title in ('1枚目・前','1枚目・後','2枚目・前','2枚目・後'):
        col = QVBoxLayout()
        line.addLayout(col)
        col.addWidget(QLabel(title))
        label = QLabel()
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pictures.append(label)
        col.addWidget(label)
    details = QLabel()
    details.setWordWrap(True)
    details.setTextFormat(Qt.TextFormat.PlainText)
    box.addWidget(details)
    def show():
        i = table.currentRow()
        if i<0:
            return
        key,record = entries[i]
        try:
            for label,blob in zip(pictures,success.recent(parent.root,key)):
                pix = QPixmap()
                pix.loadFromData(blob)
                label.setPixmap(pix.scaled(125,130,Qt.AspectRatioMode.KeepAspectRatio))
            details.setText('\n'.join(
                f"#{f['index']}　{f['pattern']}　{f['rect']}　{f['auto_reason'] or f['reason']}"
                for f in record['faces']))
        except Exception as e:
            details.setText(str(e))
    table.itemSelectionChanged.connect(show)
    if entries:
        table.selectRow(0)
    d.exec()
    d.deleteLater()
