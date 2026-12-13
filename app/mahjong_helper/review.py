"""Debug-only controls. User answers never modify the recognizer or templates."""
from html import escape
from PySide6.QtCore import Qt, QSize
from PySide6.QtGui import QIcon, QPixmap
from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QVBoxLayout, QTabBar)


def describe(tile, expected=None):
    v = tile.visual
    if tile.index < 0:
        lines = [f'検出漏れ M{-tile.index}', 'ドラッグで移動、Eで削除']
    else:
        level = v.get('estimated_layer')
        if level is None:
            level = tile.level
        def flag(name, yes, no):
            value = v.get(name)
            return '不明' if value is None else yes if value else no
        above = ('あり' if tile.above else flag('higher_blocker','あり','なし'))
        history = [text for k,text in [('history_layer','段数'),('history_pattern','柄の矛盾'),
                                      ('history_blocker','隣牌')] if v.get(k) is not None]
        lines = [f"#{tile.index}　{tile.pattern or '柄不明'}　照合値 {tile.confidence:.1%}",
                 '推定段数　' + ('不明' if level is None else f'{level+1}段'),
                 f"左 {flag('left_blocked','塞がり','空き')}　右 {flag('right_blocked','塞がり','空き')}　上の牌 {above}",
                 '履歴補正　' + ('・'.join(history) or 'なし'),
                 f'{tile.state}　{tile.reason or tile.auto_reason}']
    if expected:
        lines.append('指定した柄　'+expected)
    return '<br>'.join(escape(line) for line in lines)


class PatternDialog(QDialog):
    def __init__(self, parent, tile, expected, base, templates, count):
        super().__init__(parent)
        self.setWindowTitle('本来の柄を指定')
        screen = self.screen().availableGeometry()
        self.resize(min(760,int(.9*screen.width())),min(560,int(.85*screen.height())))
        self.answer = None
        layout = QVBoxLayout(self)
        header = QHBoxLayout()
        image = parent.review_snapshot[0]
        x,y,w,h = map(round,tile.rect)
        from PySide6.QtGui import QImage
        crop = image[y:y+h,x:x+w].copy()
        preview = QLabel()
        if crop.size:
            thumb = QImage(crop.data,crop.shape[1],crop.shape[0],crop.strides[0],QImage.Format.Format_BGR888)
            preview.setPixmap(QPixmap.fromImage(thumb).scaled(58,74,Qt.AspectRatioMode.KeepAspectRatio,
                                                             Qt.TransformationMode.SmoothTransformation))
        header.addWidget(preview)
        label = (f'{count}枚に一括指定' if count>1 else
                 f"現在の認識　{tile.pattern or '不明'}　{tile.confidence:.1%}")
        header.addWidget(QLabel(label+'\n正解指定　'+(expected or 'なし')),1)
        layout.addLayout(header)
        search = QLineEdit()
        search.setPlaceholderText('柄名で絞り込み（例　筒、五、花柄）')
        layout.addWidget(search)
        tabs = QTabBar()
        for group in ('すべて','萬子','筒子','索子','字牌','花牌','その他'):
            tabs.addTab(group)
        layout.addWidget(tabs)
        grid = self.grid = QListWidget()
        grid.setViewMode(QListWidget.ViewMode.IconMode)
        grid.setMovement(QListWidget.Movement.Static)
        grid.setResizeMode(QListWidget.ResizeMode.Adjust)
        grid.setIconSize(QSize(50,64))
        grid.setGridSize(QSize(100,94))
        layout.addWidget(grid)
        names = {n+s:[] for s in '萬筒索' for n in '一二三四五六七八九'}
        names.update({n:[] for n in '東南西北白發中'})
        categories = {name:('萬筒索'.index(name[-1])+1 if len(name)==2 else 4) for name in names}
        for entry in templates:
            names.setdefault(entry['id'],[]).append(base / entry['path'])
        if tile.pattern:
            names.setdefault(tile.pattern,[])
        for name, paths in names.items():
            for path in paths or [None]:
                item = QListWidgetItem(QIcon(QPixmap(str(path))) if path else QIcon(),name)
                item.setToolTip(name)
                grid.addItem(item)
                if name == (expected or tile.pattern) and grid.currentItem() is None:
                    grid.setCurrentItem(item)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        clear = buttons.addButton('柄の指定を解除', QDialogButtonBox.ButtonRole.ResetRole)
        layout.addWidget(buttons)
        ok = buttons.button(QDialogButtonBox.StandardButton.Ok)
        ok.setText('決定')
        def update():
            item = grid.currentItem()
            ok.setEnabled(item is not None and not item.isHidden())
        def filter_items():
            text = search.text().strip()
            tab = tabs.currentIndex()
            for i in range(grid.count()):
                item = grid.item(i)
                name = item.text()
                category = categories.get(name,5 if name.startswith(('花','季')) else 6)
                item.setHidden(text not in name or (tab != 0 and tab != category))
            update()
        def choose():
            if ok.isEnabled():
                self.answer = grid.currentItem().text()
                self.accept()
        def reset():
            self.answer = ''
            self.accept()
        grid.currentItemChanged.connect(update)
        search.textChanged.connect(filter_items)
        tabs.currentChanged.connect(filter_items)
        grid.itemDoubleClicked.connect(choose)
        buttons.accepted.connect(choose)
        clear.clicked.connect(reset)
        buttons.rejected.connect(self.reject)
        update()
