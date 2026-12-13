from PySide6.QtCore import QThread, Signal, Qt
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QHBoxLayout, QPushButton, QLabel,
                               QTableWidget, QTableWidgetItem, QAbstractItemView, QComboBox)
from PySide6.QtWidgets import QCheckBox, QMessageBox, QScrollArea
from . import improve, improve_dialog
from .scoring import latest, replay, summary


class ScoringThread(QThread):
    progress = Signal(str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, parent, root, base, settings):
        super().__init__(parent)
        self.args = root, base, settings
        self.tuning = False
        self.current = True

    def run(self):
        try:
            args = (*self.args,self.progress.emit,self.isInterruptionRequested)
            report = improve.tune(*args) if self.tuning else replay(*args,current=self.current)
            self.completed.emit(report)
        except Exception as error:
            self.failed.emit(str(error))


class ScoreDialog(QDialog):
    def __init__(self, parent, root, base, settings):
        super().__init__(parent)
        self.root,self.base,self.options = root,base,settings
        self.chosen = None
        self.trials = None
        self.setWindowTitle('精度検証')
        area = self.screen().availableGeometry()
        self.resize(min(880, int(area.width()*.9)), min(560, int(area.height()*.85)))
        layout = QVBoxLayout(self)
        path = QLabel(f'検証対象　{root}')
        path.setWordWrap(True)
        layout.addWidget(path)
        line = QHBoxLayout()
        self.start = QPushButton('一括採点')
        self.cancel = QPushButton('中止')
        self.cancel.setEnabled(False)
        self.filter = QComboBox()
        self.filter.addItems(['全項目', '実用不正解', '厳密不正解', '誤取得', '取り逃し', '判定保留', '検出漏れ解消', '柄', '実用改善', '実用悪化', '厳密改善', '厳密悪化', '処理時間'])
        line.addWidget(self.start)
        line.addWidget(self.cancel)
        line.addStretch()
        line.addWidget(self.filter)
        layout.addLayout(line)
        tools = QHBoxLayout()
        layout.addLayout(tools)
        self.actions = []
        for title,callback in [('収集候補',lambda:improve_dialog.cases(self)),
                               ('取得成功',lambda:improve_dialog.successes(self)),
                               ('苦手な配置',lambda:improve_dialog.statistics(self)),
                               ('履歴・比較',lambda:improve_dialog.history(self)),
                               ('自動探索',lambda:self.run_scores(True)),
                               ('設定を復元',self.restore)]:
            button = QPushButton(title)
            button.setAutoDefault(False)
            button.clicked.connect(lambda checked=False,f=callback:f())
            tools.addWidget(button)
            self.actions.append(button)
        self.actions[-1].setEnabled(bool(settings.tuning_backup))
        self.reopen = QPushButton('探索結果に戻る')
        self.reopen.hide()
        self.reopen.clicked.connect(lambda:self.show_trials(self.trials))
        line.insertWidget(2,self.reopen)
        self.current = QCheckBox('採点に現在の柄しきい値・候補差・明るさを使用（オフで保存時の値）')
        self.current.setChecked(True)
        layout.addWidget(self.current)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setToolTip('実用では☆の判定不明を正解とし、厳密では不正解とします。未検出はどちらも不正解です。\n'
                               '誤取得率は☆のうち取得可、取り逃し率は★のうち取得可以外、判定保留率は★・☆のうち判定不明の割合です。')
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(self.status)
        scroll.setMinimumHeight(68)
        scroll.setMaximumHeight(155)
        layout.addWidget(scroll)
        layout.addWidget(QLabel('採点行をダブルクリックで牌の画像を比較'))
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(['画像', '元の番号', '採点項目', '正解', '前回', '今回', '実用', '厳密'])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().hide()
        layout.addWidget(self.table, 1)
        self.table.cellDoubleClicked.connect(self.show_detail)
        self.worker = ScoringThread(self, root, base, settings)
        self.worker.progress.connect(self.status.setText)
        self.worker.completed.connect(self.completed_run)
        self.worker.failed.connect(self.status.setText)
        self.worker.finished.connect(self.finished_run)
        self.start.clicked.connect(lambda:self.run_scores())
        self.cancel.clicked.connect(self.worker.requestInterruption)
        self.filter.currentIndexChanged.connect(self.refresh)
        self.report = latest(root)
        if self.report:
            self.show_report(self.report)
        else:
            self.status.setText('★・☆・×・段数を指定した画像を採点します。初回の結果が次回の比較基準になります。')

    def show_detail(self,i,column):
        item = self.table.item(i,0)
        if item and item.data(Qt.ItemDataRole.UserRole):
            improve_dialog.detail(self,*item.data(Qt.ItemDataRole.UserRole))

    def restore(self):
        backup = self.options.tuning_backup
        if not all(k in backup for k in improve.PARAMS):
            return
        self.offer(backup)

    def offer(self,params):
        changes = [f'{label}　{getattr(self.options,k)} → {params[k]}'
                   for k,label in zip(improve.PARAMS,improve.LABELS)]
        message = '\n'.join(changes)+'\n設定画面に反映しますか？「保存」で確定します。'
        if QMessageBox.question(self,'認識設定の変更',message)==QMessageBox.StandardButton.Yes:
            self.chosen = params
            self.accept()

    def completed_run(self,result):
        if result is None or not self.worker.tuning:
            self.show_report(result)
            return
        self.trials = result
        self.status.setText('探索が完了しました。')

    def show_trials(self,result):
        d,box,note = improve_dialog.panel(self,'自動探索の結果')
        trials,best = result['trials'],result['best']
        note.setText(('おすすめの設定があります。' if best else '現設定を維持します。安全に精度が上がる候補はありません。')+
                     ' 正解指定の全項目を集計。新しい誤取得がある候補は除外し、同精度なら平均時間を比較します。')
        rows = []
        for i,t in enumerate(trials):
            label = '現在' if not i else '推奨' if i==best else '新規誤取得' if t['danger'] else '候補'
            rows.append([label,*[t['params'][k] for k in improve.PARAMS],
                         f"{t['practical']}/{t['total']}",f"{t['strict']}/{t['total']}",t['unsafe'],t['ms']])
        table = improve_dialog.grid(box,['区分',*improve.LABELS,'実用','厳密','誤取得','平均 ms'],rows)
        table.selectRow(best)
        preview = QPushButton('選択した試行を現在値と比較（変更なし）')
        box.addWidget(preview)
        def inspect():
            if table.currentRow()>=0:
                report = trials[table.currentRow()]['report']
                report['previous'] = '現在値' if table.currentRow() else None
                self.show_report(report)
                self.status.setText('探索プレビュー　'+self.status.text())
                d.reject()
        preview.clicked.connect(inspect)
        apply = QPushButton('推奨値を設定画面に反映…')
        apply.setEnabled(bool(best))
        apply.clicked.connect(d.accept)
        box.addWidget(apply)
        if d.exec() and best:
            self.offer(trials[best]['params'])
        d.deleteLater()

    def run_scores(self,tuning=False):
        self.trials = None
        self.reopen.hide()
        self.worker.tuning = tuning
        self.worker.current = self.current.isChecked()
        for button in self.actions:
            button.setEnabled(False)
        self.current.setEnabled(False)
        self.start.setEnabled(False)
        self.cancel.setEnabled(True)
        self.status.setText('検証中…')
        self.worker.start()

    def finished_run(self):
        self.start.setEnabled(True)
        self.cancel.setEnabled(False)
        for button in self.actions:
            button.setEnabled(True)
        self.actions[-1].setEnabled(bool(self.options.tuning_backup))
        self.current.setEnabled(True)
        if self.trials:
            self.reopen.show()
            self.show_trials(self.trials)

    def reject(self):
        if self.worker.isRunning():
            self.worker.requestInterruption()
            self.status.setText('現在の画像の処理後に中止します。')
            return
        super().reject()

    def show_report(self, report):
        if report is None:
            self.status.setText('採点を中止しました。')
            return
        self.report = report
        params = report.get('settings',{})
        label = ('採点時の3項目　'+' / '.join(str(params.get(k,'―')) for k in improve.PARAMS)
                 if report.get('current_params') else '画像保存時の設定')
        self.status.setText(label+'　'+summary(report))
        self.refresh()

    def refresh(self):
        self.table.setRowCount(0)
        mode = self.filter.currentText()
        if mode == '処理時間':
            self.table.setColumnCount(4)
            self.table.setHorizontalHeaderLabels(['画像', '前回 (ms)', '今回 (ms)', '差 (ms)'])
            for i, board in enumerate(self.report.get('boards', [])):
                self.table.insertRow(i)
                before = board.get('previous_ms')
                delta = board.get('delta_ms')
                values = [board['image'], '―' if before is None else f'{before:.1f}',
                          f"{board['elapsed_ms']:.1f}", '―' if delta is None else f'{delta:+.1f}']
                for column, value in enumerate(values):
                    self.table.setItem(i, column, QTableWidgetItem(value))
            self.table.resizeColumnsToContents()
            return
        self.table.setColumnCount(8)
        self.table.setHorizontalHeaderLabels(['画像', '元の番号', '採点項目', '正解', '前回', '今回', '実用', '厳密'])
        for board in self.report.get('boards', []):
            for row in board['rows']:
                actual = row['actual']
                expected = row['expected']
                if mode != '全項目' and not {
                    '実用不正解': not row['practical_correct'],
                    '厳密不正解': not row['correct'],
                    '誤取得': expected == '取れない' and actual == '取れる',
                    '取り逃し': expected == '取れる' and actual != '取れる',
                    '判定保留': expected in ('取れる', '取れない') and actual == '判定不明',
                    '検出漏れ解消': row['metric']=='検出漏れ解消',
                    '柄': row['metric']=='柄',
                    '実用改善': row.get('practical_change') == '改善',
                    '実用悪化': row.get('practical_change') == '悪化',
                    '厳密改善': row.get('change') == '改善',
                    '厳密悪化': row.get('change') == '悪化',
                }.get(mode):
                    continue
                i = self.table.rowCount()
                self.table.insertRow(i)
                number = f"M{-row['index']}" if row['index']<0 else f"#{row['index']}"
                values = [board['image'], number, row['metric'], expected,
                          row.get('previous', '―'), actual,
                          row.get('practical_change', '正解' if row['practical_correct'] else '不正解'),
                          row.get('change', '正解' if row['correct'] else '不正解')]
                for column, value in enumerate(values):
                    self.table.setItem(i, column, QTableWidgetItem(value))
                self.table.item(i,0).setData(Qt.ItemDataRole.UserRole,
                    (dict(image=board['image'],hash=board['hash']),row))
        self.table.resizeColumnsToContents()
