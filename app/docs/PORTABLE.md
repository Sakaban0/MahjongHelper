# Windows ポータブル版

書き込み可能な場所にフォルダごと置き、MahjongHelper.exe を起動します。_internal と json は必ず同じ場所に置いてください。

| 用途 | Python 版 | exe 版 |
| --- | --- | --- |
| アプリ基準 | app/ | exe と同じフォルダ |
| 設定・プリセット・登録牌 | app/json/ | json/ |
| 検証記録 | debug/ | exe 横の debug/ |
| 認識用データ・効果音 | app/mahjong_helper/ | パッケージ内部の同じ相対配置 |

## 配布前の点検

app で `python -m tools.portable` を実行すると、認識用データ・音源・登録画像の存在と見本パスを検査します。成果物は生成しません。
archive、dist、test-output、tests、examples、.venv、debug、過去の配布ファイルは同梱しません。
見本は設定で参照する画像だけを json/templates にコピーします。

## ビルド

app の仮想環境で `python -m pip install pyinstaller==6.22.3` を実行してから `python -m tools.build_desktop` を実行します。出力先は dist/MahjongHelper-バージョン番号 です。既存フォルダは上書きしません。

このローカル版には設定・登録牌・個人用プリセットをコピーします。第三者への配布前には個人設定の初期化、依存ライブラリのライセンス確認、別PCでの動作検証を行ってください。旧版を更新するときは json と debug をバックアップします。Python 版と exe 版の保存先は独立しています。
