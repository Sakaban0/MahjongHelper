# Mahjong Helper 3.0.0

上海麻雀ソリティアの盤面を画像認識し、取れる牌やペアをゲーム画面に表示する Windows 用ヘルパーです。

## インストール（Windows x64）

[MahjongHelper-Setup-3.0.0.exe をダウンロード](https://github.com/Sakaban0/MahjongHelper/releases/download/v3.0.0/MahjongHelper-Setup-3.0.0.exe) ・ [リリース情報](https://github.com/Sakaban0/MahjongHelper/releases/tag/v3.0.0)

1. 旧版を終了し、設定を引き継ぐ場合は使用中の json フォルダをバックアップします。
2. インストーラーを実行し、確認画面で OK を押します。Python の別途インストールは不要です。
3. スタートメニューから **Mahjong Helper** を起動します。対象ウィンドウを選び、ゲームに合わせて盤面と保有領域を指定します。

インストール先は `%LOCALAPPDATA%\MahjongHelper\app` です。初回設定に登録牌180件を含みます。設定と登録牌は exe 横の `json` に保存され、アンインストール後も残ります。既存の設定がある場合はそちらを優先します。ソース版・ポータブル版から移行する場合はアプリを閉じてから使用中の json をフォルダごとコピーしてください。

## ソース版と開発用フォルダ

| 場所 | 内容 |
| --- | --- |
| Start-Desktop.vbs | ソース版の起動。Windows x64 版 Python 3.12 と初回のネット接続が必要です |
| app/mahjong_helper | アプリ本体、認識データ、効果音、CPU処理用DLL |
| app/json | 初期設定と登録牌。デバッグ機能は初期状態でオフです。盤面・無視領域・保有領域の位置は Solitaire Mahjong Classic 用です。画面に合わせて「領域設定」で調整してください |
| app/config | Python依存関係と設定例 |
| app/tools | exe・インストーラー作成ツールとCPU処理のソース |
| app/tests・app/examples | 自動テストとサンプル盤面 |
| debug | ソース版のクイックデバッグ出力先。実行時に作成します |

[操作ガイド](app/docs/GUIDE.md) ・ [ビルド手順](app/docs/PORTABLE.md) ・ [検証記録](app/docs/VALIDATION.md)

## インストーラーの再作成

Python 3.12 x64、Windows Installer、.NET Framework 4.x の C# コンパイラーを使用します。リポジトリのルートで実行します。

~~~powershell
cd app
.\setup.cmd
.\.venv\Scripts\python.exe -m pip install pyinstaller==6.22.3
.\.venv\Scripts\python.exe -m tools.build_installer
~~~

出力先は `app/dist` です。同じバージョンのポータブル版が存在するときはそれを再利用します。ソースを変更した場合は以前のポータブル版を別の場所に退避してから再ビルドしてください。
