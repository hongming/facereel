# FaceReel — 本地人脸参考素材检索 MVP

FaceReel 是一个**完全本地运行**的离线工具：你提供 1–10 张**已获授权**的参考人物照片，它在本地图片目录和视频目录中找出目标人物出现的图片与时间段，生成静态 HTML 报告、JSON/CSV 结果、可选的剪辑片段，并提供实测性能基准与离线阈值评估。

- 推理栈：InsightFace **2.2** 官方 `FaceAnalysis`（SCRFD `det_10g.onnx` + ArcFace `w600k_r50.onnx`，模型包 `buffalo_l`）+ ONNX Runtime + OpenCV + NumPy + FFmpeg。
- 只加载 `detection` 与 `recognition` 两个模块；不加载 age/gender，不训练模型，不使用视觉语言大模型，不调用任何云端 AI 或遥测服务。
- 参考照片、素材、人脸向量与报告**只留在本机**；原素材只读，绝不修改或删除。

> **准确率声明**：余弦相似度**不是**身份概率。`candidate_threshold` / `strong_match_threshold` 的默认值（`0.35` / `0.50`）只是官方 ArcFace 常见经验起点，**不是经过验证的准确率标准**。没有人工标注时，FaceReel 不声称任何识别准确率；`evaluate` 只在你提供 `data/ground_truth.csv` 后给出基于标注的实测指标。

> **模型许可**：InsightFace 库代码为 MIT 许可；其**预训练模型仅限非商业研究用途**（见官方 README）。商业使用前请自行确认模型许可。本项目只自动下载以下官方资源：InsightFace 官方 GitHub Release `model-zoo` 的 `buffalo_l.zip`（https://github.com/deepinsight/insightface/releases/download/model-zoo/buffalo_l.zip ），以及可选的 OpenCV Zoo 模型（YuNet / SFace，仅在你显式切换 `backend: opencv` 或调用时下载）。

---

## 0. Quickstart（普通用户版）

> 照着这一节从头做一遍就能运行。下面以 **macOS** 为例（本项目在 Apple Silicon Mac 上开发验证），所有命令都在**项目根目录**执行。只有「安装依赖 + 下载模型 + 首次百度授权」需要联网；真正的人脸检索全部在本机完成，参考照片、素材和人脸向量不会上传到任何云端识别服务。

### 0.1 安装必备环境与 InsightFace 模块（只需一次）

1. 打开「终端」（Terminal）。
2. 安装 Homebrew（如果已经装过，跳过这步）：

   ```bash
   /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
   ```

3. 安装 `uv`（Python 环境管理器）和 FFmpeg（视频解码与片段导出需要）：

   ```bash
   brew install uv ffmpeg
   ```

4. 进入项目目录，安装全部 Python 依赖（包含 InsightFace 2.2 和所有必备模块）：

   ```bash
   cd /Users/stellartalk/Documents/ChatGPT/facereel
   uv sync
   ```

   - 不需要单独安装 Python：`uv` 会自动按项目要求使用 Python 3.12，并把 `.venv` 建在项目里。
   - `uv sync` 会按 `uv.lock` 安装固定版本：**InsightFace 2.2**（官方 `FaceAnalysis`）、**onnxruntime**、**opencv-python**、**numpy**、**pillow / pillow-heif**（含 iPhone HEIC 支持）、**pyyaml**、**rich**、**psutil**、**requests**、**pytest**。不需要再手动 `pip install insightface`，也不要在命令末尾附加多余的包名。
   - 如果出现代理/网络错误，先关闭代理软件，或在当前终端执行：
     `unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY`，然后重试 `uv sync`。

5. 首次下载官方模型并做环境自检：

   ```bash
   uv run python main.py doctor
   ```

   - 第一次运行会自动从 InsightFace 官方 GitHub Release 下载 `buffalo_l` 模型包（约 288.6 MB）到 `models/insightface/models/buffalo_l/`，并校验官方 SHA-256；下载中断时重新运行 `doctor` 会续传。
   - 自检会检查依赖、FFmpeg、推理后端（默认 `CPUExecutionProvider`，只用本机 CPU）、模型加载和空白图推理冒烟；全部通过即可开始使用。之后检索可**完全离线**运行，不再访问网络。
   - 说明：模型包只需下载一次；InsightFace 预训练模型仅限非商业研究用途（见顶部许可说明）。

### 0.2 百度网盘开放平台应用创建与登录授权（只搜百度网盘时需要）

如果只检索本机目录（`data/images`、`data/videos`），可以跳过这一节。

**A. 在百度网盘开放平台创建应用**

1. 用浏览器打开百度网盘开放平台：<https://pan.baidu.com/union/>，用你的百度账号登录，并按页面提示完成开发者认证。
2. 进入控制台创建应用（应用名称可填 `FaceReel`）。本工具需要的 OAuth 权限为 `basic,netdisk`（账号基础信息 + 网盘文件读取）；按控制台指引勾选/申请对应能力，提交后等待审核通过。
3. 审核通过后，在应用详情/凭证页找到以下 4 个值：
   - `AppID`
   - `AppKey`
   - `SecretKey`
   - `SignKey`
4. 关于授权回调地址：本项目默认使用 `oob`——授权完成后百度页面会直接显示授权码，**不需要自己搭建回调服务器**。如果你的应用在开放平台登记了自定义回调地址（必须是可访问的 HTTPS 地址，不能是本地 IP 或 localhost），请记下它，授权时要用同一个地址（见下文 `--redirect-uri`）。

**B. 把凭证保存为环境变量（只保存在本机，不要写进 config.yaml 或代码仓库）**

在终端执行 `nano ~/.zshenv`，在文件末尾追加下面 4 行（把引号里的内容换成你的真实值）：

```bash
export BAIDU_PAN_APP_ID='你的AppID'
export BAIDU_PAN_APP_KEY='你的AppKey'
export BAIDU_PAN_SECRET_KEY='你的SecretKey'
export BAIDU_PAN_SIGN_KEY='你的SignKey'
```

保存并退出（nano 中按 `Ctrl+O` 回车保存，`Ctrl+X` 退出），然后执行：

```bash
chmod 600 ~/.zshenv
source ~/.zshenv
```

- 以后新开的终端会自动读取这 4 个环境变量。如果已经开着的终端提示「缺少百度网盘开放平台凭证环境变量」，执行 `source ~/.zshenv` 或重开终端即可。
- **安全提醒**：不要把密钥贴到聊天、截图、README 或 Git 中。若怀疑泄露，请到开放平台重置密钥并更新 `~/.zshenv`。

**C. 首次登录授权（OAuth，一次性）**

```bash
cd /Users/stellartalk/Documents/ChatGPT/facereel
uv run python main.py baidu auth
```

1. 终端会打印授权 URL 并尝试自动打开浏览器。
2. 在浏览器中登录百度账号，确认授权。
3. 页面会显示一串授权码，复制它，粘贴回终端按回车（授权码 10 分钟内有效，且只能使用一次）。
4. 看到「百度网盘授权成功」就完成了。令牌保存在项目外的 `~/.config/facereel/baidu_token.json`（权限 600）；程序不会打印令牌，`refresh_token` 刷新后会自动轮换保存。

补充：

- 如果浏览器没有自动打开：复制终端里的 URL 手动打开，或加 `--no-open` 只打印 URL。
- 如果开放平台登记了自定义回调地址，授权时保持完全一致：

  ```bash
  uv run python main.py baidu auth --redirect-uri 'https://你的回调地址'
  # 也可以先 export BAIDU_PAN_REDIRECT_URI='https://你的回调地址'
  # 非交互：uv run python main.py baidu auth --code '授权码或完整回调URL'
  ```

- 检查授权状态、浏览网盘找到要检索的目录：

  ```bash
  uv run python main.py baidu status
  uv run python main.py baidu ls /
  uv run python main.py baidu ls "/照片备份/通工2000"
  ```

- 如果提示未授权或授权失效，重新执行 `uv run python main.py baidu auth`。`uv run python main.py baidu logout` 会删除本机保存的令牌。
- 遇到 `ProxyError` / 连接失败：你的终端可能继承了失效的系统代理，先执行
  `unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY` 再重试。

### 0.3 准备参考照片和待检索素材

1. **参考照片（必须）**：把目标人物的照片放进 `data/reference/person_001/`。
   - 支持 1–10 张，格式 `jpg / jpeg / png / heic / heif`；请只使用本人或已获得明确授权的照片。
   - 建议用清晰、正脸、单人照片。一张参考照里如果有多张人脸，程序会**拒绝该张并提示**，不会自动挑选最大人脸。
2. **本地检索素材（可选）**：
   - 图片放进 `data/images/`（可递归子目录，支持中文/空格文件名）。
   - 视频放进 `data/videos/`（`mp4 / mov / m4v`，可递归子目录）。
   - 程序只读原文件，绝不修改或删除。
3. **百度网盘素材（可选）**：不用手动下载，保持网盘目录结构即可；程序会把**原始文件**下载到临时缓存，分析完成后自动清理。

### 0.4 手动运行

所有命令都在项目根目录执行：

```bash
cd /Users/stellartalk/Documents/ChatGPT/facereel

# 环境自检（可选，随时可运行）
uv run python main.py doctor

# ① 只搜本地图片
uv run python main.py search --reference data/reference/person_001 --images data/images

# ② 只搜本地视频（默认每秒采样 2 帧，可选 1 / 2 / 5 / 10）
uv run python main.py search --reference data/reference/person_001 --videos data/videos --sample-fps 2

# ③ 本地图片 + 视频一起搜，并导出命中视频片段（H.264/AAC，保留原音轨，默认前后各留 3 秒）
uv run python main.py search --reference data/reference/person_001   --images data/images --videos data/videos --sample-fps 2 --export-clips

# ④ 检索百度网盘目录（参考照片仍用本地目录；网盘目录换成你自己的路径）
uv run python main.py search --reference data/reference/person_001   --baidu-dir "/照片备份/通工2000" --baidu-kind all --sample-fps 2

#    只搜网盘图片 / 只搜网盘视频：把 --baidu-kind all 换成 images 或 videos
#    需要导出视频片段：再加 --export-clips

# ⑤ 想保留多份报告时，指定单独的 output 目录（不写则默认 output/）
uv run python main.py search --reference data/reference/person_001   --images data/images --output output_2026-12-18

# ⑥ 清理本项目生成的报告/缩略图/片段（不触碰你的原始素材）
uv run python main.py clean --yes
```

注意：

- `--baidu-dir` **不能和** `--images` / `--videos` 同时使用（一次运行只选一种媒体来源）。
- 视频默认按 2 fps 采样；视频默认不导出片段，需要时加 `--export-clips`。
- 卡住或进度条显示异常时，可加 `--plain` 使用纯文本日志；参数含义见第 3、4 节。

### 0.5 打开报告看结果

```bash
open output/reports/index.html
```

> 请用完整的浏览器（Chrome / Safari）打开 `index.html`（双击文件或上面的 `open` 命令）。编辑器的内置预览、聊天软件/快速预览面板可能不执行页面脚本，看起来会像空白模板。

| 位置 | 内容 |
|---|---|
| `output/reports/index.html` | **主报告**（完全离线、无 CDN）：顶部是参考人物与统计；中间是可筛选（全部 / 高相似度候选 / 待人工复核）、可排序的命中图片卡片和视频卡片，点图片可放大；底部是质量统计、性能概览与错误列表。 |
| `output/reports/results.json` | 完整结构化结果（`run`、`stats`、`images[]`、`videos[]`、`errors[]`、`quality`、`performance`）。 |
| `output/reports/results.csv` | 可用 Excel 直接打开的表格（一行一个命中图片或视频片段）。 |
| `output/reports/observations.json` | 每张图片和每个采样帧的最高相似度等观察值（不含人脸向量），可用于 `evaluate` 离线评估阈值。 |
| `output/reports/benchmark.json` | 本次运行的实测性能数据。 |
| `output/thumbnails/`、`output/images/`、`output/clips/` | 报告缩略图、命中图片标注预览、导出的视频片段（仅 `--export-clips` 时生成）。 |

- 等级含义：`strong` 高相似度候选（余弦 ≥ `strong_match_threshold`，默认 0.50）；`review` 待人工复核（余弦在 `candidate_threshold`–`strong_match_threshold` 之间，或视频命中帧数不足，含单帧命中）。**余弦相似度不是身份概率**，默认阈值是实验起点，请按「候选排序 + 人工复核」使用。
#### 本次真实检索结果（2026-12-18，百度网盘 `/照片备份/通工2000`）

命令：`uv run python main.py search --reference data/reference/person_001 --baidu-dir "/照片备份/通工2000" --baidu-kind all --sample-fps 2 --plain`

| 项目 | 实测结果 |
|---|---|
| 参考人物 | 本地 `data/reference/person_001`，10 张参考照片全部可用，`mean_l2` 模板（512 维） |
| 媒体来源 | 百度网盘 `/照片备份/通工2000`，遍历 6 个目录；找到 467 个媒体文件（451 张图片 + 16 个视频，共 2,665.4 MB；跳过 19 个不支持的文件） |
| 下载 | **下载原始文件**（非缩略图），467 成功 / 0 失败，2,665.4 MB，耗时 **265.72 秒**（4 线程并发，平均约 10 MB/s）；临时缓存已自动清理 |
| 图片检索 | 扫描 451 张，失败 0；检出人脸 1,974 张；**命中 28 张**（高相似 25、待复核 3）；相似度范围 0.363–0.831，均值 0.695，最高三张 0.831 / 0.815 / 0.803；3 张待复核分数为 0.384 / 0.373 / 0.363；图片阶段 97.28 秒（平均 0.216 秒/张，约 4.64 张/秒） |
| 视频检索 | 扫描 16 个，失败 0；2 fps 采样 1,151 帧（累计 602.26 秒视频）；检出人脸 1,675 张（746 帧含人脸）；**命中 0 个视频 / 0 个候选片段**；视频阶段 112.71 秒（**5.34× 实时**） |
| 总处理耗时 | **477.15 秒**（约 7 分 57 秒；模型加载 0.52 秒）；CPU 峰值内存约 1,154 MB |
| 错误 / 片段 | `errors: []`（0 个错误）；未启用 `--export-clips`，导出片段 0 个 |
| 人脸质量（全部 3,649 张检出人脸） | `<40px` 382 张（10.5%）、`40–79px` 1,068 张（29.3%）、`80–111px` 870 张（23.8%）、`112–159px` 343 张（9.4%）、`≥160px` 986 张（27.0%） |
| 报告 | `output/reports/index.html`（及同目录 `results.json` / `results.csv` / `observations.json` / `benchmark.json`）；报告中的路径已重写为 `baidu:///照片备份/通工2000/...` 逻辑地址 |

> 说明：本次使用默认阈值 `candidate=0.35`、`strong=0.50`（实验参数），没有人工标注真值，因此上述「命中」只是需要人工复核的候选结果，**不是经过验证的准确率**。本次输出仅保存在本机 `output/`（已被 `.gitignore` 忽略，未提交到 GitHub）。

### 0.6 百度网盘补充说明（限额、缓存与错误处理）

- 处理流程：官方 OAuth → 官方 `method=list` 逐目录分页递归列举 → 筛选支持的图片/视频 → 用 `filemetas` 取 `dlink` 并下载**原始文件**到临时缓存 `output/cache/baidu/`（不是缩略图通道）→ 本地 InsightFace 分析 → 生成报告 → 清理缓存。
- 默认安全上限（在 `config.yaml` 的 `baidu:` 段可调）：`max_files: 1000`（媒体文件数）、`max_directories: 200`（遍历目录数）、`max_file_gb: 4`（单文件）、`max_total_gb: 10`（总大小）、`download_workers: 4`（并发下载线程 1–8）。超出会明确报错并停止；范围太大时缩小 `--baidu-dir` 或调大配置。
- 单个文件下载失败（链接过期、网络中断、大小不一致等）会记录为 `errors[]` 中 `stage: "fetch"` 的条目并继续其它文件；`dlink` 过期会自动刷新，下载支持断点续传并校验最终大小。
- 缓存默认在报告生成后删除（`baidu.keep_cache: false`）；设为 `true` 才保留，`main.py clean` 也会清理 `output/cache`。报告与 JSON 中的路径会重写为 `baidu:///网盘路径/文件`，不会出现本地缓存路径、`access_token`、`dlink` 或签名 URL。
- 退出码 `5` 表示百度网盘未授权/授权失效/API 或目录错误；缺少授权时会在加载模型前快速失败并提示运行 `baidu auth`。
- 限制：当前不使用缩略图做预筛；视频必须下载原文件后由 FFmpeg 解码采样，不支持官方预览流采样；仅使用官方开放平台接口访问授权目录，只读使用，不抓取分享页、不绕过验证码/提取码；请只检索你有权访问和处理的素材。更多细节见第 4、5、10 节。

---

## 1. 环境与安装

开发与验证环境：MacBook Air (Apple Silicon arm64, macOS)、`uv 0.13.1`、Python 3.12.15（由 uv 管理，项目 `.venv`）、FFmpeg 9.0.2 / ffprobe。无需 Rosetta、CUDA、Docker 或任何云服务。

依赖在 `pyproject.toml` 中固定并已由 `uv.lock` 锁定（官方 PyPI）：

| 组件 | 版本 | 用途 |
|---|---|---|
| insightface | 2.2 | 官方 `FaceAnalysis`、SCRFD 检测、ArcFace 特征、对齐 |
| onnxruntime | 1.32.0 | ONNX 推理（CPUExecutionProvider 为默认） |
| opencv-python | 5.1.0.95 | 绘图标注、图像处理、可选 OpenCV fallback 引擎 |
| numpy | 2.5.5 | 向量运算 |
| pillow / pillow-heif | 13.0.0 / 1.9.0 | EXIF 方向校正、图片解码、HEIC/HEIF 支持 |
| pyyaml / rich / psutil / requests | 6.0.5 / 15.0.0 / 7.2.2 / 2.34.2 | 配置、终端进度、内存统计、模型下载 |
| pytest | 9.2.0 | 测试 |

安装命令（在项目根目录）：

```bash
cd /Users/stellartalk/Documents/ChatGPT/facereel
uv sync
```

- `uv sync` 使用官方 PyPI。如果本地 shell 里设置了失效的代理，请先检查 `env | grep -i proxy` 并关闭代理软件或 `unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY`。
- 请勿在 `pip install` 命令末尾粘贴多余的参数（例如 `some-package`），否则 pip 会尝试安装它并报错。
- 如需手动创建 venv + pip：`.venv/bin/python -m pip install insightface==2.2 pillow pillow-heif pyyaml rich psutil pytest`（不推荐，优先 `uv sync`）。
- FFmpeg / ffprobe 需在 `PATH` 中（或通过环境变量 `FFMPEG_BIN` / `FFPROBE_BIN` 指定）。`doctor` 会检查。

### 模型下载与离线使用

`buffalo_l` 约 288.6 MB（zip），FaceReel 从官方 GitHub Release（`model-zoo` 标签）下载到 `models/insightface/models/buffalo_l/`（与官方 `FaceAnalysis` 目录布局一致）。下载细节：

- 当 `github.com` 直连缓慢或不可达时，会先通过**官方 GitHub REST API**（`api.github.com/repos/deepinsight/insightface/releases/...`，同一官方发布资产）解析一次签名 CDN 重定向地址，再用该地址并发分片下载（不使用任何第三方镜像）；两种官方入口都失败时回退到标准 Release URL。
- 分片可续传（`models/insightface/models/buffalo_l.zip.parts/`），中断后重新运行 `doctor` 会从断点继续；每片和合并后的总大小都会校验。
- 合并后的 zip 会按官方 Release API 公布的 **SHA-256**（`80ffe37d8a5940d59a7384c201a2a38d4741f2f3c51eef46ebb28218a7b0ca2f`）校验，不匹配会删除并报错；随后校验 ZIP 成员并安全解压。

`doctor` 或首次 `search` 会自动触发下载，成功后即可**完全离线**运行；之后不再访问网络。下载的模块只加载：

- `det_10g.onnx`（SCRFD 人脸检测，约 17 MB）
- `w600k_r50.onnx`（ArcFace ResNet50 识别，约 174 MB，512 维向量）

zip 中其余官方文件（`genderage.onnx`、`2d106det.onnx`、`1k3d68.onnx`）不会被 FaceReel 加载。

ONNX Runtime 遥测在 `facereel/__init__.py` 中通过 `ORT_DISABLE_TELEMETRY=1` 关闭。本项目只把 `config.yaml` 中显式配置的 provider（默认仅 `CPUExecutionProvider`）传给 ONNX Runtime，因此即使本机列出了 `AzureExecutionProvider`，也不会被使用。

---

## 2. 放入你的授权测试素材

```text
data/reference/person_001/   ← 目标人物参考照片 1–10 张（jpg/jpeg/png/heic/heif）
data/images/                 ← 待检索图片（可递归子目录；支持中文、空格、特殊字符文件名）
data/videos/                 ← 待检索视频（mp4/mov/m4v，可递归子目录）
data/ground_truth.csv        ←（可选）人工标注，复制 data/ground_truth.example.csv 修改
```

- 参考照片：单张照片里有多张人脸时会**拒绝该张并提示**，不会自动挑选最大人脸；无脸、严重模糊（112×112 对齐后 Laplacian 方差低于 `min_blur_laplacian: 12.0`）、特征异常的照片也会被跳过并报告。至少需要一张可用照片。请只放你本人或已获明确授权的照片。
- 目录为空、没有匹配、个别文件损坏都不会中止任务；单文件异常会记录在报告和 `errors` 中。
- 自动测试**不下载任何陌生人的照片**，真实人脸相关的识别准确率由你在本地用授权素材验证。

---

## 3. 常用命令与完整参数（可直接复制）

```bash
cd /Users/stellartalk/Documents/ChatGPT/facereel

# 0) 同步依赖（首次）
uv sync

# 1) 环境自检：依赖、HEIC、FFmpeg、可用 provider（会列出 CoreML 是否可用，但不强制使用）、模型文件、真实模型加载与一次空白图推理冒烟
uv run python main.py doctor

# 2) 只搜图片
uv run python main.py search --reference data/reference/person_001 --images data/images

# 3) 只搜视频（默认采样 2 fps；可选 1/2/5/10）
uv run python main.py search --reference data/reference/person_001 --videos data/videos --sample-fps 2

# 4) 图片 + 视频全量检索，并导出候选片段（FFmpeg，默认前后各 3 秒，重叠自动合并，有音轨则保留）
uv run python main.py search --reference data/reference/person_001 \
  --images data/images --videos data/videos --sample-fps 2 --export-clips

# 5) 性能基准（真实模型、真实耗时；--duration 60 表示每段视频最多处理前 60 秒，0 表示完整视频）
uv run python main.py benchmark --videos data/videos --duration 60
#    可选同时测图片： --images data/images
#    可选使用真实参考目录： --reference data/reference/person_001

# 6) 有标注后做离线阈值评估（不重新推理）
uv run python main.py evaluate --observations output/reports/observations.json \
  --ground-truth data/ground_truth.csv --thresholds 0.25,0.30,0.35,0.40,0.50

# 7) 清理本项目生成的报告/预览/剪辑（保留你的原素材；只清理带 FaceReel 标记的输出目录）
uv run python main.py clean --yes

# 8) 运行测试
uv run pytest -q
```

报告输出在 `output/reports/index.html`（完全离线、无 CDN，可直接双击用浏览器打开）；同目录还有 `results.json`、`results.csv`、`observations.json`；`benchmark.json` 在 `output/reports/`（search 与 benchmark 命令都会写出）。

常用参数：

- `search`：`--reference`（必填）、`--images` / `--videos`（至少一个）、`--sample-fps {1,2,5,10}`、`--merge-gap-seconds`、`--minimum-hits`、`--clip-padding-before`、`--clip-padding-after`、`--export-clips`、`--candidate-threshold`、`--strong-match-threshold`、`--output`、`--plain`（强制纯文本进度）、`--config`。
- `doctor`：`--no-download`、`--json`。
- `benchmark`：`--videos`（必填）、`--duration`（默认 60，0 = 完整）、`--sample-fps`、`--reference`、`--images`、`--output`、`--json`、`--plain`。
- `evaluate`：`--observations`、`--ground-truth`（默认 `data/ground_truth.csv`）、`--thresholds`（逗号分隔余弦阈值）、`--merge-gap-seconds`、`--output`（输出目录，写入 `<目录>/reports/evaluation.json`；默认 `config.yaml` 的 `output.dir`；也可直接给 `.json` 文件路径）、`--json`。
- `clean`：`--yes`、`--output`。

退出码：`0` 成功；`2` 配置/参考照片/标注/评估/输入目录问题；`3` 模型问题（含下载失败）；`4` 缺少 FFmpeg；`5` 百度网盘未授权/授权失效/API 或目录访问错误；`130` Ctrl+C 中断。单文件解码失败不会导致非零退出，而是记录在 `errors` 中。

---

## 4. 处理规则

### 4.1 参考人物注册
- 最多读取 10 张（超出时按文件名排序取前 10 张并警告）；EXIF 方向自动校正；HEIC/HEIF 通过 `pillow-heif` 解码。
- 每张照片检测全部人脸：0 张 → 跳过并报告；多于 1 张 → 跳过并提示“不会自动选择最大人脸”；严重模糊/特征异常/维度不一致 → 跳过并报告。每张参考照片都有独立的结果。
- 每张照片的向量做 L2 归一化；多张模板 = 归一化向量的均值再做 L2 归一化。记录每张参考照片与模板的余弦相似度、质量信息。
- 模板只保存在内存中，不写数据库、不持久化留存；日志与报告中不包含完整向量的数值（`observations.json` 仅保存相似度、框、质量与时间，用于离线评估）。

### 4.2 图片检索
- 递归扫描 `--images`，支持 `.jpg .jpeg .png .heic .heif`（大小写不敏感），兼容中文/空格/特殊字符路径与高分辨率原图。
- 对每张图片中的**全部人脸**与参考模板比较，取最高余弦相似度作为该图片的结果；记录图片路径、分辨率、人脸数、最大相似度、目标框 bbox、人脸像素宽度/高度、检测置信度（与相似度分开记录）、处理耗时。
- 输出用于报告的标注预览（只标记命中的目标人脸，不裁剪或标记其他人的脸）与缩略图；原始图片从不被修改。

### 4.3 视频检索
- 递归扫描 `--videos`，支持 `.mp4 .mov .m4v`（H.264/H.265、iPhone 视频、横竖屏、VFR 均可，由 FFmpeg 解码并自动应用旋转信息）。
- 不是逐帧 AI 推理：FFmpeg 按采样间隔输出帧（默认 `sample_fps: 2`，可选 1/2/5/10），时间戳取自 FFmpeg `showinfo` 的**真实 PTS**（支持 VFR），第一帧归一化为 0 秒。
- 每个采样帧检测全部人脸并与模板比较，记录文件名、真实时间戳、相似度、框、人脸像素尺寸、检测置信度。
- 分段时间聚合：按时间顺序，相邻命中帧间隔 `> merge_gap_seconds`（默认 2.0 秒）时切分为新的候选段（间隔 ≤ 阈值合并，含恰好相等）。每段记录 `start_seconds`、`end_seconds`、`duration_seconds`、命中帧数、最大/平均相似度、最佳截图（只保存每段最佳的一张）。
- 候选等级：段内命中帧数 `>= minimum_hits`（默认 2）且最大相似度 `>= strong_match_threshold` 为 `strong_match`（强候选）；否则为 `review`（待人工复核）。**单帧命中不会丢弃**：命中数不足的段（包括只命中 1 帧）仍会进入待复核列表并给出原因。
- 剪辑边界：`start - clip_padding_before`、`end + clip_padding_after`（默认各 3.0 秒），夹取到 `[0, 视频时长]`；导出前合并重叠的扩展区间（仅导出开启时）。

### 4.4 候选等级（余弦相似度）
`strong_match`：`similarity >= strong_match_threshold`；`review`：`candidate_threshold <= similarity < strong_match_threshold`；`no_match`：其余。阈值按模型分开保存：`insightface_buffalo_l` 默认 0.35 / 0.50，`opencv_sface` 默认 0.30 / 0.42。未知模型不会借用其他模型的阈值，必须在命令行同时指定两个阈值。不同模型（维度/后端）的特征向量禁止互相比对。

### 4.5 质量统计
对所有检出人脸汇总（仅统计，不做激进过滤）：各人脸宽度 × 高度、Laplacian 方差（模糊度，按 112×112 对齐人脸计算）、检测置信度，以及人脸宽度分桶：`<40px`、`40–79px`、`80–111px`、`112–159px`、`>=160px`。同时记录输入图片/视频分辨率与占比。

### 4.6 剪辑导出（默认关闭）
仅当指定 `--export-clips`（或配置 `search.export_clips: true`）时，用 FFmpeg 对合并后的候选范围导出 MP4（H.264 `yuv420p` + 有音轨时的 AAC，`+faststart`，像素格式兼容 QuickTime/Safari 等），临时文件写完后原子重命名；无音轨视频也能正常导出。源视频只读。默认关闭是为了节省磁盘，报告始终会给出候选时间范围。

### 4.7 静态报告
`output/reports/index.html` 是自包含的深色、类 Apple Photos 界面（无任何 CDN/外部资源，可完全离线打开）：
- 顶部统计：参考人物缩略图、图片数、视频数、检出人脸数、命中图片/视频数、候选片段、总耗时。
- 图片网格：标注框预览、文件名、相似度、人脸像素尺寸；点击放大/灯箱浏览；可按相似度/文件名排序，按候选等级筛选。
- 视频结果：最佳截图、文件名、时间范围、时长、相似度、命中帧数；开启 `--export-clips` 后内嵌片段播放器；单帧命中显示为待复核。
- 质量分布、性能实测、文件级错误列表（可展开）；区分强候选与待复核。
- 同目录同时写出 `results.json`、`results.csv`（UTF-8 BOM，便于 Excel 打开）、`observations.json`、`benchmark.json`。

### 4.8 性能基准（只写实测值）
`benchmark`（以及每次 `search` 写出的 `benchmark.json`）记录：模型加载耗时、实际生效的 ONNX Runtime provider、环境/包版本、视频解码等待、人脸检测耗时、特征提取耗时、特征匹配耗时、视频处理实时倍速（处理视频秒数 ÷ 分析墙钟秒数）、独立 FFmpeg 仅解码 pass 的帧数与实时倍速、峰值内存（RSS，进程生命周期）、输入视频分辨率、人脸尺寸分布；带 `--images` 时还有图片平均处理耗时与张/秒。所有数值均来自本次实际运行，未做任何估算填充；没有真实人脸素材时检测/提取参数可能接近 0 或为空，需用你的授权素材复测。

### 4.9 准确率评估（离线、需人工标注）
`data/ground_truth.csv` 表头为 `filename,target_present,start_seconds,end_seconds`（详见 `data/ground_truth.example.csv`）。`evaluate` 只读取 `observations.json` 中的余弦相似度做阈值扫描，**不重新跑模型**：
- 图片（文件级）：最高人脸相似度 ≥ 阈值即预测为有目标，与标注比较得 TP/FP/TN/FN。
- 视频（帧级）：每个采样帧是样本；真实时间戳落在标注闭区间 `[start, end]` 内为 GT 正，`target_present=0` 的视频所有帧为负；最高人脸相似度 ≥ 阈值为预测正。
- 视频（时间段级）：预测正帧按 `merge_gap_seconds` 间隔合并为区间（不应用 `minimum_hits`）。与任一 GT 区间（闭区间，单帧即 `[t,t]`）有重叠的预测区间计 1 TP；无重叠计 FP；未被任何预测区间覆盖的 GT 区间计 FN；标注为负且没有任何预测区间的视频计 1 TN。未标注文件忽略。
- 输出各阈值下 TP/FP/TN/FN、Precision、Recall、F1（分母为 0 时显示为 `null`，不伪造 0），并写入 `output/reports/evaluation.json`。

---

## 5. 配置（`config.yaml`）

| 区块 | 键 | 说明 |
|---|---|---|
| models | `root`, `backend`, `insightface.name`, `allowed_modules`, `det_size`, `det_thresh` | `det_size: auto` 使用官方 2.2 默认 `[(128,128),(640,640)]`；也支持整数或 `[[w,h],...]`。默认只加载 detection/recognition。 |
| models.opencv | 模型路径与阈值 | 可选 fallback（YuNet + SFace，128 维）；**尚未用真实模型验证**，见“未验证项”。 |
| runtime | `providers` | 默认 `[CPUExecutionProvider]`。`doctor` 会检测并报告可用 provider（本机包含 CoreML），但不会强制启用；如要尝试 CoreML，可改为 `[CoreMLExecutionProvider, CPUExecutionProvider]` 后重新跑测试。 |
| reference | `max_photos`, `min_blur_laplacian`, `reject_severely_blurred` | 参考照片上限与严重模糊跳过阈值。 |
| thresholds | `insightface_buffalo_l`, `opencv_sface` | 按模型隔离的 `candidate_threshold` / `strong_match_threshold`。 |
| search | `sample_fps`, `merge_gap_seconds`, `minimum_hits`, `clip_padding_before`, `clip_padding_after`, `export_clips`, 预览/缩略图尺寸 | 视频与导出默认值。 |
| output | `dir` | 输出目录，默认 `output`。 |
| baidu | `scope`, `redirect_uri`, `timeout_seconds`, `list_limit`, `max_files`, `max_directories`, `max_file_gb`, `max_total_gb`, `download_workers`, `keep_cache` | 百度网盘开放平台 OAuth 参数、列举/下载安全上限与临时缓存保留开关；凭证与令牌不在此处配置。 |

命令行参数优先于 `config.yaml`。

---

## 6. 项目结构

```text
facereel/
├── main.py                      # CLI 入口（uv run python main.py ...）
├── pyproject.toml / uv.lock     # 固定依赖与锁文件
├── config.yaml                  # 模型、阈值、检索与导出配置
├── README.md
├── data/
│   ├── reference/person_001/    # ← 放参考照片（1–10 张）
│   ├── images/                  # ← 放待检索图片
│   ├── videos/                  # ← 放待检索视频
│   ├── ground_truth.example.csv # 标注格式示例
│   └── ground_truth.csv         # （你创建）人工标注，已 gitignore
├── models/                      # 模型下载位置（insightface/models/buffalo_l/），已 gitignore
├── output/                      # reports/ images/ videos/ clips/ thumbnails/，已 gitignore
├── facereel/
│   ├── cli.py                   # doctor / search / benchmark / evaluate / clean
│   ├── config.py                # 配置加载与校验
│   ├── pipeline.py              # 一次完整检索流程编排与报告数据组装（本地 / 百度网盘来源）
│   ├── baidu_pan.py             # 百度网盘开放平台 OAuth + 目录列举 + 限额下载缓存
│   ├── face_engine.py           # InsightFaceEngine（主）+ OpenCVEngine（可选 fallback）+ 运行时探测
│   ├── model_store.py           # 官方模型下载/校验（可续传分片、超时控制）
│   ├── media.py                 # EXIF/HEIC 解码、递归扫描、标注、安全写文件
│   ├── reference.py             # 参考照片注册与多图模板聚合
│   ├── matcher.py               # 归一化余弦、阈值隔离与分级
│   ├── quality.py               # 质量与尺寸分桶统计
│   ├── image_search.py          # 图片检索
│   ├── video_search.py          # FFmpeg 真实时间戳采样、分段、视频检索
│   ├── clip_exporter.py         # 扩展/合并范围与 FFmpeg 剪辑导出
│   ├── ffmpeg_utils.py          # ffmpeg/ffprobe 探测
│   ├── progress.py              # rich 进度 / 纯文本回退
│   ├── report.py / report_template.py  # HTML/JSON/CSV 报告与安全清理
│   ├── benchmark.py             # 实测性能基准
│   ├── evaluation.py            # 离线阈值扫描与标注评估
│   └── doctor.py                # 环境自检
└── tests/                       # pytest（模拟向量 + 真实 FFmpeg；real_models 标记测真实模型加载）
```

`.gitignore` 排除了 `.venv/`、`models/*`、`output/*`、`data/reference/*`、`data/images/*`、`data/videos/*`、`data/ground_truth.csv` 以及所有 ONNX/向量/报告产物；**不要把人脸素材、模型或输出提交到 Git**。

---

## 7. 测试

```bash
uv run pytest -q                       # 全部（已下载模型时包含真实模型加载测试）
uv run pytest -q -m "not real_models"  # 不依赖模型权重的测试
uv run pytest -q -m real_models        # 真实 buffalo_l 加载/推理冒烟（需已下载模型）
```

- **已由自动化测试验证（模拟向量 / 合成色块图 / 真实 FFmpeg）**：向量归一化、余弦相似度、多参考图聚合、阈值分级与模型隔离、参考图拒绝规则、图片检索与失败隔离、视频真实时间戳采样（含 VFR、旋转）、分段合并边界、单帧命中进入待复核、剪辑范围扩展/夹取/去重、带音轨/无音轨视频导出、空目录/损坏文件/无脸视频、JSON/CSV/HTML 报告生成、观察文件去重、离线评估指标、CLI 退出码与清理保护。测试用合成颜色/亮度模拟人脸与向量，**不包含真实人脸照片**，因此不能用来证明真实人脸识别准确率。
- **真实模型加载测试（`tests/test_real_models.py`，需权重）**：真实 `buffalo_l` 在 CPU provider 上加载、官方 `det_size` 自动值 `[[128,128],[640,640]]`、512 维特征、空白图返回 0 张脸、未强制 CoreML、ORT 遥测关闭；真实模型加载后另以超参数 `det_size: 640` 再加载一次。
- **百度网盘集成测试（`tests/test_baidu_pan.py`，本地 mock HTTP 服务器，不访问真实百度网络）**：OAuth 授权 URL/授权码解析、令牌文件 0600 权限与单次 refresh_token 轮换、access_token 过期自动刷新重试、撤销后提示重新授权、递归分页与中文/空格文件名、类型过滤、授权目录校验、`User-Agent: pan.baidu.com` 与 `access_token` 拼接、dlink 403 后重新获取、Range 断点续传、大小校验与错误脱敏、单文件失败隔离与总大小/单文件上限、并发下载（`workers=4`，独立线程会话，失败隔离与结果排序）、`search --baidu-dir` 端到端（含剪辑导出、缓存清理、报告不泄露令牌/缓存路径）、`baidu auth/status/ls/logout` CLI。
- **最近一次测试结果（2026-12-18，本机）**：`150 passed`（含 3 项 `real_models`、15 项百度网盘 mock 测试，0 失败、0 跳过）。在此之外还做了真实模型的端到端冒烟：用本地合成的卡通人脸图片和视频（含 H.264+AAC 横屏 MP4、H.265 竖屏无音轨 MOV，中文/空格文件名）跑通 `search --export-clips`、`benchmark` 与 `evaluate`；用你放在 `data/` 的授权素材跑通本地图片检索，以及对真实百度网盘授权目录 `/照片备份/通工2000` 完成端到端 `search --baidu-dir`（467 个原文件 / 2.67 GB，0 下载失败；结果见 0.5 节）。这些运行用于验证管线与真实 FFmpeg/模型接口，不代表真实人脸识别准确率。

---

## 8. 隐私与安全

- 所有解码、检测、特征提取、比对、剪辑都在本机完成；FaceReel 不向任何服务器上传参考照片、素材、人脸裁剪或特征向量。
- 不调用外部人脸识别 API；无遥测、无统计上报；唯一的网络访问是首次按需从上述官方地址下载模型权重。
- 原素材只以只读方式打开；输出全部写入 `output/`（或 `--output`）。`clean` 只会清理带有 `.facereel_output` 标记文件的输出目录，不会触碰未标记的目录或原始素材。
- 不持久化人脸向量数据库；参考模板只存在内存中。`observations.json` 仅用于离线评估，保存目标相似度、框与时间，不保存任何向量；报告只裁剪/标注命中的目标人脸区域，不保存无关人员的人脸裁剪图。
- 日志、终端输出与报告中不打印完整向量；请勿将 `data/`、`models/`、`output/` 提交到 Git。

---

## 9. 未验证项与已知限制

- **识别准确率未验证**：没有人工标注（`data/ground_truth.csv`）就没有准确率结论。2026-12-18 两次真实运行的结果（本地 6 张图片：6 张命中，5 高相似 + 1 待复核；百度网盘目录 `/照片备份/通工2000`：451 张图片命中 28 张，25 高相似 + 3 待复核；16 个视频 0 命中）都只是候选排序，需人工复核并用 `evaluate` 在标注样本上量化；默认阈值只是实验起点。合成卡通人脸与不同"其他人物"相似度同样 > 0.50，不能作为识别能力证据。
- **真实视频基础路径已实测，极端规格仍未验证**：2026-12-18 通过百度网盘来源处理了 16 个真实 MP4 视频（2 fps 采样共 1,151 帧、累计 602.26 秒视频，5.34× 实时，0 失败、0 命中）；剪辑导出已在合成 H.264+AAC 与 H.265 无音轨短视频上跑通（约 8.4× 实时）。尚未用真实 iPhone 4K/10-bit HEVC/VFR 原片做系统测试；真实视频的速度与时间戳请先小样本试跑 `benchmark` / `search` 实测。
- **HEIC**：`pillow-heif` 1.9.0 可用并做了合成测试，但尚未用真实 iPhone HEIC 原图验证。
- **H.265/HEVC**：本机 FFmpeg 9.0.2 解码 H.265 MOV 已在合成竖屏视频上验证；4K/10-bit/带旋转元数据的 iPhone HEVC 仍建议先小样本试跑。
- **OpenCV fallback**：`backend: opencv`（YuNet + SFace）是代码级 fallback，**模型未下载、未验证**；主路径 InsightFace 正常时无需使用。
- **CoreML**：在可用 provider 列表中，但默认未启用、未做性能/正确性对比；`CPUExecutionProvider` 是唯一实测 provider。`AzureExecutionProvider` 从未被选择。
- 视频按采样帧处理，极短出现（短于采样间隔）可能漏检；可通过提高 `--sample-fps` 改善。候选等级与相似度不是概率，报告已明确说明。
- 真实人脸在侧脸、遮挡、低分辨率（如 `<40px` 的人脸）下的表现尚未系统评估；本地 6 张图片中检出 47 张脸（其中 15 张宽度 `<40px`、22 张 `40–79px`），百度网盘目录的图片+视频共检出 3,649 张人脸（`<40px` 382 张、占 10.5%；`40–79px` 1,068 张、占 29.3%），小脸召回需结合人工标注进一步评估。
- 百度网盘来源：真实账号 OAuth 授权已于 2026-12-18 完成；并对真实授权目录 `/照片备份/通工2000` 完成端到端 `search --baidu-dir`（451 张图片 + 16 个视频、共 467 个原文件 / 2.67 GB 全部下载成功，0 失败；451 张图片检出 1,974 张人脸、命中 28 张；16 个视频采样 1,151 帧、检出 1,675 张人脸、0 命中；总耗时 477.15 秒，临时缓存已清理；详见 0.5 节）。功能正确性已由 mock 测试与真实账号运行验证，但命中结果仍需人工复核才能评价准确率。未实现缩略图预筛和视频预览流采样；仅使用官方开放平台接口，不抓取分享页、不绕过验证码/提取码；只读使用授权目录。

## 10. 常见问题

- **`pip` / 百度授权报 `ProxyError` 或 `127.0.0.1:8118 Connection refused`**：本机 `launchctl getenv http_proxy` 等可能残留了已失效的代理地址（常见于代理软件关闭后）。在**当前终端**先执行 `unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY`，再重试 `uv run python main.py baidu auth`；若不再需要该代理，可在确认不影响其它软件后执行 `launchctl unsetenv http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY` 并新开终端。
- **模型下载中断**：重新运行 `uv run python main.py doctor`；`models/insightface/models/buffalo_l.zip.parts/` 会续传。下载失败会明确报错（退出码 3），不会使用损坏权重。
- **`ffmpeg` 找不到**：安装 FFmpeg 并确认 `which ffmpeg` / `which ffprobe`，或设置 `FFMPEG_BIN` / `FFPROBE_BIN`（退出码 4）。
- **参考照片全部被拒**：按终端面板逐张给出的原因处理（无脸/多脸/严重模糊），再重试。
- **没有命中**：报告仍会生成并显示 0 命中与质量/性能统计；可查看 `observations.json` 中的最高相似度，结合人工复核后再调整阈值。

## 11. 不在当前范围内

实时摄像头、RTSP、考勤、实时报警、多用户/登录、云同步、Docker、FAISS、大规模聚类、自定义训练、复杂多目标跟踪、Vue/React 前端、iOS/macOS 原生 App。
