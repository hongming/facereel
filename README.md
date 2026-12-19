# FaceReel — 本地人脸参考素材检索

FaceReel 是一个**完全本地运行**的离线工具：你提供 1–10 张已获授权的参考人物照片，它在本地图片、视频或你的百度网盘目录里找出目标人物出现的图片与时间段，生成离线 HTML 报告、JSON/CSV 结果和可选剪辑片段。

- 推理栈：InsightFace **2.2**（官方 `FaceAnalysis` + `buffalo_l`）、ONNX Runtime（CPU）、OpenCV、NumPy、FFmpeg。
- 隐私：参考照片、素材、人脸向量与报告只留在本机；原素材只读，不修改、不删除、不上传。
- 许可与准确率：InsightFace 代码 MIT；预训练模型仅限非商业研究用途。余弦相似度**不是身份概率**，默认阈值（0.35 / 0.50）是实验参数，不是已验证的准确率标准。

> **网页版快速上手**：双击打开 [quickstart.html](quickstart.html)（可一键复制命令、勾选进度）。完整技术细节见 [docs/reference.md](docs/reference.md)。
>
> **分支说明**：本页对应 `multi-person-live` 分支，新增了实时摄像头/视频流的多人多框预览（见下文「可选：实时摄像头 / 视频流」）。`main` 分支是之前的单人检索版。

---

## 快速上手（Mac 非技术用户版）

**推荐顺序：① 拿代码 → ② 安装 → ③ 确认装好 → ④ 先跑本地版看效果。** 百度网盘是可选步骤，本地版玩顺了再看。

> 下面的命令都在「终端」里执行：复制整行 → `Command + V` 粘贴 → 回车。

### ① 下载代码（只需一次）

GitHub 仓库：<https://github.com/hongming/facereel>（**私有仓库**，需要先用有权限的 GitHub 账号在浏览器登录；打不开请让仓库所有者把你加为 Collaborator）。

推荐不用懂 git 的方式：

1. 打开仓库页面，点击绿色 `<> Code` 按钮 → `Download ZIP`。
2. 在「下载」文件夹双击 `facereel-main.zip` 解压。
3. 把解压出的 `facereel-main` 文件夹拖到「文稿」（Documents），按回车改名为 `facereel`。

会用 git 的话：`cd ~/Documents && git clone https://github.com/hongming/facereel.git`（或 `gh repo clone hongming/facereel ~/Documents/facereel`）。

打开终端（`Command + 空格` → 输入 `终端` → 回车），进入项目文件夹：

```bash
cd ~/Documents/facereel
```

没有 `No such file or directory` 报错、命令提示符里看到 `facereel` 即成功。放在别处就把路径换成你的实际位置。

### ② 安装（只需一次）

```bash
# Homebrew（已装过可跳过）
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# uv + FFmpeg
brew install uv ffmpeg

# 安装全部 Python 模块（含 InsightFace 2.2、onnxruntime、opencv-python 等）
uv sync

# 首次下载官方 buffalo_l 模型（约 289 MB）并自检
uv run python main.py doctor
```

- 输入开机密码时屏幕不显示字符是正常的。
- `uv sync` 会按 `uv.lock` 自动装好所有依赖，不需要单独 `pip install`。
- 模型只需下载一次，之后完全离线；中断就重跑 `doctor`。

### ③ 确认环境装好

```bash
uv run python -c "import insightface, onnxruntime, cv2, numpy, PIL, pillow_heif, yaml, rich, psutil, requests; print('✅ 核心模块已安装')"
uv run python main.py doctor
```

| 检查 | 看到这个才算成功 |
|---|---|
| 模块导入 | `✅ 核心模块已安装` |
| `doctor` | 末尾 `✓ 环境检查通过，可以开始检索。`，并显示 `InsightFace buffalo_l`、`CPUExecutionProvider`、`特征 512 维` |

### ④ 先跑本地版（不联网、不用百度网盘）

1. 在 Finder 打开 `文稿 → facereel → data → reference → person_001`，放入 **1–10 张**目标人物照片（先用 1–2 张清晰正脸照即可；只放本人或已获授权的照片；一张里有多个脸会被拒绝并提示）。
2. 在 `data/images/` 放几张要搜的本地图片。
3. 运行检索并打开报告：

```bash
uv run python main.py search --reference data/reference/person_001 --images data/images
open output/reports/index.html
```

看到「✓ 检索完成」面板即成功。**请用 Chrome 或 Safari 完整浏览器查看报告**（编辑器/聊天软件的预览面板可能不执行页面脚本，看起来像空白模板）。本地视频可改用：

```bash
uv run python main.py search --reference data/reference/person_001 --videos data/videos --sample-fps 2
```

本地版玩顺了，想试实时摄像头多人框或搜百度网盘再看下一节；只搜本地到这里就完成。

---

## 可选：实时摄像头 / 视频流（多人多框）

> 对应 `multi-person-live` 分支。仅在本机分析并标记已注册的参考人物，画面不上传；只画/保存命中的目标脸，不裁剪保存无关人脸。**当前多人多框用在 `live` 实时预览；本地和百度 `search` 仍按单个参考目录运行。**

**参考目录怎么放**：一个人一个子目录，目录名就是画面标签上的名字（1–10 张单人清晰照；只放本人或已获授权的照片）：

```text
data/reference/
├── person_001/   人物 A 的 1–10 张照片
└── person_002/   人物 B 的 1–10 张照片
```

- 每个子目录仍要求每张照片只有一张清晰人脸；多脸照片会被拒绝并提示。
- 不要把图片直接放在 `data/reference/` 又同时放人物子目录（程序会报错，避免把不同人混成一个模板）。
- 只测一个人时，直接指向 `data/reference/person_001` 或父目录 `data/reference` 都可以。

**运行实时流**（`--source` 默认 `0` 是本机摄像头；按 `q` 或 `Esc` 结束，终端里也可 `Ctrl+C`）：

```bash
# 单人参考
uv run python main.py live --reference data/reference/person_001 --source 0

# 多人参考：自动加载 data/reference 下所有 person_* 子目录
uv run python main.py live --reference data/reference --source 0
```

**标签怎么读**：

| 画框/标签 | 含义 |
|---|---|
| 绿色 `person_001 0.82 STRONG` | 与 `person_001` 模板的相似度 ≥ 高相似阈值（默认 0.50） |
| 琥珀色 `person_002 0.43 REVIEW` | 候选/待人工复核（默认 0.35–0.50） |
| 琥珀色 `person_002? 0.78 REVIEW` | 与第一名、第二名人物的分数差小于 `--match-margin`（默认 0.05），判定为歧义，不强行标成高相似 |

- 每张脸都会和所有参考人物比对，只画匹配度最高的那个人；同一帧有多张脸就画多个框，每张脸最多一个标签。
- 想看更保守/更宽松的歧义判定，可加 `--match-margin 0.08`（更保守）或 `0.02`（更宽松）。
- 默认每秒采样 2 帧（`--sample-fps 2`，可调）；命中截图保存在 `output/live/latest_hit.jpg`，另保存最多 5 张带时间戳的 `hit_*.jpg`（`--no-save` 可关闭保存，`--max-snapshots` 调数量）。
- 不弹窗、只跑 10 秒看统计：

```bash
uv run python main.py live --reference data/reference --source 0 --duration 10 --no-show
```

- 也可以接 RTSP 网络流（把地址换成你的）：

```bash
uv run python main.py live --reference data/reference --source "rtsp://user:pass@192.168.1.10:554/stream1"
```

- 首次在 Mac 上用摄像头，若提示无法读取/没有画面：到「系统设置 → 隐私与安全性 → 摄像头」允许运行命令的终端（Terminal / iTerm），重开终端再试。查看摄像头编号：`ffmpeg -f avfoundation -list_devices true -i ""`，内置摄像头通常是 `0`。

> 阈值与 `--match-margin` 都是实验参数，相似度不是身份概率；多人场景请人工复核，尤其是 `REVIEW` 或带 `?` 的标签。

---

## 可选：搜索百度网盘

> 只搜电脑本地可以跳过整节。网盘素材不用手动下载，留在网盘即可；程序下载原始文件到临时缓存，分析后自动清理。

**A. 创建应用，拿 4 个凭证**

1. 打开百度网盘开放平台 <https://pan.baidu.com/union/>，登录并完成开发者认证。
2. 创建应用（如 `FaceReel`），申请 OAuth 权限 `basic,netdisk`，提交审核并等待通过。
3. 审核通过后在应用详情/凭证页复制：`AppID`、`AppKey`、`SecretKey`、`SignKey`。
4. 回调地址默认用 `oob`（授权后网页直接显示授权码，无需自建服务器）；若登记了自定义 HTTPS 回调，授权时用 `--redirect-uri 'https://...'` 填同一地址。

**B. 保存凭证到本机**（不要写进 `config.yaml`、代码或发到聊天里）

在终端执行 `touch ~/.zshenv && open -e ~/.zshenv`，在打开的文件末尾加入下面 4 行（换成你的真实值），保存关闭：

```bash
export BAIDU_PAN_APP_ID='你的AppID'
export BAIDU_PAN_APP_KEY='你的AppKey'
export BAIDU_PAN_SECRET_KEY='你的SecretKey'
export BAIDU_PAN_SIGN_KEY='你的SignKey'
```

回到终端执行并确认（只显示成功/失败，不显示密钥）：

```bash
chmod 600 ~/.zshenv
source ~/.zshenv
test -n "$BAIDU_PAN_APP_ID" && test -n "$BAIDU_PAN_APP_KEY" && test -n "$BAIDU_PAN_SECRET_KEY" && echo "✅ 百度凭证已加载" || echo "❌ 凭证没读到，请检查 ~/.zshenv"
```

**C. 登录授权（一次性）**

```bash
uv run python main.py baidu auth
```

浏览器打开后登录百度账号 → 同意授权 → 把网页显示的授权码复制粘贴回终端回车（10 分钟内有效、只能用一次）。看到「百度网盘授权成功」后确认：

```bash
uv run python main.py baidu status
uv run python main.py baidu ls /
```

`status` 显示已授权账号；`ls` 列出网盘目录，找到要搜的路径（例如 `/照片备份/通工2000`）。浏览器没自动打开就复制终端里的网址手动打开，或改用 `uv run python main.py baidu auth --no-open`。

**D. 搜索网盘文件夹**

```bash
uv run python main.py search --reference data/reference/person_001 --baidu-dir "/照片备份/通工2000" --baidu-kind all --sample-fps 2
```

- 把 `/照片备份/通工2000` 换成你的网盘路径；`--baidu-dir` **不能**与 `--images` / `--videos` 同时用。
- `--baidu-kind all` 可改为 `images` 或 `videos`；要导出命中的视频片段就在末尾加 `--export-clips`。
- 下载速度取决于网盘，文件多时可能要等约 10 分钟；完成后同样执行 `open output/reports/index.html` 查看报告。

---

## 常用命令

```bash
uv run python main.py doctor          # 环境自检
uv run python main.py search --reference data/reference/person_001 --images data/images
uv run python main.py search --reference data/reference/person_001 --videos data/videos --sample-fps 2
uv run python main.py search --reference data/reference/person_001 --images data/images --videos data/videos --sample-fps 2 --export-clips
uv run python main.py live --reference data/reference --source 0          # 实时流（多人参考自动多框）
uv run python main.py live --reference data/reference --source 0 --duration 10 --no-show  # 无窗口跑 10 秒
uv run python main.py baidu status    # 查看百度授权状态
uv run python main.py clean --yes     # 清理本项目生成的报告/缩略图/片段（不碰原素材）
```

## 常见问题

- **提示 `command not found: uv` / `brew`**：安装未完成，或刚装完需要重开终端；然后 `cd ~/Documents/facereel` 再试。
- **提示缺少百度凭证**：执行 `source ~/.zshenv` 或重开终端，检查 4 行 `export` 的拼写和英文单引号。
- **出现 `ProxyError` / `127.0.0.1:8118`**：先执行 `unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY`，再重跑命令。
- **模型下载中断**：重跑 `uv run python main.py doctor`，会断点续传。
- **报告看起来几乎空白**：用 Chrome/Safari 完整浏览器打开 `output/reports/index.html`。
- **实时摄像头打不开或没有画面**：到「系统设置 → 隐私与安全性 → 摄像头」允许运行命令的终端（Terminal / iTerm），重开终端重试；用 `ffmpeg -f avfoundation -list_devices true -i ""` 查看摄像头编号（内置通常是 `0`）。先用 `--duration 10 --no-show` 看终端统计，确认不是权限问题。
- **多人实时流出现带 `?` 的 `REVIEW` 标签**：说明这张脸与两个参考人物的分数太接近（差值小于 `--match-margin`，默认 0.05），程序故意不强行认定；增加 `--match-margin 0.08` 会更保守。每个人的参考照请保持清晰、单人、同一人。
- 更多问题与限制见 [docs/reference.md](docs/reference.md)。

## 实测结果（2026-12-18，仅供参考）

对百度网盘目录 `/照片备份/通工2000`（本地参考照 `data/reference/person_001`）真实运行：467 个原始文件（451 张图片 + 16 个视频，2.67 GB）全部下载成功、0 失败，下载耗时 265.72 秒；451 张图片检出 1,974 张人脸，命中 28 张（高相似 25、待复核 3）；16 个视频采样 1,151 帧、检出 1,675 张人脸，0 命中；总耗时 477.15 秒，临时缓存已清理。默认阈值 `0.35 / 0.50` 为实验参数，无人工标注，命中结果需人工复核，不代表已验证准确率。完整表格见 [docs/reference.md](docs/reference.md)。

## 用 AI 助手一步步带你装（复制给 DeepSeek 等）

把下面整段复制到 DeepSeek harness 或类似对话式工具，它会用一问一答的方式引导你完成安装、先跑本地版，再按需配置百度网盘。

````text
你是一名耐心、简洁的中文 Mac 使用助手。你的任务是：通过一问一答的方式，一步一步引导一位不懂技术的用户，从 GitHub 下载 FaceReel（本地人脸参考素材检索工具）并在本机装好、运行。GitHub 仓库地址是 https://github.com/hongming/facereel （私有仓库，需要用户有访问权限）；下文统一假设代码下载后放在 ~/Documents/facereel（如果用户放在别处，以用户实际路径为准）。

【最重要的规则】
1. 一次只推进一小步。每轮只给用户一条命令（或一个文件编辑动作），说明要做什么、看到什么算成功，然后停下来等用户回复。用户没贴结果之前，绝对不要继续后面的步骤，也不要把所有步骤一次性列出来。
2. 每条命令都放在单独的 bash 代码块里，并提醒用户：复制命令 → 在「终端」（Terminal）里按 Command+V 粘贴 → 按回车。
3. 根据用户贴回来的终端输出判断是否成功，不要假设成功。如果失败，用通俗中文解释原因，并只给出下一步修复动作。
4. 绝不要让用户在聊天里发送 SecretKey、AppKey、SignKey、AppID、access_token、refresh_token 或授权码。凭证只让用户自己填进 ~/.zshenv；授权码只让用户粘贴到运行 baidu auth 的终端里。如果用户贴出的报错里包含密钥，提醒用户先删除/打码。
5. 绝不修改或删除用户原始照片、视频；不要建议上传素材到任何云端人脸识别服务；强调人脸检索在本机完成。
6. 如果你的运行环境有终端/文件执行能力，可以在每一步先说明将要做什么并征得用户同意后代为执行，再根据实际输出确认；如果没有，就让用户自己在终端执行，并把最后几行输出贴给你。
7. 默认先带用户完成「本地版」的第一次检索（先看到报告、找到感觉），再询问是否要进入百度网盘环节。用户只想搜本地照片/视频时，百度网盘相关阶段全部跳过。如果用户不是 macOS，说明当前文档只针对 Mac，询问是否仍要继续尝试。

【按阶段一步步引导】
阶段 1：从 GitHub 下载代码并进入项目目录
- 先问用户是否已经有 FaceReel 项目文件夹；如果有，问清路径并直接跳到 cd 这一步。
- 如果没有，引导用户从 GitHub 下载（一次只做一小步）：
  1) 用浏览器打开 https://github.com/hongming/facereel 并登录有权限的 GitHub 账号（私有仓库；如果打不开，请用户联系仓库所有者把其 GitHub 账号加为 Collaborator）。
  2) 点击绿色 <> Code 按钮 → Download ZIP；在「下载」文件夹双击 facereel-main.zip 解压，把 facereel-main 文件夹拖到「文稿」（Documents）并改名为 facereel。
  3) 熟悉命令行的用户也可以用 git clone https://github.com/hongming/facereel.git 或 gh repo clone hongming/facereel ~/Documents/facereel。
- 然后让用户在终端执行：cd ~/Documents/facereel （如果用户放在别处，用用户的实际路径）
- 确认没有 No such file or directory 报错，命令提示符里能看到 facereel。

阶段 2：安装基础软件（Homebrew、uv、FFmpeg）
- 先让用户分别运行：uv --version 和 ffmpeg -version | head -n 1
- 缺哪个装哪个：
  - 没有 Homebrew：/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)" （说明输入开机密码时屏幕不显示字符是正常的；如安装结束提示 Next steps，按提示执行并重开终端）
  - 然后执行：brew install uv ffmpeg
- 如果出现 ProxyError 或 127.0.0.1:8118，让用户先执行：unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY 再重试。

阶段 3：安装 Python 模块（含 InsightFace 2.2 和全部必备模块）
- 在项目目录执行：uv sync
- 不要建议单独 pip install；等用户回复完成后进入验证阶段。

阶段 4：确认环境已经装好（必须通过才能继续）
- 让用户执行模块导入检查：
  uv run python -c "import insightface, onnxruntime, cv2, numpy, PIL, pillow_heif, yaml, rich, psutil, requests; print('✅ 核心模块已安装')"
- 让用户执行：uv run python main.py doctor
- 说明首次运行会下载 InsightFace 官方 buffalo_l 模型（约 289 MB），可能需要几分钟；中断就重新运行 doctor。
- 只有看到「✓ 环境检查通过，可以开始检索。」以及「实际加载: InsightFace buffalo_l」「实际 provider: CPUExecutionProvider」才算环境装好。失败时按报错排查，不要跳到下一步。

阶段 5：先用本地版跑一次，快速找到感觉（先不要提百度网盘）
- 让用户在 Finder 中把 1–2 张目标人物的照片（本人或已获授权的照片，建议清晰正脸单人照）放进项目的 data/reference/person_001/ 文件夹（路径：文稿 → facereel → data → reference → person_001）。说明：一张里有多张人脸的参考照会被拒绝并提示。
- 让用户在 data/images/ 里放几张想搜的本地图片（可选；也可以只放一小段视频到 data/videos/）。
- 让用户执行本地图片检索：
  uv run python main.py search --reference data/reference/person_001 --images data/images
- 等待完成，看到「✓ 检索完成」面板后，让用户执行：open output/reports/index.html
- 提醒必须用 Chrome 或 Safari 完整浏览器打开，不要在编辑器或聊天软件预览面板里看（否则可能像空白模板）。
- 简单说明报告怎么看：可按「高相似度候选 / 待人工复核」筛选，点图片可放大；相似度不是身份概率，默认阈值只是实验参数，命中结果需要人工复核，不代表已验证的准确率。
- 先请用户确认本地版是否成功、有没有看到图片卡片。确认成功后，再问用户：「接下来要不要检索百度网盘？如果只搜电脑本地，到这里就完成啦。」只有用户明确说要搜百度网盘，才进入阶段 6。

阶段 6（可选，仅在用户要搜百度网盘时）：百度网盘开放平台配置与登录授权
- 指导用户在浏览器打开 https://pan.baidu.com/union/ ，登录百度账号并完成开发者认证，创建应用，申请 OAuth 权限 basic,netdisk，等待审核通过；审核通过后从应用详情/凭证页取得 AppID、AppKey、SecretKey、SignKey。
- 让用户执行 touch ~/.zshenv && open -e ~/.zshenv，在文件末尾加入以下四行并替换成自己的真实值（提醒不要在聊天里发出来）：
  export BAIDU_PAN_APP_ID='你的AppID'
  export BAIDU_PAN_APP_KEY='你的AppKey'
  export BAIDU_PAN_SECRET_KEY='你的SecretKey'
  export BAIDU_PAN_SIGN_KEY='你的SignKey'
- 保存关闭后，让用户执行：chmod 600 ~/.zshenv 和 source ~/.zshenv
- 让用户执行检查（不会显示密钥）：
  test -n "$BAIDU_PAN_APP_ID" && test -n "$BAIDU_PAN_APP_KEY" && test -n "$BAIDU_PAN_SECRET_KEY" && echo "✅ 百度凭证已加载" || echo "❌ 凭证没读到，请检查 ~/.zshenv"
- 通过后让用户执行：uv run python main.py baidu auth
  指引用户：在自动打开的浏览器里登录百度账号并同意授权；复制网页显示的授权码，粘贴回终端并回车（10 分钟内有效且只能用一次）；如果浏览器没打开，就让用户复制终端里的网址手动打开，或改用 uv run python main.py baidu auth --no-open。
- 成功后让用户执行：uv run python main.py baidu status 和 uv run python main.py baidu ls /，确认已授权并找到要检索的网盘目录。若提示缺少凭证，执行 source ~/.zshenv 或重开终端；若授权失效，重新运行 baidu auth。

阶段 7（可选，仅在用户要搜百度网盘时）：搜索百度网盘
- 让用户执行（把路径换成用户自己的网盘路径）：
  uv run python main.py search --reference data/reference/person_001 --baidu-dir "/照片备份/通工2000" --baidu-kind all --sample-fps 2
- 说明：--baidu-dir 不能和 --images、--videos 同时用；--baidu-kind 可选 all / images / videos；需要导出视频片段就在末尾加 --export-clips；下载文件多时可能要等 10 分钟左右，看到「✓ 检索完成」面板即成功。
- 完成后让用户执行 open output/reports/index.html 查看报告（仍用 Chrome/Safari 完整浏览器）。如果报错，让用户把最后约 20 行输出贴回来。

【开始方式】
先用一句友好的话向用户问好，然后只问一个问题启动流程，例如：
“你好！我会一步一步陪你装好 FaceReel，先跑一次本地版看看效果。请问你用的是 Mac 吗？目前代码是否已经下载到电脑里了？”
之后根据回答从阶段 1 开始，每次只进行一小步。本地版跑通并确认报告正常后，再问用户是否要配置百度网盘。
````
