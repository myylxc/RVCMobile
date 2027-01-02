## v1.0.34（versionCode 35）

- 修复 PyTorch 分离模型（如 `model_bs_roformer_ep_368_sdr_12.9628.ckpt`）一启动就报 `unrecognized arguments` 退出码 2：`tools.pymss_webui` 在导入模块时执行顶层 `argparse.parse_args()`，误吞了 `separate_tool.py` 的 `--input/--ckpt` 参数。现新增 `import_pymss_webui()` 在导入期间临时替换 `sys.argv` 并在导入后完整恢复。
- 一并修复同一根因影响的 ONNX 分离 mp3/m4a 导出（`write_track` 与 `write_sum_track` 中的 `_write_audio` 导入）以及 AI 翻唱配套分离步骤 `cover_separate_step.py`。
- 修复升级安装新 APK 后旧的热更新 `patch_overlay` 脚本会覆盖新包内 `separate_tool.py` / `onnx_sep_tool.py` / `cover_separate_step.py` 的隐患：首次启动新版本时自动清理这三项的旧 overlay 文件。

## v1.0.33（versionCode 34）

- ONNX 分离内存深度优化与分段处理：
  - 关闭 ONNX Runtime `enable_mem_pattern`（消除大图静态内存计划大块预留）并保持 `enable_cpu_mem_arena=False`、`disable_prepacking=1`、`ORT_SEQUENTIAL` 顺序执行、`ORT_DISABLE_ALL` 禁用图融合（避免常量折叠/图融合额外复制大权重缓冲）。
  - 波形分离输入改为 `AudioStream` 流式读取（MP3/WAV 等原采样率文件直接磁盘 seek 分块读取，不再把整首 222 秒音频一次性载入 float32 内存）。
  - 动态输入长度的波形模型支持按「分段时长」（1/2/4/8 秒或自动，默认 2 秒）切小段逐段推理；固定输入长度（如 343980 样本/7.8 秒）的模型自动说明长度锁定并走低内存运行参数。
  - ONNX 分离首跑限制最多 2 线程；若首次进程被系统以退出码 137（SIGKILL/OOM）杀掉，自动在 Java 父进程清理临时文件后以「1 线程 + 1 秒分段 + 0.15 重叠」重试一次。
  - 实时日志每 1～2 段打印进度并同步刷新界面状态与前台服务通知；推理结束打印进程 RSS；失败摘要过滤 libmpg123 探测噪声并对 137 给出明确排查指引。
- 修复分离页「试听原声」播放后无法停止：第一行新增「停止试听」按钮（同时释放 MediaPlayer，带无障碍读屏标签）。

## v1.0.29（versionCode 30，2027-01-02）

## v1.0.32（versionCode 33，2027-01-02）

- **加速引擎 v2 永久托管到固定分卷目录 `offline-env`**：`ort-qnn-engine-arm64.zip` 已原样放入 `offline-env` Release（sha256 与 V15 原包一致），App 内一键下载/升级加速引擎的默认地址由硬编码的 `v1.0.15` 改为 `releases/download/offline-env/ort-qnn-engine-arm64.zip`，长期有效不再依赖某个历史版本。

## v1.0.31（versionCode 32，2027-01-02）

- **修复「分离」页选择音频后点「试听原声」提示文件不存在**：原 `sepInputHost` 误拼为 `rvc-rootfs/mnt/rvc/inputs`（真实目录为 `filesDir/shared/inputs`），现统一通过 `EngineService.getInputAudioFile()` 解析真实路径，并自动修正旧版残留在偏好设置里的错误路径。
- **修复 4 分轨/长音频 ONNX 分离退出码 137（signal 9 被系统 OOM 杀掉）**：
  - 重叠累加器改为磁盘映射 `numpy.memmap` 分块流式读写，222 秒以上歌曲的 4 轨累加不再占用数百 MB 堆内存；完成后自动清理临时映射文件。
  - ONNX Runtime 关闭 CPU 内存池驻留（`enable_cpu_mem_arena=False`）与权重预打包（`session.disable_prepacking=1`），显著降低 Demucs 等大模型图优化与多轮推理峰值内存。
  - WAV/FLAC 写出改为 10 秒分块流式编码（`sf.SoundFile`），「伴奏（非人声合并）」与残差轨同样分块流式合成，不生成整曲大数组副本。
- **4 分轨波形 ONNX 音轨标签修正与增强**：按官方 Demucs 顺序 `[鼓组, 贝斯, 其他, 人声]` 命名（不再把第 1 路鼓组误标为人声）；额外自动输出按非人声合并的「伴奏（非人声合并）」并把「人声」「伴奏（非人声合并）」排在结果列表最前；支持同名 yaml/json 通过 `stems` 列表自定义音轨顺序。单输出波形模型自动补充互补残差轨。

## v1.0.30（versionCode 31，2027-01-02）

- **支持导入并运行 ONNX 音色模型与 ONNX 分离模型**：
  - 「模型」页新增「导入 ONNX 音色模型」和「导入 ONNX 分离模型」两个入口（均支持单选/多选 `.onnx`、配套 `.json`/`.yaml` 配置及 `.zip/.7z/.rar/.tar` 压缩包；分离页的「导入模型」按钮也已支持 `.onnx` 与 `.yml/.json`）。
  - **ONNX 音色模型（无需同名 `.pth`）**：自动放入 `onnx_models/`（自动排除 `hubert_` 特征编码器），显示在「AI翻唱」「实时变声方案 A」音色下拉框中（标 `[纯ONNX音色]`，值以 `onnx:` 开头）。
    - 翻唱走官方 `VC` 推理流程（16k 重采样、HuBERT、F0、RMS/protect、分段试听与断点续推完整保留），挂载 `OnnxSynthRunner` 为声码器；自动适配外部官方导出签名（`phone/x`、`pitch/pitchf/nsff0`、`ds/sid` 等别名映射，自动忽略模型没有的 `noise` 输入），自动从会话输入推断 `feat_dim`（256=v1 / 768=v2）与 `if_f0`。无 `.pth` 时默认走 `onnx_cpu` 后端；若同名 `.pth` 也存在，外部导入标记 `imported_external` 保证重转脚本不会覆盖你的模型。
    - 实时变声选择 `[纯ONNX音色]` 或方案 A 下自动使用导入的 `.onnx` 直接运行，无需先转 `.pth`。
  - **ONNX 分离模型**：自动放入 `onnx_sep_models/`，加入「分离」页模型下拉框（标 `【ONNX 分离】`）。新增 `/opt/rvc/scripts/onnx_sep_tool.py`（基于离线环境已有的 `onnxruntime` + `torch`，不依赖未内置的 `audio-separator` 包）：
    - 支持 **MDX 频谱 ONNX 模型**（4 通道 STFT 实虚部排布与 audio-separator 对齐、前 3 频 bin 清零、分块加窗重叠相加、残差轨 = 原曲 - 主输出 × compensate）；自动按输入形状读取 `dim_f`/`dim_t`，或从同名 `.yaml`/`.json`（兼容 UVR/audio-separator `mdx_dim_f_set`/`mdx_dim_t_set`/`n_fft` 等键）读取 `n_fft`/`hop_length`/`compensate`/`sample_rate`。
    - 支持 **波形直进直出 ONNX 模型**（3D `[B, C, samples]` 或 2D 输入；支持单输出配互补残差两轨、多输出张量多轨、`[B, S, C, L]` 堆叠多轨；加窗重叠归一化防止音量起伏）。
    - 输出格式支持 wav / flac / mp3 / m4a，保存后可逐轨试听、导出到指定位置或一键保存到系统音乐目录 `Music/RVCMobile`。

- 标签栏顺序调整：按反馈把「分离」搬到「关于」前面（顺序：环境、AI翻唱、模型、完整WebUI、终端、实时变声、训练、分离、关于），并同步修正所有指向「关于」页（下载中心）的 `showTab` / `currentTab` 引用，功能本身不变。

## v1.0.28（versionCode 29，2027-01-02）
- 新增独立「分离」页（底部标签栏最右侧「分离」标签）：不依赖翻唱流程，单独对任意歌曲/音频做人声与伴奏分离（也可跑提主旋律、去混响等其他 PyMSS 分离模型）。
- 支持导入并使用自己的分离模型：可导入 `.ckpt`（或 `.th`）+ 配套 `.yaml`（单文件多选或 zip/7z/rar 等压缩包），自动放入 `assets/pymss_weights/` 并自动出现在分离模型下拉框中；支持「手动配对 .yaml」处理权重与配置文件不同名的情况，也支持手动覆盖 `model_type`（自动识别优先查官方 `model_catalog.json` 319 项模型目录与文件名特征）。
- 新独立分离脚本 `separate_tool.py`：直接调用 `pymss.MSSeparator` 保存模型返回的全部音轨（中文友好文件名），不受固定双音轨名限制；输出格式可选 wav / flac / mp3 / m4a；分离过程可取消、实时输出日志与状态。
- 分离结果支持逐轨「试听」「另存为到指定位置（系统保存对话框）」，以及一键免弹窗保存全部音轨到系统音乐目录 `内部存储/Music/RVCMobile`。

## v1.0.27（versionCode 28，2027-01-02）—— 修复 proot 内 `env: 'x' No such file or directory` 导致沙箱解压退出码 127

- **根因**：v1.0.26 的 proot 沙箱方式退出码 127（`/usr/bin/env: 'x': No such file or directory`）是因为 Android 11+ 应用 `nativeLibraryDir` 路径形如 `/data/app/~~xxxx==/com.rvcmobile.app-yyyy==/lib/arm64/lib7zz.so`，**含有 `=` 号**。proot 命令通过 `/usr/bin/env ... <命令> <参数>` 传递 guest 程序时，`env` 把带 `=` 的二进制路径误判为 `变量=值` 赋值吞掉，转而去执行下一个参数 `x`（7-Zip 的解压子命令），于是报 `x` 找不到。
- **修复**：在 proot 内把 `lib7zz.so` 单独绑定到不含 `=` 的干净路径（优先 `/usr/local/bin/7zz_imp`，备选 `/usr/bin/7zz_imp`）并以该干净路径启动 7-Zip，不再把含 `=` 的宿主 `nativeLibraryDir` 路径传给 `/usr/bin/env`。已在 VM 用带 `==` 的目录路径实测复现原 `env` 报错及修复后正常运行。
- 解压顺序保持：非 zip 压缩包优先 proot 沙箱解压 → 失败再试本机直接运行；zip 优先 Java 原生解压。导入结果文案与失败提示均保留两路详细原因。

## v1.0.26（versionCode 27，2027-01-02）—— 修复 7z 解压报「退出码 159」：7zz 改到 proot 沙箱内执行 + zip 恢复原生优先

- **根因**：真机导入 `单田芳.7z` 报 `7-Zip 解压失败（退出码 159）`。退出码 159 并非 7-Zip 自身错误码，而是 `128 + 31`（`SIGSYS` 信号）：纯静态 `7zzs` 直接作为应用子进程在 ColorOS 上运行时触发了系统 **seccomp 系统调用过滤**被内核终止。
- **修复方案**：
  - **非 zip 压缩包（7z / rar / tar* 等）优先放进 proot 沙箱内运行 `7zz`**：通过 `buildProotArgs` + `prootOuterEnv` 将临时解压目录绑定为 guest 内 `/arc_imp`，利用 proot 的 ptrace 系统调用接管与翻译绕过宿主 ColorOS seccomp 过滤（App 默认 `PROOT_NO_SECCOMP=1`）。
  - **自动回退链**：若 proot 沙箱内解压失败，自动换全新干净目录再尝试「本机直接运行 7zz」（兼容未初始化 rootfs 或 proot 不适用场景）。两种方式的报错都会一起展示，不再只给一个孤立数字。
  - **`.zip` 恢复优先走 Java 原生 `ZipInputStream`**：zip 在手机上原本一直正常，现优先用 Java 秒解（更快、无需外部进程）；遇到 ZIP64 等特殊编码导致 Java 解不开时才回退 7-Zip 引擎。训练素材 zip 同理。
  - **防半残文件混入**：每一次解压尝试都使用独立的全新输出子目录，失败的尝试会立即清空对应目录，避免上次残留的半截文件与新结果混在一起重复导入。
  - **可读错误码诊断**：`ArchiveExtractor` 新增退出码信号解码（如 `159` 明确标注 `128 + SIGSYS 系统调用被系统 seccomp 拦截`、`139` 对应 `SIGSEGV` 等）以及密码/加密包提示；并解完内层 `.tar` 后及时删除中间容器副本节省手机存储。

## v1.0.25（versionCode 26，2027-01-02）—— 模型与训练数据集导入支持 7z / RAR / tar 等多压缩格式

- **不再只支持 `.zip`**：新增 `ArchiveExtractor`，内置 7-Zip 官方静态编译 ARM64 独立版 `7zzs`（打包为 `lib/arm64-v8a/lib7zz.so`，纯静态 ELF、无 glibc/libstdc++ 动态依赖，随 APK 自动释放到应用 `nativeLibraryDir` 并带可执行权限，直接运行，**不依赖离线环境是否已初始化**）。
- **模型导入支持格式**：
  - 散文件不变：`.pth`（音色 → `assets/weights/`）、`.index`（索引 → `assets/indices/`）、`.ckpt` / `.yaml`（PyMSS 分离权重 → `assets/pymss_weights/`）。
  - 压缩包新增：`.7z`、`.rar`（支持 RAR / RAR5）、`.tar`、`.tar.gz` / `.tgz`、`.tar.xz` / `.txz`、`.tar.bz2` / `.tbz2` 以及 `.zip` 等（7-Zip 统一处理，兼容 UTF-8/中文文件名、ZIP64 与多种压缩编码）。解压后递归搜索包内所有子文件夹，按后缀自动分类放入对应官方目录，自动跳过 `__MACOSX` / `._*` 系统垃圾文件与点开头的隐藏文件。
  - 若压缩包内没有任何可识别的模型文件，明确弹提示告知「解压成功但未找到 .pth / .index / .ckpt / .yaml」，而不是假装导入 0 个文件。带密码加密的压缩包请先手动解压再导入散文件（遇到加密/密码报错也会给出明确提示）。
  - 安全与存储：临时压缩包与解压目录放在应用私有缓存下，使用完（或异常时）在 `finally` 中彻底清理；只按安全文件名（剥离所有路径分隔符）复制白名单后缀文件到目标目录，`../` 路径穿越条目无法越界写入模型目录。
- **训练数据集压缩包同步支持多格式**：训练页「导入训练数据集」原只支持 zip，现在也支持 7z / rar / tar / tar.gz / tar.xz / tar.bz2 等压缩包，自动提取包内 `wav/mp3/flac/ogg/m4a/aac/opus` 音频（重名自动加序号保留，不覆盖已有素材）。
- 体积变化：APK 因内置静态 `7zzs`（约 3 MB，不压缩存储）由约 1.7 MB 增至约 4.7 MB，仍属轻量精简包；离线环境 6 个 `.tar.xz` 分卷继续固定放在独立仓库 `offline-env` Release，本版**不重复挂载分卷**。7-Zip 许可证随源码保存于 `third_party/LICENSE-7zip-26.07.txt`。

## v1.0.24（versionCode 25，2027-01-02）—— 离线分卷迁移到固定专用 Release `offline-env`，以后发版免重挂

- 6 个离线环境 `.tar.xz` 分卷统一迁移至仓库 Releases 列表中单独建立的固定分卷包 **`offline-env`（离线环境分卷包）**，下载地址固定为 `https://github.com/myylxc/RVCMobile/releases/download/offline-env/<文件名>`，长期不再变动；以后发布任何新版本软件都**不需要再把约 3 GB 的环境分卷重复挂载到新版本 Release 下**。
- 该 `offline-env` Release 带有 GitHub「Pre-release（预发布）」标记（仅作分类用途，分卷内容与正式版完全同源、SHA-256 与 App 内置 `bundles.json` 一致）。这样 GitHub 的 `/releases/latest` 接口与网页跳转（App「检测更新」的数据源）仍只指向最新**正式版**软件，分卷仓库永远不会抢占软件更新检查。
- App 内「关于 → 离线环境分卷在线下载」与「环境 → 在线下载离线分卷」的下载地址已从 `/releases/latest/download/` 改为固定 `releases/download/offline-env/<文件名>`，继续支持代理前缀、失败自动回退直连、HTTP Range 断点续传、暂停/继续、大小与内置官方 SHA-256 强校验以及下载完成后自动绑定本地分卷列表。

## v1.0.23（versionCode 24，2027-01-02）—— 统一下载中心：进度弹窗、后台通知栏进度、暂停/继续断点续传、在线逐卷下载离线分卷

- **新增前台下载服务 `DownloadService`（`dataSync` 类型）与统一进度对话框**：不论是下载精简 APK 更新包、zip 脚本补丁，还是在线下载离线环境 `.tar.xz` 分卷，全部走同一套下载任务与进度 UI。
  - 进度弹窗显示文件名、进度条、百分比、已下载/总大小、实时下载速度，**禁用返回键与点击外部关闭（`setCancelable(false)`）**，只能点「取消下载」或「隐藏」；同时支持「暂停」/「继续下载」按钮。
- **隐藏后台下载 + 通知栏进度 + 关于页常驻查看**：点「隐藏」后对话框关闭，下载在前台服务中继续；通知栏实时显示进度条与速度（点击通知返回 App 自动重新弹出进度框）。「关于」页新增「下载中心」卡片实时显示下载状态，提供「查看当前下载进度弹窗」「暂停/继续下载」「取消当前下载」按钮。
- **暂停 / 继续与 HTTP Range 断点续传**：暂停时保留 `.part` 分片并中断连接，继续时发送 `Range: bytes=<已下载字节>-`（`Accept-Encoding: identity`）请求续传；若服务器不支持 Range 返回 `200` 则自动清空重下；下载中断失败也保留分片支持继续续传；「取消下载」删除临时 `.part` 文件。
- **线路回退与强校验**：下载先走用户配置的代理前缀，开启「代理失败自动回退直连」时线路失败会自动换直连并接着已有分片断点续传；完成下载后核对大小与 SHA-256（分卷直接核对内置 `bundles.json` 官方哈希，APK/补丁核对官方 `SHA256SUMS.txt`），通过后原子重命名 `.part` 为正式文件。
- **离线环境 `.tar.xz` 分卷在线逐个下载**：新增「离线环境分卷在线下载（每个分卷可单独下载）」卡片（「关于」页）与「环境」页直达按钮。6 个离线分卷（`01-system-rootfs` 至 `06-model-separator`）已直接挂载到当前最新正式版 Release 资产下（与内置 `bundles.json` 大小和 SHA-256 完全一致）。下载地址默认使用 GitHub 官方动态最新发布版地址 `releases/latest/download/<文件名>`，并内置当前 `v1.0.23` 固定 Release 地址作为额外回退（均支持代理前缀与失败回退直连、HTTP Range 断点续传），不再把主环境写死在旧子版本 `v1.0.12` 上。支持 6 选 1 逐个下载，每个分卷下载校验完成后**自动绑定到本地分卷列表**（累积写入 `localTarXzUris`），全部需要分卷就绪后可直接去「环境」页点「解包 / 继续初始化（离线）」。

## v1.0.22（versionCode 23，2027-01-02）—— 修复「选择其他签名包」点击闪退（v1.0.21 线上包已撤回合并至此）

> 说明：v1.0.21 的 GitHub Release 与 tag 应作者要求撤回删除，其「在线 zip 脚本补丁更新」与精简作者栏功能全部合并保留在本 v1.0.22 中统一发布。

- **修复「检查更新 → 手动选择其他 APK 包 / 更换签名包」点击即闪退**：根因是 v1.0.20 中弹窗 `labels` 数组按全部资产数分配、只填了 APK 项，剩余数组元素为 `null`，系统 `ArrayAdapter` 渲染到空项时调用 `toString()` 抛 `NullPointerException` 导致 Activity 崩溃。
- **加固内容**：
  - 过滤时跳过 `name` 为空或非 `.apk` 的资产，先用 `List<String>` 收集再生成等长非空 `String[]`，任何情况下都不会出现 `null` 或空标签。
  - 列表项直观标注「【推荐·匹配当前签名】」或「【其他签名包】」+ 文件名 + 大小（MB）。
  - 弹窗创建整体包裹 `try/catch(Throwable)` 保护；点击条目回调加入数组越界检查、固定 `relSnap` 快照引用并独立 `try/catch`，即使极端异常也只弹 Toast 提示而绝不闪退。
  - 同步加固了「手动选择 Release 中的补丁 zip」弹窗的非空标签、越界检查与异常保护。

## v1.0.21（versionCode 22，2027-01-02）—— 在线 zip 脚本补丁更新（不重装 APK）

- 「关于」页新增独立卡片「zip 脚本补丁更新」：支持一键在线检查并下载最新 Release 中的脚本补丁 zip（`RVCMobile-patch-vX.Y.Z.zip`），或手动选择该 Release 中其他补丁 zip、选择本地补丁 zip。
- **下载与校验复用代理与回退体系**：支持自定义/预设 GitHub 代理前缀、「代理失败自动回退直连重试」开关；优先直连拉取官方 `SHA256SUMS.txt` 核对补丁 zip 整体哈希。
- **应用不弹系统安装器、不重装 APK**：直接调用项目既有补丁引擎 `EngineService.applyPatchZip`（与「环境」页本地导入补丁完全同一套），按 `manifest.json` 逐文件核对 SHA-256 与大小后原子替换 `opt/rvc/` 和 Python `site-packages/` 文件，自动清理旧 `.pyc`，并持久化到 `patch_overlay`（重启与 APK 覆盖后脚本同步不会冲掉补丁脚本）。
- 安全边界：仅允许补丁白名单目录；若引擎正忙于翻唱/训练等任务会拒绝应用并提示先停止；若离线环境尚未完成初始化解包则保留已下载 zip 并提供「应用已下载的补丁 zip」按钮待初始化后一键补装。补丁中 Java 界面无法修改的部分会在说明中明确提示用精简 APK 更新。
- 仓库工具 `build_patch.py` 的 `--from-runtime` 扩展为打包 `syncRuntimeScripts` 的全部 9 个运行时脚本。Release 新增第 5 类附件 `RVCMobile-patch-vX.Y.Z.zip` 并纳入官方 `SHA256SUMS.txt`。
- 顺手修复「手动选择其他 APK 包」弹窗标签数组长度按全部资产分配导致末尾出现空项的小问题。

## v1.0.20（versionCode 21，2027-01-02）—— 新增「关于」页：作者信息、GitHub 在线检测更新 + 代理加速下载

- **新增第 8 页签「关于」**
  - 作者：**梦月（YumeLuna）**（Yume = 梦，Luna = 月，合为「梦月」）；联系方式：`shuyve@qq.com`；开源仓库：`https://github.com/myylxc/RVCMobile`。提供一键复制邮箱、复制仓库地址、浏览器打开仓库按钮，文字均可长按选择。
  - 显示当前安装版本号（versionName/versionCode）与当前安装包签名类型。
- **GitHub 在线检测更新 + 在线下载更新包**
  - 主通道 GitHub API `releases/latest`，失败自动回退网页跳转识别 tag 拼接官方直链。
  - **自动识别本机签名证书 SHA-256 匹配 APK**：旧证书包自动选 `thin-legacy-sign-arm64.apk`，`ylxc` 包自动选 `thin-update-arm64.apk`，防签名冲突；也可手动选择其他 APK 包。
  - 下载后台线程执行、实时百分比进度、可取消；核对官方 `SHA256SUMS.txt` 的 SHA-256 哈希（不一致自动删除）；完成后通过纯原生 `ApkInstallProvider`（ContentProvider）拉起系统安装器，支持「安装未知应用」权限引导与「安装已下载的更新包」重试按钮。
- **GitHub 代理前缀加速下载（支持自定义与优质预设）**
  - 支持自定义代理前缀输入框（自动补 `https://` 和末尾 `/`，留空=直连）+ 预设下拉框一键填充：`gh-proxy.com`（默认推荐，支持下载+API 加速）、`gh.monlor.com`（实测下载最快）、`gh-proxy.org`、`edgeone.gh-proxy.org`。
  - 以上 4 个代理均在 VM 实测下载 v1.0.19 APK 且 **SHA-256 与官方包完全一致**；未收录实测连不上的 `ghproxy.com`/`ghfast.top` 等。
  - **官方 `SHA256SUMS.txt` 优先直连 GitHub 获取**（失败才试代理），严格用官方哈希校验代理下载的 APK 防篡改/缓存错包；带「代理失败自动回退直连重试」独立开关（默认开）。API 检测在设置代理时也支持代理 API（对不支持 API 的代理自动回退直连/网页跳转）。
  - 「复制更新包下载直链」按钮可改用浏览器/下载工具下载。
  - 加强 API 兜底链：当直连 API 被限流（403 rate limit）或所选代理不支持 API 时，自动尝试内置的 API 型代理（gh-proxy.com / gh-proxy.org / edgeone.gh-proxy.org）获取完整附件列表与文件大小，全失败再回退网页跳转解析；请求禁用缓存。

## v1.0.19（versionCode 20，2027-01-02）—— 麦克风通道选择 + 攒句整段变声 + 根治 M3U8 反复播放失败
- **输入麦克风音源选择**：普通 `MIC`、通话降噪通道 `VOICE_COMMUNICATION`、原始直录 `UNPROCESSED`（失败回退 MIC，不强制改 AudioManager 模式）。
- **方案 A「攒句整段变声」（默认开启、可关）**：小块只做 10ms 级说话检测，静音期 0 次模型调用；说话攒成整句（250ms 句首预卷、判句停顿默认 800ms、单句上限默认 4000ms、句尾留 180ms 尾音）后一次性送模型。TCP 协议改为变长返回（0 字节=未出句），Java 播放/录音/PCM 推流按实际字节写入；整段输出后自动 `AudioRecord` 非阻塞清空推理期间积压的旧麦克风声音防延迟滚雪球。
- **修复 M3U8「播放失败→重试又有声→又失败」**：去掉运行中立即删片（改 120 秒寿命清理）+ 8~10 段窗口防拉片 404；20ms 墙钟节拍器匀速喂 ffmpeg（欠载补静音、超 2.5 秒积压裁最旧）保证切片稳定按墙钟产出；播放清单加最近完整缓存回退；新增稳定/超稳/轻快三档抗卡顿档位。

## v1.0.18（versionCode 19，2027-01-02）—— 实时变声推流支持标准 M3U8（HLS）直播流
- 新增独立开关的标准 HLS 推流（ffmpeg AAC + `.ts` 分段 + `live.m3u8` 清单），内置 HTTP 服务支持 `127.0.0.1` 与局域网 `http://手机IP:端口/live.m3u8` 拉流（VLC/OBS/支持 HLS 播放器），CORS `*`，不阻塞实时音频链路；与原 PCM 裸流端口可同时开启。（初版 1s×4 段体验问题在 v1.0.19 修复升级。）

## v1.0.17（versionCode 18，2027-01-02）—— 修复训练 DataLoader 崩溃 + 方案 A 说话检测门控（VAD）
- **修复官方训练第 4 步 `train.train` 启动报 `PermissionError: [Errno 13]`（SemLock）**：proot `/dev/shm` 信号量受限而官方 DataLoader 写死 `num_workers=4`；新增薄启动器 `train_official_entry.py` 默认 `num_workers=0` 主进程读取，原封不动运行官方 `train.py`，训练页新增可调 `num_workers` 参数。
- **方案 A 实时变声说话检测门控（VAD，独立开关）**：纯 NumPy 10ms 能量+自适应噪声底+语音频段占比+过零率检测，句后保持窗内连续推理，静音块跳过模型但仍更新上下文缓存防爆音/丢字；灵敏度/保持时间/静音输出方式可调，关开关恢复连续推理。

## v1.0.16（versionCode 17，2027-01-02）—— 官方全功能模型训练（原生训练页）+ 两项独立加速优化开关

- **新增第 7 页签「训练」：官方全功能版训练（非简化步数展示版）**
  - 直接调用离线 rootfs 内官方原版模块，与官方 WebUI 完全同源：① `train.preprocess`（切片切分，支持自定义切片秒数/并行 workers/32k/40k/48k）→ ② `train.dataset.extract_f0`（官方 AstraF0 音高）→ ③ `train.dataset.extract_hubert_feature`（官方 HuBERT 特征，v1 256 维 / v2 768 维）→ ④ `train.train`（官方完整 G+D 对抗训练、优化器与学习率状态恢复）→ ⑤ `train_index`（官方 FAISS IVF 特征索引）。
  - 支持**一键全流程**与**官方分步执行**（只切片 / 只提特征 / 只训练续训 / 训练+索引 / 只训索引）。所有官方核心参数均开放可编辑：实验名、版本、采样率、if_f0（NSF 或非 F0 三列 filelist）、batch_size、total_epoch、save_every_epoch、if_save_latest、if_save_every_weights、spk_id、预训练底模（自动匹配离线 `assets/pretrained{,_v2}` 全套 G/D/f0G/f0D 底模、从零训练或自定义 guest 路径）、切分秒数、并行数、强制重提特征开关。参数自动持久化。
  - **断点续训**：官方 `train.py` 内建 `latest_checkpoint_pair` 自动配对最新 G/D 检查点（含 `G_2333333` 固定最新检查点）；「④ 直接训练 / 断点续训」跳过切片与特征提取直接接续上次进度。中途停止（「停止当前训练」按钮）保留全部已提取特征与已保存检查点。
  - 训练素材支持多选导入 `wav/mp3/flac/ogg/m4a/aac/opus` 或一键导入 **数据集 ZIP**（自动解压包内音频），执行切片前统一经 `ffmpeg` 转为目标采样率 16-bit 单声道 WAV，避免压缩格式解码差异。
  - 已有实验自动扫描 `logs/` 列表与详情（切片数、特征数、最新 G 检查点、已导出推理权重），一键填入实验名续训。实时状态卡片显示当前阶段、epoch、百分比、global_step、loss_disc/loss_gen/loss_mel/loss_kl 与训练用时，同时完整转发官方 stdout/stderr 并写入 `logs/<exp>/*_cli.log`（与官方 WebUI 日志互通）。
  - 训练产出的推理小权重直接保存到 `assets/weights/`，立即可在「模型」页与「AI翻唱」音色下拉框选用；索引以硬链接/真实文件落盘到 `assets/indices/`（规避 proot 绝对符号链接在 Android 宿主侧失效问题）。
  - 训练启动时若 WebUI 正在运行会自动暂停 WebUI 释放内存（与翻唱一致），并接入现有任务互斥、WakeLock 与进程树取消机制。
- **AI翻唱新增两项独立性能优化开关（默认关闭，防负优化，参数与分段缓存哈希完全隔离）**：
  - **开关① ONNX 定长桶补齐（`onnxBucketPad`）**：声码器 ONNX 输入帧数向上补齐到 200 帧（2.0 秒）整数倍桶，减少 NNAPI 因每段帧数不同反复重编译计算图；合成后裁回原长。已在桌面端用官方 40k/48k 卷积结构小模型做波形对齐验证：输出样本数精确等于原帧数×upp，去掉段尾 20ms 重叠裁剪区后波形相对 L2 误差约 4.9e-5（差异仅落在官方原本就会丢弃的段尾重叠区）。
  - **开关② HuBERT 特征提取改用宿主 ONNX（`hubertOnnx`）**：原在 proot PyTorch CPU 上逐段运行的 HuBERT 特征提取改为通过带 token 鉴权的宿主 ORT 桥执行（可选宿主 CPU 后端默认 / 宿主 NNAPI 后端实验），避免 proot 内 CPU 特征提取开销。支持「自动匹配模型版本（按声码器 sidecar `feat_dim` 判 v1/v2）/ v1 / v2」选择；首次开启由新增 `runtime/export_hubert_onnx.py` 自动导出约 360MB 动态长度 ONNX（基于权重 SHA-256 sidecar 缓存，哈希一致秒过）并用 ORT 自检。若 HuBERT ONNX 推理异常会**自动回退官方 PyTorch HuBERT** 并在日志明确说明，后续分段不再重复失败。VM 桌面端实测导出+自检约 11 秒，最大绝对误差 `2.15e-5`（浮点级）。
- 新增运行时脚本 `export_hubert_onnx.py`、`training_runner.py` 已加入 `syncRuntimeScripts` 自动部署列表，老用户覆盖安装 APK 后自动同步到设备 proot，无需重解离线分卷。
- 诚实说明：VM 已完成 Python 语法/单元测试（filelist 与 config 生成规则、HuBERT 导出与数值自检、桶补齐长度对齐）以及 APK DEX/资产逐字节与双证书核验；原生训练页与两个开关尚未在 Android 真机逐项点击测试。纯 CPU 训练很慢（含反向传播），建议先小数据集小轮数试跑；官方「完整WebUI」页的训练面板也可作为进阶（多说话人 manifest）补充入口。


## v1.0.15（2027-01-02）—— 修复 NNAPI 未编译报错 + 宿主桥 CPU/线程与误报优化
- 修复 `onnx_nnapi` 报 `This binary was not compiled with NNAPI support`：官方 `onnxruntime-android-qnn` 原生库未编译 NNAPI，而 `onnxruntime-android` 标准版含 NNAPI 但缺 QNN 静态库。加速引擎升级为 **v2 双原生库包**（根目录标准版供 NNAPI/CPU，子目录 `qnn/` 供 QNN），在宿主用两个独立 `DexClassLoader` 命名空间分别加载，规避同名 SONAME 冲突。已装旧版 v1 引擎在翻唱选加速后端时会**自动下载升级 v2**，也可在模型页手动一键升级。
- 宿主 ONNX 会话线程数改为读取用户在 App 设置的「CPU 推理线程数」（原写死 4 线程），`interOp` 设为 1，缓存 key 纳入线程数；回退 CPU 日志明确显示实际线程数。
- 修复宿主桥推理时进度心跳误报「近 15 秒 CPU 几乎未增长（疑似阻塞或卡死）」：桥后端推理发生在宿主 Java 进程，Python 子进程阻塞等待 socket，子进程 CPU 不增长属正常，心跳文案已区分说明。
- 修复 `OrtBridge` 重写 `ort-helper.jar` 前未恢复可写导致第二次启动桥接器 Permission denied 的隐患。
- 翻唱取消/中断时日志不再误报 `翻唱结束（异常）：read interrupted by close() on another thread`，统一提示已保留分段断点可在历史记录继续推理，并记录取消来源（按钮或 onDestroy）。

## v1.0.14 (versionCode 15) 精简覆盖更新包（修复实时变声 A 模式参数漏传与停止黑盒）

- **修复方案 A（RVC 音色实时变声）启动即报 `InferenceSession ... Invoked with: SessionOptions, None, False, False`**：根因是宿主 `RealtimeVoiceService` 拼装 proot 命令时漏传 `--onnx-model`，Python 拿到默认空字符串 `""`，onnxruntime 对空路径按字节流模式处理并把模型参数置为 `None`。现已显式传入 `/mnt/rvc/onnx_models/<模型>.onnx`，并在 `OnnxSynthRunner` 入口增加空路径中文校验（同时校验顺序提前到加载重型 HuBERT 之前，失败秒报原因）。
- **方案 A 听感与稳定性优化**：接缝交叉淡化改为标准等功率公式（去掉此前导致接缝音量凸起的多余归一化）；`soxr` 增加线性插值兜底；支持 SIGTERM 优雅关闭连接。已在云主机用真实 ONNX CPU 合成会话 + 模拟特征跑通 `OnnxRealtimeRVC.process` 多块连续推理，输出块长精确对齐且无 NaN。
- **修复方案 B（DSP 实时变声）日志连续刷 3 次裸“已停止”且无法定位原因**：`stopAll()` 改为幂等清理（单次会话只清理并记录一次），每次停止都明确打印具体原因（用户 ACTION_STOP / 系统 onDestroy / onTaskRemoved / Python 进程意外退出 exitCode=N / Java 异常类型与消息 / 工作线程结束）；增加 Python 进程 `waitFor` 退出监控（原生层崩溃无 Python 报错时也能捕获退出码）与启动指令审计日志。
- **并发会话隔离**：`onStartCommand` 启动新会话前清理旧资源，旧工作线程的 `finally` 受会话代数（`sessionSeq`）保护不能误杀新会话；`stopSelf(startId)` 带指定 ID 停止防止误停后续启动；`READY` 头改为单字节精确读取，绝不预读后续音频字节。
- `syncRuntimeScripts` 每次同步清理 `/opt/rvc/scripts/__pycache__` 防止旧字节码缓存干扰。继续沿用 v1.0.0 离线分卷哈希，覆盖安装不重解包。

## v1.0.13 (versionCode 14) 精简覆盖更新包（QNN/NNAPI 加速 · ONNX 合成器转换 · 双方案实时变声）

- **模型页新增 `.pth` → ONNX 合成器转换**：新增「ONNX 合成器模型转换」卡片，手机端直接导出 RVC `net_g.infer` 全分支动态长度 ONNX 图（支持 v1/v2、F0 与 nono）。无需联网 pip 安装 `onnx` 包（使用 PyTorch 内置导出 + proot 自带 onnxruntime 试跑自检 + sidecar JSON 记录输入模型大小与 SHA-256，一致则秒复用）。解决了官方 MultiHeadAttention 相对位置编码含 Python `int()`/断言导致无法动态追踪的问题；将 `SineGen` 随机算子显式化为外部输入（`sine_noise` / `rand_ini` / `noise`），输出与官方 PyTorch 推理实测最大绝对误差约 `1e-7`（纯浮点舍入级）。
- **AI 翻唱支持可选 ONNX 合成器后端**：翻唱页新增「声码器合成后端」下拉：官方 PyTorch（默认）、ONNX CPU、宿主 QNN NPU、宿主 NNAPI。后端标识纳入分段缓存哈希，不同后端不混用缓存；断点续推同样支持。纯 CPU 的 ONNX 后端完全在 proot 内本地 `onnxruntime` 执行，无需下载任何额外原生库；实测桌面 x86 CPU 短段声码器耗时 PyTorch 633.8ms vs ONNX 489.7ms（T=80），真机 ARM 提速幅度以实测为准。
- **应用内开启 QNN API / NNAPI 硬件加速（宿主桥架构）**：由于 proot 内为 glibc Python 而 QNN 驱动为 Android bionic，采用宿主 Android 进程加载 `onnxruntime-android-qnn` **1.23.2** 的 `libonnxruntime.so`（QNN EP 静态内置）。通过公开 `DexClassLoader(..., librarySearchPath=engineDir, parent)` 加载独立 DEX 容器 `assets/ort-helper.jar`（内含 `OrtRunner` 与 ORT Java API 类，主 APK DEX 不重复打包 ORT 类），使 `System.loadLibrary` 在 `engineDir` 内找到原生库。proot Python 经带 token 鉴权的 `127.0.0.1` TCP socket 传输张量（连接首包认证一次 token，后续每帧仅发请求）。高通专有 `libQnnHtp.so` 等库**不随开源仓库/APK 分发**，由用户在「模型」页导入自己合法获取的高通 QNN SDK zip（自动筛选 Android ARM64 与 Hexagon `.so` 并设置 `ADSP_LIBRARY_PATH`）。**诚实回退原则**：QNN/NNAPI 建会话或推理失败时明确回退 CPU 会话，并在返回的 `usedBackend`（如 `CPU(回退)`）与 `note` 中如实说明原因，日志也会打印实际执行后端，绝不把 CPU 运行冒充 NPU 加速。
- **新增第 6 个页签「实时变声」（方案 A + 方案 B 都做）**：
  - **方案 B 低延迟 DSP 变声**：双颗粒 WSOLA 变调（颗粒源按块起点无漂移推进、边界交叉淡化）+ 频谱倾斜共振峰近似，无需音色模型，块长可调（默认 60ms），适合说话实时变声。
  - **方案 A RVC 音色实时变声**：proot 内官方 HuBERT + AstraF0（`PitchExtractor`）+ ONNX 合成器（CPU / QNN / NNAPI 可选），支持选模型（未转 ONNX 自动先转），可选耳返与音高半音偏移。因手机纯 CPU 神经网络推理较重，界面实时显示每块计算耗时与 RTF，按实测呈现不承诺 1:1 超低延迟。
  - 宿主独立前台服务 `RealtimeVoiceService`（`foregroundServiceType="microphone"`，不改动原翻唱服务类型）负责 `AudioRecord` 采集与 `AudioTrack` 耳返，按定长 PCM16 块通过 lockstep socket 与 proot `realtime_voice_server.py` 交换。支持录音保存为 WAV（停止自动回填 RIFF 长度）、试听/导出最近实时录音，以及本地 `127.0.0.1:端口` 外部 PCM 推流（头 `RVC_PCM16_48000\n` + 连续 48kHz 单声道 PCM16），便于对接外部音频转发工具。检测到翻唱任务正在运行时会拒绝启动实时变声避免抢占 CPU。
- 精简包仍为约 1.66MB（versionCode 14，bundles.json 哈希不变，覆盖安装直接跳过 2.8GB 离线环境重解包，不卸载即可保留音色与历史记录）。
- 本版本同时提供 `ylxc` 正式签名包与旧证书（SHA-256 `5ed0ba3c…`）覆盖签名包。

## v1.0.12 (versionCode 13) 精简覆盖更新包（GitHub Release 分发适配版）
- 新增「选择本地离线分卷（多选 .tar.xz）」：从 GitHub Releases 下载 6 个独立 `.tar.xz` 离线资源分卷后，无需合并成全量 APK，在环境页多选这 6 个文件即可直接绑定并离线解包（按官方文件名自动匹配，先校验字节大小，解包后仍逐分卷核对 SHA-256 才写入 `.done`）。
- 与「指定本地全量APK」「直接内置全量包」并存：已内置全量包或已绑定本地分卷的优先级处理互不冲突，老用户直接覆盖升级不影响已解包环境。
- 开源仓库配套：`build_apk.py` 去除硬编码签名密码（改由 `RVC_STORE_PASS` / `RVC_KEY_PASS` 环境变量传入）并支持 `--bundles-json` / `--bundles-dir` / `--keystore` 与自动下载缺失 Java 依赖 jar 和 R8；附带 `bundles.json` 清单、MIT LICENSE、README 与 .gitignore。

## v1.0.11 (versionCode 12) 精简覆盖更新包
- 伴奏与纯人声混音：新增「选择伴奏音频 / 清除伴奏」；勾选「纯人声模式：输入已是纯人声」后跳过 PyMSS 分离直接转换人声，若已选伴奏则在合成完成后自动把新声与伴奏混合成完整成品（未选伴奏则输出纯人声）。未勾选纯人声时也可选自定义伴奏代替分离伴奏混音。
- 分段级伴奏对齐：wrapper 输出每段在原曲中的精确起点 `start_sec` 与帧数到 `seg_meta.json`，混音时按每段长度切取对应伴奏逐段拼接（伴奏多长跟分段走，不漂移），再与整首新声混合。伴奏不足尾部自动补静音并提示。
- 人声/成品/伴奏单独导出：新增「导出最近纯人声」「导出最近伴奏」及历史任务中的「单独下载人声」「导出成品」「导出伴奏」按钮（系统 SAF 保存到任意目录）。
- 历史记录：AI翻唱页新增历史列表，持久化 `job_meta.json` 与每段试听片段；未完成任务点「继续推理」复用原任务目录、原输入文件、已完成 PyMSS 分离结果与逐段 `.npy` 断点缓存；支持查看该任务分段试听、播放/导出成品；长按卡片或点删除按钮（带确认弹窗）连同 `.seg_cache` 断点缓存一并删除。
- 顺带修复输出格式选 `wav` 时把 `ai_cover.wav` 复制到自身报 `SameFileError` 的隐藏 bug，并让旧版本遗留的 `job_*` 目录也出现在历史中（支持导出与删除）。

## v1.0.10 (versionCode 11) 精简覆盖更新包
- 新增「分段试听」：AI翻唱页底部新增分段列表，每合成完一段立即导出已裁去 1s 重叠边的纯人声 `seg_XXXX.wav`，自动生成播放按钮；进程中途被杀或切后台，已生成的片段也随时可点听，App 重启后也会恢复上次任务的分段列表。
- 新增逐段断点续算：按输入音频内容 + 模型/音高/index/参数哈希持久缓存每段合成结果；整首未完成或被杀时重选同一音频与参数再点开始，已完成的段直接命中缓存秒过并补齐试听文件。整首成功后自动清理临时 `.npy` 缓存，仅保留 `segments/*.wav` 试听片段。
- 内置 OpenBLAS=1（须在 import torch/numpy 前）+ flush_denormal(True) + mkldnn 提速优化、分段 F0/vc 计时钩子、`subnormal` 警告过滤（无需再打 speed1/diag 补丁），并做一次性迁移清理旧 `patch_overlay/opt/rvc/scripts` 覆盖层以防旧脚本覆盖新脚本。
- 线程建议：16 线程实测掉速（同 20s 段掉到约 129s），推荐固定 8～12 线程（12 线程峰值内存约 2.86GB，8 线程约 2.5GB，更易活过后台内存回收）。

# v1.0.9 增量更新（versionCode 10，精简覆盖 APK）

- 新增界面“低内存分段时长”下拉选择：10 秒（最省内存）/ 15 秒（默认）/ 20 秒 / 30 秒（官方原值），保存在偏好 `segSec`，传给 `cover_pipeline.py --segment-sec` 并以环境变量 `RVC_LOW_VRAM_SEG_SEC` 注入官方推理子进程。
- 同步官方 `infer/vc/pipeline.py`（打进 `assets/runtime/pipeline.py`，启动/任务前自动同步并清理旧 `.pyc`）：`low_vram=True` 分支读取 `RVC_LOW_VRAM_SEG_SEC`（默认 15，范围 5～60），`t_center=seg*sr`、`t_max=(seg+2)*sr`、`t_query=min(5,max(1,seg//5))*sr`，保留段间重叠衔接，其余官方逻辑不变。
- 内置此前 5KB 补丁内容：`rvc_cli_threaded.py` 行缓冲 + 忽略无害 FutureWarning，`cover_pipeline.py` 子进程 `-u` + 每 15 秒心跳日志；并在升级到 v1.0.9 时一次性清理旧 `scriptSyncVer<9` 的 `patch_overlay` 避免旧脚本覆盖 `--segment-sec` 支持。

# v1.0.8 增量更新（versionCode 9，精简覆盖 APK）

- 修复 `rvc_cli_threaded.py` 报 `No module named 'infer'`：通过脚本路径启动时 `sys.path[0]` 是脚本目录而非 RVC 工作目录，现显式插入 `/opt/rvc/RVC` 到 `sys.path[0]` 并 `chdir` 到 RVC 根目录（行为等价于 `python -m infer.cli`）。
- 补丁包新增支持持久覆盖 `opt/rvc/scripts/*.py`：替换后自动保存到 `files/patch_overlay/`，此后 `syncRuntimeScripts()` 在写入 APK 自带脚本之后会再应用补丁覆盖层，因此这三个自带脚本以后也可用几 KB 补丁 zip 修复。

# v1.0.7 增量更新（versionCode 8，精简覆盖 APK）

- 包含 v1.0.6 的 `/dev/shm` 信号量目录绑定修复（files/shm 01777 覆盖 guest `/dev/shm`）。
- 扩展脚本补丁包能力（以后更多问题可直接用几 KB～几 MB 补丁 zip 修复，无需重装 APK）：
  - `applyPatchZip` 路径白名单从 `opt/rvc/` 扩展至 Python `site-packages/`（`opt/conda/envs/rvc/lib/python3.12/site-packages/`），替换 `.py` 后自动清除对应旧 `.pyc`。
  - 支持补丁写入 `opt/rvc/config/proot_extra.conf`：按行配置 `bind=宿主路径:guest路径`（校验宿主路径存在、guest 为绝对路径）或 `env=KEY=VALUE`，proot 启动时自动追加挂载与环境变量。
- `build_patch.py` 同步支持上述新路径与说明。

# v1.0.6 增量修复（versionCode 7，精简覆盖 APK）

- 修复真机推理时 joblib/Numba 报 `[Errno 2] No such file or directory`、退化为单线程串行：安卓宿主通常没有可写 `/dev/shm`，而 `-b /dev` 把宿主 `/dev` 绑给了 guest，导致 POSIX `sem_open` 信号量创建失败。现单独创建 App 私有可写目录 `files/shm`（权限 01777）并在 `-b /dev` 之后绑定覆盖 guest `/dev/shm`，`proot-tmp` 同样设为 01777；guest 环境传 `TMPDIR=/tmp`、`JOBLIB_TEMP_FOLDER=/tmp`。
- 自检 1 输出 `/dev/shm` 目录详情到日志；自检 2 新增实测 `multiprocessing.Lock()` 获取/释放并打印 `dev_shm_writable` 状态。
- 保持官方低内存分段模式（`--low-vram`）。

# v1.0.5 增量更新（versionCode 6，精简覆盖 APK）

- 按用户要求恢复官方低内存分段模式（`--low-vram`），避免整段推理在手机 RAM 不足时占用过高；保留 v1.0.4 的线程滑条（1～16）与 `torch.set_num_threads`、PyMSS 分离线程优化。

# v1.0.4 增量更新（versionCode 5，精简覆盖 APK）

- 放开环境页 CPU 推理线程滑条上限：1～16 线程可调（原硬编码上限 4）。说明官方 AstraF0 音高模块源码内部另有 `min(..., 4)` 上限，另附可选几 KB 补丁 zip 供自愿解锁/一键还原。
- 推理进程显式调用 `torch.set_num_threads(N)`（新增 `rvc_cli_threaded.py` 包装器，通过 runpy 原样调用官方 `infer.cli`，不改动官方源码），PyMSS 分离子进程同步 `torch.set_num_threads(N)`，并传 `OMP_THREAD_LIMIT`/`NUMEXPR_NUM_THREADS`。
- 一键翻唱在 CPU 上不再传 `--low-vram`（原参数为省显存把音频切约 30 秒小段重复计算 F0，CPU 内存充足时整段推理更快）。
- 精简 APK 内置最新 `runtime/*.py` 并在服务启动/翻唱前自动同步到 `rootfs/opt/rvc/scripts/`。

# v1.0.3 增量修复（versionCode 4，精简覆盖 APK 约 1.5 MB）

- 修复精简包选择本地全量 APK 时报“无法读取所选文件”：SAF 返回的 ParcelFileDescriptor 底层文件处于 DocumentsProvider/FUSE 挂载命名空间，安卓 SELinux/FUSE 不允许通过 `/proc/self/fd/<fd>` 路径让 ZipFile 二次打开。改为新增 `ApkBundleReader` 直接使用 `new FileInputStream(pfd.getFileDescriptor()).getChannel()` 做位置无关读取（pread）解析 EOCD 中央目录与 local header，支持 STORED/DEFLATE，完全不二次打开路径；并增加 `ZipInputStream` 顺序流兜底以兼容非可定位句柄。
- 读取异常会输出到 App 可见日志与弹窗原因链，不再只写 logcat。

# v1.0.2 增量修复（versionCode 3，精简覆盖 APK 约 1.9 MB）

- 修复解包组件 1/6 在约 3.1MB 压缩流处报 `初始化失败：link failed: EACCES (Permission denied)`：Ubuntu rootfs 含硬链接 `usr/bin/perl5.38.2 -> usr/bin/perl` 与 `usr/bin/uncompress -> usr/bin/gunzip`，安卓内核/SELinux 拒绝 App 私有目录创建硬链接。改为实体文件复制（`.part` + 原子移动 + chmod），并支持链接目标后于当前条目出现时在分卷末尾补齐。
- 每个分卷解包流结束自动做 SHA-256 校验，匹配 bundles.json 才写完成标记。
- 精简增量包不含 tar.xz 分卷：当精简包覆盖时环境尚未初始化完成，可在“环境”页点击「指定本地全量APK（精简包解包用）」选中手机里原先下载的全量离线 APK，通过 `/proc/self/fd` + `ZipFile` 直接流式读取原文件内分卷（不重新下载、不额外复制 3GB），断点按已写完整文件大小自动跳过续解。
- 补齐 `commons-lang3-3.14.0` 与 `commons-codec` 进 D8 dex 编译闭包（commons-compress 1.26.2 的 TarArchiveEntry 在部分文件名规范化路径引用 `SystemProperties`），避免后续条目触发 `NoClassDefFoundError`。
- 错误日志打印完整因果链与具体出错 tar 条目名，便于排障。

# 更新日志

## v1.0.0（首个离线整合版）

### 新增与打包
- 基于官方 RVC `Retrieval-based-Voice-Conversion-WebUI`（提交 `18fe9fc8`）原样打包，未篡改官方推理代码。
- 构建服务器提前准备完整运行栈并封装进单个离线 APK：
  - Termux 官方 ARM64 `proot` + **64 位 / 32 位 loader**（`libproot_loader.so` / `libproot_loader32.so`）+ 补丁后的 `libtalloc2.so` 与 `libandroid-shmem.so`。
  - Ubuntu 24.04.5 ARM64 最小 rootfs，含 `ffmpeg`（支持 mp3/aac/flac/soxr 等）及 `portaudio`、`libsndfile` 动态库闭包，并补全 Debian BLAS/LAPACK 相对软链接。
  - Conda Python 3.12 环境 + PyTorch 2.4.1 CPU（ARM64 原版 wheel，无 `+cpu` x86 后缀问题）、torchaudio、torchvision、Transformers 4.49、Gradio 3.14、Numba 0.60、faiss、librosa、soundfile 等离线 wheel 全部预装；Conda 文本前缀按 `/opt/conda/envs/rvc` 重写。
  - 官方底模：Transformers 格式 `hubert_base`、`astraf0.pt`（当前官方统一音高方案），V1/V2 `pretrained` 与 `pretrained_v2` **全部 F0 与非 F0 G/D 权重（24 个文件，SHA-256 校验）**。
  - PyMSS 人声分离：内置默认“去伴奏” BS-RoFormer-368 权重（ckpt + yaml）与 `logs/mute`。
- 原生 Android 界面（包名 `com.rvcmobile.app`）5 个页签：
  - 环境：离线分卷流式解包（前台服务 + WakeLock + `.part` 原子落盘 + 同尺寸断点跳过 + 单分卷完成标记），一键自检 proot/loader/bash/ffmpeg/Python/PyTorch，禁用 seccomp 开关，CPU 线程设置，电池优化白名单跳转。
  - AI翻唱：音频 SAF 选择、音色模型下拉选择、变调/索引/RMS/protect/人声器乐增益滑条、多格式导出（wav/mp3/flac/m4a）、跳过分离开关、自动防爆音混音、试听与 SAF 导出；分离与推理在独立子进程串行执行以释放峰值内存。
  - 模型：导入 `.pth` / `.index` / `.ckpt` / `.yaml` / `.zip`（自动分类放入官方目录），模型大小展示与删除管理。
  - 完整WebUI：运行官方 `webui.py` 并在内置 WebView 打开（支持文件上传、端口探测、就绪自动跳转），也可外跳系统浏览器。
  - 终端：在 guest rootfs 内执行自定义 bash 命令调试。
- loader 启动加固：`PROOT_LOADER` / `PROOT_LOADER_32` / `PROOT_TMP_DIR` 配置，`nativeLibraryDir` 同名路径 bind 到 guest 内，外层 Bionic 库路径与 guest glibc `LD_LIBRARY_PATH` 严格隔离。

### 增量更新支持（首版即内置）
- **双通道增量更新**，避免每次更新重复下载数 GB 模型：
  - 内置「脚本增量补丁」导入器（`.zip` + `manifest.json` + 逐文件 SHA-256/大小校验 + `opt/rvc/` 路径白名单 + 原子替换），几 KB～几 MB 即可修复 Python/一键翻唱脚本/RVC 代码问题，无需重装 APK；附独立生成工具 `build-scripts/build_patch.py`。
  - 构建时同步产出**同签名精简增量 APK**（versionCode 更高，含 `bundles.json` 但不含大分卷，约几 MB），可直接覆盖全量包保留已解压环境与用户模型；新增 `bundles.json` 缺失保护提示，避免精简包单独误用。
- 排除运行时不需要的 C/C++ 头文件目录，减小 system 分卷体积与解压耗时。

### 构建工具链
- 不依赖 Gradle：纯 Python + `aapt2` + JDK17 `javac` + 新版 R8 8.5.27 `D8`（规避 build-tools 34 自带旧 R8 解析 commons-io 的 NPE）+ `zipalign` + `apksigner`（v1+v2 签名）+ `keytool` 持久自签名证书（支持后续覆盖安装）。
- 提供完整一键复现脚本 `build_all.sh`（默认阿里云国内源，支持环境变量切换清华源）及官方模型 LFS SHA-256 校验下载器。
