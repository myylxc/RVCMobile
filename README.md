# RVCMobile · 安卓本地离线 AI 翻唱（官方 RVC + Termux proot + Conda）

[![Platform](https://img.shields.io/badge/Android-8.0%2B%20(arm64--v8a)-green.svg)](https://developer.android.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](./LICENSE)
[![Upstream](https://img.shields.io/badge/Upstream-Official%20RVC%20WebUI-blue.svg)](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)

把**官方 RVC 推理框架**（[RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI)）完整装进安卓 App，在手机本地通过 **Termux proot（非 chroot、非 Crouton）+ Ubuntu 24.04 ARM64 rootfs + Conda Python 3.12 + PyTorch 2.4.1 CPU** 离线运行 AI 翻唱。不依赖任何远程推理服务器，手机端不需要 root。

- 包名：`com.rvcmobile.app`
- 支持架构：**arm64-v8a（ARM64 安卓手机 / 平板）**
- 系统要求：**Android 8.0（API 26）及以上**
- 首次解包建议剩余存储：**10 GB 以上**

---

## 一、功能特性（当前最新 v1.0.28）

1. **原生一键 AI 翻唱流水线**：PyMSS 分离人声/伴奏 → 官方 `infer.cli` 低内存分段音色转换 → 人声/伴奏对齐混音与防削波 → 输出 wav / mp3 / flac / m4a。
2. **原版低内存分段推理（保留官方 `--low-vram`）**：分段时长可选 10s / 15s（默认）/ 20s / 30s，段间自动重叠衔接，适合手机运行内存。
3. **分段试听（边算边出）**：每算完一段立即裁剪重叠边并原子落盘为 `segments/seg_XXXX.wav`，界面自动生成播放按钮，随时点听已完成的片段。
4. **逐段断点续算 + 历史记录**：
   - 按输入音频内容 + 模型/参数哈希缓存每段结果（`.seg_cache`）。
   - 历史记录自动保存每次任务的参数与文件；**未推完的任务点「继续推理」**会复用原任务目录、已完成的 PyMSS 分离结果和已算分段缓存接着算。
   - 支持查看任意历史任务的分段片段、播放/导出成品，**长按历史卡片（或点删除按钮）连同断点缓存一并删除**。
5. **伴奏混音与纯人声模式**：
   - 普通整曲：自动分离人声与伴奏，可另选自定义伴奏混音。
   - 勾选「纯人声模式」：跳过 PyMSS 分离直接转换纯人声；若已选择伴奏，合成完成后自动混合成完整成品（不选伴奏则直接输出纯人声）。
   - 伴奏按每段人声的精确起点与时长逐段对齐切片合并（`seg_meta.json`），避免错位。
6. **人声 / 伴奏 / 成品单独导出**：支持将 `converted_vocal.wav`（纯人声）、伴奏和完整成品通过系统文件选择器保存到手机任意目录。
7. **官方完整 WebUI**：内置本地 `webui.py` WebView 入口（支持文件上传），保留官方推理、批量、PyMSS 分离、模型融合、训练/索引等功能代码。
8. **proot 终端与自检**：可直接执行 guest 内 bash 命令、查看完整日志、切换 `PROOT_NO_SECCOMP=1` 兼容国产 ROM。
9. **小体积增量更新通道**：
   - **几 KB～几 MB 脚本补丁 zip**：替换 `opt/rvc/` 下 Python 脚本 / site-packages / `proot_extra.conf`（SHA-256 校验 + 原子替换）。
   - **约 1.66MB 同签名精简覆盖 APK**：更新 Java 界面与运行时脚本而无需重新下载几 GB 离线资源。
10. **ONNX 合成器模型转换（模型页）**：把 `.pth` 声码器动态导出为 ONNX 图（支持 v1/v2、F0/nono），内置导出与 ORT 自检、模型哈希秒复用；短内容合成通常比分段 PyTorch 更快（桌面短块约 1.15～1.29×，真机 ARM 以实测为准）。
11. **应用内开启 QNN NPU / NNAPI 加速**：AI翻唱与实时变声可选 `ONNX + 宿主 QNN NPU` 或 `宿主 NNAPI`。宿主进程内调用官方 `addQnn` Execution Provider，通过带 token 的本机 socket 桥与 proot Python 互通；若 QNN 不可用会自动明确回退 CPU 并在日志标注实际后端（绝不虚报）。高通专有 `libQnnHtp.so` 等库因专有许可证**不随仓库分发**，需在「模型」页导入你自己合法获取的高通 QNN SDK zip。
12. **实时变声（新页签，方案 A + 方案 B）**：
    - 方案 B：低延迟 WSOLA 变调 + 共振峰近似 DSP（无需模型，几十毫秒级块处理）。
    - 方案 A：RVC HuBERT + AstraF0 + ONNX 合成器实时音色变声（可选 ONNX CPU / QNN / NNAPI，延迟以真机实测 RTF 为准）。
    - 支持耳返开关、实时录音 WAV 试听与导出、`127.0.0.1` 外部 PCM16 推流端口。首次启动请授予「麦克风」权限。

13. **独立加速优化开关（翻唱页，默认关闭）**：① ONNX 声码器定长桶补齐（减少 NNAPI 重编译，裁回原长）与 ② HuBERT 特征提取改走宿主 ONNX 桥（可选宿主 CPU / NNAPI，自动按权重哈希导出并自检，异常自动回退 PyTorch）。两个开关相互独立，分段缓存互不混用。
14. **官方全功能模型训练（第 7 页签「训练」）**：原生调用官方 `train.preprocess`、AstraF0、`extract_hubert_feature`、`train.train`（完整 G+D 与优化器恢复）、`train.train_index` 五大官方模块；支持一键全流程与分步执行、所有官方核心训练参数、多音频与数据集 ZIP 导入（自动 ffmpeg 转码）、官方预训练底模自动匹配、同名实验断点续训与实时 epoch/loss 状态卡。训练出的 `.pth` 与 `.index` 直接进入翻唱可用目录。也可切到「完整WebUI」使用官方网页训练面板（多说话人 manifest 等进阶场景）。

---

## 二、下载与安装（GitHub Releases）

打开本仓库 **Releases** 页下载最新版本（`v1.0.28`）附件。

### 为什么 Release 里放的是 6 个 `.tar.xz` 分卷而不是单个“全量 APK”？

GitHub Release **单个附件大小上限为 2 GiB**，而内置全部 Ubuntu rootfs + Conda + PyTorch + 官方预训练底模 + HuBERT + AstraF0 + PyMSS 分离模型的完整 APK 约 **2.98 GB**，超过平台单文件上限无法直传。

因此 Release 提供的是**完全等价的离线内容**（App 内解包后会逐文件解包到同一目录并做 **SHA-256 强校验**）：
- 最新版精简 APK（约 1.5MB）：`RVCMobile-v1.0.28-thin-update-arm64.apk`
- 6 个离线资源分卷（每个 0.8MB～1.13GB，均符合 2 GiB 限制）：
  - `01-system-rootfs.tar.xz`（Ubuntu 24.04 ARM64 + Conda Python 3.12 + PyTorch 2.4.1 + ffmpeg）
  - `02-rvc-app.tar.xz`（官方 RVC 源码）
  - `03-model-hubert.tar.xz`（HuBERT-base + AstraF0 底模）
  - `04-model-pretrained-v1.tar.xz`（官方 RVC v1 预训练底模全集）
  - `05-model-pretrained-v2.tar.xz`（官方 RVC v2 预训练底模全集）
  - `06-model-separator.tar.xz`（PyMSS BS-RoFormer-368 人声/伴奏分离模型）
- `SHA256SUMS.txt`（校验所有附件哈希）

### 方式 A：全新安装（没有全量包的新手机，推荐）

1. 在手机上下载上述**最新精简 APK** 和 **全部 6 个 `.tar.xz` 分卷**（一般会在系统的 `Download` / `下载` 目录，文件名请保持原样不要改名）。
2. 安装精简 APK，打开应用进入底部「环境」页。
3. 点击 **「选择本地离线分卷（多选 .tar.xz）」**，在文件选择器里**一次性选中这 6 个分卷文件**并确认。
4. App 会按文件名自动绑定并核对文件大小；随后点击 **「解包 / 继续初始化（离线）」**。
5. 解包过程中每个分卷都会核对官方清单里的 **SHA-256**，全部通过后自动执行 proot / Conda / PyTorch 自检。
   - 6 个 `.tar.xz` 原文件在解包后仍保留在下载目录中（App 不会删除你的文件）；确认环境自检通过后可以手动删除或留着备份，以节省空间。

### 方式 B：已经装过全量包 / 旧精简包的老用户

- 直接下载**最新精简 APK**覆盖安装（**不要卸载旧版**，否则私有目录里的已解包环境会被清除）。
- GitHub Releases 官方发布包使用统一的正式签名证书（证书 SHA-256 指纹：`cc71cd8b6d98f656dbaa2769e20c5152fd475f9a84654fe44aedda259760bf66`），Release 官方包之间可无缝覆盖安装。**注意：早期私下测试包曾使用另一张证书（指纹 `5ed0ba3c448fb50d6d8fb9018b43ef013476b5e917aab7e06380227a9aa76689`）**，如果你手机上当前装的是早期测试证书签名的包，直接安装 Release 包会被系统拦截为签名冲突（需先卸载，卸载会清除私有目录已解包环境；若有数据请先备份或使用同签名版本过渡）。
- 若是从未解包完成但手机里有早期全量 APK，也可以在「环境」页点「指定本地全量APK」从全量 APK 继续解包。

### 音色模型（重要）

离线包内置了 RVC **预训练底模**（用于训练初始化，不是具体歌手音色）。实际翻唱需要你自己的 **RVC 音色模型 `.pth`**：
- 在「模型」页点「导入 .pth / .index」导入你的 `.pth`（以及对应的 `.index` 特征检索文件，可选；无索引可将“索引混合率”设为 0 或让应用自动重试）。
- 请确保你对所使用音色模型和歌曲音频拥有合法使用权，不要用于侵权、冒充他人或诈骗。

---

## 三、性能与使用建议（真机实测结论）

- **CPU 线程数建议 8～12**：声码器 `net_g` 合成占总推理时间约 85%。实测部分机型开到 16 线程会因线程竞争反而掉速；12 线程内存峰值约 2.8～3.0 GB，8 线程约 2.5 GB。
- **分段时长建议**：内存偏紧或经常切后台被系统回收时，选 **10 秒**分段可显著降低峰值内存并更快看到试听片段（15 秒档切点实际输入块约 14～20 秒，属官方静音搜索切点 + 前后 1s 重叠设计）。
- **防杀后台**：建议在系统设置里允许本应用自启动 / 后台运行，并点「环境」页的「允许后台保活（避免系统杀进程）」。中途即便被系统杀掉，也可以去「历史记录」点「继续推理」从断点恢复。
- **关于 `joblib` / Numba `/dev/shm` 权限警告**：安卓私有目录挂载 `/dev/shm` 时信号量权限受限，joblib 会自动退化为串行、Numba 仅替换初始化锁（多线程计算池正常工作），不影响推理与音质。
- 使用脚本是 proot（模拟 Linux 用户态），不是 chroot。

---

## 四、源码目录结构

```text
RVCMobile/
├── android-app/                 # 纯 Java Android 原生 App（无 Gradle 依赖构建脚本）
│   ├── AndroidManifest.xml
│   ├── res/                     # 资源文件
│   └── src/com/rvcmobile/app/   # MainActivity / EngineService / ApkBundleReader 等
├── runtime/                     # 打包进 APK assets/runtime 的运行时 Python 脚本
│   ├── cover_pipeline.py        # 一键流水线：PyMSS 分离 → RVC 转换 → 按分段对齐混音
│   ├── cover_separate_step.py   # 独立进程跑 PyMSS 分离（跑完即退出释放内存）
│   ├── rvc_cli_threaded.py      # 官方 infer.cli 包装器：线程/OpenBLAS 优化、分段缓存、试听 WAV 导出
│   └── pipeline.py              # 官方 low_vram 分段参数补丁（支持 RVC_LOW_VRAM_SEG_SEC）
├── build-scripts/               # 离线资源交叉构建与打包脚本
│   ├── build_all.sh 入口在根目录（见 build_all.sh）
│   ├── make_bundles.py          # 生成 6 个 tar.xz 离线分卷与 bundles.json（含 sha256）
│   ├── build_apk.py             # 纯 Python 调用 aapt2/D8/zipalign/apksigner 打包精简/全量 APK
│   ├── build_patch.py           # 生成小体积脚本增量补丁 zip（带 sha256 清单）
│   ├── download_official_assets.py / make_bundles.py 等
│   └── bundles.json             # 离线分卷清单（与 Release 附件一致）
├── prebuilt/arm64-v8a/          # proot、64/32 位 loader、libtalloc2、libandroid-shmem（Termux 构建）
├── build_all.sh                 # 全量环境 + 离线分卷 + APK 一键复现脚本（Linux x86_64 主机）
├── LICENSE                      # MIT License（遵循上游官方 RVC 许可证）
├── THIRD_PARTY_NOTICES.md       # 第三方开源组件、模型权重许可证与出处声明
└── CHANGELOG.md                 # 版本更新记录
```

---

## 五、从源码自行构建（开发者）

### 1. 构建精简更新包（不重新构建离线大资源，最快）

前提：
- JDK 17、Android SDK `platforms;android-34` 与 `build-tools;34.0.0`。
- `bundles.json`（仓库已附 `build-scripts/bundles.json`，包含分卷大小与 sha256，App 据此判断已解包阶段是否完成）。
- Java 依赖 jar（commons-codec、commons-compress、commons-io、commons-lang3、xz）与 R8 `8.5.27`：脚本在缺失时会自动从阿里云 / Maven Central / Google Maven 下载到 `../build/tools/` 下。

命令示例：

```bash
export JAVA_HOME=/path/to/jdk17
# 指定签名参数（首次没有 keystore 时会自动生成本地测试签名；正式分发给用户须用同一 keystore）
export RVC_STORE_PASS="你的签名密码"
export RVC_KEY_PASS="你的key密码"

python3 build-scripts/build_apk.py \
  --only-thin \
  --sdk /path/to/android-sdk \
  --bundles-json build-scripts/bundles.json

# 或者使用原生 PKCS#8 私钥 + X.509 证书直接签名（与官方 Release 相同的方式）：
python3 build-scripts/build_apk.py \
  --only-thin \
  --sdk /path/to/android-sdk \
  --bundles-json build-scripts/bundles.json \
  --sign-key /path/to/your.pk8 \
  --sign-cert /path/to/your.x509.pem
```

> 私钥文件（`.pk8` / `.jks` / `.keystore`）请放在仓库目录之外妥善保管，切勿提交到公开仓库。

默认输出在 `../dist/RVC_AI翻唱-v1.0.14-thin-update-arm64.apk`（上传到 Release 的正式附件统一使用纯英文文件名 `RVCMobile-v1.0.28-thin-update-arm64.apk`，内容完全相同）。

### 2. 构建离线资源分卷与全量包（完整复现）

在 **x86_64 Ubuntu/Debian** 主机上执行（需要 Python3、curl、tar、xz、patchelf、dpkg-deb、JDK17、micromamba 等）：

```bash
export RVC_STORE_PASS="你的签名密码"
export RVC_KEY_PASS="你的key密码"
bash build_all.sh
```

`build_all.sh` 会自动完成：下载 Ubuntu Base ARM64、Termux proot/loader、交叉构建 Python 3.12 Conda 环境并离线安装 ARM64 PyTorch 2.4.1 wheel、按固定 commit `18fe9fc8e820b9845cdfdb3b20409f5f4b17113c` 拉取官方 RVC、下载官方 HF 模型（LFS SHA-256 校验），最后生成 6 个 `tar.xz` 分卷、`bundles.json` 和全量 + 精简 APK。

> **注意**：`keystore/` 已被 `.gitignore` 忽略，仓库不包含任何私钥。自行构建的签名与官方 Release 不同，**不能互相覆盖安装**（需先卸载旧版，但卸载会清除已解包环境）。

### 3. 生成几 KB 脚本增量补丁 zip

```bash
python3 build-scripts/build_patch.py \
  --version "1.0.12-myfix" \
  --out RVC补丁-示例.zip \
  --file opt/rvc/scripts/rvc_cli_threaded.py runtime/rvc_cli_threaded.py
```

在 App「环境」页点「导入脚本增量补丁 (.zip)」即可热更新脚本（无需重装 APK）。

---

## 六、开源许可证（License）与第三方声明

- **本项目遵循 MIT License**，与官方 RVC 保持一致。请阅读根目录 [`LICENSE`](./LICENSE) 文件。
- **官方 RVC 许可证说明**：官方仓库 [RVC-Project/Retrieval-based-Voice-Conversion-WebUI](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI) 的 `LICENSE` 是 **MIT License**（版权持有者：`liujing04`、`源文雨`、`Ftps`），不是 Apache-2.0。官方模型权重仓库 [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI) 的许可元数据同样标注为 **MIT**。按 MIT 要求，再分发时必须保留上述版权与许可声明（已包含在根目录 `LICENSE`、`THIRD_PARTY_NOTICES.md` 以及离线包内 `opt/rvc/RVC/LICENSE` 中）。
- 本仓库**不包含**运行时的几 GB 离线大资源于 Git 提交历史中（遵循 GitHub 单文件 100MB / 仓库体积规范），这些二进制资源统一放在 Releases 附件中分发，并保留各自原始许可证文件。
- **第三方组件许可证各自适用**，详见 [`THIRD_PARTY_NOTICES.md`](./THIRD_PARTY_NOTICES.md)，主要包括：
  - **Termux proot**：GPL-2.0-or-later / GPL-3.0（对应上游源码与 Termux 构建仓库链接见 `THIRD_PARTY_NOTICES.md`）；libtalloc：LGPL-3.0+；libandroid-shmem：ISC/MIT。
  - **Ubuntu 24.04 / ffmpeg 等系统组件**：GPL / LGPL 等（版权文件保留在 rootfs `/usr/share/doc/<包名>/copyright`）。
  - **ONNX Runtime 1.23.2（MIT，Microsoft）**：详见 `THIRD_PARTY_NOTICES.md`；**高通 QNN SDK 为高通专有许可证**，本仓库不内置其原生库，需用户自行合法导入。
  - **Python 3.12（PSF）**、**PyTorch（BSD-3-Clause）**、Transformers / Gradio（Apache-2.0）、PyMSS、HuBERT / AstraF0 等：各自遵循其上游许可证与声明。
  - **Java 打包依赖**（Apache Commons Compress / IO / Codec / Lang3 为 Apache-2.0，XZ for Java 为 Public Domain）。

## 免责声明

本项目仅为技术学习与推理框架的移动端工程封装，不提供在线推理服务。用户应自行确保导入的音色模型、歌曲音频以及翻唱输出内容的合法性，不得侵犯他人著作权、肖像权、声音权益或用于欺诈等违法用途。
