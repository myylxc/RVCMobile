# Third-Party Notices / 第三方开源声明

本安装包内包含了以下开源组件的二进制、源码或模型权重。所有权利归各原作者所有。

## 1. Retrieval-based-Voice-Conversion-WebUI（RVC）
- 上游仓库：https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI
- 打包提交：`18fe9fc8e820b9845cdfdb3b20409f5f4b17113c`
- 模型权重来源：https://huggingface.co/lj1995/VoiceConversionWebUI
- 许可证：MIT License（原文如下）

```
MIT License

Copyright (c) 2023 liujing04
Copyright (c) 2023 源文雨
Copyright (c) 2023 Ftps

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 2. AstraF0（官方当前版本使用的音高模型与 CPU 核）
- 权重来源：https://github.com/KdaiP/AstraF0
- 仓库内实现路径：`infer/astraf0`、`infer/astraf0_cpu`、`assets/astraf0.pt`

## 3. PyMSS（官方 WebUI 使用的人声/伴奏分离模块）
- 官方 WebUI 内置集成：`tools/pymss_webui.py`
- 内置模型：BS-RoFormer `model_bs_roformer_ep_368_sdr_12.9628`（随官方 HF 资产仓库 `lj1995/VoiceConversionWebUI` 分发）

## 4. Termux proot 与原生依赖（在 Android 上运行 Linux 的容器工具）
- 上游项目：https://github.com/termux/proot 、https://github.com/termux/termux-packages
- 二进制来源：Termux 官方 APT 仓库 `packages.termux.dev`（`proot`、`libtalloc`、`libandroid-shmem` 的 aarch64 包）
- 许可证：proot 遵循 GPL-2.0-or-later / GPL-3.0（含已公开源码与补丁；上游地址见上），talloc 遵循 LGPL-3.0+，libandroid-shmem 遵循 ISC/MIT 许可证。用户如需对应源码，可从上述官方仓库与对应版本的 deb 源码包获取。

## 5. Ubuntu Base 24.04 及 Ubuntu-ports ARM64 软件包
- 来源：Ubuntu 官方镜像（阿里云 `ubuntu-ports` 镜像下载）
- 说明：包内包含 bash、coreutils、ffmpeg（GPL/LGPL 多组件构建）、libavcodec、libsndfile、portaudio、libblas/liblapack、ca-certificates 等系统动态库。各包的版权与许可证原文已保留在 rootfs 的 `/usr/share/doc/<包名>/copyright` 文件中。

## 6. Python 与 PyPI 依赖（位于 Conda 环境 `site-packages` 及各 `.dist-info` 内）
- Python 3.12（PSF License）、PyTorch 2.4.1 / torchaudio 2.4.1 / torchvision 0.19.1（BSD-3-Clause，附 ThirdParty 声明于各 `.dist-info`）、Transformers（Apache-2.0）、Gradio（Apache-2.0）、NumPy / SciPy（BSD）、Numba / llvmlite（BSD / Apache-2.0 with LLVM exceptions）、soundfile（BSD-3-Clause，内嵌 libsndfile 遵循 LGPL）、faiss-cpu（MIT）、librosa（ISC）、PyYAML（MIT）、onnxruntime（MIT）、websockets（BSD-3-Clause）等。
- 各组件的 `METADATA`、`LICENSE*` 文件均随 wheel 安装保留在环境内。

## 7. Android 打包工具与 Java 第三方库
- Apache Commons Compress 1.26.2、Commons IO 2.15.1：Apache License 2.0
- XZ for Java (org.tukaani:xz:1.9)：Public Domain
- Android SDK build-tools / R8：Android 项目构建期使用，遵循其各自许可。

## 8. ONNX Runtime Android QNN（宿主硬件加速引擎与 `libs/ort-classes.jar`）
- 上游项目：https://github.com/microsoft/onnxruntime
- 来源：Maven Central `com.microsoft.onnxruntime:onnxruntime-android-qnn:1.23.2`（MIT License，版权 © Microsoft Corporation）
- 说明：精简 APK 的 `assets/ort-helper.jar` 仅包含本项目 `OrtRunner` 与该 AAR 中的 Java API 类（`ai.onnxruntime.*`）编译后的 DEX 字节码；原生库 `libonnxruntime.so` 与 `libonnxruntime4j_jni.so` 不打入精简 APK，而是单独打包为 Release 附件 `ort-qnn-engine-arm64.zip`（随附 ONNX Runtime MIT `LICENSE-MIT.txt`），由用户在 App 内一键下载或本地 zip 导入到私有目录后动态加载。`libs/ort-classes.jar` 取自该 AAR 的 `classes.jar`，仅用于编译期类型引用。

## 9. 高通 QNN SDK 专有原生库（不随本仓库/APK/Releases 分发）
- 高通 QNN SDK 中的 `libQnnHtp.so`、`libQnnHtpStub.so`、`libQnnHtpVxxSkel.so`、`libcdsprpc.so` 等属于**高通专有许可软件**，不适用 MIT 许可证，且不允许未经授权再分发。因此本项目**不提供、不打包、不上传**这些 `.so` 文件。
- 需要 NPU 加速的用户须自行通过高通官方渠道（Qualcomm Developer Network / QPM）合法下载并遵守高通 QNN SDK 许可证，在 App「模型」页自行导入 zip。App 仅提供本地解压与运行时路径加载功能。
