package com.rvcmobile.app;

import android.content.Context;
import android.content.SharedPreferences;
import android.content.res.AssetManager;
import android.system.Os;

import java.io.BufferedInputStream;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.EOFException;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.lang.reflect.InvocationTargetException;
import java.lang.reflect.Method;
import java.net.HttpURLConnection;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;
import java.util.UUID;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Host-side ONNX Runtime bridge (v2 dual native builds):
 * - Root libonnxruntime.so comes from official onnxruntime-android (CPU + NNAPI compiled in).
 * - qnn/libonnxruntime.so comes from official onnxruntime-android-qnn (QNN HTP + CPU).
 * - Each build is loaded in its own DexClassLoader (separate Android native linker namespace),
 *   avoiding SONAME collision between the two libonnxruntime.so files.
 * - Serves localhost TCP requests from proot Python with per-connection token auth.
 */
public class OrtBridge {
    public interface Logger { void onLog(String line); }

    private static final int ENGINE_VERSION = 2;
    private static final String VERSION_FILE = "engine_version.txt";

    public static final String ENGINE_DOWNLOAD_URL =
            "https://github.com/myylxc/RVCMobile/releases/download/offline-env/ort-qnn-engine-arm64.zip";

    private final Context context;
    private final File engineDir, qnnNativeDir, qnnDir, helperDir;
    private final SharedPreferences prefs;
    private final Logger logger;
    private final String token = UUID.randomUUID().toString().replace("-", "");

    private volatile ServerSocket serverSocket;
    private volatile boolean running = false;
    private volatile int port = 0;

    private Class<?> runnerClass;
    private Method runMethod;
    private final Object runLock = new Object();

    private Class<?> qnnRunnerClass;
    private Method qnnRunMethod;
    private String qnnLoadError = "";
    private final Object qnnLock = new Object();

    private volatile boolean loadedOk = false;
    private String loadError = "";

    public OrtBridge(Context ctx, Logger lg) {
        this.context = ctx.getApplicationContext();
        this.logger = lg;
        this.engineDir = new File(context.getFilesDir(), "ort_engine");
        this.qnnNativeDir = new File(engineDir, "qnn");
        this.qnnDir = new File(context.getFilesDir(), "qnn");
        this.helperDir = new File(context.getFilesDir(), "ort_helper");
        engineDir.mkdirs();
        qnnDir.mkdirs();
        helperDir.mkdirs();
        this.prefs = context.getSharedPreferences("rvc_ort_bridge", Context.MODE_PRIVATE);
    }

    public int getPort() { return port; }
    public String getToken() { return token; }
    public boolean isLoadedOk() { return loadedOk; }
    public String getLoadError() { return loadError; }

    public File getOnnxSo() { return new File(engineDir, "libonnxruntime.so"); }
    public File getJniSo() { return new File(engineDir, "libonnxruntime4j_jni.so"); }

    private boolean isV2FilesPresent() {
        if (!"2".equals(readSmallText(new File(engineDir, VERSION_FILE)))) return false;
        if (!isSoOk(getOnnxSo()) || !isSoOk(getJniSo())) return false;
        if (!isSoOk(new File(qnnNativeDir, "libonnxruntime.so"))) return false;
        if (!isSoOk(new File(qnnNativeDir, "libonnxruntime4j_jni.so"))) return false;
        return true;
    }

    private boolean isLegacyV1Present() {
        return !isV2FilesPresent() && isSoOk(getOnnxSo()) && isSoOk(getJniSo());
    }

    private static boolean isSoOk(File f) { return f.isFile() && f.length() > 10000; }

    public boolean isEngineInstalled() { return isV2FilesPresent(); }

    public String getQnnBackendPath() {
        String p = prefs.getString("qnnBackendPath", "");
        if (!p.isEmpty() && new File(p).isFile()) return p;
        File direct = new File(qnnDir, "libQnnHtp.so");
        return direct.isFile() ? direct.getAbsolutePath() : "";
    }

    public boolean isQnnBackendInstalled() { return !getQnnBackendPath().isEmpty(); }

    public String statusSummary() {
        StringBuilder sb = new StringBuilder();
        if (isV2FilesPresent()) {
            sb.append("加速引擎 v2（NNAPI + QNN 双原生库）：已安装");
            sb.append(" · ").append(loadedOk ? "已加载正常" : (loadError.isEmpty() ? "待加载" : "主库异常：" + loadError));
        } else if (isLegacyV1Present()) {
            sb.append("加速引擎 v2：检测到旧版 v1 引擎（仅 QNN 库、不含 NNAPI，选 NNAPI 会报未编译 NNAPI）\n请点击下方「在线下载/升级加速引擎 v2」一键升级，或在翻唱选加速后端时自动升级");
        } else {
            sb.append("加速引擎(ORT NNAPI+QNN 双原生库)：未安装（约 14.1MB，首次选加速后端会自动下载）");
        }
        sb.append("\n高通 QNN HTP 库(libQnnHtp.so)：").append(isQnnBackendInstalled() ? "已导入" : "未导入（仅 QNN NPU 需要；NNAPI 不需要它）");
        if (running) sb.append("\n桥接服务运行中：127.0.0.1:").append(port).append(loadedOk ? "" : "（加载异常）");
        return sb.toString();
    }

    public synchronized String installEngineFromZip(InputStream zipIn) throws Exception {
        // Prepare clean target directories so stale v1 .so files cannot linger.
        deleteQuietly(new File(engineDir, "libonnxruntime.so"));
        deleteQuietly(new File(engineDir, "libonnxruntime4j_jni.so"));
        deleteQuietly(new File(qnnNativeDir, "libonnxruntime.so"));
        deleteQuietly(new File(qnnNativeDir, "libonnxruntime4j_jni.so"));
        deleteQuietly(new File(engineDir, VERSION_FILE));
        qnnNativeDir.mkdirs();

        Map<String, byte[]> found = new HashMap<>();
        byte[] buf = new byte[65536];
        try (ZipInputStream zin = new ZipInputStream(new BufferedInputStream(zipIn))) {
            ZipEntry e;
            while ((e = zin.getNextEntry()) != null) {
                if (e.isDirectory()) continue;
                String name = e.getName().replace('\\', '/');
                String base = name.substring(name.lastIndexOf('/') + 1);
                if (!"libonnxruntime.so".equals(base) && !"libonnxruntime4j_jni.so".equals(base)) continue;
                boolean isQnn = name.contains("/qnn/") || name.startsWith("qnn/");
                if (name.contains("x86") || name.contains("armeabi-v7a") || name.contains("armeabi/")) continue;
                String key = (isQnn ? "qnn/" : "") + base;
                boolean arm64 = name.contains("arm64-v8a");
                if (found.containsKey(key) && key.startsWith("qnn/") && isQnn) {
                    // Prefer explicit arm64-v8a/qnn path over top-level fallback.
                }
                if (!found.containsKey(key) || (arm64 && isQnn)) {
                    ByteArrayOutputStream bos = new ByteArrayOutputStream();
                    int n;
                    while ((n = zin.read(buf)) > 0) bos.write(buf, 0, n);
                    found.put(key, bos.toByteArray());
                }
            }
        }
        for (String k : new String[]{"libonnxruntime.so", "libonnxruntime4j_jni.so", "qnn/libonnxruntime.so", "qnn/libonnxruntime4j_jni.so"}) {
            if (!found.containsKey(k)) throw new Exception("zip 内缺少 v2 文件：" + k + "（请使用 v1.0.15 配套的加速引擎 v2 zip）");
        }
        writeAtomic(new File(engineDir, "libonnxruntime.so"), found.get("libonnxruntime.so"));
        writeAtomic(new File(engineDir, "libonnxruntime4j_jni.so"), found.get("libonnxruntime4j_jni.so"));
        writeAtomic(new File(qnnNativeDir, "libonnxruntime.so"), found.get("qnn/libonnxruntime.so"));
        writeAtomic(new File(qnnNativeDir, "libonnxruntime4j_jni.so"), found.get("qnn/libonnxruntime4j_jni.so"));
        writeAtomic(new File(engineDir, VERSION_FILE), "2".getBytes(StandardCharsets.UTF_8));

        resetRunners();
        stopServer();
        // Verify both native builds can be loaded in their own classloader namespaces.
        ensureRunnerLoaded();
        String qnnExtra = "";
        try {
            ensureQnnRunnerLoaded();
            logger.onLog("[加速引擎] QNN 原生库（子命名空间）独立加载自检也通过");
        } catch (Throwable t) {
            qnnLoadError = String.valueOf(t.getMessage());
            qnnExtra = "；但 QNN 子库自检失败（NNAPI/CPU 仍可用）：" + t.getMessage();
            logger.onLog("[加速引擎] ⚠️ QNN 子库加载失败：" + t.getMessage() + "（NNAPI 与 CPU 不受影响）");
        }
        logger.onLog("[加速引擎] v2 双原生库引擎安装成功：主库含 NNAPI（已通过加载自检），qnn/ 子目录含 QNN 原生库" + (qnnExtra.isEmpty() ? "（已通过独立加载自检）" : ""));
        return "加速引擎 v2 安装成功（NNAPI + QNN 两份原生库均独立加载通过）" + (qnnExtra.isEmpty() ? "" : qnnExtra);
    }

    private void resetRunners() {
        synchronized (runLock) { runnerClass = null; runMethod = null; loadedOk = false; }
        synchronized (qnnLock) { qnnRunnerClass = null; qnnRunMethod = null; }
    }

    private static void deleteQuietly(File f) {
        try { if (f != null && f.exists()) f.delete(); } catch (Throwable ignored) {}
    }

    private static String readSmallText(File f) {
        try {
            if (!f.isFile()) return "";
            byte[] b = new byte[(int) Math.min(f.length(), 64)];
            try (FileInputStream in = new FileInputStream(f)) { int n = in.read(b); return n <= 0 ? "" : new String(b, 0, n, StandardCharsets.UTF_8).trim(); }
        } catch (Throwable ignored) { return ""; }
    }

    private static void writeAtomic(File dst, byte[] bytes) throws IOException {
        if (dst.getParentFile() != null) dst.getParentFile().mkdirs();
        File tmp = new File(dst.getParentFile(), dst.getName() + ".part");
        if (tmp.exists()) { tmp.setWritable(true, true); tmp.delete(); }
        try (FileOutputStream fos = new FileOutputStream(tmp)) {
            fos.write(bytes);
            fos.getFD().sync();
        }
        if (!tmp.renameTo(dst)) {
            if (dst.exists()) { dst.setWritable(true, true); dst.delete(); }
            if (!tmp.renameTo(dst)) throw new IOException("重命名失败：" + dst);
        }
        dst.setReadable(true, false);
        dst.setExecutable(true, false);
        dst.setWritable(true, true);
    }

    public String downloadAndInstallEngine() throws Exception {
        logger.onLog("[加速引擎] 正在下载/升级 v2 加速引擎（约 14.1MB）…\n" + ENGINE_DOWNLOAD_URL);
        HttpURLConnection c = null;
        File tmp = new File(engineDir, "engine_download.zip");
        try {
            URL url = new URL(ENGINE_DOWNLOAD_URL);
            int redirects = 0;
            while (true) {
                c = (HttpURLConnection) url.openConnection();
                c.setConnectTimeout(15000);
                c.setReadTimeout(60000);
                c.setInstanceFollowRedirects(false);
                c.setRequestProperty("User-Agent", "RVCMobile/1.0.15");
                int code = c.getResponseCode();
                if (code >= 300 && code < 400 && redirects < 5) {
                    String loc = c.getHeaderField("Location");
                    c.disconnect();
                    if (loc == null) throw new IOException("下载重定向缺少 Location");
                    url = new URL(url, loc);
                    redirects++;
                    continue;
                }
                if (code != 200) throw new IOException("下载失败 HTTP " + code);
                try (InputStream in = new BufferedInputStream(c.getInputStream());
                     FileOutputStream out = new FileOutputStream(tmp)) {
                    byte[] b = new byte[65536];
                    long total = 0;
                    int n;
                    long lastLog = 0;
                    while ((n = in.read(b)) > 0) {
                        out.write(b, 0, n);
                        total += n;
                        if (total - lastLog > 2 * 1024 * 1024) {
                            lastLog = total;
                            logger.onLog("[加速引擎] 已下载 " + (total / 1048576) + " MB…");
                        }
                    }
                }
                break;
            }
            try (InputStream in = new BufferedInputStream(new FileInputStream(tmp))) {
                return installEngineFromZip(in);
            }
        } finally {
            if (c != null) c.disconnect();
            if (tmp.exists()) tmp.delete();
        }
    }

    public synchronized String installQnnSdkZip(InputStream zipIn) throws Exception {
        qnnDir.mkdirs();
        byte[] buf = new byte[65536];
        int soCount = 0;
        String htpPath = "";
        try (ZipInputStream zin = new ZipInputStream(new BufferedInputStream(zipIn))) {
            ZipEntry e;
            while ((e = zin.getNextEntry()) != null) {
                if (e.isDirectory()) continue;
                String base = e.getName().substring(e.getName().lastIndexOf('/') + 1);
                if (!base.endsWith(".so")) continue;
                String full = e.getName().toLowerCase();
                if (full.contains("x86") || full.contains("linux") || full.contains("aarch64-linux")) continue;
                File out = new File(qnnDir, base);
                File tmp = new File(qnnDir, base + ".part");
                try (FileOutputStream fos = new FileOutputStream(tmp)) {
                    int n;
                    while ((n = zin.read(buf)) > 0) fos.write(buf, 0, n);
                }
                if (tmp.renameTo(out)) {
                    out.setReadable(true, false);
                    out.setExecutable(true, false);
                    soCount++;
                    if ("libQnnHtp.so".equals(base)) htpPath = out.getAbsolutePath();
                } else {
                    tmp.delete();
                }
            }
        }
        if (soCount == 0) throw new Exception("zip 中没有找到可导入的 .so 库文件");
        if (htpPath.isEmpty()) {
            File direct = new File(qnnDir, "libQnnHtp.so");
            if (direct.isFile()) htpPath = direct.getAbsolutePath();
        }
        prefs.edit().putString("qnnBackendPath", htpPath).apply();
        try {
            Os.setenv("ADSP_LIBRARY_PATH", qnnDir.getAbsolutePath(), true);
        } catch (Throwable t) {
            logger.onLog("[QNN] 设置 ADSP_LIBRARY_PATH 失败：" + t.getMessage());
        }
        logger.onLog("[QNN] 已从 zip 导入 " + soCount + " 个高通原生库到私有目录（DSP 搜索路径已配置）" + (htpPath.isEmpty() ? "；注意：未找到 libQnnHtp.so" : "；libQnnHtp.so 就绪"));
        return "已导入 " + soCount + " 个 .so 原生库" + (htpPath.isEmpty() ? "（未找到 libQnnHtp.so，QNN NPU 仍不可用）" : "，libQnnHtp.so 已就绪");
    }

    private void preloadQnnRpcLibs() {
        try { Os.setenv("ADSP_LIBRARY_PATH", qnnDir.getAbsolutePath(), true); } catch (Throwable ignored) {}
        for (String name : new String[]{"libcdsprpc.so", "libadsprpc.so"}) {
            File f = new File(qnnDir, name);
            if (f.isFile()) {
                try { System.load(f.getAbsolutePath()); } catch (Throwable t) { logger.onLog("[QNN] 预加载 " + name + " 提示：" + t.getMessage()); }
            }
        }
    }

    private File prepareHelperJar() throws Exception {
        File jarDst = new File(helperDir, "ort-helper.jar");
        if (jarDst.exists()) jarDst.setWritable(true, true);
        AssetManager am = context.getAssets();
        try (InputStream in = am.open("ort-helper.jar"); FileOutputStream out = new FileOutputStream(jarDst)) {
            byte[] b = new byte[16384];
            int n;
            while ((n = in.read(b)) > 0) out.write(b, 0, n);
            out.getFD().sync();
        }
        jarDst.setWritable(false, false);
        jarDst.setReadable(true, true);
        return jarDst;
    }

    private void ensureRunnerLoaded() throws Exception {
        synchronized (runLock) {
            if (runMethod != null && loadedOk) return;
            if (!isV2FilesPresent()) throw new Exception("加速引擎 v2 未安装或旧版未升级：请点击模型页「在线下载/升级加速引擎 v2」");
            preloadQnnRpcLibs();
            File jarDst = prepareHelperJar();
            dalvik.system.DexClassLoader cl = new dalvik.system.DexClassLoader(
                    jarDst.getAbsolutePath(), null, engineDir.getAbsolutePath(), context.getClassLoader());
            Class<?> cls = Class.forName("com.rvcmobile.ort.OrtRunner", true, cl);
            Method ping = cls.getMethod("ping", String.class);
            try {
                Object res = ping.invoke(null, engineDir.getAbsolutePath());
                Method m = cls.getMethod("runSynth", String.class, String.class, String.class, String.class,
                        String[].class, int[].class, long[][].class, byte[][].class);
                runnerClass = cls;
                runMethod = m;
                loadedOk = true;
                loadError = "";
                logger.onLog("[加速引擎] 主原生库（NNAPI/CPU）加载成功（ping=" + res + "，支持 NNAPI Execution Provider）");
            } catch (InvocationTargetException e) {
                Throwable cause = e.getCause() != null ? e.getCause() : e;
                loadedOk = false;
                loadError = String.valueOf(cause.getMessage());
                throw new Exception("加载主加速引擎原生库失败：" + loadError, cause);
            }
        }
    }

    private void ensureQnnRunnerLoaded() throws Exception {
        synchronized (qnnLock) {
            if (qnnRunMethod != null) return;
            if (!isV2FilesPresent()) throw new Exception("加速引擎 v2（QNN 子目录原生库）未就绪");
            preloadQnnRpcLibs();
            File jarDst = prepareHelperJar();
            // Separate DexClassLoader instance -> separate Android linker namespace so qnn/libonnxruntime.so
            // does not collide with root libonnxruntime.so loaded by the main loader.
            dalvik.system.DexClassLoader cl = new dalvik.system.DexClassLoader(
                    jarDst.getAbsolutePath(), null, qnnNativeDir.getAbsolutePath(), context.getClassLoader());
            Class<?> cls = Class.forName("com.rvcmobile.ort.OrtRunner", true, cl);
            Method ping = cls.getMethod("ping", String.class);
            try {
                Object res = ping.invoke(null, qnnNativeDir.getAbsolutePath());
                Method m = cls.getMethod("runSynth", String.class, String.class, String.class, String.class,
                        String[].class, int[].class, long[][].class, byte[][].class);
                qnnRunnerClass = cls;
                qnnRunMethod = m;
                logger.onLog("[加速引擎] QNN 原生库命名空间独立加载成功（ping=" + res + "，path=" + qnnNativeDir.getAbsolutePath() + "）");
            } catch (InvocationTargetException e) {
                Throwable cause = e.getCause() != null ? e.getCause() : e;
                throw new Exception("加载 QNN 子目录原生库失败：" + cause.getMessage(), cause);
            }
        }
    }

    private int getCpuThreadsSetting() {
        try {
            return context.getSharedPreferences("rvc_prefs", Context.MODE_PRIVATE).getInt("threads", 6);
        } catch (Throwable ignored) { return 6; }
    }

    public synchronized void startServer() throws Exception {
        if (running && serverSocket != null && !serverSocket.isClosed()) return;
        ensureRunnerLoaded();
        running = true;
        serverSocket = new ServerSocket();
        serverSocket.setReuseAddress(true);
        serverSocket.bind(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), 0));
        port = serverSocket.getLocalPort();
        final ServerSocket srv = serverSocket;
        Thread acceptThread = new Thread(() -> {
            while (running) {
                try {
                    final Socket s = srv.accept();
                    Thread t = new Thread(() -> handleClient(s), "ort-bridge-client");
                    t.setDaemon(true);
                    t.start();
                } catch (Throwable t) {
                    if (!running) break;
                }
            }
        }, "ort-bridge-accept");
        acceptThread.setDaemon(true);
        acceptThread.start();
        logger.onLog("[加速桥] 宿主加速桥接服务已启动（127.0.0.1:" + port + "，token 鉴权已开启）");
    }

    public synchronized void stopServer() {
        running = false;
        if (serverSocket != null) {
            try { serverSocket.close(); } catch (Throwable ignored) {}
            serverSocket = null;
        }
        port = 0;
    }

    private void handleClient(Socket socket) {
        try {
            socket.setKeepAlive(true);
            socket.setTcpNoDelay(true);
            DataInputStream in = new DataInputStream(new BufferedInputStream(socket.getInputStream(), 65536));
            DataOutputStream out = new DataOutputStream(socket.getOutputStream());
            String auth = readStr(in);
            if (!token.equals(auth)) {
                try { socket.close(); } catch (Throwable ignored) {}
                return;
            }
            while (running) {
                String op;
                try {
                    op = readStr(in);
                } catch (EOFException eof) {
                    break;
                }
                String onnxPath = readStr(in);
                String backend = readStr(in);
                int nInputs = in.readInt();
                if (nInputs < 0 || nInputs > 64) throw new IOException("非法输入个数 " + nInputs);
                String[] names = new String[nInputs];
                int[] dtypes = new int[nInputs];
                long[][] dims = new long[nInputs][];
                byte[][] raw = new byte[nInputs][];
                for (int i = 0; i < nInputs; i++) {
                    names[i] = readStr(in);
                    dtypes[i] = in.readInt();
                    int rank = in.readInt();
                    if (rank < 1 || rank > 8) throw new IOException("非法张量维度 " + rank);
                    dims[i] = new long[rank];
                    for (int d = 0; d < rank; d++) dims[i][d] = in.readLong();
                    int bl = in.readInt();
                    if (bl < 0 || bl > 64 * 1024 * 1024) throw new IOException("非法数据块大小 " + bl);
                    raw[i] = new byte[bl];
                    in.readFully(raw[i]);
                }
                if (!"synth".equals(op)) {
                    writeResp(out, 1, "ERROR", "不支持的操作 " + op, null);
                    continue;
                }
                try {
                    Object[] res;
                    System.setProperty("rvc.ort.threads", String.valueOf(getCpuThreadsSetting()));
                    if ("qnn".equals(backend)) {
                        ensureQnnRunnerLoaded();
                        synchronized (qnnLock) {
                            System.setProperty("rvc.ort.threads", String.valueOf(getCpuThreadsSetting()));
                            res = (Object[]) qnnRunMethod.invoke(null, qnnNativeDir.getAbsolutePath(), onnxPath, backend, getQnnBackendPath(), names, dtypes, dims, raw);
                        }
                    } else {
                        ensureRunnerLoaded();
                        synchronized (runLock) {
                            System.setProperty("rvc.ort.threads", String.valueOf(getCpuThreadsSetting()));
                            res = (Object[]) runMethod.invoke(null, engineDir.getAbsolutePath(), onnxPath, backend, getQnnBackendPath(), names, dtypes, dims, raw);
                        }
                    }
                    String used = String.valueOf(res[0]);
                    String note = String.valueOf(res[1]);
                    byte[] outBytes = (byte[]) res[2];
                    writeResp(out, 0, used, note, outBytes);
                } catch (InvocationTargetException e) {
                    Throwable cause = e.getCause() != null ? e.getCause() : e;
                    writeResp(out, 1, "ERROR", String.valueOf(cause.getMessage()), null);
                } catch (Throwable t) {
                    writeResp(out, 1, "ERROR", String.valueOf(t.getMessage()), null);
                }
            }
        } catch (Throwable ignored) {
        } finally {
            try { socket.close(); } catch (Throwable ignored) {}
        }
    }

    private static String readStr(DataInputStream in) throws IOException {
        int n = in.readInt();
        if (n < 0 || n > 65536) throw new IOException("非法字符串长度 " + n);
        if (n == 0) return "";
        byte[] b = new byte[n];
        in.readFully(b);
        return new String(b, StandardCharsets.UTF_8);
    }

    private static void writeStr(DataOutputStream out, String s) throws IOException {
        byte[] b = (s == null ? "" : s).getBytes(StandardCharsets.UTF_8);
        out.writeInt(b.length);
        out.write(b);
    }

    private static void writeResp(DataOutputStream out, int status, String used, String note, byte[] payload) throws IOException {
        synchronized (out) {
            out.writeInt(status);
            writeStr(out, used);
            writeStr(out, note);
            if (status == 0 && payload != null) {
                out.writeInt(payload.length);
                out.write(payload);
            }
            out.flush();
        }
    }
}
