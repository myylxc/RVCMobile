package com.rvcmobile.app;

import android.content.Context;
import android.content.SharedPreferences;
import android.content.res.AssetManager;
import android.os.Build;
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
import java.util.concurrent.ConcurrentHashMap;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Host-side ONNX Runtime bridge:
 * - Installs the QNN-capable bionic libonnxruntime.so / libonnxruntime4j_jni.so into filesDir/ort_engine.
 * - Loads them via a DexClassLoader whose librarySearchPath points to that exact directory (public API).
 * - Serves localhost TCP requests from proot Python with per-connection token auth, running
 *   OrtSession with QNN / NNAPI / CPU Execution Providers and returning honest backend labels.
 */
public class OrtBridge {
    public interface Logger { void onLog(String line); }

    public static final String ENGINE_DOWNLOAD_URL =
            "https://github.com/myylxc/RVCMobile/releases/download/v1.0.12/ort-qnn-engine-arm64.zip";

    private final Context context;
    private final File engineDir, qnnDir, helperDir;
    private final SharedPreferences prefs;
    private final Logger logger;
    private final String token = UUID.randomUUID().toString().replace("-", "");

    private volatile ServerSocket serverSocket;
    private volatile boolean running = false;
    private volatile int port = 0;

    private Class<?> runnerClass;
    private Method runMethod;
    private volatile boolean loadedOk = false;
    private String loadError = "";

    public OrtBridge(Context ctx, Logger lg) {
        this.context = ctx.getApplicationContext();
        this.logger = lg;
        this.engineDir = new File(context.getFilesDir(), "ort_engine");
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

    public boolean isEngineInstalled() {
        File a = getOnnxSo(), b = getJniSo();
        return a.isFile() && a.length() > 1000000 && b.isFile() && b.length() > 10000;
    }

    public String getQnnBackendPath() {
        String p = prefs.getString("qnnBackendPath", "");
        if (!p.isEmpty() && new File(p).isFile()) return p;
        File direct = new File(qnnDir, "libQnnHtp.so");
        return direct.isFile() ? direct.getAbsolutePath() : "";
    }

    public boolean isQnnBackendInstalled() { return !getQnnBackendPath().isEmpty(); }

    public String statusSummary() {
        StringBuilder sb = new StringBuilder();
        sb.append("加速引擎(ORT+QNN原生库)：").append(isEngineInstalled() ? "已安装" : "未安装（约 7.2MB）");
        if (isEngineInstalled()) sb.append(" · ").append(loadedOk ? "已加载正常" : "待加载");
        sb.append("\n高通 QNN HTP 库(libQnnHtp.so)：").append(isQnnBackendInstalled() ? "已导入" : "未导入（用 QNN NPU 时需导入高通官方 QNN SDK 中的库）");
        if (running) sb.append("\n桥接服务运行中：127.0.0.1:").append(port).append(loadedOk ? "" : "（加载异常）");
        return sb.toString();
    }

    public synchronized String installEngineFromZip(InputStream zipIn) throws Exception {
        engineDir.mkdirs();
        Map<String, byte[]> found = new HashMap<>();
        byte[] buf = new byte[65536];
        try (ZipInputStream zin = new ZipInputStream(new BufferedInputStream(zipIn))) {
            ZipEntry e;
            while ((e = zin.getNextEntry()) != null) {
                if (e.isDirectory()) continue;
                String name = e.getName();
                String base = name.substring(name.lastIndexOf('/') + 1);
                if ("libonnxruntime.so".equals(base) || "libonnxruntime4j_jni.so".equals(base)) {
                    // Prefer arm64-v8a when multiple ABIs exist in zip.
                    boolean prefer = name.contains("arm64-v8a") || !name.contains("armeabi") && !name.contains("x86");
                    if (!found.containsKey(base) || prefer) {
                        ByteArrayOutputStream bos = new ByteArrayOutputStream();
                        int n;
                        while ((n = zin.read(buf)) > 0) bos.write(buf, 0, n);
                        found.put(base, bos.toByteArray());
                    }
                }
            }
        }
        if (!found.containsKey("libonnxruntime.so") || !found.containsKey("libonnxruntime4j_jni.so")) {
            throw new Exception("zip 内未同时找到 arm64-v8a 的 libonnxruntime.so 与 libonnxruntime4j_jni.so");
        }
        writeAtomic(new File(engineDir, "libonnxruntime.so"), found.get("libonnxruntime.so"));
        writeAtomic(new File(engineDir, "libonnxruntime4j_jni.so"), found.get("libonnxruntime4j_jni.so"));
        stopServer();
        runnerClass = null;
        runMethod = null;
        loadedOk = false;
        ensureRunnerLoaded();
        logger.onLog("[QNN引擎] 加速引擎安装成功并已通过原生库加载自检");
        return "加速引擎安装成功（ORT+QNN 原生库已加载验证通过）";
    }

    private static void writeAtomic(File dst, byte[] bytes) throws IOException {
        File tmp = new File(dst.getParentFile(), dst.getName() + ".part");
        try (FileOutputStream fos = new FileOutputStream(tmp)) {
            fos.write(bytes);
            fos.getFD().sync();
        }
        if (!tmp.renameTo(dst)) {
            if (dst.exists()) dst.delete();
            if (!tmp.renameTo(dst)) throw new IOException("重命名失败：" + dst);
        }
        dst.setReadable(true, false);
        dst.setExecutable(true, false);
        dst.setWritable(true, true);
    }

    public String downloadAndInstallEngine() throws Exception {
        logger.onLog("[QNN引擎] 正在下载加速引擎（约 7.2MB）…\n" + ENGINE_DOWNLOAD_URL);
        HttpURLConnection c = null;
        File tmp = new File(engineDir, "engine_download.zip");
        try {
            URL url = new URL(ENGINE_DOWNLOAD_URL);
            int redirects = 0;
            while (true) {
                c = (HttpURLConnection) url.openConnection();
                c.setConnectTimeout(15000);
                c.setReadTimeout(45000);
                c.setInstanceFollowRedirects(false);
                c.setRequestProperty("User-Agent", "RVCMobile/1.0.13");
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
                            logger.onLog("[QNN引擎] 已下载 " + (total / 1048576) + " MB…");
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
                // Skip x86/x86_64 libraries if mixed ABIs are present (only take Android ARM64 or neutral-named libs).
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
        logger.onLog("[QNN] 已从 zip 导入 " + soCount + " 个高通原生库到私有目录（DSP 搜索路径已配置）" + (htpPath.isEmpty() ? "；注意：未找到 libQnnHtp.so，请确认导入了 HTP 后端的 SDK zip" : "；libQnnHtp.so 就绪"));
        return "已导入 " + soCount + " 个 .so 原生库" + (htpPath.isEmpty() ? "（未找到 libQnnHtp.so，QNN NPU 仍不可用）" : "，libQnnHtp.so 已就绪");
    }

    /** Preload rpc libs if user extracted them into qnnDir, so HTP native deps resolve cleanly. */
    private void preloadQnnRpcLibs() {
        // ADSP_LIBRARY_PATH must be set before HTP backend dlopen.
        try { Os.setenv("ADSP_LIBRARY_PATH", qnnDir.getAbsolutePath(), true); } catch (Throwable ignored) {}
        for (String name : new String[]{"libcdsprpc.so", "libadsprpc.so"}) {
            File f = new File(qnnDir, name);
            if (f.isFile()) {
                try { System.load(f.getAbsolutePath()); } catch (Throwable t) { logger.onLog("[QNN] 预加载 " + name + " 提示：" + t.getMessage()); }
            }
        }
    }

    private void ensureRunnerLoaded() throws Exception {
        if (runMethod != null && loadedOk) return;
        if (!isEngineInstalled()) throw new Exception("加速引擎未安装：请先点击「在线下载加速引擎」或「从本地 zip 导入加速引擎」");
        preloadQnnRpcLibs();

        File jarDst = new File(helperDir, "ort-helper.jar");
        AssetManager am = context.getAssets();
        try (InputStream in = am.open("ort-helper.jar"); FileOutputStream out = new FileOutputStream(jarDst)) {
            byte[] b = new byte[16384];
            int n;
            while ((n = in.read(b)) > 0) out.write(b, 0, n);
            out.getFD().sync();
        }
        // Android 14 requires dynamically loaded code files to be read-only.
        jarDst.setWritable(false, false);
        jarDst.setReadable(true, true);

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
            logger.onLog("[QNN引擎] 宿主 ONNX Runtime 原生库加载成功（ping=" + res + "）");
        } catch (InvocationTargetException e) {
            Throwable cause = e.getCause() != null ? e.getCause() : e;
            loadedOk = false;
            loadError = String.valueOf(cause.getMessage());
            throw new Exception("加载加速引擎原生库失败：" + loadError, cause);
        }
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
        logger.onLog("[QNN桥] 宿主加速桥接服务已启动（127.0.0.1:" + port + "，token 鉴权已开启）");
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
                    Object[] res = (Object[]) runMethod.invoke(null, engineDir.getAbsolutePath(), onnxPath, backend, getQnnBackendPath(), names, dtypes, dims, raw);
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
