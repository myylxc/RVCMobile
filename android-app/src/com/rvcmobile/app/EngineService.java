package com.rvcmobile.app;

import android.app.ActivityManager;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.content.SharedPreferences;
import android.net.Uri;
import android.os.Binder;
import android.os.IBinder;
import android.os.PowerManager;
import android.os.StatFs;
import android.system.ErrnoException;
import android.system.Os;
import android.util.Log;

import org.apache.commons.compress.archivers.tar.TarArchiveEntry;
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream;
import org.json.JSONArray;
import org.json.JSONObject;
import org.tukaani.xz.XZInputStream;

import java.io.BufferedInputStream;
import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.concurrent.CopyOnWriteArrayList;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

public class EngineService extends Service {
    public static final String TAG = "RVCEngine";
    private static final String CHANNEL = "rvc_engine";
    private static final int NOTIF_ID = 1024;

    public interface Listener {
        void onLog(String line);
        void onChanged();
    }

    public class EngineBinder extends Binder {
        public EngineService service() { return EngineService.this; }
    }

    private final IBinder binder = new EngineBinder();
    private final CopyOnWriteArrayList<Listener> listeners = new CopyOnWriteArrayList<>();
    private final CopyOnWriteArrayList<String> logLines = new CopyOnWriteArrayList<>();
    private final ExecutorService taskExecutor = Executors.newSingleThreadExecutor();
    private final ExecutorService webExecutor = Executors.newSingleThreadExecutor();
    private final Object taskLock = new Object();

    public File rootfs, rvcDir, sharedDir, prootTmpDir, nativeLibDir, stateDir, shmDir;
    private volatile Process webProcess, taskProcess;
    private volatile boolean installCancel, taskCancel, webStopping;
    private volatile boolean busy;
    private volatile String busyLabel = "";
    public volatile boolean webUiRunning = false;
    public volatile String webUiUrl = "";
    public volatile String currentSegmentsDir = "";
    public static volatile EngineService sInstance;
    private volatile OrtBridge ortBridge;
    private volatile Process onnxExportProcess;
    private volatile boolean onnxExportRunning = false;
    private volatile boolean autoOpenWebUi = false;
    private PowerManager.WakeLock wakeLock;

    public void addListener(Listener l) { listeners.addIfAbsent(l); }
    public void removeListener(Listener l) { listeners.remove(l); }
    public List<String> snapshotLogs() { return new ArrayList<>(logLines); }

    public void clearLogs() {
        logLines.clear();
        notifyChanged();
    }

    public void log(String s) {
        Log.i(TAG, s);
        String line = s;
        logLines.add(line);
        while (logLines.size() > 700) logLines.remove(0);
        for (Listener l : listeners) {
            try { l.onLog(line); } catch (Throwable ignored) {}
        }
    }

    public void notifyChanged() {
        for (Listener l : listeners) {
            try { l.onChanged(); } catch (Throwable ignored) {}
        }
        updateNotification(busy ? busyLabel : (webUiRunning ? "官方 WebUI 正在运行" : "本地引擎后台就绪"));
    }

    @Override public void onCreate() {
        super.onCreate();
        sInstance = this;
        rootfs = new File(getFilesDir(), "rvc-rootfs");
        rvcDir = new File(rootfs, "opt/rvc/RVC");
        sharedDir = new File(getFilesDir(), "shared");
        prootTmpDir = new File(getFilesDir(), "proot-tmp");
        shmDir = new File(getFilesDir(), "shm");
        stateDir = new File(getFilesDir(), "state");
        nativeLibDir = new File(getApplicationInfo().nativeLibraryDir);
        rootfs.mkdirs(); sharedDir.mkdirs(); prootTmpDir.mkdirs(); stateDir.mkdirs(); shmDir.mkdirs();
        new File(sharedDir, "inputs").mkdirs();
        new File(sharedDir, "outputs").mkdirs();
        new File(rvcDir, "assets/weights").mkdirs();
        new File(rvcDir, "assets/indices").mkdirs();
        syncRuntimeScripts();
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm != null) {
            NotificationChannel ch = new NotificationChannel(CHANNEL, "RVC 本地引擎", NotificationManager.IMPORTANCE_LOW);
            ch.setShowBadge(false);
            nm.createNotificationChannel(ch);
        }
        goForeground("RVC 本地引擎服务已启动");
    }

    @Override public IBinder onBind(Intent intent) { return binder; }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        goForeground("RVC 本地引擎服务运行中");
        return START_NOT_STICKY;
    }

    @Override public void onDestroy() {
        log("EngineService 进入 onDestroy（系统回收或服务停止，正在中断活动子进程并保留断点）");
        sInstance = null;
        if (ortBridge != null) { try { ortBridge.stopServer(); } catch (Throwable ignored) {} }
        stopWebUi();
        cancelTask("服务 onDestroy");
        taskExecutor.shutdownNow();
        webExecutor.shutdownNow();
        releaseWake();
        super.onDestroy();
    }

    private void goForeground(String text) {
        Intent open = new Intent(this, MainActivity.class);
        PendingIntent pi = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Notification n = buildNotif(text, -1, pi);
        startForeground(NOTIF_ID, n);
    }

    private Notification buildNotif(String text, int progress, PendingIntent pi) {
        Notification.Builder b = new Notification.Builder(this, CHANNEL)
                .setContentTitle("RVC AI翻唱")
                .setContentText(text)
                .setSmallIcon(android.R.drawable.stat_sys_download_done)
                .setContentIntent(pi)
                .setOngoing(true);
        if (progress >= 0) b.setProgress(100, Math.max(0, Math.min(100, progress)), false);
        else b.setProgress(0, 0, false);
        return b.build();
    }

    private void updateNotification(String text) {
        updateNotificationProgress(text, -1);
    }

    private void updateNotificationProgress(String text, int progress) {
        NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
        if (nm != null) nm.notify(NOTIF_ID, buildNotif(text, progress, null));
    }

    private void acquireWake() {
        try {
            PowerManager pm = (PowerManager) getSystemService(Context.POWER_SERVICE);
            if (pm != null && (wakeLock == null || !wakeLock.isHeld())) {
                wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "rvcmobile:engine");
                wakeLock.acquire(3 * 60 * 60 * 1000L);
            }
        } catch (Throwable t) { log("WakeLock 警告：" + t); }
    }

    private void releaseWake() {
        try { if (wakeLock != null && wakeLock.isHeld()) wakeLock.release(); } catch (Throwable ignored) {}
        wakeLock = null;
    }

    private String readAssetText(String name) throws IOException {
        try (InputStream in = getAssets().open(name)) {
            byte[] b = new byte[Math.max(1024, in.available())];
            int off = 0, n;
            while ((n = in.read(b, off, b.length - off)) > 0) {
                off += n;
                if (off == b.length) {
                    byte[] bigger = new byte[b.length * 2];
                    System.arraycopy(b, 0, bigger, 0, off);
                    b = bigger;
                }
            }
            return new String(b, 0, off, StandardCharsets.UTF_8);
        }
    }

    public List<JSONObject> getBundles() throws Exception {
        List<JSONObject> list = new ArrayList<>();
        JSONObject root = new JSONObject(readAssetText("bundles.json"));
        JSONArray arr = root.getJSONArray("bundles");
        for (int i = 0; i < arr.length(); i++) list.add(arr.getJSONObject(i));
        return list;
    }

    public File nativeFile(String name) { return new File(nativeLibDir, name); }

    public boolean nativeToolsOk() {
        String[] names = {"libproot.so", "libproot_loader.so", "libproot_loader32.so", "libtalloc2.so", "libandroid-shmem.so"};
        for (String n : names) {
            File f = nativeFile(n);
            if (!f.isFile() || f.length() == 0) return false;
        }
        return true;
    }

    public boolean isStageDone(JSONObject b) {
        try {
            String sha = b.getString("sha256");
            File mark = new File(stateDir, b.getString("id") + ".done");
            File check = new File(rootfs, b.getString("check"));
            return mark.isFile() && sha.equals(readSmallText(mark)) && check.isFile() && check.length() > 0;
        } catch (Exception e) { return false; }
    }

    public boolean areBundlesExtracted() {
        try {
            for (JSONObject b : getBundles()) if (!isStageDone(b)) return false;
            return true;
        } catch (Exception e) { return false; }
    }

    public boolean isRuntimeReady() { return areBundlesExtracted(); }

    public String statusSummary() {
        boolean nat = nativeToolsOk();
        int done = 0, total = 0;
        try {
            List<JSONObject> bs = getBundles();
            total = bs.size();
            for (JSONObject b : bs) if (isStageDone(b)) done++;
        } catch (Exception ignored) {}
        StatFs st = new StatFs(getFilesDir().getAbsolutePath());
        long freeGb = (long) (st.getAvailableBlocksLong() * st.getBlockSizeLong() / (1024.0 * 1024 * 1024) * 10) / 10;
        return "proot/loader: " + (nat ? "已打包 ✓" : "缺失 ✗")
                + "\n离线分卷: " + done + "/" + total + " 已就绪"
                + "\n一键翻唱环境: " + (areBundlesExtracted() ? "已安装 ✓" : "待初始化")
                + "\n官方 WebUI: " + (webUiRunning ? ("运行中 " + webUiUrl) : "未运行")
                + "\n剩余存储: " + freeGb + " GB（首次解包建议预留 10 GB）";
    }

    public long totalUncompressedBytes() {
        long sum = 0;
        try {
            for (JSONObject b : getBundles()) sum += b.getLong("uncompressed");
        } catch (Exception ignored) {}
        return sum;
    }

    public void startInstall(boolean force) {
        synchronized (taskLock) {
            if (busy) { log("已有任务在运行：" + busyLabel); return; }
            busy = true; busyLabel = "正在离线解包运行环境";
            installCancel = false;
        }
        acquireWake();
        notifyChanged();
        taskExecutor.execute(() -> {
            try {
                if (!nativeToolsOk()) throw new IOException("native proot/loader 文件缺失，安装包不完整");
                if (force) {
                    File[] marks = stateDir.listFiles();
                    if (marks != null) for (File m : marks) m.delete();
                    // Remove only rootfs payload when forced; preserve user imported models below if present.
                    log("开始强制重新解包所有分卷");
                }
                long need = totalUncompressedBytes() + 1024L * 1024 * 1024;
                StatFs st = new StatFs(getFilesDir().getAbsolutePath());
                long free = st.getAvailableBlocksLong() * st.getBlockSizeLong();
                log(String.format(Locale.CHINA, "可用存储 %.1f GB，预计解包后需要约 %.1f GB", free / 1e9, need / 1e9));
                if (!force && free < totalUncompressedBytes() && !areBundlesExtracted()) {
                    throw new IOException("可用存储空间不足：解包后约需 " + (need / 1073741824) + " GB，建议预留 10 GB 后重试");
                }
                List<JSONObject> bundles = getBundles();
                for (int i = 0; i < bundles.size(); i++) {
                    if (installCancel) throw new IOException("用户取消解包");
                    JSONObject b = bundles.get(i);
                    if (isStageDone(b) && !force) {
                        log("跳过已完整安装的组件：" + b.getString("desc"));
                        continue;
                    }
                    extractBundle(b, i + 1, bundles.size(), force);
                }
                if (installCancel) throw new IOException("用户取消解包");
                syncRuntimeScripts();
                log("全部离线分卷解包完成，开始自检 proot/loader/Conda/PyTorch…");
                int rc = runSelfCheckBlocking();
                if (rc != 0) {
                    log("自检返回非零退出码 " + rc + "。文件已解包，可在“环境”页点击“重新自检”，或开启禁用 seccomp 后重试。若提示 loader 找不到，请确认 proot-tmp 目录绑定日志。");
                } else {
                    log("环境自检通过：proot + loader + Conda + PyTorch 已就绪！");
                }
            } catch (Throwable t) {
                log("初始化失败：" + rootCauseText(t));
                Log.e(TAG, "install failed", t);
            } finally {
                busy = false; busyLabel = "";
                releaseWake();
                notifyChanged();
            }
        });
    }

    private ApkBundleReader externalBundleReader;
    private android.os.ParcelFileDescriptor externalBundlePfd;

    public synchronized String setLocalFullApk(Uri uri) throws Exception {
        try { getContentResolver().takePersistableUriPermission(uri, Intent.FLAG_GRANT_READ_URI_PERMISSION); }
        catch (Throwable ignored) {}
        getPrefs().edit().putString("localFullApkUri", uri.toString()).apply();
        closeExternalBundleZip();
        try {
            ApkBundleReader r = ensureExternalReader();
            if (r == null) throw new IOException("系统返回的文件句柄为空");
            int found = 0;
            java.util.List<JSONObject> bs = getBundles();
            for (JSONObject b : bs) if (r.contains("assets/bundles/" + b.getString("file"))) found++;
            String msg = "本地全量APK已连接：识别到内置离线分卷 " + found + "/" + bs.size() + " 个（直接按句柄偏移读取原文件，无需重下或复制）";
            log(msg);
            return msg;
        } catch (Throwable t) {
            log("本地全量APK随机直读未能连接：" + rootCauseText(t) + "（不影响解包，解包时会自动切换顺序流模式读取）");
            closeExternalBundleZip();
            // Also verify sequential stream access is at least openable.
            try (InputStream probe = getContentResolver().openInputStream(uri)) {
                if (probe == null) throw new IOException("系统文件流打开返回空");
                byte[] head = new byte[4];
                int n = probe.read(head);
                if (n < 4 || head[0] != 'P' || head[1] != 'K') throw new IOException("所选文件不是有效的 APK/ZIP 文件（文件头不是 PK）");
            }
            return "本地全量APK顺序流读取通道可用：解包时将使用流式读取原文件（无需重下）";
        }
    }

    /** Registers one or more downloaded .tar.xz offline bundle files for extraction from thin APK. */
    public synchronized String setLocalTarXzBundles(List<Uri> uris) throws Exception {
        List<JSONObject> bs = getBundles();
        Map<String, JSONObject> byFile = new HashMap<>();
        for (JSONObject b : bs) byFile.put(b.getString("file"), b);
        JSONObject map = new JSONObject(getPrefs().getString("localTarXzUris", "{}"));
        Set<String> matched = new TreeSet<>();
        List<String> unknown = new ArrayList<>();
        for (Uri u : uris) {
            if (u == null) continue;
            try { getContentResolver().takePersistableUriPermission(u, Intent.FLAG_GRANT_READ_URI_PERMISSION); } catch (Throwable ignored) {}
            String disp = queryDisplayName(u);
            JSONObject hit = byFile.get(disp);
            if (hit == null) {
                for (Map.Entry<String, JSONObject> e : byFile.entrySet()) {
                    if (disp != null && (disp.endsWith(e.getKey()) || e.getKey().endsWith(disp))) { hit = e.getValue(); break; }
                }
            }
            if (hit != null) {
                map.put(hit.getString("file"), u.toString());
                matched.add(hit.getString("file"));
            } else {
                unknown.add(String.valueOf(disp));
            }
        }
        getPrefs().edit().putString("localTarXzUris", map.toString()).apply();
        List<String> missing = new ArrayList<>();
        for (JSONObject b : bs) {
            String fn = b.getString("file");
            if (!map.optString(fn, "").isEmpty() && !isStageDone(b)) {
                File probe = null; // size verified on stream open
            }
            if (isStageDone(b)) continue;
            if (map.optString(fn, "").isEmpty()) missing.add(fn);
        }
        String msg = "已绑定本地离线分卷（本次匹配 " + matched.size() + " 个）" + (matched.isEmpty() ? "" : "：\n" + String.join("\n", matched));
        if (!missing.isEmpty()) msg += "\n\n尚未绑定的未完成分卷（" + missing.size() + " 个）：\n" + String.join("\n", missing);
        if (!unknown.isEmpty()) msg += "\n\n未识别文件名（请保持 Release 原始文件名）：" + String.join(", ", unknown);
        if (missing.isEmpty()) msg += "\n\n所有未完成分卷均已就绪，点「解包 / 继续初始化（离线）」即可（无需全量 APK）。";
        log(msg);
        return msg;
    }

    public String localTarXzStatus() {
        try {
            JSONObject map = new JSONObject(getPrefs().getString("localTarXzUris", "{}"));
            int n = 0;
            for (JSONObject b : getBundles()) if (!map.optString(b.getString("file"), "").isEmpty()) n++;
            return n > 0 ? ("已绑定本地 .tar.xz 分卷 " + n + "/6 个（解包时优先读取）") : "";
        } catch (Throwable t) { return ""; }
    }

    private InputStream openLocalTarXzStream(JSONObject b) throws Exception {
        String fn = b.getString("file");
        JSONObject map = new JSONObject(getPrefs().getString("localTarXzUris", "{}"));
        String ustr = map.optString(fn, "");
        if (ustr.isEmpty()) return null;
        InputStream in = getContentResolver().openInputStream(Uri.parse(ustr));
        if (in == null) throw new IOException("无法打开所选分卷：" + fn + "，请重新选择该 .tar.xz 文件");
        long expected = b.getLong("size");
        try (android.os.ParcelFileDescriptor pfd = getContentResolver().openFileDescriptor(Uri.parse(ustr), "r")) {
            long actual = pfd != null ? pfd.getStatSize() : -1;
            if (actual > 0 && actual != expected) {
                in.close();
                throw new IOException(fn + " 文件大小不符（实际 " + actual + " 字节，应为 " + expected + " 字节），可能是下载不完整，请重新下载完整分卷后重新绑定");
            }
        } catch (IOException ioe) { throw ioe; } catch (Throwable ignored) {}
        log("使用本地绑定的 .tar.xz 分卷：" + fn + "（大小校验一致，无需全量 APK）");
        return in;
    }

    private synchronized void closeExternalBundleZip() {
        if (externalBundleReader != null) { externalBundleReader.close(); externalBundleReader = null; }
        if (externalBundlePfd != null) { try { externalBundlePfd.close(); } catch (Exception ignored) {} externalBundlePfd = null; }
    }

    private synchronized ApkBundleReader ensureExternalReader() {
        if (externalBundleReader != null) return externalBundleReader;
        String ustr = getPrefs().getString("localFullApkUri", "");
        if (ustr == null || ustr.isEmpty()) return null;
        try {
            android.os.ParcelFileDescriptor pfd = getContentResolver().openFileDescriptor(Uri.parse(ustr), "r");
            if (pfd == null) return null;
            ApkBundleReader r = new ApkBundleReader(pfd.getFileDescriptor());
            externalBundlePfd = pfd;
            externalBundleReader = r;
            return r;
        } catch (Throwable t) {
            log("按句柄随机打开全量APK失败，将用顺序流兜底：" + rootCauseText(t));
            closeExternalBundleZip();
            return null;
        }
    }

    private InputStream openExternalBundleStream(String fileName) throws Exception {
        String entryPath = "assets/bundles/" + fileName;
        ApkBundleReader r = ensureExternalReader();
        if (r != null) {
            try {
                log("从本地全量APK按句柄直读分卷（无需二次打开路径）：" + fileName);
                return r.openEntry(entryPath);
            } catch (Throwable t) {
                log("句柄直读分卷异常，切换顺序流模式：" + rootCauseText(t));
            }
        }
        String ustr = getPrefs().getString("localFullApkUri", "");
        if (ustr == null || ustr.isEmpty()) throw new IOException("尚未指定本地全量APK");
        Uri uri = Uri.parse(ustr);
        InputStream in = getContentResolver().openInputStream(uri);
        if (in == null) throw new IOException("无法打开所选全量APK文件流，请重新点击「指定本地全量APK」授权");
        ZipInputStream zis = new ZipInputStream(new BufferedInputStream(in, 256 * 1024));
        ZipEntry ze;
        while ((ze = zis.getNextEntry()) != null) {
            if (entryPath.equals(ze.getName())) {
                log("顺序流已定位到分卷：" + fileName);
                return zis;
            }
        }
        zis.close();
        throw new IOException("顺序读取整个本地全量APK也未找到分卷 " + fileName + "，请确认选的是最初的全量离线安装包。");
    }

    public String localFullApkStatus() {
        String u = getPrefs().getString("localFullApkUri", "");
        return (u == null || u.isEmpty()) ? "未指定（全量包用户可忽略；精简包未完成解包时需指定）" : ("已指定：" + u);
    }

    private static String rootCauseText(Throwable t) {
        StringBuilder sb = new StringBuilder();
        Throwable cur = t;
        int depth = 0;
        while (cur != null && depth < 5) {
            if (cur.getMessage() != null && !cur.getMessage().isEmpty()) {
                if (sb.length() > 0) sb.append(" <- ");
                sb.append(cur.getClass().getSimpleName()).append(": ").append(cur.getMessage());
            }
            if (cur.getCause() == cur) break;
            cur = cur.getCause();
            depth++;
        }
        return sb.length() > 0 ? sb.toString() : t.toString();
    }

    private void extractBundle(JSONObject b, int idx, int count, boolean force) throws Exception {
        String fileName = b.getString("file");
        long total = b.getLong("size");
        File mark = new File(stateDir, b.getString("id") + ".done");
        if (mark.exists()) mark.delete();
        log(String.format(Locale.CHINA, "解包组件 %d/%d：%s（压缩包 %.1f MB）", idx, count, b.getString("desc"), total / 1e6));

        InputStream rawIn;
        InputStream localTarIn = openLocalTarXzStream(b);
        if (hasAsset("bundles/" + fileName)) {
            if (localTarIn != null) localTarIn.close();
            rawIn = getAssets().open("bundles/" + fileName);
        } else if (localTarIn != null) {
            rawIn = localTarIn;
        } else {
            rawIn = openExternalBundleStream(fileName);
        }

        final java.security.MessageDigest shaDigest = java.security.MessageDigest.getInstance("SHA-256");
        InputStream digestIn = new FilterInputStream(rawIn) {
            @Override public int read() throws IOException {
                int v = in.read();
                if (v >= 0) shaDigest.update((byte) v);
                return v;
            }
            @Override public int read(byte[] b, int off, int len) throws IOException {
                int n = in.read(b, off, len);
                if (n > 0) shaDigest.update(b, off, n);
                return n;
            }
            @Override public long skip(long n) throws IOException {
                long skipped = 0;
                while (skipped < n) {
                    long s = in.skip(n - skipped);
                    if (s <= 0) { int c = read(); if (c < 0) break; s = 1; }
                    skipped += s;
                }
                return skipped;
            }
        };
        CountingInput inCounter = new CountingInput(digestIn);
        File canonicalRoot = rootfs.getCanonicalFile();
        String rootNorm = rootfs.toPath().toAbsolutePath().normalize().toString();
        final List<String[]> pendingLinks = new ArrayList<>();
        try (TarArchiveInputStream tar = new TarArchiveInputStream(
                new XZInputStream(new BufferedInputStream(inCounter, 256 * 1024)))) {
            TarArchiveEntry e;
            long lastUpdate = 0;
            byte[] buf = new byte[128 * 1024];
            while ((e = tar.getNextTarEntry()) != null) {
                if (installCancel) throw new IOException("已取消初始化");
                String name = e.getName();
                while (name.startsWith("./")) name = name.substring(2);
                if (name.isEmpty() || name.equals(".")) continue;
                final String entryName = name;
                try {
                    File target = new File(rootfs, name);
                    String norm = target.toPath().toAbsolutePath().normalize().toString();
                    if (!norm.equals(rootNorm) && !norm.startsWith(rootNorm + File.separator)) {
                        log("跳过不安全路径条目：" + name);
                        continue;
                    }
                    File parent = target.getParentFile();
                    if (parent != null && !parent.isDirectory()) parent.mkdirs();
                    if (e.isDirectory()) {
                        target.mkdirs();
                        chmodQuietly(target, e.getMode());
                    } else if (e.isSymbolicLink()) {
                        if (target.exists() || isSymlink(target)) target.delete();
                        Os.symlink(e.getLinkName(), target.getAbsolutePath());
                    } else if (e.isLink()) {
                        // Android SELinux commonly rejects hardlink() with EACCES on app private dirs.
                        // Copying the file content is functionally identical inside proot and never fails on link().
                        String relLink = e.getLinkName();
                        File src = safeLinkTarget(relLink, canonicalRoot);
                        if (src != null && src.isFile()) {
                            materializeHardLink(src, target, e.getMode());
                        } else {
                            pendingLinks.add(new String[]{name, relLink, String.valueOf(e.getMode())});
                        }
                    } else if (e.isFile()) {
                        if (!force && target.isFile() && !isSymlink(target) && target.length() == e.getSize()) {
                            chmodQuietly(target, e.getMode());
                        } else {
                            File part = new File(parent, target.getName() + ".part");
                            if (part.exists()) part.delete();
                            try (OutputStream out = new FileOutputStream(part)) {
                                int n;
                                while ((n = tar.read(buf)) > 0) {
                                    if (installCancel) throw new IOException("已取消初始化");
                                    out.write(buf, 0, n);
                                }
                                out.flush();
                            }
                            if (target.exists() || isSymlink(target)) target.delete();
                            Files.move(part.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING);
                            chmodQuietly(target, e.getMode());
                        }
                    }
                } catch (IOException ex) {
                    throw new IOException("解包条目失败 [" + entryName + "]：" + ex.getMessage(), ex);
                } catch (Throwable ex) {
                    throw new IOException("解包条目异常 [" + entryName + "]：" + ex, ex);
                }
                long now = System.currentTimeMillis();
                if (now - lastUpdate > 700) {
                    lastUpdate = now;
                    int pct = total > 0 ? (int) (inCounter.bytes * 100L / total) : 0;
                    updateNotificationProgress(b.getString("desc"), pct);
                    log(String.format(Locale.CHINA, "  组件 %d/%d 进度 %d%%（已读取压缩流 %.1f MB）", idx, count, Math.min(100, pct), inCounter.bytes / 1e6));
                }
            }
            // Resolve any hard-link entries whose source appeared later in the archive.
            for (String[] pl : pendingLinks) {
                try {
                    File src = safeLinkTarget(pl[1], canonicalRoot);
                    File dst = new File(rootfs, pl[0]);
                    if (src != null && src.isFile()) {
                        materializeHardLink(src, dst, Integer.parseInt(pl[2]));
                    } else {
                        log("警告：链接目标未找到，已跳过非关键硬链接 " + pl[0]);
                    }
                } catch (Throwable t) {
                    log("警告：补齐硬链接副本失败 " + pl[0] + "：" + t.getMessage());
                }
            }
        }
        String hex = toHex(shaDigest.digest());
        String expected = b.optString("sha256", "");
        if (!expected.isEmpty() && !expected.equalsIgnoreCase(hex)) {
            throw new IOException("分卷 SHA-256 校验不一致（文件可能损坏或选错全量包）：" + fileName);
        }
        writeSmallText(mark, b.getString("sha256"));
        log("组件完成（SHA-256 校验通过）：" + b.getString("desc"));
    }

    private static String toHex(byte[] bytes) {
        StringBuilder sb = new StringBuilder(bytes.length * 2);
        for (byte v : bytes) sb.append(String.format(Locale.US, "%02x", v & 0xff));
        return sb.toString();
    }

    private void materializeHardLink(File src, File target, int mode) throws Exception {
        File parent = target.getParentFile();
        if (parent != null && !parent.isDirectory()) parent.mkdirs();
        File part = new File(parent, target.getName() + ".part");
        if (part.exists()) part.delete();
        byte[] buf = new byte[128 * 1024];
        try (InputStream in = new BufferedInputStream(new FileInputStream(src)); OutputStream out = new FileOutputStream(part)) {
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
            out.flush();
        }
        if (target.exists() || isSymlink(target)) target.delete();
        Files.move(part.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING);
        chmodQuietly(target, mode);
    }

    private static File safeLinkTarget(String linkName, File canonicalRoot) {
        try {
            String clean = linkName.startsWith("./") ? linkName.substring(2) : linkName;
            while (clean.startsWith("/")) clean = clean.substring(1);
            File f = new File(canonicalRoot, clean);
            String rootPath = canonicalRoot.getCanonicalPath();
            String c = f.getCanonicalPath();
            if (!c.startsWith(rootPath + File.separator) && !c.equals(rootPath)) return null;
            return f;
        } catch (Exception e) { return null; }
    }

    private boolean isSymlink(File f) {
        try { return Files.isSymbolicLink(f.toPath()); } catch (Throwable t) { return false; }
    }

    private void chmodQuietly(File f, int mode) {
        try {
            int m = mode & 0777;
            if (m == 0) m = 0644;
            Os.chmod(f.getAbsolutePath(), m);
        } catch (Throwable t) {
            f.setReadable(true, false);
            f.setExecutable((mode & 0111) != 0, false);
        }
    }

    public void cancelTask() { cancelTask("用户手动点击取消"); }

    public void cancelTask(String reason) {
        log("收到任务取消/中断请求（来源：" + reason + "）");
        installCancel = true;
        taskCancel = true;
        Process p = taskProcess;
        if (p != null) killProcessTree(p);
        Process ep = onnxExportProcess;
        if (ep != null) killProcessTree(ep);
    }

    public void runSelfCheckAsync() {
        synchronized (taskLock) {
            if (busy) { log("已有任务在运行：" + busyLabel); return; }
            busy = true; busyLabel = "正在自检环境";
        }
        taskExecutor.execute(() -> {
            try { runSelfCheckBlocking(); }
            catch (Throwable t) { log("自检异常：" + t); }
            finally { busy = false; busyLabel = ""; notifyChanged(); }
        });
    }

    private int runSelfCheckBlocking() throws Exception {
        log("=== 自检 1/2：proot 与 loader 直接运行 guest /usr/bin/bash ===");
        List<String> guest = new ArrayList<>();
        guest.add("/usr/bin/bash"); guest.add("-c");
        guest.add("uname -m; ls -ld /dev/shm /tmp; ls -l /lib/ld-linux-aarch64.so.1 /opt/conda/envs/rvc/bin/python3.12 /usr/bin/ffmpeg; ffmpeg -version | head -n 1");
        int rc1 = runProotGuest(guest, 120000, true);
        log("bash/动态链接器自检退出码：" + rc1);
        log("=== 自检 2/2：Conda Python + PyTorch + 多进程信号量锁 ===");
        List<String> py = new ArrayList<>();
        py.add("/opt/conda/envs/rvc/bin/python"); py.add("-c");
        py.add("import sys, os, torch, soundfile, multiprocessing as mp; l=mp.Lock(); l.acquire(); l.release(); print('RVC_PY_OK', sys.version.split()[0], torch.__version__, 'dev_shm_writable=', os.access('/dev/shm', os.W_OK), 'mp_lock=OK')");
        int rc2 = runProotGuest(py, 120000, true);
        log("Python/PyTorch 自检退出码：" + rc2);
        return (rc1 == 0 && rc2 == 0) ? 0 : (rc1 != 0 ? rc1 : rc2);
    }

    public List<String> buildProotArgs(List<String> guestCommand, String cwd) {
        List<String> a = new ArrayList<>();
        a.add(nativeFile("libproot.so").getAbsolutePath());
        a.add("-0");
        a.add("-r"); a.add(rootfs.getAbsolutePath());
        a.add("-w"); a.add(cwd != null ? cwd : "/opt/rvc/RVC");
        a.add("-b"); a.add("/dev");
        if (shmDir == null) shmDir = new File(getFilesDir(), "shm");
        shmDir.mkdirs();
        if (!prootTmpDir.exists()) prootTmpDir.mkdirs();
        try { Os.chmod(shmDir.getAbsolutePath(), 01777); } catch (Throwable ignored) {}
        try { Os.chmod(prootTmpDir.getAbsolutePath(), 01777); } catch (Throwable ignored) {}
        // Override /dev/shm from host /dev bind: Android lacks a writable /dev/shm for guest POSIX sem_open.
        a.add("-b"); a.add(shmDir.getAbsolutePath() + ":/dev/shm");
        a.add("-b"); a.add("/proc");
        a.add("-b"); a.add("/sys");
        String nl = nativeLibDir.getAbsolutePath();
        a.add("-b"); a.add(nl + ":" + nl); // guest execve(loader) resolves the exact same absolute path
        String tmp = prootTmpDir.getAbsolutePath();
        a.add("-b"); a.add(tmp + ":/tmp");
        a.add("-b"); a.add(tmp + ":" + tmp);
        a.add("-b"); a.add(sharedDir.getAbsolutePath() + ":/mnt/rvc");
        List<String> extraBinds = new ArrayList<>();
        List<String> extraEnv = new ArrayList<>();
        File extraConf = new File(rootfs, "opt/rvc/config/proot_extra.conf");
        if (extraConf.isFile()) {
            try (BufferedReader br = new BufferedReader(new java.io.InputStreamReader(new FileInputStream(extraConf), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) {
                    line = line.trim();
                    if (line.isEmpty() || line.startsWith("#")) continue;
                    if (line.startsWith("bind=")) {
                        String spec = line.substring(5);
                        int c = spec.indexOf(':');
                        if (c > 0 && c < spec.length() - 1) {
                            String h = spec.substring(0, c), g = spec.substring(c + 1);
                            if (g.startsWith("/") && new File(h).exists()) {
                                extraBinds.add("-b"); extraBinds.add(h + ":" + g);
                            }
                        }
                    } else if (line.startsWith("env=")) {
                        String kv = line.substring(4);
                        int eq = kv.indexOf('=');
                        if (eq > 0) extraEnv.add(kv);
                    }
                }
            } catch (Throwable t) { log("读取 proot_extra.conf 警告：" + t.getMessage()); }
        }
        for (int i = 0; i < extraBinds.size(); i += 2) { a.add(extraBinds.get(i)); a.add(extraBinds.get(i + 1)); }
        a.add("/usr/bin/env");
        a.add("HOME=/root");
        a.add("PATH=/opt/conda/envs/rvc/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin");
        a.add("LD_LIBRARY_PATH=/opt/conda/envs/rvc/lib:/usr/lib/aarch64-linux-gnu:/lib/aarch64-linux-gnu");
        int th = getPrefs().getInt("threads", defaultThreads());
        a.add("OMP_NUM_THREADS=" + th);
        a.add("OMP_THREAD_LIMIT=" + th);
        a.add("OPENBLAS_NUM_THREADS=" + th);
        a.add("MKL_NUM_THREADS=" + th);
        a.add("NUMEXPR_NUM_THREADS=" + th);
        a.add("RVC_CPU_THREADS=" + th);
        a.add("TMPDIR=/tmp");
        a.add("JOBLIB_TEMP_FOLDER=/tmp");
        a.add("GRADIO_ANALYTICS_ENABLED=False");
        a.add("HF_HUB_DISABLE_TELEMETRY=1");
        a.add("NO_PROXY=127.0.0.1,localhost");
        a.add("no_proxy=127.0.0.1,localhost");
        a.addAll(extraEnv);
        a.addAll(guestCommand);
        return a;
    }

    Map<String, String> prootOuterEnv() {
        Map<String, String> env = new HashMap<>();
        String nl = nativeLibDir.getAbsolutePath();
        env.put("LD_LIBRARY_PATH", nl);
        env.put("PROOT_LOADER", new File(nl, "libproot_loader.so").getAbsolutePath());
        env.put("PROOT_LOADER_32", new File(nl, "libproot_loader32.so").getAbsolutePath());
        env.put("PROOT_TMP_DIR", prootTmpDir.getAbsolutePath());
        if (getPrefs().getBoolean("noSeccomp", true)) env.put("PROOT_NO_SECCOMP", "1");
        env.put("LC_ALL", "C.UTF-8");
        env.put("LANG", "C.UTF-8");
        return env;
    }

    public int runProotGuest(List<String> guest, long timeoutMs, boolean logOutput) throws Exception {
        List<String> full = buildProotArgs(guest, "/opt/rvc/RVC");
        ProcessBuilder pb = new ProcessBuilder(full);
        pb.environment().putAll(prootOuterEnv());
        pb.redirectErrorStream(true);
        Process p = pb.start();
        ProcessResultHolder holder = new ProcessResultHolder();
        Thread reader = new Thread(() -> {
            try (BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) {
                    synchronized (holder.lines) { holder.lines.add(line); }
                    if (logOutput) log(line);
                }
            } catch (IOException ignored) {}
        });
        reader.start();
        long end = System.currentTimeMillis() + timeoutMs;
        while (System.currentTimeMillis() < end) {
            try { return p.exitValue(); }
            catch (IllegalThreadStateException e) { Thread.sleep(500); }
        }
        killProcessTree(p);
        reader.join(3000);
        throw new IOException("自检超时，已终止 proot 进程");
    }

    private static class ProcessResultHolder {
        final List<String> lines = new ArrayList<>();
    }

    public void startWebUi(boolean openWhenReady) {
        if (webUiRunning || webProcess != null) {
            log("官方 WebUI 已在运行：" + webUiUrl);
            autoOpenWebUi = openWhenReady;
            notifyChanged();
            return;
        }
        if (!areBundlesExtracted()) {
            log("请先完成离线环境初始化，再启动官方 WebUI。");
            return;
        }
        autoOpenWebUi = openWhenReady;
        webStopping = false;
        webUiRunning = true;
        acquireWake();
        log("正在启动官方 RVC WebUI（首次加载 Gradio 与检查模型目录需要几十秒）…");
        notifyChanged();
        webExecutor.execute(() -> {
            try {
                int port = findFreePort();
                final String url = "http://127.0.0.1:" + port;
                webUiUrl = url;
                List<String> guest = new ArrayList<>();
                guest.add("/opt/conda/envs/rvc/bin/python"); guest.add("-u"); guest.add("webui.py");
                guest.add("--port"); guest.add(String.valueOf(port)); guest.add("--noautoopen");
                List<String> full = buildProotArgs(guest, "/opt/rvc/RVC");
                ProcessBuilder pb = new ProcessBuilder(full);
                pb.environment().putAll(prootOuterEnv());
                pb.redirectErrorStream(true);
                Process p = pb.start();
                webProcess = p;
                Thread reader = new Thread(() -> {
                    try (BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
                        String line;
                        while ((line = br.readLine()) != null) log("[WebUI] " + line);
                    } catch (IOException ignored) {}
                });
                reader.start();
                boolean ready = false;
                long deadline = System.currentTimeMillis() + 240000;
                while (!webStopping && p == webProcess && System.currentTimeMillis() < deadline) {
                    try {
                        URL u = new URL(url);
                        HttpURLConnection c = (HttpURLConnection) u.openConnection();
                        c.setConnectTimeout(1500); c.setReadTimeout(2000);
                        int code = c.getResponseCode();
                        c.disconnect();
                        if (code >= 200 && code < 500) { ready = true; break; }
                    } catch (Exception ignored) {}
                    Thread.sleep(2000);
                }
                if (ready && !webStopping) {
                    log("官方 WebUI 已就绪：" + url);
                    notifyChanged();
                    if (autoOpenWebUi) {
                        autoOpenWebUi = false;
                        Intent it = new Intent(this, WebUiActivity.class);
                        it.putExtra("url", url);
                        it.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
                        startActivity(it);
                    }
                } else if (!webStopping) {
                    log("WebUI 启动超时，请查看上方日志中的 Python/Gradio 报错。");
                }
                int code = p.waitFor();
                log("官方 WebUI 进程退出，退出码 " + code);
            } catch (Throwable t) {
                if (!webStopping) log("WebUI 运行异常：" + t);
            } finally {
                webProcess = null;
                webUiRunning = false;
                webUiUrl = "";
                if (!busy) releaseWake();
                notifyChanged();
            }
        });
    }

    public void stopWebUi() {
        webStopping = true;
        autoOpenWebUi = false;
        Process p = webProcess;
        if (p != null) killProcessTree(p);
        webProcess = null;
        webUiRunning = false;
        webUiUrl = "";
        notifyChanged();
    }

    private int findFreePort() {
        for (int port = 7865; port < 7900; port++) {
            try (ServerSocket ss = new ServerSocket()) {
                ss.setReuseAddress(true);
                ss.bind(new InetSocketAddress("127.0.0.1", port));
                return port;
            } catch (Exception ignored) {}
        }
        return 7865;
    }

    public void startCover(final Map<String, Object> params) {
        synchronized (taskLock) {
            if (busy) { log("已有任务在运行：" + busyLabel); return; }
            busy = true; busyLabel = "AI 翻唱推理中";
            taskCancel = false;
        }
        acquireWake();
        notifyChanged();
        taskExecutor.execute(() -> {
            try {
                if (!areBundlesExtracted()) throw new IOException("请先完成离线环境初始化");
                syncRuntimeScripts();
                String model = (String) params.get("model");
                if (model == null || model.isEmpty()) throw new IOException("请先导入并在模型页刷新选择一个 RVC 音色 .pth");
                if (webUiRunning) {
                    log("翻唱需要较多内存，已自动暂停完整 WebUI（可在翻唱完成后重新启动）。");
                    stopWebUi();
                    Thread.sleep(1500);
                }
                String resumeJobId = String.valueOf(params.getOrDefault("resumeJobId", "")).trim();
                if ("null".equals(resumeJobId)) resumeJobId = "";
                if (!resumeJobId.isEmpty() && !resumeJobId.matches("job_[0-9]+")) throw new IOException("非法的任务 ID");

                File inputsDir = new File(sharedDir, "inputs");
                inputsDir.mkdirs();
                String jobId;
                File hostInput;
                String inName, audioName, accompInputName;
                long startTime;

                if (!resumeJobId.isEmpty()) {
                    // Resume in place: reuse original input file and original job directory so segment cache hits.
                    jobId = resumeJobId;
                    File hostJobDirPrev = new File(sharedDir, "outputs/" + jobId);
                    JSONObject oldMeta = readJsonFile(new File(hostJobDirPrev, "job_meta.json"));
                    String savedInPath = oldMeta != null ? oldMeta.optString("hostInputPath", "") : "";
                    if (savedInPath.isEmpty()) savedInPath = String.valueOf(params.getOrDefault("hostInputPath", ""));
                    hostInput = new File(savedInPath);
                    if (!hostInput.isFile()) throw new IOException("该历史任务的原输入音频已不在本地，无法直接续推。请重新选音频点开始（相同分段仍会命中断点缓存）。");
                    inName = hostInput.getName();
                    if (!hostInput.getParentFile().getCanonicalPath().equals(inputsDir.getCanonicalPath())) {
                        File moved = new File(inputsDir, "song_" + System.currentTimeMillis() + "_" + safeName(inName));
                        try (InputStream in = new FileInputStream(hostInput); OutputStream out = new FileOutputStream(moved)) { copyStream(in, out); }
                        hostInput = moved;
                        inName = hostInput.getName();
                    }
                    audioName = oldMeta != null ? oldMeta.optString("audioName", inName) : inName;
                    startTime = oldMeta != null ? oldMeta.optLong("startTime", System.currentTimeMillis()) : System.currentTimeMillis();
                    accompInputName = oldMeta != null ? oldMeta.optString("accompInputName", "") : "";
                    log("续推历史任务 " + jobId + "（原音频：" + audioName + "，复用原任务目录与分段缓存）");
                } else {
                    Uri audioUri = Uri.parse((String) params.get("audioUri"));
                    audioName = String.valueOf(params.getOrDefault("audioName", "input.wav"));
                    inName = "song_" + System.currentTimeMillis() + "_" + safeName(audioName);
                    hostInput = new File(inputsDir, inName);
                    log("复制选中音频到本地工作目录：" + inName);
                    try (InputStream in = getContentResolver().openInputStream(audioUri); OutputStream out = new FileOutputStream(hostInput)) {
                        if (in == null) throw new IOException("无法读取选中的音频 URI");
                        copyStream(in, out);
                    }
                    jobId = "job_" + System.currentTimeMillis();
                    startTime = System.currentTimeMillis();
                    accompInputName = String.valueOf(params.getOrDefault("accompInputName", ""));
                    if ("null".equals(accompInputName)) accompInputName = "";
                }

                File hostJobDir = new File(sharedDir, "outputs/" + jobId);
                hostJobDir.mkdirs();
                currentSegmentsDir = new File(hostJobDir, "segments").getAbsolutePath();
                new File(hostJobDir, "segments").mkdirs();
                getPrefs().edit().putString("lastSegmentsDir", currentSegmentsDir).putString("currentJobId", jobId).apply();

                String format = String.valueOf(params.getOrDefault("format", "wav"));
                String synthBackend = String.valueOf(params.getOrDefault("synthBackend", "pytorch"));
                if (synthBackend == null || "null".equals(synthBackend) || synthBackend.isEmpty()) synthBackend = "pytorch";
                boolean bucketPad = Boolean.TRUE.equals(params.get("bucketPad"));
                boolean hubertOnnx = Boolean.TRUE.equals(params.get("hubertOnnx"));
                String hubertOnnxBackend = String.valueOf(params.getOrDefault("hubertOnnxBackend", "cpu"));
                if (!"nnapi".equals(hubertOnnxBackend)) hubertOnnxBackend = "cpu";
                String hubOnnxVersionPref = String.valueOf(params.getOrDefault("hubertOnnxVersion", "auto"));
                // Persist job metadata so unfinished tasks can be resumed even after process kill or App restart.
                try {
                    JSONObject m = new JSONObject();
                    m.put("jobId", jobId);
                    m.put("audioName", audioName);
                    m.put("hostInputPath", hostInput.getAbsolutePath());
                    m.put("accompInputName", accompInputName);
                    m.put("model", model);
                    m.put("pitch", params.getOrDefault("pitch", 0));
                    m.put("indexRate", params.getOrDefault("indexRate", 0.3f));
                    m.put("rmsMix", params.getOrDefault("rmsMix", 1.0f));
                    m.put("protect", params.getOrDefault("protect", 0.33f));
                    m.put("vocalGain", params.getOrDefault("vocalGain", 1.0f));
                    m.put("accompGain", params.getOrDefault("accompGain", 0.85f));
                    m.put("format", format);
                    m.put("skipSeparation", Boolean.TRUE.equals(params.get("skipSeparation")));
                    m.put("segSec", params.getOrDefault("segSec", 15));
                    m.put("synthBackend", synthBackend);
                    m.put("startTime", startTime);
                    m.put("updatedTime", System.currentTimeMillis());
                    File mf = new File(hostJobDir, "job_meta.json");
                    File mtmp = new File(hostJobDir, "job_meta.json.tmp");
                    writeSmallText(mtmp, m.toString());
                    if (!mtmp.renameTo(mf)) writeSmallText(mf, m.toString());
                } catch (Throwable me) {
                    log("写入任务元数据警告：" + me.getMessage());
                }

                int hostOrtPort = 0;
                String hostOrtToken = "";
                String pureOnnxFile = "";
                String modelGuestArg = model;
                if (model != null && model.startsWith("onnx:")) {
                    pureOnnxFile = new File(model.substring(5)).getName();
                    modelGuestArg = "/mnt/rvc/onnx_models/" + pureOnnxFile;
                    File pf = new File(getOnnxModelsDir(), pureOnnxFile);
                    if (!pf.isFile()) throw new IOException("纯 ONNX 音色模型不存在：" + pureOnnxFile + "（请在「模型」页重新导入该 ONNX 音色）");
                    if ("pytorch".equals(synthBackend)) {
                        synthBackend = "onnx_cpu";
                        log("[纯ONNX音色] 音色本体就是 ONNX 模型（" + pureOnnxFile + "），已自动将声码器后端切为 ONNX CPU。");
                    }
                }
                final String modelArgFinal = modelGuestArg;
                String onnxGuestPath = "";
                if (!"pytorch".equals(synthBackend) || pureOnnxFile.length() > 0) {
                    if (pureOnnxFile.length() > 0 && synthBackend.equals("onnx_cpu")) log("纯 ONNX 音色声码器：" + synthBackend + "（" + pureOnnxFile + "）");
                    else log("声码器后端：" + synthBackend + "，正在检查/导出 ONNX 合成器（哈希一致则秒过）…");
                    File onnxFile = pureOnnxFile.length() > 0 ? new File(getOnnxModelsDir(), pureOnnxFile) : ensureOnnxModelForPth(model);
                    if (onnxFile == null || !onnxFile.isFile()) throw new IOException("ONNX 合成器转换失败，已停止本次任务（可改回官方 PyTorch 后端重试）");
                    onnxGuestPath = "/mnt/rvc/onnx_models/" + onnxFile.getName();
                    if ("onnx_qnn".equals(synthBackend) || "onnx_nnapi".equals(synthBackend)) {
                        OrtBridge br = getOrtBridge();
                        if (!br.isEngineInstalled()) {
                            log("宿主加速引擎 v2 尚未安装或当前为旧版（需含 NNAPI），正在自动下载升级（约 14.1MB）…");
                            br.downloadAndInstallEngine();
                        }
                        br.startServer();
                        hostOrtPort = br.getPort();
                        hostOrtToken = br.getToken();
                        if ("onnx_qnn".equals(synthBackend) && !br.isQnnBackendInstalled()) {
                            log("提示：尚未导入高通 QNN SDK 的 libQnnHtp.so；若 QNN 初始化失败会明确回退 CPU 并在日志说明。");
                        }
                    }
                }

                String hubOnnxGuest = "", hubOnnxHost = "", hubVer = "v2";
                if (bucketPad) {
                    if (!"pytorch".equals(synthBackend)) log("[加速开关] ONNX 声码器定长桶补齐：开启");
                    else log("[加速开关] ONNX 定长桶补齐已开启，但当前声码器为 PyTorch（不作用于 PyTorch，切到 ONNX 声码器时生效）");
                }
                if (hubertOnnx) {
                    if ("v1".equals(hubOnnxVersionPref)) hubVer = "v1";
                    else if ("v2".equals(hubOnnxVersionPref)) hubVer = "v2";
                    else {
                        File metaOnnxRef = pureOnnxFile.length() > 0 ? new File(getOnnxModelsDir(), pureOnnxFile) : onnxFileForPthName(model);
                        JSONObject synMeta = readJsonFile(new File(metaOnnxRef.getAbsolutePath() + ".json"));
                        hubVer = (synMeta != null && synMeta.optInt("feat_dim", 768) == 256) ? "v1" : "v2";
                    }
                    log("[加速开关] HuBERT ONNX 特征提取：开启（版本 " + hubVer + "，桥后端 " + hubertOnnxBackend + "）；正在检查/导出 HuBERT ONNX（哈希一致秒过）…");
                    File hubF = ensureHubertOnnxModel(hubVer);
                    hubOnnxGuest = "/mnt/rvc/onnx_models/" + hubF.getName();
                    hubOnnxHost = hubF.getAbsolutePath();
                    if (hostOrtPort <= 0) {
                        OrtBridge br = getOrtBridge();
                        if (!br.isEngineInstalled()) {
                            log("宿主加速引擎 v2 尚未安装，正在自动下载（约 14.1MB）供 HuBERT ONNX 使用…");
                            br.downloadAndInstallEngine();
                        }
                        br.startServer();
                        hostOrtPort = br.getPort();
                        hostOrtToken = br.getToken();
                    }
                }

                List<String> guest = new ArrayList<>();
                guest.add("/opt/conda/envs/rvc/bin/python"); guest.add("-u"); guest.add("/opt/rvc/scripts/cover_pipeline.py");
                guest.add("--input"); guest.add("/mnt/rvc/inputs/" + inName);
                guest.add("--model"); guest.add(modelArgFinal);
                guest.add("--pitch"); guest.add(String.valueOf(params.getOrDefault("pitch", 0)));
                guest.add("--index-rate"); guest.add(String.valueOf(params.getOrDefault("indexRate", 0.3f)));
                guest.add("--rms-mix-rate"); guest.add(String.valueOf(params.getOrDefault("rmsMix", 1.0f)));
                guest.add("--protect"); guest.add(String.valueOf(params.getOrDefault("protect", 0.33f)));
                guest.add("--vocal-gain"); guest.add(String.valueOf(params.getOrDefault("vocalGain", 1.0f)));
                guest.add("--accompaniment-gain"); guest.add(String.valueOf(params.getOrDefault("accompGain", 0.85f)));
                guest.add("--format"); guest.add(format);
                guest.add("--job-dir"); guest.add("/mnt/rvc/outputs/" + jobId);
                guest.add("--threads"); guest.add(String.valueOf(getPrefs().getInt("threads", defaultThreads())));
                guest.add("--segment-sec"); guest.add(String.valueOf(params.getOrDefault("segSec", 15)));
                guest.add("--result-json"); guest.add("/mnt/rvc/outputs/" + jobId + "/result.json");
                guest.add("--synth-backend"); guest.add(synthBackend);
                if (onnxGuestPath.length() > 0) { guest.add("--onnx-model"); guest.add(onnxGuestPath); }
                if (hostOrtPort > 0) { guest.add("--host-ort-port"); guest.add(String.valueOf(hostOrtPort)); guest.add("--host-ort-token"); guest.add(hostOrtToken); }
                if (Boolean.TRUE.equals(params.get("skipSeparation"))) guest.add("--skip-separation");
                if (accompInputName != null && !accompInputName.isEmpty() && new File(inputsDir, accompInputName).isFile()) {
                    guest.add("--accompaniment"); guest.add("/mnt/rvc/inputs/" + new File(accompInputName).getName());
                }

                ProcessBuilder pb = new ProcessBuilder(buildProotArgs(guest, "/opt/rvc/RVC"));
                pb.environment().putAll(prootOuterEnv());
                pb.environment().put("RVC_HOST_SHARED_DIR", sharedDir.getAbsolutePath());
                pb.environment().put("RVC_ONNX_BUCKET_PAD", bucketPad ? "1" : "0");
                if (hostOrtPort > 0) {
                    pb.environment().put("RVC_HOST_ORT_PORT", String.valueOf(hostOrtPort));
                    pb.environment().put("RVC_HOST_ORT_TOKEN", hostOrtToken);
                }
                if (hubertOnnx && hubOnnxGuest.length() > 0) {
                    pb.environment().put("RVC_HUBERT_ONNX_GUEST", hubOnnxGuest);
                    pb.environment().put("RVC_HUBERT_ONNX_HOST", hubOnnxHost);
                    pb.environment().put("RVC_HUBERT_ONNX_VERSION", hubVer);
                    pb.environment().put("RVC_HUBERT_ONNX_BACKEND", hubertOnnxBackend);
                }
                pb.redirectErrorStream(true);
                Process p = pb.start();
                taskProcess = p;
                final StringBuilder lastLines = new StringBuilder();
                BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8));
                String line;
                while ((line = br.readLine()) != null) {
                    log(line);
                    lastLines.append(line).append('\n');
                    if (lastLines.length() > 4000) lastLines.delete(0, lastLines.length() - 3000);
                }
                int code = p.waitFor();
                if (taskCancel) throw new IOException("用户取消翻唱（已算完的分段已保留，可在历史记录点击继续推理）");
                File outFile = new File(hostJobDir, "ai_cover." + format);
                if (code != 0 || !outFile.isFile()) {
                    throw new IOException("翻唱任务未完成（退出码 " + code + "）。已算完的片段仍可在下方「分段试听」播放，也可到「历史记录」点该任务的「继续推理」从断点接上。");
                }
                getPrefs().edit().putString("lastOutput", outFile.getAbsolutePath()).apply();
                log("翻唱成品已生成：" + outFile.getAbsolutePath());
            } catch (Throwable t) {
                if (taskCancel) {
                    log("翻唱已取消/中断（已算完的分段与断点缓存均已保留，可在「历史记录」点该任务的「继续推理」从断点接着算）");
                } else {
                    log("翻唱结束（异常）：" + t.getMessage() + "（已算完分段保留，可在「历史记录」点「继续推理」）");
                }
            } finally {
                taskProcess = null;
                busy = false; busyLabel = "";
                releaseWake();
                notifyChanged();
            }
        });
    }

    private static JSONObject readJsonFile(File f) {
        try {
            if (!f.isFile()) return null;
            byte[] b = Files.readAllBytes(f.toPath());
            return new JSONObject(new String(b, StandardCharsets.UTF_8));
        } catch (Throwable t) { return null; }
    }

    private static void writeJsonAtomic(JSONObject m, File f) throws IOException {
        File tmp = new File(f.getParentFile(), f.getName() + ".tmp");
        try (FileOutputStream out = new FileOutputStream(tmp)) { out.write(m.toString().getBytes(StandardCharsets.UTF_8)); }
        if (!tmp.renameTo(f)) { writeBytesDirect(f, m.toString()); try { tmp.delete(); } catch (Throwable ignored) {} }
    }

    private static void writeBytesDirect(File f, String s) throws IOException {
        try (FileOutputStream out = new FileOutputStream(f)) { out.write(s.getBytes(StandardCharsets.UTF_8)); }
    }

    /** Copies an audio Uri into shared inputs so resume can access it without SAF permission. Returns stored filename. */
    // ---------------- Standalone vocal / accompaniment separation (built-in + user-imported PyMSS models) ----------------
    public volatile boolean sepBusy = false;
    public volatile String sepStatus = "尚未开始分离";
    private volatile boolean sepCancel = false;
    private volatile Process sepProcess = null;
    public volatile List<String> sepLastFiles = new ArrayList<>();
    private volatile String sepLastJobDir = "";

    private static final String[][] SEP_PRESETS = {
        {"vocals-bs-roformer-368", "去伴奏（人声+伴奏分离，离线内置）", "bs_roformer", "model_bs_roformer_ep_368_sdr_12.9628.ckpt", "model_bs_roformer_ep_368_sdr_12.9628.yaml", "264600"},
        {"vocals-bs-roformer-317", "去伴奏（激进版 BS-RoFormer 317）", "bs_roformer", "model_bs_roformer_ep_317_sdr_12.9755.ckpt", "model_bs_roformer_ep_317_sdr_12.9755.yaml", "176400"},
        {"karaoke-mel-roformer-10.1956", "提主旋律（卡拉OK 人声/伴奏）", "mel_band_roformer", "model_mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt", "config_mel_band_roformer_karaoke.yaml", "264600"},
        {"dereverb-less-aggressive-18.8050", "去混响（温和）", "mel_band_roformer", "dereverb_mel_band_roformer_less_aggressive_anvuew_sdr_18.8050.ckpt", "dereverb_mel_band_roformer_anvuew.yaml", "176400"},
        {"dereverb-anvuew-19.1729", "去混响（激进）", "mel_band_roformer", "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt", "dereverb_mel_band_roformer_anvuew.yaml", "176400"},
    };

    private JSONArray loadPymssCatalog() {
        File f = new File(rootfs, "opt/rvc/RVC/tools/pymss/resources/model_catalog.json");
        if (!f.isFile()) return new JSONArray();
        try {
            JSONObject o = new JSONObject(new String(java.nio.file.Files.readAllBytes(f.toPath()), StandardCharsets.UTF_8));
            JSONArray arr = o.optJSONArray("models");
            return arr != null ? arr : new JSONArray();
        } catch (Throwable t) {
            return new JSONArray();
        }
    }

    private JSONObject matchCatalogForCkpt(String ckptName, JSONArray catalog) {
        String bn = ckptName.toLowerCase(java.util.Locale.ROOT);
        String stem = bn.endsWith(".ckpt") ? bn.substring(0, bn.length() - 5) : bn;
        for (int i = 0; i < catalog.length(); i++) {
            JSONObject o = catalog.optJSONObject(i);
            if (o == null) continue;
            String name = o.optString("name", "").toLowerCase(java.util.Locale.ROOT);
            String rel = o.optString("relpath", "");
            String relBase = new File(rel).getName().toLowerCase(java.util.Locale.ROOT);
            if (bn.equals(name) || bn.equals(relBase) || bn.equals(stem)) return o;
            JSONArray al = o.optJSONArray("aliases");
            if (al != null) {
                for (int j = 0; j < al.length(); j++) {
                    String a = al.optString(j, "").toLowerCase(java.util.Locale.ROOT);
                    if (!a.isEmpty() && (bn.equals(a) || stem.equals(a))) return o;
                }
            }
        }
        return null;
    }

    private String guessTypeFromCkptName(String name) {
        String l = name.toLowerCase(java.util.Locale.ROOT).replace('-', '_');
        if (l.contains("mel_band_roformer") || l.contains("melband") || l.contains("mel_roformer")) return "mel_band_roformer";
        if (l.contains("bs_roformer") || l.contains("bsroformer")) return "bs_roformer";
        if (l.contains("bandit_v2") || l.contains("banditv2")) return "bandit_v2";
        if (l.contains("bandit")) return "bandit";
        if (l.contains("htdemucs") || l.contains("ht_demucs") || l.contains("hdemucs")) return "htdemucs";
        if (l.contains("demucs")) return "demucs";
        if (l.contains("tasnet")) return "legacy_tasnet";
        if (l.contains("scnet")) return "scnet";
        if (l.contains("apollo")) return "apollo";
        if (l.startsWith("1band") || l.startsWith("2band") || l.startsWith("3band") || l.startsWith("4band") || l.startsWith("vr_")) return "vr";
        return "auto";
    }

    private String pickYamlForCkpt(File dir, String ckptName, JSONArray catalog) {
        String manual = getPrefs().getString("sep_yaml_for_" + ckptName, "");
        if (!manual.isEmpty() && new File(dir, manual).isFile()) return manual;
        String same = ckptName.replaceAll("(?i)\\.(ckpt|th)$", ".yaml");
        if (new File(dir, same).isFile()) return same;
        JSONObject cat = matchCatalogForCkpt(ckptName, catalog);
        if (cat != null) {
            String cfg = new File(cat.optString("config_relpath", "")).getName();
            if (!cfg.isEmpty() && new File(dir, cfg).isFile()) return cfg;
        }
        File[] yamls = dir.listFiles((d, n) -> n.toLowerCase(java.util.Locale.ROOT).endsWith(".yaml"));
        if (yamls != null && yamls.length == 1) return yamls[0].getName();
        return "";
    }

    /** Lists built-in default separator, any installed official separators, and all user-imported .ckpt models. */
    public List<JSONObject> listSeparationModels() {
        List<JSONObject> out = new ArrayList<>();
        File dir = new File(rvcDir, "assets/pymss_weights");
        JSONArray catalog = loadPymssCatalog();
        java.util.Set<String> seenCkpt = new java.util.HashSet<>();
        try {
            for (int i = 0; i < SEP_PRESETS.length; i++) {
                String[] sp = SEP_PRESETS[i];
                File ck = new File(dir, sp[3]);
                File yf = new File(dir, sp[4]);
                boolean installed = ck.isFile() && yf.isFile();
                // Keep default built-in model visible always; list other official presets once their weights exist.
                if (i > 0 && !installed) continue;
                JSONObject o = new JSONObject();
                o.put("key", "preset:" + sp[0]);
                o.put("tag", i == 0 ? "内置默认" : "官方预设");
                o.put("label", sp[1]);
                o.put("ckpt", sp[3]);
                o.put("yaml", sp[4]);
                o.put("modelType", sp[2]);
                o.put("overlap", Integer.parseInt(sp[5]));
                o.put("batch", 1);
                o.put("installed", installed);
                out.add(o);
                seenCkpt.add(sp[3].toLowerCase(java.util.Locale.ROOT));
            }
            File[] cks = dir.listFiles((d, n) -> { String ln = n.toLowerCase(java.util.Locale.ROOT); return ln.endsWith(".ckpt") || ln.endsWith(".th"); });
            if (cks != null) {
                java.util.Arrays.sort(cks, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
                for (File cf : cks) {
                    if (seenCkpt.contains(cf.getName().toLowerCase(java.util.Locale.ROOT))) continue;
                    String yaml = pickYamlForCkpt(dir, cf.getName(), catalog);
                    JSONObject cat = matchCatalogForCkpt(cf.getName(), catalog);
                    String mt = cat != null && !cat.optString("model_type", "").isEmpty()
                            ? cat.optString("model_type") : guessTypeFromCkptName(cf.getName());
                    JSONObject o = new JSONObject();
                    o.put("key", "ckpt:" + cf.getName());
                    o.put("tag", "自导入");
                    o.put("label", cf.getName().replaceAll("(?i)\\.(ckpt|th)$", "") + (yaml.isEmpty() ? "（缺.yaml配置，请点手动配对）" : ""));
                    o.put("ckpt", cf.getName());
                    o.put("yaml", yaml);
                    o.put("modelType", mt);
                    o.put("overlap", 0);
                    o.put("batch", 1);
                    o.put("installed", !yaml.isEmpty());
                    out.add(o);
                }
            }
        } catch (Throwable ignored) {}
                // Imported ONNX separation models (stored in sharedDir/onnx_sep_models)
        File[] onx = getOnnxSepModelsDir().listFiles((d, n) -> n.toLowerCase(Locale.ROOT).endsWith(".onnx"));
        if (onx != null) {
            java.util.Arrays.sort(onx, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
            for (File f : onx) {
                try {
                    JSONObject o = new JSONObject();
                    o.put("key", "onnx:" + f.getName());
                    o.put("tag", "ONNX 分离");
                    o.put("label", f.getName());
                    o.put("engine", "onnx");
                    o.put("onnx", f.getName());
                    o.put("ckpt", "onnx:" + f.getName());
                    o.put("yaml", "");
                    o.put("modelType", "onnx");
                    o.put("overlap", 0);
                    o.put("batch", 1);
                    o.put("size", f.length());
                    o.put("installed", true);
                    out.add(o);
                } catch (Throwable ignored) {}
            }
        }
return out;
    }

    public List<String> listSeparationYamls() {
        List<String> list = new ArrayList<>();
        File dir = new File(rvcDir, "assets/pymss_weights");
        File[] ys = dir.listFiles((d, n) -> n.toLowerCase(java.util.Locale.ROOT).endsWith(".yaml"));
        if (ys != null) {
            java.util.Arrays.sort(ys, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
            for (File f : ys) list.add(f.getName());
        }
        return list;
    }

    public void rememberSepYamlPair(String ckptName, String yamlName) {
        getPrefs().edit().putString("sep_yaml_for_" + ckptName, yamlName).apply();
    }

    public synchronized void startSeparation(String inputStoredName, JSONObject modelOpt, String modelTypeOverride, String format, String dispName) {
        if (sepBusy) { log("已有分离任务在运行"); return; }
        if (isBusy()) { log("其他主任务运行中：" + getBusyLabel() + "，请先完成或停止后再分离"); return; }
        File inFile = new File(new File(sharedDir, "inputs"), new File(inputStoredName).getName());
        final boolean isOnnxSep = modelOpt != null && "onnx".equals(modelOpt.optString("engine", "pymss"));
        String ckptName = modelOpt != null ? new File(modelOpt.optString("ckpt", "")).getName() : "";
        String yamlName = modelOpt != null ? new File(modelOpt.optString("yaml", "")).getName() : "";
        final String onnxSepName = modelOpt != null ? new File(modelOpt.optString("onnx", "")).getName() : "";
        File pyFile = new File(rootfs, isOnnxSep ? "opt/rvc/scripts/onnx_sep_tool.py" : "opt/rvc/scripts/separate_tool.py");
        File pyBin = new File(rootfs, "opt/conda/envs/rvc/bin/python");
        if (!inFile.isFile()) { sepStatus = "分离失败：找不到所选输入音频，请重新选择音频。"; log(sepStatus); notifyChanged(); return; }
        if (isOnnxSep) {
            if (onnxSepName.isEmpty() || !new File(getOnnxSepModelsDir(), onnxSepName).isFile()) {
                sepStatus = "分离失败：ONNX 分离模型不存在，请先点「导入模型」导入 .onnx 分离模型。"; log(sepStatus); notifyChanged(); return;
            }
        } else {
            if (ckptName.isEmpty() || !new File(new File(rvcDir, "assets/pymss_weights"), ckptName).isFile()) {
                sepStatus = "分离失败：模型权重不存在，请先导入 .ckpt 权重或先完成离线初始化。"; log(sepStatus); notifyChanged(); return;
            }
            if (yamlName.isEmpty() || !new File(new File(rvcDir, "assets/pymss_weights"), yamlName).isFile()) {
                sepStatus = "分离失败：未配对 .yaml 配置。请为「" + ckptName + "」点「手动配对 .yaml」或先导入配套配置文件。"; log(sepStatus); notifyChanged(); return;
            }
        }
        if (!pyBin.isFile()) { sepStatus = "分离失败：离线 Python 环境尚未就绪，请先去「环境」页完成离线初始化。"; log(sepStatus); notifyChanged(); return; }

        syncRuntimeScripts();
        if (!pyFile.isFile()) { sepStatus = "分离失败：分离脚本未同步到环境（/opt/rvc/scripts/ 下脚本缺失）。"; log(sepStatus); notifyChanged(); return; }

        sepBusy = true;
        sepCancel = false;
        sepLastFiles = new ArrayList<>();
        sepStatus = "准备分离：" + dispName;
        final String jobName = "job_" + System.currentTimeMillis();
        final File hostOutDir = new File(sharedDir, "sep_outputs/" + jobName);
        hostOutDir.mkdirs();
        final String guestOut = "/mnt/rvc/sep_outputs/" + jobName;
        final String ckF = ckptName, yF = yamlName, inName = new File(inputStoredName).getName(), fmt = format;
        final String basePrefix;
        String stem = dispName == null ? "audio" : dispName.replaceAll("\\.[^.]+$", "");
        String clean = stem.replaceAll("[^0-9A-Za-z\\u4e00-\\u9fa5_-]", "_");
        basePrefix = (clean.isEmpty() ? "audio" : clean.length() > 32 ? clean.substring(0, 32) : clean);
        final String mt = (modelTypeOverride != null && !modelTypeOverride.trim().isEmpty()) ? modelTypeOverride
                : (modelOpt != null && !modelOpt.optString("modelType", "auto").isEmpty() ? modelOpt.optString("modelType", "auto") : "auto");
        final int overlap = modelOpt != null ? modelOpt.optInt("overlap", 0) : 0;
        final int batch = modelOpt != null ? modelOpt.optInt("batch", 1) : 1;
        final int th = getPrefs().getInt("threads", defaultThreads());
        acquireWake();
        notifyChanged();

        final double onnxSegSec = Double.parseDouble(getPrefs().getString("sepOnnxSegSec", "2"));
        final int onnxFirstThreads = Math.max(1, Math.min(th, 2));
        new Thread(() -> {
            Process p = null;
            int code = -1;
            String tail = "";
            try {
                int maxAttempts = isOnnxSep ? 2 : 1;
                for (int attempt = 0; attempt < maxAttempts; attempt++) {
                    if (sepCancel) { code = -2; break; }
                    StringBuilder tStr = new StringBuilder();
                    List<String> guest = new ArrayList<>();
                    if (isOnnxSep) {
                        boolean retryUltra = attempt > 0;
                        String fam = ("mdx".equals(modelTypeOverride) || "waveform".equals(modelTypeOverride)) ? modelTypeOverride : "auto";
                        int useThreads = retryUltra ? 1 : onnxFirstThreads;
                        double useSegSec = retryUltra ? Math.min(1.0, onnxSegSec > 0 ? onnxSegSec : 1.0) : onnxSegSec;
                        double useOverlap = retryUltra ? 0.15 : (overlap > 0 ? overlap : 0.25);
                        java.util.Collections.addAll(guest, "/opt/conda/envs/rvc/bin/python", "-u", "/opt/rvc/scripts/onnx_sep_tool.py",
                                "--input", "/mnt/rvc/inputs/" + inName,
                                "--onnx", "/mnt/rvc/onnx_sep_models/" + onnxSepName,
                                "--family", fam,
                                "--out-dir", guestOut,
                                "--format", fmt,
                                "--name-prefix", basePrefix,
                                "--overlap", String.valueOf(useOverlap),
                                "--threads", String.valueOf(useThreads),
                                "--seg-sec", String.valueOf(useSegSec),
                                "--graph-opt", "off",
                                "--low-mem", "1",
                                "--result-json", guestOut + "/result.json");
                        String msg = retryUltra
                            ? "首次运行被系统内存回收（137），自动切换【单线程 + 超低内存分段重试】…"
                            : ("开始低内存分段分离（" + useThreads + " 线程，分段 " + useSegSec + " 秒）…");
                        sepStatus = msg;
                        updateNotification(msg);
                        log(msg);
                        notifyChanged();
                    } else {
                        String weightsGuest = "/opt/rvc/RVC/assets/pymss_weights/";
                        java.util.Collections.addAll(guest, "/opt/conda/envs/rvc/bin/python", "-u", "/opt/rvc/scripts/separate_tool.py",
                                "--input", "/mnt/rvc/inputs/" + inName,
                                "--ckpt", weightsGuest + ckF,
                                "--yaml", weightsGuest + yF,
                                "--model-type", mt,
                                "--out-dir", guestOut,
                                "--format", fmt,
                                "--name-prefix", basePrefix,
                                "--overlap-size", String.valueOf(overlap),
                                "--batch-size", String.valueOf(batch),
                                "--threads", String.valueOf(th),
                                "--result-json", guestOut + "/result.json");
                    }
                    ProcessBuilder pb = new ProcessBuilder(buildProotArgs(guest, "/opt/rvc/RVC"));
                    pb.directory(hostOutDir);
                    pb.redirectErrorStream(true);
                    pb.environment().putAll(prootOuterEnv());
                    p = pb.start();
                    sepProcess = p;
                    if (!isOnnxSep) log("开始独立分离：模型=" + ckF + "，配置=" + yF);
                    long lastProgMs = 0;
                    try (BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
                        String line;
                        while ((line = br.readLine()) != null) {
                            final String ln = line.trim();
                            if (!ln.isEmpty()) {
                                log(ln);
                                tStr.append(ln).append('\n');
                                if (tStr.length() > 1600) tStr.delete(0, tStr.length() - 1200);
                                if (ln.startsWith("[分离]")) {
                                    sepStatus = ln;
                                    notifyChanged();
                                } else if (ln.startsWith("[ONNX分离] 进度")) {
                                    sepStatus = ln;
                                    long nowMs = System.currentTimeMillis();
                                    if (nowMs - lastProgMs > 2500) { lastProgMs = nowMs; updateNotification(ln); }
                                    notifyChanged();
                                }
                            }
                        }
                    }
                    code = p.waitFor();
                    tail = tStr.toString();
                    sepProcess = null;
                    if (sepCancel) { code = -2; break; }
                    if (!(isOnnxSep && code == 137 && attempt == 0)) break;
                    // Clean partial temp files before retry attempt
                    try {
                        for (File tmpf : hostOutDir.listFiles()) {
                            if (tmpf.getName().startsWith(".wf_") || tmpf.getName().startsWith(".mdx_") || tmpf.getName().startsWith(".tmp_") || tmpf.getName().startsWith(".in_decoded")) tmpf.delete();
                        }
                    } catch (Throwable ignored) {}
                }
            } catch (Throwable t) {
                log("分离异常：" + t.getMessage());
                tail = String.valueOf(t.getMessage());
            } finally {
                sepProcess = null;
            }
            sepBusy = false;
            try { releaseWake(); } catch (Throwable ignored) {}
            if (sepCancel) {
                sepStatus = "已取消分离（已生成的临时文件保留在分离输出目录）。";
            } else if (code == 0) {
                List<String> files = new ArrayList<>();
                JSONObject rj = readJsonFile(new File(hostOutDir, "result.json"));
                JSONArray tracks = rj != null ? rj.optJSONArray("tracks") : null;
                if (tracks != null) {
                    for (int i = 0; i < tracks.length(); i++) {
                        JSONObject t = tracks.optJSONObject(i);
                        if (t == null) continue;
                        File f = new File(hostOutDir, t.optString("fileName", ""));
                        if (f.isFile()) files.add(f.getAbsolutePath());
                    }
                }
                sepLastFiles = files;
                sepLastJobDir = hostOutDir.getAbsolutePath();
                getPrefs().edit().putString("sepLastDir", sepLastJobDir).apply();
                if (files.isEmpty()) {
                    sepStatus = "分离进程结束，但未找到生成的音轨文件，请查看日志。";
                } else {
                    sepStatus = "分离完成！共 " + files.size() + " 个音轨（用时见上方日志）。可逐个试听或保存，也可一键全部存到 Music/RVCMobile。";
                }
            } else if (code == 137) {
                StringBuilder cleanMsg = new StringBuilder();
                for (String l : tail.split("\n")) {
                    if (l.contains("libmpg123") || l.contains("skip_junk")) continue;
                    if (!l.trim().isEmpty()) cleanMsg.append(l.trim()).append(" ");
                }
                sepStatus = "分离失败（退出码 137 = 运行内存不足被系统回收）：已尝试自动单线程低内存重试仍超限。可在「分离」页把分段时长改为 1秒 再试，或先清理手机后台大内存应用后重跑。"
                        + (cleanMsg.length() > 0 ? "\n最后日志：" + cleanMsg.substring(Math.max(0, cleanMsg.length() - 180)) : "");
            } else {
                StringBuilder cleanMsg = new StringBuilder();
                for (String l : tail.split("\n")) {
                    if (l.contains("libmpg123") || l.contains("skip_junk")) continue;
                    if (!l.trim().isEmpty()) cleanMsg.append(l.trim()).append(" ");
                }
                String lastLine = cleanMsg.toString().trim();
                if (lastLine.length() > 260) lastLine = lastLine.substring(lastLine.length() - 260);
                sepStatus = "分离失败（退出码 " + code + "）：" + lastLine;
            }
            updateNotification(sepStatus);
            log(sepStatus);
            notifyChanged();
        }, "rvc-separate").start();
    }

    public void cancelSeparation() {
        if (!sepBusy) return;
        sepCancel = true;
        sepStatus = "正在取消分离…";
        Process p = sepProcess;
        if (p != null) killProcessTree(p);
        notifyChanged();
    }

    public String copyUriToSharedInputs(Uri uri, String prefix) throws Exception {
        File inputsDir = new File(sharedDir, "inputs");
        inputsDir.mkdirs();
        String disp = queryDisplayName(uri);
        String name = prefix + "_" + System.currentTimeMillis() + "_" + safeName(disp);
        File dst = new File(inputsDir, name);
        try (InputStream in = getContentResolver().openInputStream(uri); OutputStream out = new FileOutputStream(dst)) {
            if (in == null) throw new IOException("无法读取音频文件");
            copyStream(in, out);
        }
        return name;
    }

    public List<JSONObject> listCoverHistory() {
        List<JSONObject> list = new ArrayList<>();
        File outRoot = new File(sharedDir, "outputs");
        File[] dirs = outRoot.listFiles((d, n) -> n.startsWith("job_") && new File(d, n).isDirectory());
        if (dirs == null) return list;
        java.util.Arrays.sort(dirs, (a, b) -> Long.compare(b.lastModified(), a.lastModified()));
        for (File d : dirs) {
            try {
                JSONObject meta = readJsonFile(new File(d, "job_meta.json"));
                String fmt = meta != null ? meta.optString("format", "wav") : "wav";
                File outF = new File(d, "ai_cover." + fmt);
                File vocalF = new File(d, "converted_vocal.wav");
                File accF = new File(d, "original_accompaniment.wav");
                if (!accF.isFile()) accF = new File(d, "used_accompaniment.wav");
                File segDir = new File(d, "segments");
                File[] segs = segDir.isDirectory() ? segDir.listFiles((dd, n) -> n.startsWith("seg_") && n.endsWith(".wav")) : null;
                JSONObject o = new JSONObject();
                String jobId = d.getName();
                o.put("jobId", jobId);
                o.put("dir", d.getAbsolutePath());
                o.put("segDir", segDir.getAbsolutePath());
                o.put("segCount", segs != null ? segs.length : 0);
                o.put("finished", outF.isFile());
                o.put("outPath", outF.isFile() ? outF.getAbsolutePath() : "");
                o.put("vocalPath", vocalF.isFile() ? vocalF.getAbsolutePath() : "");
                o.put("accompPath", accF.isFile() ? accF.getAbsolutePath() : "");
                o.put("hasMeta", meta != null);
                o.put("audioName", meta != null ? meta.optString("audioName", jobId) : jobId);
                o.put("model", meta != null ? meta.optString("model", "") : "");
                o.put("pitch", meta != null ? meta.optInt("pitch", 0) : 0);
                o.put("segSec", meta != null ? meta.optInt("segSec", 15) : 15);
                o.put("skipSeparation", meta != null && meta.optBoolean("skipSeparation", false));
                o.put("startTime", meta != null ? meta.optLong("startTime", d.lastModified()) : d.lastModified());
                list.add(o);
            } catch (Throwable ignored) {}
        }
        java.util.Collections.sort(list, (a, b) -> Long.compare(b.optLong("startTime", 0), a.optLong("startTime", 0)));
        return list;
    }

    public void resumeCoverJob(String jobId) {
        if (jobId == null || !jobId.matches("job_[0-9]+")) { log("非法的历史任务 ID"); return; }
        File d = new File(sharedDir, "outputs/" + jobId);
        JSONObject m = readJsonFile(new File(d, "job_meta.json"));
        if (m == null) {
            log("该任务来自旧版本，未保存完整参数，无法一键续推。请重新选择同一音频与参数点开始，已算分段仍会命中缓存。");
            return;
        }
        Map<String, Object> p = new HashMap<>();
        p.put("resumeJobId", jobId);
        p.put("hostInputPath", m.optString("hostInputPath", ""));
        p.put("audioName", m.optString("audioName", "audio"));
        p.put("model", m.optString("model", ""));
        p.put("pitch", m.optInt("pitch", 0));
        p.put("indexRate", (float) m.optDouble("indexRate", 0.3));
        p.put("rmsMix", (float) m.optDouble("rmsMix", 1.0));
        p.put("protect", (float) m.optDouble("protect", 0.33));
        p.put("vocalGain", (float) m.optDouble("vocalGain", 1.0));
        p.put("accompGain", (float) m.optDouble("accompGain", 0.85));
        p.put("format", m.optString("format", "wav"));
        p.put("skipSeparation", m.optBoolean("skipSeparation", false));
        p.put("segSec", m.optInt("segSec", 15));
        p.put("synthBackend", m.optString("synthBackend", "pytorch"));
        startCover(p);
    }

    public boolean deleteCoverJob(String jobId) {
        if (jobId == null || !jobId.matches("job_[0-9]+")) return false;
        File d = new File(sharedDir, "outputs/" + jobId);
        try {
            File cf = new File(d, "cache_dir_name.txt");
            if (cf.isFile()) {
                String cn = readSmallText(cf).trim();
                if (cn.matches("[A-Za-z0-9]+")) deleteTreeQuietly(new File(outCacheRoot(), cn));
            }
            deleteTreeQuietly(d);
            String lastOut = getPrefs().getString("lastOutput", "");
            if (!lastOut.isEmpty() && lastOut.startsWith(d.getAbsolutePath() + File.separator)) {
                getPrefs().edit().remove("lastOutput").apply();
            }
            return !d.exists();
        } catch (Throwable t) { log("删除历史失败：" + t.getMessage()); return false; }
    }

    private File outCacheRoot() { return new File(sharedDir, "outputs/.seg_cache"); }

    private static void deleteTreeQuietly(File f) {
        if (f == null || !f.exists()) return;
        if (f.isDirectory()) {
            File[] kids = f.listFiles();
            if (kids != null) for (File k : kids) deleteTreeQuietly(k);
        }
        try { f.delete(); } catch (Throwable ignored) {}
    }

    public boolean isBusy() { return busy; }
    public String getBusyLabel() { return busyLabel; }

    private void killProcessTree(Process p) {
        try {
            int pid = (int) p.pid();
            if (pid > 0) Os.kill(-pid, 9);
        } catch (Throwable ignored) {}
        try { p.destroy(); } catch (Throwable ignored) {}
        try {
            if (!p.waitFor(5, java.util.concurrent.TimeUnit.SECONDS)) p.destroyForcibly();
        } catch (Throwable t) { try { p.destroyForcibly(); } catch (Throwable ignored) {} }
    }

    public File[] listVoiceModels() {
        File dir = new File(rvcDir, "assets/weights");
        File[] fs = dir.listFiles((d, n) -> n.toLowerCase(Locale.ROOT).endsWith(".pth"));
        return fs == null ? new File[0] : fs;
    }

    public File[] listIndices() {
        File dir = new File(rvcDir, "assets/indices");
        File[] fs = dir.listFiles((d, n) -> n.toLowerCase(Locale.ROOT).endsWith(".index"));
        return fs == null ? new File[0] : fs;
    }

    private static class ExtractOutcome {
        File tmpRoot;
        File outDir;
        String via;
        ExtractOutcome(File t, File o, String v) { tmpRoot = t; outDir = o; via = v; }
    }

    /** Copies archive Uri to private cache and extracts with proot-sandboxed 7zz first, falling back to direct exec. */
    private ExtractOutcome extractArchiveToTemp(Uri uri, String safeArchiveName) throws Exception {
        File tmpRoot = new File(getCacheDir(), "arc_imp_" + System.currentTimeMillis() + "_" + (System.nanoTime() % 100000));
        if (!tmpRoot.mkdirs()) throw new IOException("无法创建临时解压目录");
        boolean handedOver = false;
        try {
            File src = new File(tmpRoot, safeArchiveName);
            try (InputStream in = getContentResolver().openInputStream(uri)) {
                if (in == null) throw new IOException("无法读取所选压缩包");
                copyToFile(in, src);
            }
            File sevenZip = sevenZipBinary();
            String firstErr = null;

            // Attempt 1: run 7zz inside proot so guest syscalls are ptrace-emulated (avoids ColorOS seccomp SIGSYS).
            if (new File(rootfs, "usr/bin/env").isFile()) {
                File out1 = new File(tmpRoot, "x1");
                try {
                    log("正在 proot 沙箱内解压「" + safeArchiveName + "」（内置 7-Zip）…");
                    ArchiveExtractor.extractToDir(sevenZip, src, out1, prootRunnerFor(tmpRoot, sevenZip));
                    handedOver = true;
                    return new ExtractOutcome(tmpRoot, out1, "proot 沙箱");
                } catch (Throwable e1) {
                    firstErr = e1.getMessage();
                    log("proot 沙箱内解压未成功（" + firstErr + "），自动尝试直接运行 7-Zip…");
                    ArchiveExtractor.deleteTreeQuietly(out1);
                }
            }

            // Attempt 2: direct native execution (works on devices without strict seccomp on child exec).
            File out2 = new File(tmpRoot, "x2");
            try {
                log("正在使用内置 7-Zip 引擎解压「" + safeArchiveName + "」…");
                ArchiveExtractor.extractToDir(sevenZip, src, out2, ArchiveExtractor.localRunner(sevenZip));
                handedOver = true;
                return new ExtractOutcome(tmpRoot, out2, "直接运行");
            } catch (Throwable e2) {
                ArchiveExtractor.deleteTreeQuietly(out2);
                if (firstErr != null) {
                    throw new IOException("压缩包解压失败（proot 沙箱与直接运行均试过）。\n· 沙箱方式：" + firstErr + "\n· 直接方式：" + e2.getMessage()
                            + "\n若反复失败可先把包内文件解压为 .pth/.index 散文件再导入。");
                }
                throw e2;
            }
        } finally {
            if (!handedOver) ArchiveExtractor.deleteTreeQuietly(tmpRoot);
        }
    }

    /** Runner that executes lib7zz.so inside proot, binding the archive's private temp dir at /arc_imp. */
    private ArchiveExtractor.Runner prootRunnerFor(final File tmpRoot, final File sevenZip) {
        return new ArchiveExtractor.Runner() {
            @Override public void run(List<String> sevenZipArgs, long timeoutSec) throws IOException {
              try {
                String hostRoot = tmpRoot.getCanonicalPath();
                String guestRoot = "/arc_imp";
                // Guest binary path MUST NOT contain '=' (Android nativeLibraryDir has /data/app/~~xxx==/...==/ paths,
                // which /usr/bin/env mistakes for VAR=VALUE assignments). Bind lib7zz.so to a clean path inside proot.
                String guestBin = new File(rootfs, "usr/local/bin").isDirectory() ? "/usr/local/bin/7zz_imp" : "/usr/bin/7zz_imp";
                List<String> guest = new ArrayList<>();
                guest.add(guestBin);
                for (String arg : sevenZipArgs) guest.add(arg.replace(hostRoot, guestRoot));
                List<String> full = new ArrayList<>(buildProotArgs(guest, "/tmp"));
                int idx = full.indexOf("/usr/bin/env");
                List<String> bindArgs = java.util.Arrays.asList("-b", hostRoot + ":" + guestRoot, "-b", sevenZip.getAbsolutePath() + ":" + guestBin);
                if (idx > 0) full.addAll(idx, bindArgs);
                else full.addAll(bindArgs);
                ArchiveExtractor.execAndWait(full, prootOuterEnv(), null, timeoutSec);
              } catch (IOException ioe) { throw ioe; }
                catch (Exception e) { throw new IOException("proot 启动解压失败：" + e.getMessage(), e); }
            }
        };
    }

    private boolean importZipModelsViaJava(Uri uri, StringBuilder sb, String kind) {
        try (InputStream raw = getContentResolver().openInputStream(uri); ZipInputStream z = new ZipInputStream(raw)) {
            if (raw == null) return false;
            ZipEntry e; int count = 0;
            while ((e = z.getNextEntry()) != null) {
                if (e.isDirectory()) continue;
                String entryPath = e.getName().replace('\\', '/');
                if (entryPath.startsWith("__MACOSX/") || entryPath.contains("/__MACOSX/")) continue;
                String base = new File(entryPath).getName();
                if (base.startsWith(".")) continue;
                String bl = base.toLowerCase(Locale.ROOT);
                File destDir = importDestDirFor(bl, kind);
                if (destDir != null) {
                    destDir.mkdirs();
                    File outF = new File(destDir, safeName(base));
                    copyToFile(z, outF);
                    afterImportPlaced(outF, kind);
                    count++;
                }
            }
            if (count > 0) {
                sb.append("已从 ZIP 导入 ").append(count).append(" 个模型/索引/权重文件");
                return true;
            }
            return false;
        } catch (Throwable t) {
            log("Java ZIP 解压未命中或失败（" + t.getMessage() + "），转用 7-Zip 多格式引擎尝试…");
            return false;
        }
    }

    /** Imports .pth/.index/.ckpt/.yaml/.th/.onnx/.json directly or from archives, routed by kind ("voice"/"sep"/"auto"). */
    public String importUri(Uri uri, String fallbackName) throws Exception {
        return importUri(uri, fallbackName, "auto");
    }

    /**
     * kind = "voice": .onnx stored into voice onnx_models/ (AI cover + realtime mode A)
     * kind = "sep":   .onnx and .yaml/.json configs stored into onnx_sep_models/ (also mirrored to pymss_weights for yaml)
     * kind = "auto":  .onnx defaults to voice onnx_models/ (legacy entry point behavior)
     */
    public String importUri(Uri uri, String fallbackName, String kind) throws Exception {
        String k = kind == null ? "auto" : kind;
        String name = fallbackName;
        if (name == null || name.isEmpty()) name = queryDisplayName(uri);
        name = safeName(name);
        String lower = name.toLowerCase(Locale.ROOT);
        StringBuilder sb = new StringBuilder();
        if (lower.endsWith(".zip")) {
            if (importZipModelsViaJava(uri, sb, k)) {
                log(sb.toString());
                notifyChanged();
                return sb.toString();
            }
        }
        if (ArchiveExtractor.isArchiveName(lower)) {
            ExtractOutcome oc = extractArchiveToTemp(uri, name);
            try {
                List<File> found = new ArrayList<>();
                collectRegularFiles(oc.outDir, found, 0);
                int count = 0;
                for (File f : found) {
                    String bn = f.getName();
                    if (bn.startsWith(".")) continue;
                    String bl = bn.toLowerCase(Locale.ROOT);
                    File destDir = importDestDirFor(bl, k);
                    if (destDir != null) {
                        destDir.mkdirs();
                        File outF = new File(destDir, safeName(bn));
                        copyToFile(new FileInputStream(f), outF);
                        afterImportPlaced(outF, k);
                        count++;
                    }
                }
                if (count == 0) throw new IOException("压缩包解压成功（" + oc.via + "），但里面没有找到 .pth / .index / .ckpt / .yaml / .onnx 等模型文件");
                sb.append("已从压缩包「").append(name).append("」导入 ").append(count).append(" 个模型/配置/索引文件（").append(oc.via).append("解压，自动分类放入对应目录）");
            } finally {
                if (oc.tmpRoot != null) ArchiveExtractor.deleteTreeQuietly(oc.tmpRoot);
            }
        } else {
            File destDir = importDestDirFor(lower, k);
            if (destDir == null) {
                throw new IOException("不支持的文件类型：" + name + "（支持 .pth / .index / .ckpt / .th / .yaml / .onnx / .json 单文件，或包含它们的 .7z / .zip / .rar / .tar 等压缩包）");
            }
            destDir.mkdirs();
            File outF = new File(destDir, name);
            try (InputStream in = getContentResolver().openInputStream(uri)) {
                if (in == null) throw new IOException("无法读取所选文件");
                copyToFile(in, outF);
            }
            afterImportPlaced(outF, k);
            sb.append("已导入：").append(outF.getName()).append("（").append(outF.length() / 1048576).append(" MB）→ ").append(outF.getParentFile().getName());
        }
        log(sb.toString());
        notifyChanged();
        return sb.toString();
    }

    private File importDestDirFor(String bl, String kind) {
        boolean sep = "sep".equals(kind);
        if (bl.endsWith(".pth")) return new File(rvcDir, "assets/weights");
        if (bl.endsWith(".index")) return new File(rvcDir, "assets/indices");
        if (bl.endsWith(".ckpt") || bl.endsWith(".th")) return new File(rvcDir, "assets/pymss_weights");
        if (bl.endsWith(".onnx")) return sep ? getOnnxSepModelsDir() : getOnnxModelsDir();
        if (bl.endsWith(".yaml") || bl.endsWith(".yml")) return sep ? getOnnxSepModelsDir() : new File(rvcDir, "assets/pymss_weights");
        if (bl.endsWith(".json")) return sep ? getOnnxSepModelsDir() : getOnnxModelsDir();
        return null;
    }

    /** Post-placement: mirror sep yaml configs for both PyMSS & ONNX; mark voice ONNX as external so .pth hash re-export never overwrites it. */
    private void afterImportPlaced(File outF, String kind) {
        try {
            String bn = outF.getName();
            String bl = bn.toLowerCase(Locale.ROOT);
            boolean sep = "sep".equals(kind);
            if (bl.endsWith(".yaml") || bl.endsWith(".yml")) {
                if (sep) {
                    File mirror = new File(new File(rvcDir, "assets/pymss_weights"), bn);
                    if (!mirror.exists()) copyLocalFile(outF, mirror);
                } else {
                    File mirror = new File(getOnnxSepModelsDir(), bn);
                    if (!mirror.exists()) copyLocalFile(outF, mirror);
                }
            }
            if (bl.endsWith(".onnx") && outF.getParentFile().getCanonicalPath().equals(getOnnxModelsDir().getCanonicalPath())) {
                File side = new File(outF.getAbsolutePath() + ".json");
                if (!side.isFile()) {
                    JSONObject m = new JSONObject();
                    m.put("imported_external", true);
                    m.put("source", "external_import");
                    writeSmallText(side, m.toString());
                } else {
                    try {
                        JSONObject m = new JSONObject(readFileText(side));
                        m.put("imported_external", true);
                        writeSmallText(side, m.toString());
                    } catch (Throwable ignored) {}
                }
            }
        } catch (Throwable t) {
            log("写入 ONNX 外部导入标记时跳过：" + t.getMessage());
        }
    }

    private void copyLocalFile(File src, File dst) throws IOException {
        try (InputStream in = new FileInputStream(src)) { copyToFile(in, dst); }
    }

    private String readFileText(File f) throws IOException {
        try (InputStream in = new FileInputStream(f)) {
            java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
            byte[] b = new byte[8192]; int n;
            while ((n = in.read(b)) > 0) bos.write(b, 0, n);
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        }
    }

    private File sevenZipBinary() throws IOException {
        File f = nativeFile("lib7zz.so");
        if (!f.isFile() || f.length() < 100000) {
            throw new IOException("内置 7-Zip 解压引擎（lib7zz.so）不存在，请重新安装完整应用包");
        }
        if (!f.canExecute()) {
            try { f.setExecutable(true); } catch (Throwable ignored) {}
        }
        return f;
    }

    private static void collectRegularFiles(File dir, List<File> out, int depth) {
        if (dir == null || depth > 32) return;
        File[] kids = dir.listFiles();
        if (kids == null) return;
        for (File k : kids) {
            if ("__MACOSX".equals(k.getName())) continue;
            if (k.isDirectory()) collectRegularFiles(k, out, depth + 1);
            else out.add(k);
        }
    }

    public String queryDisplayName(Uri uri) {
        try (android.database.Cursor c = getContentResolver().query(uri, new String[]{"_display_name"}, null, null, null)) {
            if (c != null && c.moveToFirst()) return c.getString(0);
        } catch (Throwable ignored) {}
        String last = uri.getLastPathSegment();
        return last != null ? last : "model.pth";
    }

    private static String safeName(String n) {
        String base = new File(n == null ? "file" : n).getName();
        return base.replaceAll("[\\r\\n/\\\\]", "_");
    }

    private void copyToFile(InputStream in, File outF) throws IOException {
        try (OutputStream out = new FileOutputStream(outF)) { copyStream(in, out); }
    }

    private static void copyStream(InputStream in, OutputStream out) throws IOException {
        byte[] b = new byte[128 * 1024];
        int n;
        while ((n = in.read(b)) > 0) out.write(b, 0, n);
        out.flush();
    }

    private String readSmallText(File f) throws IOException {
        try (InputStream in = new FileInputStream(f)) {
            byte[] b = new byte[(int) Math.min(4096, f.length())];
            int n = in.read(b);
            return n > 0 ? new String(b, 0, n, StandardCharsets.UTF_8).trim() : "";
        }
    }

    private void writeSmallText(File f, String s) throws IOException {
        try (FileOutputStream out = new FileOutputStream(f)) { out.write(s.getBytes(StandardCharsets.UTF_8)); }
    }

    public int defaultThreads() {
        int cores = Runtime.getRuntime().availableProcessors();
        return Math.max(4, Math.min(12, cores));
    }

    /** Copies bundled Python pipeline scripts from APK assets into rootfs so thin updates refresh scripts too. */
    public void syncRuntimeScripts() {
        String[] names = {"cover_pipeline.py", "cover_separate_step.py", "rvc_cli_threaded.py", "onnx_synth_common.py", "export_onnx_synth.py", "realtime_voice_server.py", "export_hubert_onnx.py", "training_runner.py", "train_official_entry.py", "separate_tool.py", "onnx_sep_tool.py"};
        File dir = new File(rootfs, "opt/rvc/scripts");
        dir.mkdirs();
        byte[] buf = new byte[16384];
        for (String n : names) {
            try (InputStream in = getAssets().open("runtime/" + n); OutputStream out = new FileOutputStream(new File(dir, n))) {
                int k;
                while ((k = in.read(buf)) > 0) out.write(buf, 0, k);
                new File(dir, n).setExecutable(true, false);
            } catch (Throwable ignored) {}
        }
        deleteQuietly(new File(dir, "__pycache__"));
        // One-time migration at v1.0.10: speed/FTZ/diag hooks are now built-in; discard old speed1 overlay
        // so it cannot overwrite segment preview + resume scripts.
        if (getPrefs().getInt("scriptSyncVer", 0) < 11) {
            deleteQuietly(new File(getFilesDir(), "patch_overlay/opt/rvc/scripts"));
            getPrefs().edit().putInt("scriptSyncVer", 11).apply();
        }
        // v1.0.34: one-time cleanup of stale overlay separation scripts so a newer APK's fixed scripts are not overwritten by old hot-update files.
        if (getPrefs().getInt("scriptBundleRev", 0) < 35) {
            File ovDir = new File(getFilesDir(), "patch_overlay/opt/rvc/scripts");
            deleteQuietly(new File(ovDir, "separate_tool.py"));
            deleteQuietly(new File(ovDir, "onnx_sep_tool.py"));
            deleteQuietly(new File(ovDir, "cover_separate_step.py"));
            getPrefs().edit().putInt("scriptBundleRev", 35).apply();
        }
        applyScriptOverlay(new File(getFilesDir(), "patch_overlay/opt/rvc/scripts"), dir);
        // Keep official pipeline.py synced with configurable low_vram segment duration (reads RVC_LOW_VRAM_SEG_SEC).
        if (hasAsset("runtime/pipeline.py")) {
            try {
                File pt = new File(rootfs, "opt/rvc/RVC/infer/vc/pipeline.py");
                File ptmp = new File(pt.getParentFile(), "pipeline.patchpart");
                try (InputStream in = getAssets().open("runtime/pipeline.py"); OutputStream out = new FileOutputStream(ptmp)) {
                    int k;
                    while ((k = in.read(buf)) > 0) out.write(buf, 0, k);
                }
                Files.move(ptmp.toPath(), pt.toPath(), StandardCopyOption.REPLACE_EXISTING);
                File pyc = new File(pt.getParentFile(), "__pycache__/pipeline.cpython-312.pyc");
                if (pyc.exists()) pyc.delete();
            } catch (Throwable ignored) {}
        }
    }

    private void deleteQuietly(File f) {
        if (f == null || !f.exists()) return;
        if (f.isDirectory()) { File[] ks = f.listFiles(); if (ks != null) for (File k : ks) deleteQuietly(k); }
        f.delete();
    }

    private void applyScriptOverlay(File from, File to) {
        if (from == null || !from.exists()) return;
        if (from.isDirectory()) {
            to.mkdirs();
            File[] kids = from.listFiles();
            if (kids != null) for (File k : kids) applyScriptOverlay(k, new File(to, k.getName()));
            return;
        }
        try (InputStream in = new java.io.FileInputStream(from); OutputStream out = new FileOutputStream(to)) {
            byte[] b = new byte[16384]; int k;
            while ((k = in.read(b)) > 0) out.write(b, 0, k);
            to.setExecutable(true, false);
        } catch (Throwable ignored) {}
    }

    // --- ONNX synthesizer conversion & host QNN/NNAPI bridge management ---
    public OrtBridge getOrtBridge() {
        if (ortBridge == null) {
            synchronized (this) {
                if (ortBridge == null) {
                    ortBridge = new OrtBridge(this, new OrtBridge.Logger() {
                        @Override public void onLog(String line) { log(line); }
                    });
                }
            }
        }
        return ortBridge;
    }

    /** Real host path of an imported separation input audio file (under sharedDir/inputs, bound to guest /mnt/rvc/inputs). */
    public File getInputAudioFile(String storedName) {
        return new File(new File(sharedDir, "inputs"), safeName(storedName == null ? "" : storedName));
    }

    public File getOnnxModelsDir() {
        File d = new File(sharedDir, "onnx_models");
        d.mkdirs();
        return d;
    }

    public File[] listOnnxModels() {
        File[] fs = getOnnxModelsDir().listFiles((d, n) -> n.toLowerCase(Locale.ROOT).endsWith(".onnx"));
        return fs == null ? new File[0] : fs;
    }

    public File getOnnxSepModelsDir() {
        File d = new File(sharedDir, "onnx_sep_models");
        d.mkdirs();
        return d;
    }

    /** Voice timbre .onnx models for cover and realtime mode A (excludes hubert_ encoders). */
    public List<String> listOnnxVoiceModels() {
        List<String> out = new ArrayList<>();
        File[] fs = getOnnxModelsDir().listFiles((d, n) -> n.toLowerCase(Locale.ROOT).endsWith(".onnx") && !n.startsWith("hubert_"));
        if (fs != null) {
            java.util.Arrays.sort(fs, (a, b) -> a.getName().compareToIgnoreCase(b.getName()));
            for (File f : fs) out.add(f.getName());
        }
        return out;
    }

    public File onnxFileForPthName(String pthName) {
        String base = pthName == null ? "model" : pthName;
        if (base.toLowerCase(Locale.ROOT).endsWith(".pth")) base = base.substring(0, base.length() - 4);
        base = safeName(base);
        return new File(getOnnxModelsDir(), base + ".onnx");
    }

    public boolean isOnnxExportRunning() { return onnxExportRunning; }

    public void exportOnnxModelAsync(String pthName) {
        synchronized (taskLock) {
            if (onnxExportRunning) { log("已有一个 ONNX 转换任务正在运行，请稍候"); return; }
            onnxExportRunning = true;
        }
        new Thread(() -> {
            try {
                if (!areBundlesExtracted()) throw new IOException("请先完成离线环境初始化");
                syncRuntimeScripts();
                ensureOnnxModelForPth(pthName);
            } catch (Throwable t) {
                log("ONNX 转换失败：" + t.getMessage());
            } finally {
                onnxExportRunning = false;
                notifyChanged();
            }
        }, "onnx-export").start();
    }

    /** Runs export_onnx_synth.py synchronously in proot (Python skips re-export if .pth SHA-256 matches sidecar). */
    public File ensureOnnxModelForPth(String pthName) throws Exception {
        if (pthName == null || pthName.isEmpty()) throw new IOException("未指定音色模型");
        syncRuntimeScripts();
        File pthHost = new File(new File(rvcDir, "assets/weights"), pthName);
        if (!pthHost.isFile()) {
            // Also support if pthName is just a basename somewhere in weights dir.
            File[] found = new File(rvcDir, "assets/weights").listFiles((d, n) -> n.equals(pthName));
            if (found != null && found.length > 0) pthHost = found[0];
        }
        if (!pthHost.isFile()) throw new IOException("音色模型 .pth 不存在：" + pthName);
        File outHost = onnxFileForPthName(pthName);
        File outDir = getOnnxModelsDir();
        outDir.mkdirs();
        String onnxGuest = "/mnt/rvc/onnx_models/" + outHost.getName();
        List<String> guest = new ArrayList<>();
        guest.add("/opt/conda/envs/rvc/bin/python"); guest.add("-u");
        guest.add("/opt/rvc/scripts/export_onnx_synth.py");
        guest.add("--pth"); guest.add("/opt/rvc/RVC/assets/weights/" + pthHost.getName());
        guest.add("--out"); guest.add(onnxGuest);
        ProcessBuilder pb = new ProcessBuilder(buildProotArgs(guest, "/opt/rvc/RVC"));
        pb.environment().putAll(prootOuterEnv());
        pb.redirectErrorStream(true);
        Process p = pb.start();
        onnxExportProcess = p;
        try {
            BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8));
            String line;
            while ((line = br.readLine()) != null) {
                log(line);
            }
            int code = p.waitFor();
            if (code != 0 || !outHost.isFile()) throw new IOException("ONNX 转换进程退出码 " + code + "，请查看上方日志");
            return outHost;
        } finally {
            onnxExportProcess = null;
        }
    }

    /** Exports HuBERT v1/v2 ONNX via proot script (script checks hash sidecar and skips if unchanged). */
    public File ensureHubertOnnxModel(String version) throws Exception {
        String ver = "v1".equals(version) ? "v1" : "v2";
        syncRuntimeScripts();
        File outHost = new File(getOnnxModelsDir(), "hubert_" + ver + ".onnx");
        List<String> guest = new ArrayList<>();
        guest.add("/opt/conda/envs/rvc/bin/python"); guest.add("-u");
        guest.add("/opt/rvc/scripts/export_hubert_onnx.py");
        guest.add("--version"); guest.add(ver);
        guest.add("--out"); guest.add("/mnt/rvc/onnx_models/hubert_" + ver + ".onnx");
        ProcessBuilder pb = new ProcessBuilder(buildProotArgs(guest, "/opt/rvc/RVC"));
        pb.environment().putAll(prootOuterEnv());
        pb.redirectErrorStream(true);
        Process p = pb.start();
        onnxExportProcess = p;
        try {
            BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8));
            String line;
            while ((line = br.readLine()) != null) log(line);
            int code = p.waitFor();
            if (code != 0 || !outHost.isFile()) throw new IOException("HuBERT ONNX 导出失败（退出码 " + code + "）");
            return outHost;
        } finally {
            onnxExportProcess = null;
        }
    }

    // --- Official full-feature model training orchestration ---
    public volatile String trainStageText = "";
    public volatile String trainProgressText = "";
    public volatile String trainLossText = "";
    public volatile long trainStartMs = 0;

    public static String cleanExpName(String s) {
        if (s == null) return "exp1";
        String c = s.trim().replaceAll("[^A-Za-z0-9_.\u4e00-\u9fff-]", "");
        if (c.isEmpty() || ".".equals(c) || "..".equals(c)) c = "exp1";
        if (c.length() > 48) c = c.substring(0, 48);
        return c;
    }

    public File getTrainingInputsDir(String expName) {
        return new File(sharedDir, "training_inputs/" + cleanExpName(expName));
    }

    private static boolean isTrainAudioName(String n) {
        String l = n.toLowerCase(Locale.ROOT);
        return l.endsWith(".wav") || l.endsWith(".mp3") || l.endsWith(".flac") || l.endsWith(".ogg")
            || l.endsWith(".m4a") || l.endsWith(".aac") || l.endsWith(".opus");
    }

    private static File uniqueChild(File dir, String name) {
        File f = new File(dir, name);
        if (!f.exists()) return f;
        String base = name, ext = "";
        int dot = name.lastIndexOf('.');
        if (dot > 0) { base = name.substring(0, dot); ext = name.substring(dot); }
        int i = 2;
        while (f.exists()) { f = new File(dir, base + "_" + (i++) + ext); }
        return f;
    }

    public String importTrainingUris(List<Uri> uris, String expName) throws Exception {
        File dir = getTrainingInputsDir(expName);
        dir.mkdirs();
        int added = 0;
        for (Uri u : uris) {
            if (u == null) continue;
            String disp = safeName(queryDisplayName(u));
            String lower = disp.toLowerCase(Locale.ROOT);
            if (ArchiveExtractor.isArchiveName(lower)) {
                int inArc = 0;
                ExtractOutcome oc = null;
                if (lower.endsWith(".zip")) {
                    try (InputStream raw = getContentResolver().openInputStream(u); ZipInputStream z = new ZipInputStream(raw)) {
                        if (raw != null) {
                            ZipEntry ze; int c0 = 0;
                            while ((ze = z.getNextEntry()) != null) {
                                if (ze.isDirectory()) continue;
                                String ep2 = ze.getName().replace('\\', '/');
                                if (ep2.startsWith("__MACOSX/") || ep2.contains("/__MACOSX/")) continue;
                                String b0 = safeName(new File(ep2).getName());
                                if (b0.startsWith(".") || !isTrainAudioName(b0)) continue;
                                File dst0 = uniqueChild(dir, b0);
                                try (OutputStream o0 = new FileOutputStream(dst0)) { copyStream(z, o0); }
                                c0++; inArc++; added++;
                            }
                            if (c0 > 0) log("训练素材 ZIP「" + disp + "」内提取了 " + c0 + " 个音频文件");
                        }
                    } catch (Throwable ignored) {}
                }
                if (inArc == 0) {
                    oc = extractArchiveToTemp(u, disp);
                    try {
                        List<File> found = new ArrayList<>();
                        collectRegularFiles(oc.outDir, found, 0);
                        for (File ef : found) {
                            String base = safeName(ef.getName());
                            if (base.startsWith(".") || !isTrainAudioName(base)) continue;
                            File dst = uniqueChild(dir, base);
                            copyToFile(new FileInputStream(ef), dst);
                            inArc++; added++;
                        }
                    } finally {
                        ArchiveExtractor.deleteTreeQuietly(oc.tmpRoot);
                    }
                    log("训练素材压缩包「" + disp + "」（" + oc.via + "）内提取了 " + inArc + " 个音频文件");
                }
            } else if (isTrainAudioName(lower)) {
                File dst = uniqueChild(dir, disp);
                try (InputStream in = getContentResolver().openInputStream(u); OutputStream out = new FileOutputStream(dst)) {
                    if (in == null) throw new IOException("无法读取音频：" + disp);
                    copyStream(in, out);
                }
                added++;
            } else {
                log("跳过非音频文件（支持 wav/mp3/flac/ogg/m4a/aac/opus，或含它们的 zip/7z/rar/tar 压缩包）：" + disp);
            }
        }
        String msg = "本次新增 " + added + " 个训练音频到「" + cleanExpName(expName) + "」素材目录。\n" + describeTrainingInputs(expName);
        log(msg.replace("\n", " "));
        notifyChanged();
        return msg;
    }

    public String clearTrainingInputs(String expName) {
        File dir = getTrainingInputsDir(expName);
        if (dir.exists()) deleteTreeQuietly(dir);
        dir.mkdirs();
        log("已清空实验「" + cleanExpName(expName) + "」的已导入训练素材（不影响 logs 下已切片的预处理与特征数据）");
        notifyChanged();
        return "已清空训练素材目录";
    }

    public String describeTrainingInputs(String expName) {
        File dir = getTrainingInputsDir(expName);
        File[] fs = dir.listFiles((d, n) -> isTrainAudioName(n));
        if (fs == null || fs.length == 0) return "当前已选训练素材：0 个文件";
        long bytes = 0;
        StringBuilder sb = new StringBuilder();
        sb.append("当前已选训练素材：").append(fs.length).append(" 个音频文件（");
        for (File f : fs) bytes += f.length();
        sb.append(String.format(Locale.CHINA, "%.1f MB）", bytes / 1048576.0));
        for (int i = 0; i < Math.min(fs.length, 10); i++) sb.append("\n• ").append(fs[i].getName());
        if (fs.length > 10) sb.append("\n… 其余 ").append(fs.length - 10).append(" 个略");
        return sb.toString();
    }

    public List<String> listTrainingExperiments() {
        File logs = new File(rvcDir, "logs");
        File[] dirs = logs.listFiles((d, n) -> d.isDirectory() && !n.endsWith("_norm_src") && !n.equals("mute")
            && (new File(d, "config.json").isFile() || new File(d, "filelist.txt").isFile() || new File(d, "0_gt_wavs").isDirectory()));
        List<String> out = new ArrayList<>();
        if (dirs != null) {
            java.util.Arrays.sort(dirs, (a, b) -> a.getName().compareTo(b.getName()));
            for (File d : dirs) out.add(d.getName());
        }
        return out;
    }

    public String describeExperiment(String expName) {
        String clean = cleanExpName(expName);
        File d = new File(rvcDir, "logs/" + clean);
        if (!d.isDirectory()) return "本地 logs 下暂无实验「" + clean + "」";
        File[] wavs = new File(d, "0_gt_wavs").listFiles((x, n) -> n.toLowerCase(Locale.ROOT).endsWith(".wav"));
        int nWav = wavs == null ? 0 : wavs.length;
        int nFea = 0;
        for (String sub : new String[]{"3_feature768", "3_feature256"}) {
            File[] fs = new File(d, sub).listFiles((x, n) -> n.endsWith(".npy") && !n.startsWith("mute"));
            if (fs != null && fs.length > nFea) nFea = fs.length;
        }
        File[] gs = d.listFiles((x, n) -> n.startsWith("G_") && n.endsWith(".pth"));
        StringBuilder sb = new StringBuilder();
        sb.append("实验 logs/").append(clean).append("：切片 ").append(nWav).append(" 个，HuBERT 特征 ").append(nFea).append(" 个，G 训练检查点 ")
          .append(gs == null ? 0 : gs.length).append(" 个");
        File bestG = null;
        if (gs != null && gs.length > 0) {
            bestG = gs[0];
            for (File g : gs) if (g.lastModified() > bestG.lastModified()) bestG = g;
            sb.append("（最新 ").append(bestG.getName()).append("）");
        }
        File f0cand = new File(d, "filelist.txt");
        sb.append(f0cand.isFile() ? "\nfilelist.txt：已生成" : "\nfilelist.txt：尚未生成（执行训练时会自动生成）");
        File[] wOut = new File(rvcDir, "assets/weights").listFiles((x, n) -> n.startsWith(clean) && n.endsWith(".pth"));
        if (wOut != null && wOut.length > 0) {
            sb.append("\n推理权重：");
            for (int i = 0; i < Math.min(wOut.length, 5); i++) sb.append(i == 0 ? "" : "、").append(wOut[i].getName());
        }
        return sb.toString();
    }

    public void startTraining(final Map<String, Object> params) {
        synchronized (taskLock) {
            if (busy) { log("已有任务在运行：" + busyLabel); return; }
            busy = true; busyLabel = "官方模型训练";
            taskCancel = false;
        }
        trainStageText = "准备训练环境…";
        trainProgressText = "";
        trainLossText = "";
        trainStartMs = System.currentTimeMillis();
        acquireWake();
        notifyChanged();
        taskExecutor.execute(() -> {
            try {
                if (!areBundlesExtracted()) throw new IOException("请先完成离线环境初始化");
                syncRuntimeScripts();
                String expName = cleanExpName(String.valueOf(params.get("expName")));
                int pFlag = ((Number) params.getOrDefault("stagePreprocess", 1)).intValue();
                if (webUiRunning) {
                    log("训练需要较多运行内存，已自动暂停完整 WebUI（训练完成后可手动重新启动）。");
                    stopWebUi();
                    Thread.sleep(1500);
                }
                List<String> guest = new ArrayList<>();
                guest.add("/opt/conda/envs/rvc/bin/python"); guest.add("-u"); guest.add("/opt/rvc/scripts/training_runner.py");
                guest.add("--exp-name"); guest.add(expName);
                guest.add("--input-dir"); guest.add("/mnt/rvc/training_inputs/" + expName);
                String[] strKeys = {"sr", "version", "pretrainG", "pretrainD"};
                String[] dstFlags = {"--sr", "--version", "--pretrain-g", "--pretrain-d"};
                String[] defVals = {"40k", "v2", "auto", "auto"};
                for (int i = 0; i < strKeys.length; i++) {
                    guest.add(dstFlags[i]); guest.add(String.valueOf(params.getOrDefault(strKeys[i], defVals[i])));
                }
                String[] intKeys = {"spkId", "batchSize", "totalEpoch", "saveEpoch", "ifLatest", "saveEveryWeights", "ifF0",
                    "workers", "indexWorkers", "forceFeatures", "stagePreprocess", "stageF0", "stageHubert", "stageTrain", "stageIndex"};
                String[] intFlags = {"--spk-id", "--batch-size", "--total-epoch", "--save-epoch", "--if-latest", "--save-every-weights", "--if-f0",
                    "--workers", "--index-workers", "--force-features", "--stage-preprocess", "--stage-f0", "--stage-hubert", "--stage-train", "--stage-index"};
                int[] intDefs = {0, 4, 100, 10, 1, 1, 1, 2, 4, 0, 1, 1, 1, 1, 1};
                for (int i = 0; i < intKeys.length; i++) {
                    guest.add(intFlags[i]); guest.add(String.valueOf(((Number) params.getOrDefault(intKeys[i], intDefs[i])).intValue()));
                }
                guest.add("--seconds"); guest.add(String.valueOf(params.getOrDefault("seconds", 3.7f)));
                guest.add("--dataloader-workers"); guest.add(String.valueOf(((Number) params.getOrDefault("dataloaderWorkers", 0)).intValue()));
                guest.add("--threads"); guest.add(String.valueOf(getPrefs().getInt("threads", defaultThreads())));

                ProcessBuilder pb = new ProcessBuilder(buildProotArgs(guest, "/opt/rvc/RVC"));
                pb.environment().putAll(prootOuterEnv());
                pb.environment().put("CUDA_VISIBLE_DEVICES", "");
                pb.redirectErrorStream(true);
                Process p = pb.start();
                taskProcess = p;
                BufferedReader br = new BufferedReader(new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8));
                String line;
                while ((line = br.readLine()) != null) {
                    log(line);
                    if (line.contains("[TRAIN-STAGE]")) trainStageText = line.substring(line.indexOf("[TRAIN-STAGE]")).replace("[TRAIN-STAGE] ", "").trim();
                    else if (line.contains("[TRAIN-PROGRESS]")) trainProgressText = line.substring(line.indexOf("[TRAIN-PROGRESS]")).replace("[TRAIN-PROGRESS] ", "").trim();
                    else if (line.contains("[TRAIN-LOSS]")) trainLossText = line.substring(line.indexOf("[TRAIN-LOSS]")).replace("[TRAIN-LOSS] ", "").trim();
                }
                int code = p.waitFor();
                if (taskCancel) {
                    log("训练已停止/中断：已提取的切片特征与已保存的官方 G/D 检查点全部保留。下次以相同实验名执行「直接训练 / 断点续训」即可继续。");
                } else if (code != 0) {
                    throw new IOException("官方训练编排退出码 " + code + "，请查看上方官方日志；已保存的检查点与特征均已保留，可直接续训。");
                } else {
                    log("官方训练任务完成，训练出的音色权重已就绪（到「模型」页可查看，到「AI翻唱」页可直接选用）。");
                }
            } catch (Throwable t) {
                if (taskCancel) log("训练已取消（断点已保留）");
                else { log("训练结束（异常）：" + t.getMessage()); trainStageText = "异常结束：" + t.getMessage(); }
            } finally {
                taskProcess = null;
                busy = false; busyLabel = "";
                releaseWake();
                notifyChanged();
            }
        });
    }

    SharedPreferences getPrefs() { return getSharedPreferences("rvc_prefs", Context.MODE_PRIVATE); }

    private boolean hasAsset(String path) {
        try (InputStream in = getAssets().open(path)) { return true; }
        catch (Exception e) { return false; }
    }

    /** Applies a signed-by-hash zip patch produced by build_patch.py to guest rootfs opt/rvc/... files. */
    public String applyPatchZip(Uri uri) throws Exception {
        java.util.Map<String, org.json.JSONObject> meta = new HashMap<>();
        String version = "未知";
        try (ZipInputStream z = new ZipInputStream(getContentResolver().openInputStream(uri))) {
            ZipEntry e;
            while ((e = z.getNextEntry()) != null) {
                if ("manifest.json".equals(e.getName())) {
                    java.io.ByteArrayOutputStream bos = new java.io.ByteArrayOutputStream();
                    byte[] b = new byte[8192]; int n;
                    while ((n = z.read(b)) > 0) bos.write(b, 0, n);
                    org.json.JSONObject root = new org.json.JSONObject(bos.toString("UTF-8"));
                    version = root.optString("version", "未知");
                    org.json.JSONArray arr = root.getJSONArray("files");
                    for (int i = 0; i < arr.length(); i++) {
                        org.json.JSONObject item = arr.getJSONObject(i);
                        meta.put(item.getString("arc"), item);
                    }
                    break;
                }
            }
        }
        if (meta.isEmpty()) throw new IOException("补丁包缺少 manifest.json 或格式不正确");
        int applied = 0;
        java.util.List<String> notes = new ArrayList<>();
        try (ZipInputStream z = new ZipInputStream(getContentResolver().openInputStream(uri))) {
            ZipEntry e;
            byte[] buf = new byte[65536];
            while ((e = z.getNextEntry()) != null) {
                org.json.JSONObject item = meta.get(e.getName());
                if (item == null) continue;
                String rel = item.getString("path");
                boolean allowed = (rel.startsWith("opt/rvc/") || rel.startsWith("opt/conda/envs/rvc/lib/python3.12/site-packages/")) && !rel.contains("..");
                if (!allowed) {
                    throw new IOException("补丁包含不允许的路径（允许 opt/rvc/ 和 Python site-packages/）：" + rel);
                }
                File target = new File(rootfs, rel);
                if (!target.getCanonicalPath().startsWith(rootfs.getCanonicalPath() + File.separator)) {
                    throw new IOException("补丁路径越界：" + rel);
                }
                target.getParentFile().mkdirs();
                File part = new File(target.getParentFile(), target.getName() + ".patchpart");
                java.security.MessageDigest md = java.security.MessageDigest.getInstance("SHA-256");
                long written = 0;
                try (OutputStream out = new FileOutputStream(part)) {
                    int n;
                    while ((n = z.read(buf)) > 0) { out.write(buf, 0, n); md.update(buf, 0, n); written += n; }
                    out.flush();
                }
                StringBuilder hex = new StringBuilder();
                for (byte b : md.digest()) hex.append(String.format(Locale.US, "%02x", b));
                String expectSha = item.getString("sha256");
                if (!expectSha.equals(hex.toString()) || written != item.getLong("size")) {
                    part.delete();
                    throw new IOException("补丁文件校验失败（SHA-256/大小不符）：" + rel);
                }
                if (target.exists()) target.delete();
                Files.move(part.toPath(), target.toPath(), StandardCopyOption.REPLACE_EXISTING);
                chmodQuietly(target, 0755);
                if (rel.endsWith(".py")) {
                    String base = target.getName().substring(0, target.getName().length() - 3);
                    File pyc = new File(new File(target.getParentFile(), "__pycache__"), base + ".cpython-312.pyc");
                    if (pyc.exists()) pyc.delete();
                }
                if (rel.startsWith("opt/rvc/scripts/")) {
                    File ov = new File(getFilesDir(), "patch_overlay/" + rel);
                    ov.getParentFile().mkdirs();
                    Files.copy(target.toPath(), ov.toPath(), StandardCopyOption.REPLACE_EXISTING);
                }
                notes.add(rel);
                applied++;
            }
        }
        String summary = "增量补丁 v" + version + " 应用成功：" + applied + " 个文件已更新并校验 SHA-256。\n" + String.join("\n", notes);
        log(summary);
        notifyChanged();
        return summary;
    }

    private static class CountingInput extends FilterInputStream {
        long bytes = 0;
        CountingInput(InputStream in) { super(in); }
        @Override public int read() throws IOException { int r = super.read(); if (r >= 0) bytes++; return r; }
        @Override public int read(byte[] b, int off, int len) throws IOException { int n = super.read(b, off, len); if (n > 0) bytes += n; return n; }
    }
}
