package com.rvcmobile.app;

import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Context;
import android.content.Intent;
import android.os.Build;
import android.os.IBinder;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Foreground download service shared by APK update, script-patch zip and offline .tar.xz bundles.
 * - Progress dialog (in Activity) can be hidden; download continues in this foreground service.
 * - Notification shows determinate progress + speed; tapping it returns to progress dialog.
 * - Pause keeps .part file; Resume issues HTTP Range bytes=<existing>- (server ignoring Range -> restart clean).
 */
public class DownloadService extends Service {
    private static final String CHANNEL = "rvc_download_channel";
    private static final int NOTIF_ID = 1025;

    public static final String ACTION_START = "com.rvcmobile.app.dl.START";
    public static final String ACTION_PAUSE = "com.rvcmobile.app.dl.PAUSE";
    public static final String ACTION_RESUME = "com.rvcmobile.app.dl.RESUME";
    public static final String ACTION_CANCEL = "com.rvcmobile.app.dl.CANCEL";

    public static final String ST_RUNNING = "RUNNING";
    public static final String ST_PAUSED = "PAUSED";
    public static final String ST_VERIFYING = "VERIFYING";
    public static final String ST_SUCCESS = "SUCCESS";
    public static final String ST_FAILED = "FAILED";
    public static final String ST_CANCELED = "CANCELED";

    public static final class Task {
        public String id;
        public String kind; // "apk", "patch", "bundle"
        public String name;
        public String directUrl;
        public String proxyPrefix;
        public String extraFallbackUrl; // optional additional release-tag URL fallback after primary/fallbackDirect
        public boolean fallbackDirect;
        public long expectedSize;
        public String expectedSha256; // known upfront for bundles; fetched from SHA256SUMS for apk/patch
        public String sumsUrl;        // direct URL of official SHA256SUMS.txt (for apk/patch)
        public File outFile;
        public File partFile;

        public volatile String status = ST_RUNNING;
        public volatile long downloaded = 0L;
        public volatile long total = 0L;
        public volatile double speedBps = 0.0;
        public volatile String message = "准备开始下载…";
        public volatile boolean shaVerified = false;
        public volatile boolean uiHandled = false; // MainActivity post-completion action executed once

        public void snapshotIntoExtras(Intent it) {
            it.putExtra("kind", kind).putExtra("name", name).putExtra("directUrl", directUrl)
                    .putExtra("proxyPrefix", proxyPrefix == null ? "" : proxyPrefix)
                    .putExtra("fallbackDirect", fallbackDirect).putExtra("expectedSize", expectedSize)
                    .putExtra("expectedSha256", expectedSha256 == null ? "" : expectedSha256)
                    .putExtra("sumsUrl", sumsUrl == null ? "" : sumsUrl)
                    .putExtra("extraFallbackUrl", extraFallbackUrl == null ? "" : extraFallbackUrl)
                    .putExtra("outPath", outFile.getAbsolutePath())
                    .putExtra("partPath", partFile.getAbsolutePath()).putExtra("id", id);
        }
    }

    private static volatile DownloadService sInstance;
    public static volatile Task sTask = null;
    private Thread sWorker;
    private volatile boolean sPauseReq = false;
    private volatile boolean sCancelReq = false;
    private volatile InputStream sIn;
    private volatile OutputStream sOut;
    private volatile HttpURLConnection sConn;
    private final Object lock = new Object();

    public static boolean isActive() {
        Task t = sTask;
        return t != null && (ST_RUNNING.equals(t.status) || ST_VERIFYING.equals(t.status));
    }

    public static void startNew(Context ctx, Task t) {
        Intent it = new Intent(ctx, DownloadService.class);
        it.setAction(ACTION_START);
        t.snapshotIntoExtras(it);
        try {
            if (Build.VERSION.SDK_INT >= 26) ctx.startForegroundService(it);
            else ctx.startService(it);
        } catch (Throwable e) {
            t.status = ST_FAILED;
            t.message = "无法启动下载服务：" + e.getMessage();
        }
    }

    public static void sendAction(Context ctx, String action) {
        Intent it = new Intent(ctx, DownloadService.class);
        it.setAction(action);
        try {
            if (Build.VERSION.SDK_INT >= 26) ctx.startForegroundService(it);
            else ctx.startService(it);
        } catch (Throwable e) {
            try { ctx.startService(it); } catch (Throwable ignored) {}
        }
    }

    private static Task taskFromIntent(Intent it) {
        Task t = new Task();
        t.id = it.getStringExtra("id");
        t.kind = it.getStringExtra("kind");
        t.name = it.getStringExtra("name");
        t.directUrl = it.getStringExtra("directUrl");
        t.proxyPrefix = it.getStringExtra("proxyPrefix");
        t.fallbackDirect = it.getBooleanExtra("fallbackDirect", true);
        t.expectedSize = it.getLongExtra("expectedSize", 0L);
        t.expectedSha256 = it.getStringExtra("expectedSha256");
        t.sumsUrl = it.getStringExtra("sumsUrl");
        t.extraFallbackUrl = it.getStringExtra("extraFallbackUrl");
        t.outFile = new File(it.getStringExtra("outPath"));
        t.partFile = new File(it.getStringExtra("partPath"));
        return t;
    }

    @Override public void onCreate() {
        super.onCreate();
        sInstance = this;
        ensureChannel();
    }

    private void ensureChannel() {
        if (Build.VERSION.SDK_INT >= 26) {
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm != null && nm.getNotificationChannel(CHANNEL) == null) {
                nm.createNotificationChannel(new NotificationChannel(CHANNEL, "下载进度", NotificationManager.IMPORTANCE_LOW));
            }
        }
    }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        String act = intent != null ? intent.getAction() : null;
        if (act == null && sWorker != null && sWorker.isAlive()) return START_NOT_STICKY;
        // Always enter foreground immediately to satisfy startForegroundService timeout rules.
        Task cur = sTask;
        startForeground(NOTIF_ID, buildNotification(cur == null ? "下载准备中…" : statusSummary(cur), cur, true));

        synchronized (lock) {
            if (ACTION_START.equals(act) && intent != null) {
                if (sWorker != null && sWorker.isAlive()) {
                    // Another download is already active; keep single-task rule explicit via notification status.
                    Task running = sTask;
                    if (running != null) {
                        running.message = running.message + "\n（已有任务运行中，新任务未启动）";
                        notifyBar();
                    }
                    return START_NOT_STICKY;
                }
                Task t = taskFromIntent(intent);
                if (t.outFile.exists() && t.expectedSize > 0 && t.outFile.length() != t.expectedSize) {
                    // Stale final file of wrong size; remove so clean download proceeds.
                    try { t.outFile.delete(); } catch (Throwable ignored) {}
                }
                sTask = t;
                sPauseReq = false;
                sCancelReq = false;
                startWorkerLocked(t);
            } else if (ACTION_PAUSE.equals(act)) {
                pauseInternalLocked();
            } else if (ACTION_RESUME.equals(act)) {
                Task t = sTask;
                if (t != null && (ST_PAUSED.equals(t.status) || ST_FAILED.equals(t.status))) {
                    if (sWorker == null || !sWorker.isAlive()) {
                        sPauseReq = false;
                        sCancelReq = false;
                        t.status = ST_RUNNING;
                        t.message = "正在重新连接并断点续传…";
                        startForeground(NOTIF_ID, buildNotification(statusSummary(t), t, true));
                        startWorkerLocked(t);
                    }
                }
            } else if (ACTION_CANCEL.equals(act)) {
                cancelInternalLocked();
            }
        }
        return START_NOT_STICKY;
    }

    private void startWorkerLocked(Task t) {
        sWorker = new Thread(() -> runDownload(t), "rvc-download-worker");
        sWorker.start();
    }

    private void pauseInternalLocked() {
        Task t = sTask;
        if (t == null || !ST_RUNNING.equals(t.status)) return;
        sPauseReq = true;
        closeIoQuietly();
        // If worker is in SHA verify phase, runDownload checks sPauseReq as well.
    }

    private void cancelInternalLocked() {
        sCancelReq = true;
        sPauseReq = false;
        closeIoQuietly();
        Task t = sTask;
        if (t != null && (ST_PAUSED.equals(t.status) || ST_FAILED.equals(t.status) || t.outFile == null || !t.outFile.exists())) {
            // No live worker to clean up: handle cancellation immediately.
            if (sWorker == null || !sWorker.isAlive()) {
                if (t.partFile != null && t.partFile.exists()) { try { t.partFile.delete(); } catch (Throwable ignored) {} }
                t.status = ST_CANCELED;
                t.speedBps = 0;
                t.message = "已取消下载";
                stopForeground(true);
                stopSelf();
            }
        }
    }

    private void closeIoQuietly() {
        try { if (sIn != null) sIn.close(); } catch (Throwable ignored) {}
        try { if (sOut != null) sOut.close(); } catch (Throwable ignored) {}
        try { if (sConn != null) sConn.disconnect(); } catch (Throwable ignored) {}
        sIn = null; sOut = null; sConn = null;
    }

    private static class PauseSignal extends Exception {}
    private static class CancelSignal extends Exception {}

    private void runDownload(Task t) {
        try {
            // Pass 1: preferred URL (proxy if set); Pass 2 (if proxy failed and fallback enabled): direct URL.
            List<String> urls = new ArrayList<>();
            java.util.LinkedHashSet<String> uniq = new java.util.LinkedHashSet<>();
            List<String> bases = new ArrayList<>();
            bases.add(t.directUrl);
            if (t.extraFallbackUrl != null && !t.extraFallbackUrl.isEmpty()) bases.add(t.extraFallbackUrl);
            for (String base : bases) {
                if (t.proxyPrefix != null && !t.proxyPrefix.isEmpty()) {
                    uniq.add(t.proxyPrefix + base);
                    if (t.fallbackDirect) uniq.add(base);
                } else {
                    uniq.add(base);
                }
            }
            urls.addAll(uniq);
            Exception lastErr = null;
            boolean ok = false;
            for (int attempt = 0; attempt < urls.size(); attempt++) {
                if (sCancelReq) throw new CancelSignal();
                if (sPauseReq) throw new PauseSignal();
                String u = urls.get(attempt);
                try {
                    t.message = "正在连接下载源（" + (u.equals(t.directUrl) ? "直连 GitHub" : "代理加速") + "）…";
                    notifyBar();
                    downloadLoop(t, u);
                    ok = true;
                    break;
                } catch (PauseSignal ps) {
                    throw ps;
                } catch (CancelSignal cs) {
                    throw cs;
                } catch (Exception e) {
                    lastErr = e;
                    if (sCancelReq) throw new CancelSignal();
                    if (sPauseReq) throw new PauseSignal();
                    // Keep downloaded .part bytes; next URL attempt will resume with Range from partFile.length().
                    if (attempt + 1 < urls.size()) {
                        t.message = "当前线路失败（" + e.getMessage() + "），自动切换备用线路并断点续传…";
                        t.status = ST_RUNNING;
                        t.speedBps = 0;
                        notifyBar();
                        try { Thread.sleep(500); } catch (InterruptedException ie) { throw new PauseSignal(); }
                    }
                }
            }
            if (!ok) {
                if (lastErr != null) throw lastErr;
                throw new IOException("下载未完成");
            }

            // Verify size & SHA-256 before atomic rename
            t.status = ST_VERIFYING;
            t.message = "正在校验文件完整性与 SHA-256…";
            t.speedBps = 0;
            notifyBar();
            long flen = t.partFile.exists() ? t.partFile.length() : 0L;
            if (t.expectedSize > 0 && flen != t.expectedSize) {
                throw new IOException("文件大小不完整（" + flen + " / " + t.expectedSize + " 字节），可点继续下载断点续传");
            }
            String expectSha = (t.expectedSha256 != null && !t.expectedSha256.isEmpty()) ? t.expectedSha256 : null;
            if (expectSha == null && t.sumsUrl != null && !t.sumsUrl.isEmpty()) {
                String sums = null;
                try { sums = UpdateManager.fetchTextSmall(t.sumsUrl, () -> sCancelReq || sPauseReq); } catch (Throwable ignored) {}
                if (sums == null && t.proxyPrefix != null && !t.proxyPrefix.isEmpty()) {
                    try { sums = UpdateManager.fetchTextSmall(t.proxyPrefix + t.sumsUrl, () -> sCancelReq || sPauseReq); } catch (Throwable ignored) {}
                }
                if (sCancelReq) throw new CancelSignal();
                if (sPauseReq) throw new PauseSignal();
                if (sums != null) expectSha = UpdateManager.findSha256InSums(sums, t.name);
            }
            if (expectSha != null) {
                String actual = sha256OfFile(t.partFile);
                if (!expectSha.equalsIgnoreCase(actual)) {
                    try { t.partFile.delete(); } catch (Throwable ignored) {}
                    throw new IOException("SHA-256 校验不一致（期望 " + expectSha + "，实际 " + actual + "），已删除损坏文件，请重新下载");
                }
                t.shaVerified = true;
                t.expectedSha256 = expectSha;
            } else {
                t.shaVerified = false;
            }
            t.outFile.getParentFile().mkdirs();
            if (t.outFile.exists() && !t.outFile.delete()) throw new IOException("无法替换旧目标文件");
            if (!t.partFile.renameTo(t.outFile)) throw new IOException("重命名临时文件失败");
            t.downloaded = t.outFile.length();
            t.total = t.downloaded;
            t.status = ST_SUCCESS;
            t.speedBps = 0;
            t.message = "下载完成" + (t.shaVerified ? "（SHA-256 校验通过）" : "（已完成文件写入）");
            stopForeground(false);
            notifyBar();
            stopSelf();
        } catch (PauseSignal ps) {
            long have = t.partFile.exists() ? t.partFile.length() : 0L;
            t.downloaded = have;
            if (t.total <= 0 && t.expectedSize > 0) t.total = t.expectedSize;
            t.status = ST_PAUSED;
            t.speedBps = 0;
            t.message = "已暂停（已保存已下载部分，点「继续下载」走断点续传）";
            closeIoQuietly();
            stopForeground(false);
            notifyBar();
            stopSelf();
        } catch (CancelSignal cs) {
            if (t.partFile != null && t.partFile.exists()) { try { t.partFile.delete(); } catch (Throwable ignored) {} }
            t.status = ST_CANCELED;
            t.downloaded = 0;
            t.speedBps = 0;
            t.message = "已取消下载";
            closeIoQuietly();
            stopForeground(true);
            stopSelf();
        } catch (Exception e) {
            if (sCancelReq) {
                if (t.partFile != null && t.partFile.exists()) { try { t.partFile.delete(); } catch (Throwable ignored) {} }
                t.status = ST_CANCELED;
                t.message = "已取消下载";
            } else if (sPauseReq) {
                t.status = ST_PAUSED;
                t.message = "已暂停（已保存已下载部分）";
            } else {
                t.status = ST_FAILED;
                long have = t.partFile.exists() ? t.partFile.length() : 0L;
                t.downloaded = have;
                t.message = "下载中断：" + e.getMessage() + (have > 0 ? "（已保留已下载部分，点「继续下载」可断点续传）" : "");
            }
            t.speedBps = 0;
            closeIoQuietly();
            stopForeground(false);
            notifyBar();
            stopSelf();
        }
    }

    private void downloadLoop(Task t, String firstUrl) throws Exception {
        String curUrl = firstUrl;
        HttpURLConnection c = null;
        InputStream in = null;
        FileOutputStream fos = null;
        try {
            for (int hop = 0; hop < 10; hop++) {
                URL urlObj = new URL(curUrl);
                c = (HttpURLConnection) urlObj.openConnection();
                c.setInstanceFollowRedirects(false);
                c.setUseCaches(false);
                c.setConnectTimeout(15000);
                c.setReadTimeout(20000);
                c.setRequestProperty("User-Agent", "RVCMobile-Downloader/1.0");
                c.setRequestProperty("Accept-Encoding", "identity"); // required for byte-exact Range resume
                long exist0 = t.partFile.exists() ? t.partFile.length() : 0L;
                if (exist0 > 0) c.setRequestProperty("Range", "bytes=" + exist0 + "-");
                sConn = c;
                int code = c.getResponseCode();
                if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                    String loc = c.getHeaderField("Location");
                    c.disconnect();
                    sConn = null;
                    if (loc == null || loc.isEmpty()) throw new IOException("重定向缺少 Location");
                    curUrl = new URL(urlObj, loc).toString();
                    continue;
                }
                break;
            }
            if (c == null) throw new IOException("无法建立下载连接");
            int code = c.getResponseCode();
            long exist = t.partFile.exists() ? t.partFile.length() : 0L;
            if (code == 416) {
                if (t.expectedSize > 0 && exist == t.expectedSize) {
                    t.downloaded = exist; t.total = t.expectedSize;
                    return; // already fully downloaded on disk
                }
                try { t.partFile.delete(); } catch (Throwable ignored) {}
                throw new IOException("服务器拒绝断点范围（HTTP 416），已清理临时分片，请重新开始下载");
            }
            if (code != 200 && code != 206) {
                throw new IOException("下载服务器返回 HTTP " + code + (code == 403 || code == 429 ? "（可能被限流，可稍后重试）" : ""));
            }
            boolean append = (code == 206 && exist > 0);
            if (code == 206 && exist == 0) append = false;
            long cl = c.getContentLengthLong();
            if (append) t.downloaded = exist; else t.downloaded = 0;
            long total = cl > 0 ? (append ? exist + cl : cl) : (t.expectedSize > 0 ? t.expectedSize : 0);
            t.total = total;
            in = c.getInputStream();
            fos = new FileOutputStream(t.partFile, append);
            sIn = in; sOut = fos;
            byte[] buf = new byte[65536];
            long lastTime = System.currentTimeMillis();
            long lastBytes = t.downloaded;
            long lastNotify = lastTime;
            int r;
            while ((r = in.read(buf)) != -1) {
                if (sCancelReq) throw new CancelSignal();
                if (sPauseReq) throw new PauseSignal();
                fos.write(buf, 0, r);
                t.downloaded += r;
                long now = System.currentTimeMillis();
                if (now - lastTime >= 600) {
                    t.speedBps = (t.downloaded - lastBytes) * 1000.0 / (now - lastTime);
                    lastTime = now; lastBytes = t.downloaded;
                }
                if (now - lastNotify >= 500) {
                    lastNotify = now;
                    notifyBar();
                }
            }
            fos.flush();
            t.downloaded = t.partFile.length();
            notifyBar();
            // Premature EOF guard: some servers close TCP without throwing in JDK; verify exact expected length.
            if (t.expectedSize > 0 && t.partFile.length() != t.expectedSize) {
                throw new IOException("连接提前断开（已下载 " + t.partFile.length() + " / 预期 " + t.expectedSize + " 字节）");
            }
        } finally {
            try { if (fos != null) fos.close(); } catch (Throwable ignored) {}
            try { if (in != null) in.close(); } catch (Throwable ignored) {}
            if (c != null) try { c.disconnect(); } catch (Throwable ignored) {}
            sIn = null; sOut = null; sConn = null;
        }
    }

    private static String sha256OfFile(File f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        try (InputStream in = new FileInputStream(f)) {
            byte[] buf = new byte[65536]; int n;
            while ((n = in.read(buf)) > 0) md.update(buf, 0, n);
        }
        StringBuilder sb = new StringBuilder();
        for (byte b : md.digest()) sb.append(String.format(Locale.US, "%02x", b));
        return sb.toString();
    }

    private static String fmtSize(double bytes) {
        if (bytes >= 1073741824.0) return String.format(Locale.US, "%.2f GB", bytes / 1073741824.0);
        if (bytes >= 1048576.0) return String.format(Locale.US, "%.2f MB", bytes / 1048576.0);
        return String.format(Locale.US, "%.0f KB", bytes / 1024.0);
    }

    public static String statusSummary(Task t) {
        if (t == null) return "当前没有下载任务";
        long tot = t.total > 0 ? t.total : t.expectedSize;
        String pct = tot > 0 ? String.format(Locale.US, "%.1f%%", t.downloaded * 100.0 / tot) : "";
        String line1 = "【" + stateLabel(t.status) + "】" + (t.name == null ? "下载任务" : t.name) + (pct.isEmpty() ? "" : " " + pct);
        String line2 = "已下载 " + fmtSize(t.downloaded) + (tot > 0 ? " / " + fmtSize(tot) : "")
                + (ST_RUNNING.equals(t.status) ? (" · 速度 " + fmtSize(Math.max(0, t.speedBps)) + "/s") : "");
        return line1 + "\n" + line2 + (t.message != null && !t.message.isEmpty() && (ST_PAUSED.equals(t.status) || ST_FAILED.equals(t.status) || ST_SUCCESS.equals(t.status) || ST_CANCELED.equals(t.status) || ST_VERIFYING.equals(t.status)) ? ("\n" + t.message) : "");
    }

    public static String stateLabel(String st) {
        if (ST_RUNNING.equals(st)) return "下载中";
        if (ST_PAUSED.equals(st)) return "已暂停";
        if (ST_VERIFYING.equals(st)) return "正在校验";
        if (ST_SUCCESS.equals(st)) return "已完成";
        if (ST_FAILED.equals(st)) return "失败/中断";
        if (ST_CANCELED.equals(st)) return "已取消";
        return st;
    }

    private void notifyBar() {
        try {
            NotificationManager nm = (NotificationManager) getSystemService(Context.NOTIFICATION_SERVICE);
            if (nm != null) nm.notify(NOTIF_ID, buildNotification(sTask != null ? statusSummary(sTask).replace("\n", " · ") : "下载任务", sTask, false));
        } catch (Throwable ignored) {}
    }

    private Notification buildNotification(String text, Task t, boolean forForeground) {
        ensureChannel();
        Intent open = new Intent(this, MainActivity.class);
        open.setFlags(Intent.FLAG_ACTIVITY_SINGLE_TOP | Intent.FLAG_ACTIVITY_CLEAR_TOP);
        open.putExtra("showDownloadProgress", true);
        int piFlags = PendingIntent.FLAG_UPDATE_CURRENT | (Build.VERSION.SDK_INT >= 23 ? PendingIntent.FLAG_IMMUTABLE : 0);
        PendingIntent pi = PendingIntent.getActivity(this, 71, open, piFlags);

        boolean running = t != null && (ST_RUNNING.equals(t.status) || ST_VERIFYING.equals(t.status));
        String shortTitle = t != null && t.name != null ? t.name : "RVCMobile 下载任务";
        if (t != null && ST_PAUSED.equals(t.status)) shortTitle = "已暂停：" + t.name;
        else if (t != null && ST_SUCCESS.equals(t.status)) shortTitle = "下载完成：" + t.name;
        else if (t != null && ST_FAILED.equals(t.status)) shortTitle = "下载中断（可继续）：" + t.name;
        else if (t != null && ST_CANCELED.equals(t.status)) shortTitle = "下载已取消";

        Notification.Builder b = Build.VERSION.SDK_INT >= 26 ? new Notification.Builder(this, CHANNEL) : new Notification.Builder(this);
        b.setContentTitle(shortTitle)
                .setContentText(text != null && text.length() > 120 ? text.substring(0, 120) + "…" : text)
                .setSmallIcon(t != null && ST_SUCCESS.equals(t.status) ? android.R.drawable.stat_sys_download_done : android.R.drawable.stat_sys_download)
                .setContentIntent(pi)
                .setOnlyAlertOnce(true)
                .setOngoing(running);
        if (t != null && ST_RUNNING.equals(t.status)) {
            long tot = t.total > 0 ? t.total : t.expectedSize;
            if (tot > 0) {
                int pct = (int) Math.min(100, Math.max(0, t.downloaded * 100L / tot));
                b.setProgress(100, pct, false);
            } else b.setProgress(0, 0, true);
        } else if (t != null && ST_VERIFYING.equals(t.status)) {
            b.setProgress(0, 0, true);
        } else {
            b.setProgress(0, 0, false);
        }
        return b.build();
    }

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override public void onDestroy() {
        super.onDestroy();
        if (sInstance == this) sInstance = null;
    }
}
