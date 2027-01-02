package com.rvcmobile.app;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Multi-format archive extractor backed by the bundled static 7-Zip standalone binary (lib7zz.so / 7zzs).
 * Pure Java (no Android framework imports) so extraction & traversal logic can be unit-tested on desktop JVM.
 * Security: callers only pick whitelisted file basenames from the extracted temp tree, so ../ entries can never
 * escape into model/audio destination folders.
 */
public final class ArchiveExtractor {
    private ArchiveExtractor() {}

    public static boolean isArchiveName(String name) {
        if (name == null) return false;
        String l = name.toLowerCase(Locale.ROOT);
        return l.endsWith(".7z") || l.endsWith(".zip") || l.endsWith(".rar")
                || l.endsWith(".tar") || l.endsWith(".tar.gz") || l.endsWith(".tgz")
                || l.endsWith(".tar.xz") || l.endsWith(".txz")
                || l.endsWith(".tar.bz2") || l.endsWith(".tbz2") || l.endsWith(".tar.bz")
                || l.endsWith(".gz") || l.endsWith(".bz2") || l.endsWith(".xz") || l.endsWith(".lzma");
    }

    private static boolean isNestedContainer(String lower) {
        // Nested tarballs produced by 7zz unpacking .tar.gz / .tar.xz / .tar.bz2 in a single pass, plus common nested archives.
        return lower.endsWith(".tar") || lower.endsWith(".tar.gz") || lower.endsWith(".tgz")
                || lower.endsWith(".tar.xz") || lower.endsWith(".txz")
                || lower.endsWith(".tar.bz2") || lower.endsWith(".tbz2");
    }

    public static List<File> extractToDir(File sevenZip, File archive, File destDir) throws IOException {
        if (sevenZip == null || !sevenZip.isFile()) throw new IOException("内置 7-Zip 解压引擎不存在");
        if (archive == null || !archive.isFile()) throw new IOException("待解压压缩包不存在");
        if (!destDir.exists() && !destDir.mkdirs()) throw new IOException("无法创建解压临时目录");
        Set<String> done = new HashSet<>();
        run7z(sevenZip, archive, destDir, 1800);

        // Up to 4 extra passes to unpack outer .tar (from .tar.gz/.tar.xz/.tar.bz2) plus nested tarballs inside archives.
        for (int pass = 0; pass < 4; pass++) {
            boolean any = false;
            List<File> current = new ArrayList<>();
            collectFiles(destDir, current, 0);
            for (File f : current) {
                if (f.getName().startsWith("._")) continue;
                String l = f.getName().toLowerCase(Locale.ROOT);
                if (!isNestedContainer(l)) continue;
                String cp = f.getCanonicalPath();
                if (done.contains(cp)) continue;
                done.add(cp);
                File sub = new File(f.getParentFile(), f.getName() + "_unpacked");
                if (sub.exists()) continue;
                sub.mkdirs();
                try {
                    run7z(sevenZip, f, sub, 900);
                    any = true;
                } catch (IOException e) {
                    // Non-fatal: inner tar may just be an unrelated binary asset, keep extracting remaining items.
                }
            }
            if (!any) break;
        }
        List<File> out = new ArrayList<>();
        collectFiles(destDir, out, 0);
        return out;
    }

    private static void collectFiles(File dir, List<File> out, int depth) {
        if (depth > 32 || dir == null) return;
        File[] kids = dir.listFiles();
        if (kids == null) return;
        for (File k : kids) {
            String n = k.getName();
            if (n.equals("__MACOSX") || k.isDirectory()) {
                if (k.isDirectory()) collectFiles(k, out, depth + 1);
                continue;
            }
            out.add(k);
        }
    }

    private static void run7z(File sevenZip, File archive, File outDir, long timeoutSec) throws IOException {
        String destArg = "-o" + outDir.getCanonicalPath();
        String arcPath = archive.getCanonicalPath();
        ProcessBuilder pb = new ProcessBuilder(
                sevenZip.getAbsolutePath(), "x", "-y", "-p", "-bso0", "-bse1",
                destArg, arcPath);
        pb.redirectErrorStream(true);
        try {
            File devNull = new File("/dev/null");
            if (devNull.exists()) pb.redirectInput(devNull);
        } catch (Throwable ignored) {}

        final Process proc = pb.start();
        try { proc.getOutputStream().close(); } catch (Throwable ignored) {}
        final StringBuilder log = new StringBuilder();
        final Object logLock = new Object();
        Thread gobbler = new Thread(() -> {
            try (BufferedReader br = new BufferedReader(new InputStreamReader(proc.getInputStream(), "UTF-8"))) {
                char[] buf = new char[4096];
                int n;
                StringBuilder acc = new StringBuilder();
                while ((n = br.read(buf)) != -1) {
                    acc.append(buf, 0, n);
                    if (acc.length() > 40000) acc.delete(0, acc.length() - 20000);
                    synchronized (logLock) { log.setLength(0); log.append(acc); }
                }
            } catch (Throwable ignored) {}
        });
        gobbler.setDaemon(true);
        gobbler.start();

        long deadline = System.currentTimeMillis() + timeoutSec * 1000L;
        int code = -999;
        boolean exited = false;
        while (System.currentTimeMillis() < deadline) {
            try {
                code = proc.exitValue();
                exited = true;
                break;
            } catch (IllegalThreadStateException running) {
                try { Thread.sleep(120); } catch (InterruptedException ie) {
                    Thread.currentThread().interrupt();
                    proc.destroyForcibly();
                    throw new IOException("解压被中断");
                }
            }
        }
        if (!exited) {
            proc.destroyForcibly();
            throw new IOException("解压超时（超过 " + (timeoutSec / 60) + " 分钟）");
        }
        try { gobbler.join(2000); } catch (InterruptedException ignored) {}
        String tail;
        synchronized (logLock) { tail = log.toString().trim(); }
        if (tail.length() > 600) tail = tail.substring(tail.length() - 600);
        if (code != 0) {
            String hint = "";
            String tl = tail.toLowerCase(Locale.ROOT);
            if (tl.contains("password") || tl.contains("encrypted")) hint = "（压缩包可能有密码保护，加密压缩包请先解压成散文件再导入）";
            throw new IOException("7-Zip 解压失败（退出码 " + code + "）" + hint + (tail.isEmpty() ? "" : "：" + tail));
        }
    }

    public static void deleteTreeQuietly(File f) {
        if (f == null || !f.exists()) return;
        if (f.isDirectory()) {
            File[] kids = f.listFiles();
            if (kids != null) for (File k : kids) deleteTreeQuietly(k);
        }
        f.delete();
    }
}
