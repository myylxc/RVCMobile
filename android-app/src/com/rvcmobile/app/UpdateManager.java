package com.rvcmobile.app;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.ByteArrayOutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;

/** GitHub Releases update checker and downloader (no external dependencies). */
public final class UpdateManager {
    public static final String REPO_URL = "https://github.com/myylxc/RVCMobile";
    public static final String API_LATEST = "https://api.github.com/repos/myylxc/RVCMobile/releases/latest";
    public static final String PAGE_LATEST = "https://github.com/myylxc/RVCMobile/releases/latest";
    public static final String CERT_YLXC = "cc71cd8b6d98f656dbaa2769e20c5152fd475f9a84654fe44aedda259760bf66";
    public static final String CERT_LEGACY = "5ed0ba3c448fb50d6d8fb9018b43ef013476b5e917aab7e06380227a9aa76689";

    public static class AssetInfo {
        public String name;
        public String url;
        public long size;
    }

    public static class ReleaseInfo {
        public String tag = "";
        public String name = "";
        public String notes = "";
        public boolean fromApi = true;
        public List<AssetInfo> assets = new ArrayList<>();
    }

    public interface Progress {
        void onProgress(long downloaded, long total);
    }

    public interface Cancel {
        boolean isCancelled();
    }

    private UpdateManager() {}

    private static HttpURLConnection openFollowing(String urlStr, int connectMs, int readMs) throws IOException {
        String cur = urlStr;
        for (int hop = 0; hop < 8; hop++) {
            URL u = new URL(cur);
            HttpURLConnection c = (HttpURLConnection) u.openConnection();
            c.setInstanceFollowRedirects(false);
            c.setConnectTimeout(connectMs);
            c.setReadTimeout(readMs);
            c.setRequestProperty("User-Agent", "RVCMobile-Updater/1.0 (Android; +https://github.com/myylxc/RVCMobile)");
            c.setRequestProperty("Accept", "application/vnd.github+json, */*");
            c.setUseCaches(false);
            c.setRequestProperty("Cache-Control", "no-cache");
            int code = c.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = c.getHeaderField("Location");
                c.disconnect();
                if (loc == null || loc.isEmpty()) throw new IOException("重定向响应缺少 Location 地址");
                cur = new URL(u, loc).toString();
                continue;
            }
            return c;
        }
        throw new IOException("链接重定向次数过多（超过 8 次）");
    }

    public static String normalizeProxyPrefix(String raw) {
        if (raw == null) return "";
        String s = raw.trim();
        if (s.isEmpty()) return "";
        if (!s.startsWith("https://") && !s.startsWith("http://")) s = "https://" + s;
        while (s.endsWith("/") && s.length() > 8) s = s.substring(0, s.length() - 1);
        return s + "/";
    }

    public static String applyProxy(String url, String proxyPrefix) {
        String p = normalizeProxyPrefix(proxyPrefix);
        return p.isEmpty() ? url : (p + url);
    }

    public static ReleaseInfo fetchLatestRelease() throws Exception {
        return fetchLatestRelease("");
    }

    public static ReleaseInfo fetchLatestRelease(String proxyPrefix) throws Exception {
        String p = normalizeProxyPrefix(proxyPrefix);
        Exception lastErr = null;
        if (!p.isEmpty()) {
            try { return fetchViaApi(p); } catch (Exception e) { lastErr = e; }
        }
        try { return fetchViaApi(""); } catch (Exception e) { lastErr = e; }
        // Fallback: try known API-capable community proxies to obtain full asset list & sizes
        // (handles direct API 403 rate-limit and user proxy like gh.monlor.com that only serves files).
        String[] apiFallbackProxies = {"https://gh-proxy.com/", "https://gh-proxy.org/", "https://edgeone.gh-proxy.org/"};
        for (String ap : apiFallbackProxies) {
            if (ap.equals(p)) continue;
            try { return fetchViaApi(ap); } catch (Exception e) { lastErr = e; }
        }
        try {
            ReleaseInfo info = fetchViaPageRedirect(!p.isEmpty() ? p : "");
            info.notes = "（GitHub API 暂时访问失败，已通过" + (!p.isEmpty() ? "代理" : "网页直连") + "跳转识别最新版本：" + tagShort(info.tag) + "）\n\n" + info.notes;
            return info;
        } catch (Exception e1) {
            try {
                ReleaseInfo info = fetchViaPageRedirect("");
                info.notes = "（GitHub API 暂时访问失败，已通过网页直连跳转识别最新版本：" + tagShort(info.tag) + "）\n\n" + info.notes;
                return info;
            } catch (Exception e2) {
                if (lastErr != null) throw new IOException("API 与网页跳转均失败：" + lastErr.getMessage() + " / " + e2.getMessage());
                throw e2;
            }
        }
    }

    private static ReleaseInfo fetchViaApi(String proxyPrefix) throws Exception {
        String baseApi = normalizeProxyPrefix(proxyPrefix).isEmpty() ? API_LATEST : (normalizeProxyPrefix(proxyPrefix) + API_LATEST);
        // Cache-buster query param so proxy edge caches never return an older cached /releases/latest tag.
        String apiUrl = baseApi + (baseApi.contains("?") ? "&" : "?") + "cb=" + System.currentTimeMillis();
        HttpURLConnection c = openFollowing(apiUrl, 10000, 12000);
        try {
            int code = c.getResponseCode();
            if (code != 200) throw new IOException("GitHub API HTTP " + code);
            InputStream in = c.getInputStream();
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int r;
            while ((r = in.read(buf)) > 0) bos.write(buf, 0, r);
            in.close();
            String body = new String(bos.toByteArray(), StandardCharsets.UTF_8);
            return parseReleaseJson(body);
        } finally {
            c.disconnect();
        }
    }

    public static ReleaseInfo parseReleaseJson(String body) throws Exception {
        JSONObject jo = new JSONObject(body);
        ReleaseInfo rel = new ReleaseInfo();
        rel.tag = jo.optString("tag_name", "");
        rel.name = jo.optString("name", "");
        rel.notes = jo.optString("body", "");
        rel.fromApi = true;
        JSONArray arr = jo.optJSONArray("assets");
        if (arr != null) {
            for (int i = 0; i < arr.length(); i++) {
                JSONObject a = arr.optJSONObject(i);
                if (a == null) continue;
                AssetInfo ai = new AssetInfo();
                ai.name = a.optString("name", "");
                ai.url = a.optString("browser_download_url", "");
                ai.size = a.optLong("size", 0L);
                if (!ai.name.isEmpty() && !ai.url.isEmpty()) rel.assets.add(ai);
            }
        }
        if (rel.tag.isEmpty() || rel.assets.isEmpty()) throw new IOException("GitHub Release 数据不完整（tag 或附件为空）");
        return rel;
    }

    private static ReleaseInfo fetchViaPageRedirect(String proxyPrefix) throws Exception {
        String pageUrl = normalizeProxyPrefix(proxyPrefix).isEmpty() ? PAGE_LATEST : (normalizeProxyPrefix(proxyPrefix) + PAGE_LATEST);
        HttpURLConnection c = openFollowingNoRedirect(pageUrl);
        try {
            int code = c.getResponseCode();
            String loc = c.getHeaderField("Location");
            if ((code == 302 || code == 301) && loc != null && loc.contains("/releases/tag/")) {
                String tag = loc.substring(loc.indexOf("/releases/tag/") + "/releases/tag/".length());
                int slash = tag.indexOf('/');
                if (slash >= 0) tag = tag.substring(0, slash);
                tag = tag.trim();
                if (!tag.isEmpty()) {
                    ReleaseInfo rel = new ReleaseInfo();
                    rel.tag = tag;
                    rel.name = tag;
                    rel.notes = "";
                    rel.fromApi = false;
                    String base = REPO_URL + "/releases/download/" + tag + "/";
                    addFallbackAsset(rel, "RVCMobile-" + tag + "-thin-update-arm64.apk", base);
                    addFallbackAsset(rel, "RVCMobile-" + tag + "-thin-legacy-sign-arm64.apk", base);
                    addFallbackAsset(rel, "ort-qnn-engine-arm64.zip", base);
                    addFallbackAsset(rel, "SHA256SUMS.txt", base);
                    return rel;
                }
            }
            throw new IOException("网页跳转解析失败（HTTP " + code + "）");
        } finally {
            c.disconnect();
        }
    }

    private static HttpURLConnection openFollowingNoRedirect(String urlStr) throws IOException {
        URL u = new URL(urlStr);
        HttpURLConnection c = (HttpURLConnection) u.openConnection();
        c.setInstanceFollowRedirects(false);
        c.setConnectTimeout(10000);
        c.setReadTimeout(10000);
        c.setRequestProperty("User-Agent", "RVCMobile-Updater/1.0");
        c.setUseCaches(false);
        c.setRequestProperty("Cache-Control", "no-cache");
        return c;
    }

    private static void addFallbackAsset(ReleaseInfo rel, String name, String base) {
        AssetInfo ai = new AssetInfo();
        ai.name = name;
        ai.url = base + name;
        ai.size = 0L;
        rel.assets.add(ai);
    }

    public static String tagShort(String tag) {
        if (tag == null) return "";
        return tag.startsWith("v") ? tag : ("v" + tag);
    }

    public static int[] versionNumbers(String tagOrVer) {
        String s = tagOrVer == null ? "" : tagOrVer.trim();
        if (s.startsWith("v") || s.startsWith("V")) s = s.substring(1);
        StringBuilder clean = new StringBuilder();
        for (int i = 0; i < s.length(); i++) {
            char ch = s.charAt(i);
            if ((ch >= '0' && ch <= '9') || ch == '.') clean.append(ch);
            else break;
        }
        String[] parts = clean.toString().split("\\.");
        int[] out = {0, 0, 0};
        for (int i = 0; i < 3 && i < parts.length; i++) {
            try { out[i] = Integer.parseInt(parts[i]); } catch (Exception ignored) {}
        }
        return out;
    }

    public static boolean isVersionNewer(String remoteTag, String localVersionName) {
        int[] a = versionNumbers(remoteTag), b = versionNumbers(localVersionName);
        for (int i = 0; i < 3; i++) {
            if (a[i] != b[i]) return a[i] > b[i];
        }
        return false;
    }

    /** Pick the APK asset matching installed signing cert so update never conflicts. */
    public static AssetInfo selectMatchingAsset(ReleaseInfo rel, String installedCertSha256, StringBuilder why) {
        List<AssetInfo> apks = new ArrayList<>();
        AssetInfo legacy = null, ylxc = null;
        for (AssetInfo a : rel.assets) {
            if (a.name.endsWith(".apk")) {
                apks.add(a);
                String low = a.name.toLowerCase();
                if (low.contains("legacy")) legacy = a;
                else if (ylxc == null) ylxc = a;
            }
        }
        if (apks.isEmpty()) return null;
        if (CERT_LEGACY.equalsIgnoreCase(installedCertSha256) && legacy != null) {
            if (why != null) why.append("检测到当前安装的是「旧证书签名包」，已自动匹配对应的旧证书覆盖包（保证可直接覆盖）");
            return legacy;
        }
        if (CERT_YLXC.equalsIgnoreCase(installedCertSha256) && ylxc != null) {
            if (why != null) why.append("检测到当前安装的是「ylxc 正式签名包」，已自动匹配正式签名覆盖包");
            return ylxc;
        }
        AssetInfo fallback = ylxc != null ? ylxc : apks.get(0);
        if (why != null) why.append("未识别到匹配的官方签名（可能是自签包），默认选中该包；若提示签名冲突请取消并手动选择对应包");
        return fallback;
    }

    public static void downloadToFile(String urlStr, File outPart, long expectedSize, Progress cb, Cancel cancel) throws Exception {
        File parent = outPart.getParentFile();
        if (parent != null && !parent.exists()) parent.mkdirs();
        HttpURLConnection c = openFollowing(urlStr, 12000, 25000);
        try {
            int code = c.getResponseCode();
            if (code != 200) throw new IOException("下载服务器返回 HTTP " + code);
            long total = c.getContentLengthLong();
            if (total <= 0) total = expectedSize;
            InputStream in = c.getInputStream();
            FileOutputStream fos = new FileOutputStream(outPart);
            try {
                byte[] buf = new byte[65536];
                long done = 0;
                long lastCb = 0;
                int r;
                while ((r = in.read(buf)) > 0) {
                    if (cancel != null && cancel.isCancelled()) throw new IOException("下载已取消");
                    fos.write(buf, 0, r);
                    done += r;
                    long now = System.currentTimeMillis();
                    if (cb != null && now - lastCb >= 200) {
                        lastCb = now;
                        cb.onProgress(done, total);
                    }
                }
                fos.flush();
                if (cb != null) cb.onProgress(done, total > 0 ? total : done);
            } finally {
                try { fos.close(); } catch (Exception ignored) {}
                try { in.close(); } catch (Exception ignored) {}
            }
            if (outPart.length() <= 0) throw new IOException("下载得到空文件");
            if (expectedSize > 0 && Math.abs(outPart.length() - expectedSize) > expectedSize * 0.02) {
                throw new IOException("下载文件大小异常（" + outPart.length() + " 字节，预期约 " + expectedSize + "）");
            }
        } finally {
            c.disconnect();
        }
    }

    public static String fetchTextSmall(String urlStr, Cancel cancel) throws Exception {
        HttpURLConnection c = openFollowing(urlStr, 10000, 15000);
        try {
            int code = c.getResponseCode();
            if (code != 200) return null;
            InputStream in = c.getInputStream();
            ByteArrayOutputStream bos = new ByteArrayOutputStream();
            byte[] buf = new byte[8192];
            int r;
            while ((r = in.read(buf)) > 0) {
                if (cancel != null && cancel.isCancelled()) return null;
                bos.write(buf, 0, r);
                if (bos.size() > 1024 * 1024) break;
            }
            in.close();
            return new String(bos.toByteArray(), StandardCharsets.UTF_8);
        } finally {
            c.disconnect();
        }
    }

    public static String findSha256InSums(String sumsText, String assetName) {
        if (sumsText == null || assetName == null) return null;
        String[] lines = sumsText.split("\\r?\\n");
        for (String line : lines) {
            String t = line.trim();
            if (t.isEmpty()) continue;
            String[] toks = t.split("\\s+");
            if (toks.length < 2) continue;
            String name = toks[1];
            if (name.startsWith("*")) name = name.substring(1);
            if (assetName.equals(name) && toks[0].matches("(?i)[0-9a-f]{64}")) {
                return toks[0].toLowerCase();
            }
        }
        return null;
    }

    public static String sha256OfFile(File f) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        InputStream in = new java.io.FileInputStream(f);
        try {
            byte[] buf = new byte[65536];
            int r;
            while ((r = in.read(buf)) > 0) md.update(buf, 0, r);
        } finally {
            in.close();
        }
        return toHex(md.digest());
    }

    public static String sha256OfBytes(byte[] data) throws Exception {
        return toHex(MessageDigest.getInstance("SHA-256").digest(data));
    }

    private static String toHex(byte[] b) {
        StringBuilder sb = new StringBuilder(b.length * 2);
        for (byte x : b) {
            String h = Integer.toHexString(x & 0xff);
            if (h.length() == 1) sb.append('0');
            sb.append(h);
        }
        return sb.toString();
    }
}
