package com.rvcmobile.app;

import java.io.ByteArrayOutputStream;
import java.io.FileDescriptor;
import java.io.FileInputStream;
import java.io.FilterInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.zip.Inflater;
import java.util.zip.InflaterInputStream;

/**
 * Reads ZIP entries directly from an already-open FileDescriptor using positional FileChannel reads.
 * Never re-opens /proc/self/fd/<n> as a path, which fails under Android SELinux/FUSE mount namespaces.
 */
public final class ApkBundleReader {
    public static final class Entry {
        public final String name;
        public final int method;
        public final long compressedSize;
        public final long uncompressedSize;
        public final long localHeaderOffset;
        Entry(String name, int method, long compressedSize, long uncompressedSize, long localHeaderOffset) {
            this.name = name; this.method = method; this.compressedSize = compressedSize;
            this.uncompressedSize = uncompressedSize; this.localHeaderOffset = localHeaderOffset;
        }
    }

    private static final int LFH = 0x04034b50;
    private static final int CDFH = 0x02014b50;
    private static final int EOCD = 0x06054b50;

    private final FileChannel channel;
    private final FileInputStream stream;
    private final Map<String, Entry> entries = new HashMap<>();

    public ApkBundleReader(FileDescriptor fd) throws Exception {
        this.stream = new FileInputStream(fd);
        this.channel = stream.getChannel();
        long size = channel.size();
        if (size <= 22) throw new IOException("文件长度异常：" + size);
        loadCentralDirectory(size);
        if (entries.isEmpty()) scanLocalHeaders(size);
        if (entries.isEmpty()) throw new IOException("未能在文件中解析出 ZIP 条目");
    }

    public List<String> listNames() { return new ArrayList<>(entries.keySet()); }

    public boolean contains(String name) { return entries.containsKey(name); }

    public long entrySize(String name) { Entry e = entries.get(name); return e == null ? -1 : e.uncompressedSize; }

    public void close() {
        // Closing channel closes the underlying FileDescriptor. EngineService must drop references afterwards.
        try { channel.close(); } catch (Exception ignored) {}
    }

    private void loadCentralDirectory(long fileSize) throws IOException {
        int tailLen = (int) Math.min(fileSize, 65557L);
        ByteBuffer tail = readAt(fileSize - tailLen, tailLen);
        byte[] b = tail.array();
        int eocdIdx = -1;
        for (int i = b.length - 22; i >= 0; i--) {
            if (u32(b, i) == EOCD) { eocdIdx = i; break; }
        }
        if (eocdIdx < 0) return;
        long cdSize = u32(b, eocdIdx + 12);
        long cdOff = u32(b, eocdIdx + 16);
        if (cdOff + cdSize > fileSize || cdSize > 64 * 1024 * 1024) return;
        ByteBuffer cd = readAt(cdOff, (int) cdSize);
        byte[] c = cd.array();
        int pos = 0;
        while (pos + 46 <= c.length && u32(c, pos) == CDFH) {
            int method = u16(c, pos + 10);
            long csize = u32(c, pos + 20);
            long usize = u32(c, pos + 24);
            int fnl = u16(c, pos + 28);
            int exl = u16(c, pos + 30);
            int cml = u16(c, pos + 32);
            long lho = u32(c, pos + 42);
            if (pos + 46 + fnl + exl + cml > c.length) break;
            String name = new String(c, pos + 46, fnl, StandardCharsets.UTF_8);
            entries.put(name, new Entry(name, method, csize, usize, lho));
            pos += 46 + fnl + exl + cml;
        }
    }

    private void scanLocalHeaders(long fileSize) throws IOException {
        long pos = 0;
        while (pos + 30 <= fileSize) {
            ByteBuffer h = readAt(pos, 30);
            byte[] b = h.array();
            if (u32(b, 0) != LFH) break;
            int method = u16(b, 8);
            long csize = u32(b, 18);
            long usize = u32(b, 22);
            int fnl = u16(b, 26);
            int exl = u16(b, 28);
            String name = new String(readAt(pos + 30, fnl).array(), StandardCharsets.UTF_8);
            entries.put(name, new Entry(name, method, csize, usize, pos));
            long next = pos + 30 + fnl + exl + csize;
            if (csize == 0 && method == 8) return; // data descriptor unknown size; central dir needed
            pos = next;
        }
    }

    public InputStream openEntry(String name) throws IOException {
        Entry e = entries.get(name);
        if (e == null) throw new IOException("ZIP 中找不到条目：" + name);
        ByteBuffer h = readAt(e.localHeaderOffset, 30);
        byte[] b = h.array();
        if (u32(b, 0) != LFH) throw new IOException("条目本地头损坏：" + name);
        int fnl = u16(b, 26);
        int exl = u16(b, 28);
        long dataStart = e.localHeaderOffset + 30L + fnl + exl;
        long dataEnd = dataStart + e.compressedSize;
        BoundedChannelInputStream raw = new BoundedChannelInputStream(channel, dataStart, e.compressedSize);
        if (e.method == 0) return raw;
        if (e.method == 8) return new InflaterInputStream(raw, new Inflater(true));
        throw new IOException("不支持的 ZIP 压缩方式 method=" + e.method);
    }

    private static final class BoundedChannelInputStream extends InputStream {
        private final FileChannel ch;
        private long pos, remaining;
        BoundedChannelInputStream(FileChannel ch, long pos, long remaining) { this.ch = ch; this.pos = pos; this.remaining = remaining; }
        @Override public int read() throws IOException {
            byte[] one = new byte[1];
            int n = read(one, 0, 1);
            return n < 0 ? -1 : (one[0] & 0xff);
        }
        @Override public int read(byte[] b, int off, int len) throws IOException {
            if (remaining <= 0) return -1;
            int toRead = (int) Math.min(len, remaining);
            ByteBuffer bb = ByteBuffer.allocate(toRead);
            int total = 0;
            while (total < toRead) {
                int n = ch.read(bb, pos + total);
                if (n < 0) break;
                if (n == 0) continue;
                total += n;
            }
            if (total <= 0) return -1;
            System.arraycopy(bb.array(), 0, b, off, total);
            pos += total;
            remaining -= total;
            return total;
        }
        @Override public long skip(long n) throws IOException {
            long s = Math.min(n, remaining);
            if (s > 0) { pos += s; remaining -= s; }
            return s;
        }
        @Override public int available() { return (int) Math.min(remaining, Integer.MAX_VALUE); }
        @Override public void close() { remaining = 0; }
    }

    private synchronized ByteBuffer readAt(long offset, int len) throws IOException {
        ByteBuffer bb = ByteBuffer.allocate(len);
        int total = 0;
        while (total < len) {
            int n = channel.read(bb, offset + total);
            if (n < 0) throw new IOException("读取偏移 " + offset + " 时提前到达文件末尾");
            if (n == 0) continue;
            total += n;
        }
        bb.flip();
        return bb;
    }

    private static int u16(byte[] b, int i) { return (b[i] & 0xff) | ((b[i + 1] & 0xff) << 8); }
    private static long u32(byte[] b, int i) { return u16(b, i) | ((long) u16(b, i + 2) << 16); }
}
