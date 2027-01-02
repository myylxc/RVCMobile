package com.rvcmobile.app;

import android.content.ContentProvider;
import android.content.ContentValues;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.net.Uri;
import android.os.ParcelFileDescriptor;
import android.provider.OpenableColumns;

import java.io.File;
import java.io.FileNotFoundException;

/** Minimal read-only provider so system PackageInstaller can read APKs in app-private storage without AndroidX. */
public class ApkInstallProvider extends ContentProvider {
    public static final String AUTHORITY = "com.rvcmobile.app.installprovider";

    public static Uri uriFor(File file) {
        return Uri.parse("content://" + AUTHORITY + "/" + android.net.Uri.encode(file.getName()));
    }

    private File resolveSafe(Uri uri) throws FileNotFoundException {
        if (uri == null) throw new FileNotFoundException("uri null");
        String name = uri.getLastPathSegment();
        if (name == null || name.contains("/") || name.contains("\\") || name.contains("..") || !name.endsWith(".apk")) {
            throw new FileNotFoundException("invalid file name");
        }
        File base = getContext().getExternalFilesDir("updates");
        if (base == null) base = new File(getContext().getFilesDir(), "updates");
        try {
            File f = new File(base, name);
            String expected = new File(base.getCanonicalPath(), name).getCanonicalPath();
            if (!f.getCanonicalPath().equals(expected)) throw new FileNotFoundException("path mismatch");
            if (!f.isFile()) throw new FileNotFoundException("not found: " + name);
            return f;
        } catch (FileNotFoundException e) {
            throw e;
        } catch (Exception e) {
            throw new FileNotFoundException(String.valueOf(e.getMessage()));
        }
    }

    @Override public boolean onCreate() { return true; }

    @Override public String getType(Uri uri) { return "application/vnd.android.package-archive"; }

    @Override public ParcelFileDescriptor openFile(Uri uri, String mode) throws FileNotFoundException {
        if (mode == null || !mode.startsWith("r")) throw new FileNotFoundException("read-only provider");
        return ParcelFileDescriptor.open(resolveSafe(uri), ParcelFileDescriptor.MODE_READ_ONLY);
    }

    @Override public Cursor query(Uri uri, String[] projection, String selection, String[] selectionArgs, String sortOrder) {
        try {
            File f = resolveSafe(uri);
            MatrixCursor mc = new MatrixCursor(new String[]{OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE}, 1);
            mc.addRow(new Object[]{f.getName(), f.length()});
            return mc;
        } catch (Exception e) {
            return null;
        }
    }

    @Override public Uri insert(Uri uri, ContentValues values) { throw new UnsupportedOperationException("read-only"); }
    @Override public int delete(Uri uri, String selection, String[] selectionArgs) { throw new UnsupportedOperationException("read-only"); }
    @Override public int update(Uri uri, ContentValues values, String selection, String[] selectionArgs) { throw new UnsupportedOperationException("read-only"); }
}
