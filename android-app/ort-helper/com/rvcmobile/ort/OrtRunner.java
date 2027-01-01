package com.rvcmobile.ort;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxTensorLike;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtException;
import ai.onnxruntime.OrtSession;

import java.io.File;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.LongBuffer;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Loaded via dalvik.system.DexClassLoader with librarySearchPath pointing to the extracted
 * ONNX Runtime (QNN build) .so directory. All arguments/return values use only bootstrap
 * Java types so no classloader identity issues occur between host and helper.
 */
public class OrtRunner {
    private static OrtEnvironment env;
    private static String engineDirPath = "";

    private static class Holder {
        OrtSession session;
        String label;
        String note;
        String key;
    }

    private static final Map<String, Holder> CACHE = new ConcurrentHashMap<>();

    private static synchronized OrtEnvironment getEnv(String engineDir) throws Exception {
        if (env == null) {
            engineDirPath = engineDir != null ? engineDir : "";
            System.setProperty("onnxruntime.native.path", engineDirPath);
            env = OrtEnvironment.getEnvironment();
        }
        return env;
    }

    public static String ping(String engineDir) throws Exception {
        getEnv(engineDir);
        return "ORT_OK";
    }

    private static int getThreads() {
        try {
            int t = Integer.parseInt(System.getProperty("rvc.ort.threads", "4"));
            return Math.max(1, Math.min(12, t));
        } catch (Throwable ignored) { return 4; }
    }

    private static Holder createHolder(OrtEnvironment environment, String key, String path, String backend, String qnnBackendPath, int threads) {
        Holder h = new Holder();
        h.key = key;
        OrtSession.SessionOptions so = null;
        try {
            so = new OrtSession.SessionOptions();
            so.setIntraOpNumThreads(threads);
            try { so.setInterOpNumThreads(1); } catch (Throwable ignored) {}
            if ("qnn".equals(backend)) {
                Map<String, String> q = new HashMap<>();
                if (qnnBackendPath != null && qnnBackendPath.length() > 0 && new File(qnnBackendPath).exists()) {
                    q.put("backend_path", qnnBackendPath);
                }
                so.addQnn(q);
                h.label = "QNN";
                h.note = "已挂载 QNN Execution Provider（backend_path=" + (q.containsKey("backend_path") ? qnnBackendPath : "默认") + "；不被 QNN 支持的算子由 ORT 图分区回退 CPU）";
            } else if ("nnapi".equals(backend)) {
                so.addNnapi();
                h.label = "NNAPI";
                h.note = "已挂载 Android NNAPI Execution Provider（NNAPI 驱动分配 NPU/DSP/GPU；不支持的子算子由 ORT 图分区留在 CPU 属正常）";
            } else {
                so.addCPU(true);
                h.label = "CPU";
                h.note = "宿主 ONNX Runtime CPU 推理";
            }
            h.session = environment.createSession(path, so);
            try { so.close(); } catch (Throwable ignored) {}
            return h;
        } catch (Throwable t) {
            try { if (so != null) so.close(); } catch (Throwable ignored) {}
            if ("cpu".equals(backend)) {
                throw new RuntimeException("CPU ONNX 会话创建失败：" + t.getMessage(), t);
            }
            // Transparent, honestly-reported fallback to CPU.
            try {
                OrtSession.SessionOptions soCpu = new OrtSession.SessionOptions();
                soCpu.setIntraOpNumThreads(threads);
                try { soCpu.setInterOpNumThreads(1); } catch (Throwable ignored) {}
                soCpu.addCPU(true);
                h.session = environment.createSession(path, soCpu);
                try { soCpu.close(); } catch (Throwable ignored) {}
                h.label = "CPU(回退)";
                h.note = backend.toUpperCase() + " 会话初始化失败，已明确回退宿主 CPU（" + threads + " 线程）：" + t.getMessage();
                return h;
            } catch (Throwable t2) {
                throw new RuntimeException(backend.toUpperCase() + " 初始化失败且 CPU 回退也失败：" + t2.getMessage(), t2);
            }
        }
    }

    private static byte[] runOnce(OrtEnvironment environment, Holder h, String[] names, long[][] dims, List<OnnxTensor> tensors, Map<String, OnnxTensorLike> inputs) throws Exception {
        OrtSession.Result result = null;
        try {
            result = h.session.run(inputs);
            OnnxValue v = result.get(0);
            if (!(v instanceof OnnxTensor)) throw new RuntimeException("输出第 0 项不是张量");
            FloatBuffer fb = ((OnnxTensor) v).getFloatBuffer();
            int n = fb.remaining();
            ByteBuffer rawOut = ByteBuffer.allocate(n * 4).order(ByteOrder.LITTLE_ENDIAN);
            FloatBuffer outBuf = rawOut.asFloatBuffer();
            outBuf.put(fb);
            return rawOut.array();
        } finally {
            if (result != null) try { result.close(); } catch (Throwable ignored) {}
            for (OnnxTensor t : tensors) try { t.close(); } catch (Throwable ignored) {}
        }
    }

    public static Object[] runSynth(String engineDir, String onnxPath, String backend, String qnnBackendPath,
                                    String[] names, int[] dtypes, long[][] dims, byte[][] raw) throws Exception {
        OrtEnvironment environment = getEnv(engineDir);
        int threads = getThreads();
        File f = new File(onnxPath);
        String key = onnxPath + "|" + backend + "|" + f.lastModified() + "|" + f.length() + "|" + qnnBackendPath + "|t" + threads;
        Holder h = CACHE.get(onnxPath);
        if (h == null || !key.equals(h.key) || h.session == null) {
            if (h != null && h.session != null) try { h.session.close(); } catch (Throwable ignored) {}
            h = createHolder(environment, key, onnxPath, backend, qnnBackendPath, threads);
            CACHE.put(onnxPath, h);
        }

        Map<String, OnnxTensorLike> inputs = new HashMap<>();
        List<OnnxTensor> tensors = new ArrayList<>();
        try {
            for (int i = 0; i < names.length; i++) {
                ByteBuffer bb = ByteBuffer.wrap(raw[i]).order(ByteOrder.LITTLE_ENDIAN);
                OnnxTensor t = (dtypes[i] == 1)
                        ? OnnxTensor.createTensor(environment, bb.asLongBuffer(), dims[i])
                        : OnnxTensor.createTensor(environment, bb.asFloatBuffer(), dims[i]);
                tensors.add(t);
                inputs.put(names[i], t);
            }
        } catch (Throwable ex) {
            for (OnnxTensor t : tensors) try { t.close(); } catch (Throwable ignored) {}
            throw ex;
        }

        final Holder hh = h;
        final String label = hh.label;
        final String note = hh.note;
        try {
            byte[] out = runOnce(environment, hh, names, dims, tensors, inputs);
            return new Object[]{label, note, out};
        } catch (Throwable runErr) {
            if (!("CPU".equals(label))) {
                // QNN/NNAPI graph run failed mid-execution -> clear honest fallback to CPU.
                try { hh.session.close(); } catch (Throwable ignored) {}
                CACHE.remove(onnxPath);
                Holder fallback = createHolder(environment, key, onnxPath, "cpu", "", threads);
                fallback.label = "CPU(运行异常回退)";
                fallback.note = label + " 推理执行异常，已明确回退 CPU：" + runErr.getMessage();
                CACHE.put(onnxPath, fallback);
                List<OnnxTensor> t2 = new ArrayList<>();
                Map<String, OnnxTensorLike> in2 = new HashMap<>();
                try {
                    for (int i = 0; i < names.length; i++) {
                        ByteBuffer bb = ByteBuffer.wrap(raw[i]).order(ByteOrder.LITTLE_ENDIAN);
                        OnnxTensor t = (dtypes[i] == 1)
                                ? OnnxTensor.createTensor(environment, bb.asLongBuffer(), dims[i])
                                : OnnxTensor.createTensor(environment, bb.asFloatBuffer(), dims[i]);
                        t2.add(t);
                        in2.put(names[i], t);
                    }
                    byte[] out = runOnce(environment, fallback, names, dims, t2, in2);
                    return new Object[]{fallback.label, fallback.note, out};
                } catch (Throwable e2) {
                    for (OnnxTensor t : t2) try { t.close(); } catch (Throwable ignored) {}
                    throw new RuntimeException("宿主推理与 CPU 回退均失败：" + e2.getMessage(), e2);
                }
            }
            throw new RuntimeException("宿主 ONNX 推理失败：" + runErr.getMessage(), runErr);
        }
    }
}
