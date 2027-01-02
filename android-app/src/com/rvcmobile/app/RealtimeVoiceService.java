package com.rvcmobile.app;

import android.Manifest;
import android.app.Notification;
import android.app.NotificationChannel;
import android.app.NotificationManager;
import android.app.PendingIntent;
import android.app.Service;
import android.content.Intent;
import android.content.pm.PackageManager;
import android.content.pm.ServiceInfo;
import android.media.AudioAttributes;
import android.media.AudioFormat;
import android.media.AudioRecord;
import android.media.AudioTrack;
import android.media.MediaRecorder;
import android.os.Build;
import android.os.IBinder;
import android.os.PowerManager;

import org.json.JSONObject;
import java.io.BufferedReader;
import java.io.ByteArrayOutputStream;
import java.io.DataInputStream;
import java.io.DataOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.io.RandomAccessFile;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.CopyOnWriteArrayList;

public class RealtimeVoiceService extends Service {
    public static final String ACTION_START = "com.rvcmobile.app.RT_START";
    public static final String ACTION_STOP = "com.rvcmobile.app.RT_STOP";
    private static final String CHANNEL_ID = "rvc_rt_voice";
    private static final int NOTIF_ID = 1025;

    public static volatile boolean running = false;
    public static volatile String statusText = "未运行";
    public static volatile String statsText = "";
    public static volatile String lastRecordingPath = "";
    public static volatile long framesProcessed = 0;

    private volatile boolean stopRequested = false;
    private volatile boolean cleanedUp = true;
    private int sessionSeq = 0;
    private int currentStartId = 0;
    private Thread workerThread;
    private Process pyProcess;
    private AudioRecord audioRecord;
    private AudioTrack audioTrack;
    private Socket controlSocket;
    private ServerSocket extStreamServer;
    private final List<Socket> extClients = new CopyOnWriteArrayList<>();
    private PowerManager.WakeLock wakeLock;
    private FileOutputStream wavOut;
    private File wavFile;

    private final int sampleRate = 48000;

    @Override public IBinder onBind(Intent intent) { return null; }

    @Override public int onStartCommand(Intent intent, int flags, int startId) {
        String action = intent != null ? intent.getAction() : "null";
        log("[实时变声] 收到服务指令 action=" + action + " startId=" + startId + " 当前running=" + running);
        if (intent != null && ACTION_STOP.equals(action)) {
            statusText = "正在停止…";
            stopAll("收到停止指令 ACTION_STOP（" + startId + "）");
            return START_NOT_STICKY;
        }
        if (intent == null || (intent.getAction() != null && !ACTION_START.equals(action))) {
            return START_NOT_STICKY;
        }
        if (running && !stopRequested) {
            statusText = "实时变声已在运行中（如需切换参数请先停止再开始）";
            log("[实时变声] 当前已在运行中，忽略重复启动请求");
            return START_STICKY;
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            statusText = "未授予麦克风权限，请先在实时变声页授予录音权限";
            log("[实时变声] 拒绝启动：未授予 RECORD_AUDIO 权限");
            return START_NOT_STICKY;
        }

        // Clean up any stale resources left from a previous non-running session before starting fresh.
        stopAll("新会话启动前清理旧资源");
        final int myStartId = startId;
        final int myGen;
        synchronized (this) {
            currentStartId = myStartId;
            myGen = ++sessionSeq;
            stopRequested = false;
            cleanedUp = false;
        }
        running = true;
        framesProcessed = 0;
        statsText = "初始化中…";
        statusText = "正在启动麦克风与实时引擎…";
        try {
            startForegroundCompat("RVC 实时变声运行中");
        } catch (Throwable t) {
            log("[实时变声] 启动前台通知失败：" + t);
        }
        acquireWakeLock();

        final Intent cfg = new Intent(intent);
        workerThread = new Thread(() -> runPipeline(cfg, myGen, myStartId), "rt-voice-worker-" + myGen);
        workerThread.start();
        return START_STICKY;
    }

    private void startForegroundCompat(String text) {
        NotificationManager nm = (NotificationManager) getSystemService(NOTIFICATION_SERVICE);
        if (Build.VERSION.SDK_INT >= 26 && nm != null) {
            NotificationChannel ch = new NotificationChannel(CHANNEL_ID, "实时变声服务", NotificationManager.IMPORTANCE_LOW);
            nm.createNotificationChannel(ch);
        }
        Intent open = new Intent(this, MainActivity.class);
        open.putExtra("openTab", 5);
        PendingIntent pi = PendingIntent.getActivity(this, 0, open, PendingIntent.FLAG_UPDATE_CURRENT | PendingIntent.FLAG_IMMUTABLE);
        Notification n = new Notification.Builder(this, Build.VERSION.SDK_INT >= 26 ? CHANNEL_ID : null)
                .setContentTitle("RVC 实时变声")
                .setContentText(text)
                .setSmallIcon(android.R.drawable.ic_btn_speak_now)
                .setContentIntent(pi)
                .setOngoing(true)
                .build();
        if (Build.VERSION.SDK_INT >= 29) {
            startForeground(NOTIF_ID, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE);
        } else {
            startForeground(NOTIF_ID, n);
        }
    }

    private void acquireWakeLock() {
        try {
            PowerManager pm = (PowerManager) getSystemService(POWER_SERVICE);
            wakeLock = pm.newWakeLock(PowerManager.PARTIAL_WAKE_LOCK, "rvcmobile:rt_voice");
            wakeLock.acquire();
        } catch (Throwable ignored) {}
    }

    private void log(String s) {
        EngineService eng = EngineService.sInstance;
        if (eng != null) eng.log(s);
    }

    private void runPipeline(Intent cfg, final int myGen, final int myStartId) {
        String mode = cfg.getStringExtra("mode");
        if (mode == null) mode = "dsp";
        String pthName = cfg.getStringExtra("pthName");
        String backend = cfg.getStringExtra("backend");
        if (backend == null) backend = "onnx_cpu";
        int pitchSemi = cfg.getIntExtra("pitchSemi", 0);
        int formantSemi = cfg.getIntExtra("formantSemi", 0);
        int blockMs = cfg.getIntExtra("blockMs", "onnx".equals(mode) ? 160 : 60);
        int extraMs = cfg.getIntExtra("extraMs", 700);
        boolean monitor = cfg.getBooleanExtra("monitor", false);
        boolean saveWav = cfg.getBooleanExtra("record", true);
        int extStreamPort = cfg.getIntExtra("extStreamPort", 0);
        boolean vadEnable = cfg.getBooleanExtra("vadEnable", true);
        int vadSensitivity = cfg.getIntExtra("vadSensitivity", 6);
        int vadHoldMs = cfg.getIntExtra("vadHoldMs", 700);
        String micSource = cfg.getStringExtra("micSource");
        if (micSource == null) micSource = "mic";
        boolean phraseMode = "onnx".equals(mode) && cfg.getBooleanExtra("phraseMode", true);
        int phraseHoldMs = cfg.getIntExtra("phraseHoldMs", 800);
        int phraseMaxMs = cfg.getIntExtra("phraseMaxMs", 4000);
        String hlsProfile = cfg.getStringExtra("hlsProfile");
        if (!"fast".equals(hlsProfile) && !"ultra".equals(hlsProfile)) hlsProfile = "stable";
        boolean hlsEnable = cfg.getBooleanExtra("hlsEnable", false);
        int hlsPort = cfg.getIntExtra("hlsPort", 47455);
        String hlsBitrate = cfg.getStringExtra("hlsBitrate");
        if (!"96k".equals(hlsBitrate) && !"192k".equals(hlsBitrate)) hlsBitrate = "128k";
        String vadSilenceMode = cfg.getStringExtra("vadSilenceMode");
        if (!"pass".equals(vadSilenceMode)) vadSilenceMode = "mute";

        try {
            EngineService eng = EngineService.sInstance;
            if (eng == null) throw new Exception("引擎服务未启动，请先在「环境」页初始化并绑定引擎服务");
            if (eng.isBusy()) throw new Exception("当前有离线推理任务正在运行，为避免 CPU 抢占请先完成或取消该任务再开启实时变声");
            eng.syncRuntimeScripts();

            int pyPort = pickFreePort();
            int hostOrtPort = 0;
            String hostOrtToken = "";
            String onnxGuestPath = "";

            if ("onnx".equals(mode)) {
                if (pthName == null || pthName.isEmpty()) throw new Exception("请先选择一个音色模型");
                statusText = "正在准备 ONNX 合成器模型（已转换则秒过）…";
                File onnxHost;
                if (pthName != null && pthName.startsWith("onnx:")) {
                    onnxHost = new File(eng.getOnnxModelsDir(), new File(pthName.substring(5)).getName());
                    if (!onnxHost.isFile()) throw new Exception("纯 ONNX 音色模型不存在：" + onnxHost.getName() + "，请在「模型」页重新导入");
                    log("[实时变声] 直接使用导入的纯 ONNX 音色模型：" + onnxHost.getName() + "（若 QNN/NNAPI 加载失败可切换 ONNX CPU 后端）");
                } else {
                    onnxHost = eng.ensureOnnxModelForPth(pthName);
                }
                if (onnxHost == null || !onnxHost.isFile()) throw new Exception("ONNX 合成器导出失败，请查看日志");
                onnxGuestPath = "/mnt/rvc/onnx_models/" + onnxHost.getName();
                log("[实时变声] 使用合成器模型：" + onnxGuestPath + "（后端=" + backend + "）");

                if ("onnx_qnn".equals(backend) || "onnx_nnapi".equals(backend)) {
                    OrtBridge bridge = eng.getOrtBridge();
                    if (!bridge.isEngineInstalled()) {
                        statusText = "正在下载宿主加速引擎（约 7.2MB）…";
                        bridge.downloadAndInstallEngine();
                    }
                    bridge.startServer();
                    hostOrtPort = bridge.getPort();
                    hostOrtToken = bridge.getToken();
                    if ("onnx_qnn".equals(backend) && !bridge.isQnnBackendInstalled()) {
                        throw new Exception("QNN NPU 加速需要 libQnnHtp.so：请先在「模型」页导入高通 QNN SDK 库 zip，或在实时变声页改用「宿主 NNAPI」/「ONNX CPU」");
                    }
                }
            }

            List<String> g = new ArrayList<>();
            g.add("RVC_HOST_SHARED_DIR=" + eng.sharedDir.getAbsolutePath());
            g.add("python");
            g.add("-u");
            g.add("/opt/rvc/scripts/realtime_voice_server.py");
            g.add("--port"); g.add(String.valueOf(pyPort));
            g.add("--mode"); g.add(mode);
            g.add("--pitch-semi"); g.add(String.valueOf(pitchSemi));
            g.add("--formant-semi"); g.add(String.valueOf(formantSemi));
            g.add("--backend"); g.add(backend);
            if (!onnxGuestPath.isEmpty()) { g.add("--onnx-model"); g.add(onnxGuestPath); }
            g.add("--host-ort-port"); g.add(String.valueOf(hostOrtPort));
            g.add("--host-ort-token"); g.add(hostOrtToken);
            g.add("--extra-ms"); g.add(String.valueOf(extraMs));
            g.add("--crossfade-ms"); g.add("20");
            g.add("--threads"); g.add(String.valueOf(eng.getPrefs().getInt("threads", 8)));
            g.add("--vad-enable"); g.add(("onnx".equals(mode) && vadEnable) ? "1" : "0");
            g.add("--vad-sensitivity"); g.add(String.valueOf(vadSensitivity));
            g.add("--vad-hold-ms"); g.add(String.valueOf(vadHoldMs));
            g.add("--vad-silence-mode"); g.add(vadSilenceMode);
            g.add("--hls-enable"); g.add(hlsEnable ? "1" : "0");
            g.add("--hls-port"); g.add(String.valueOf(hlsPort));
            g.add("--hls-bitrate"); g.add(hlsBitrate);
            g.add("--hls-seg-sec"); g.add("2.0");
            g.add("--hls-profile"); g.add(hlsProfile);
            g.add("--phrase-mode"); g.add(phraseMode ? "1" : "0");
            g.add("--phrase-hold-ms"); g.add(String.valueOf(phraseHoldMs));
            g.add("--phrase-max-ms"); g.add(String.valueOf(phraseMaxMs));

            ProcessBuilder pb = new ProcessBuilder(eng.buildProotArgs(g, "/opt/rvc/RVC"));
            Map<String, String> envMap = eng.prootOuterEnv();
            if (envMap != null) pb.environment().putAll(envMap);
            pb.directory(eng.rootfs);
            pb.redirectErrorStream(true);
            final Process pyProc = pb.start();
            pyProcess = pyProc;
            log("[实时变声] 已启动实时 Python 引擎进程（模式=" + mode + "，后端=" + backend + "）");

            // Monitor Python process exit (catches native segfault/abort or unexpected exit with no Python traceback).
            Thread pyMon = new Thread(() -> {
                try {
                    int code = pyProc.waitFor();
                    if (!stopRequested && myGen == sessionSeq) {
                        log("[实时变声] Python 引擎进程意外退出，exitCode=" + code + "（若是崩溃且无 Python 报错，通常是原生层异常或内存不足）");
                        stopAll("Python 引擎进程退出 exitCode=" + code);
                    }
                } catch (Throwable ignored) {}
            }, "rt-voice-pywait-" + myGen);
            pyMon.setDaemon(true);
            pyMon.start();

            final boolean[] rtFailed = {false};
            final String[] failMsg = {""};
            Thread logReader = new Thread(() -> {
                try (BufferedReader br = new BufferedReader(new InputStreamReader(pyProc.getInputStream(), StandardCharsets.UTF_8))) {
                    String line;
                    while ((line = br.readLine()) != null) {
                        if (line.startsWith("RT_STAT ")) {
                            try { JSONObject jo = new JSONObject(line.substring(8)); if (jo.optInt("phrase", 0) == 1) {
                                statsText = "整段变声已合成 " + jo.optInt("vad_inferred") + " 句 · 状态：" + jo.optString("vad") + " · 最近一句模型耗时 " + jo.optInt("phrase_cost_ms") + "ms";
                            } else {
                                statsText = "单块计算 " + jo.optString("cost_ms") + "ms · RTF " + jo.optString("rtf") + "（已处理 " + jo.optString("blocks") + " 块）"
                                    + (jo.optString("vad", "").isEmpty() ? "" : " · " + jo.optString("vad") + "（累计推理 " + jo.optInt("vad_inferred") + " 块 / 跳过静音 " + jo.optInt("vad_skipped") + " 块）");
                            } } catch (Throwable e2) { statsText = line.substring(8); }
                        } else if (line.startsWith("RT_LISTENING")) {
                            log("[实时变声] Python 引擎已监听本地端口 " + pyPort);
                        } else if (line.startsWith("RT_ERROR")) {
                            rtFailed[0] = true;
                            failMsg[0] = line;
                            log(line);
                            statusText = line;
                        } else {
                            log(line);
                        }
                    }
                } catch (Throwable ignored) {}
            }, "rt-voice-log-" + myGen);
            logReader.setDaemon(true);
            logReader.start();

            statusText = "等待实时引擎就绪（首次加载模型/编译 QNN 图可能需数十秒）…";
            Socket sock = null;
            long deadline = System.currentTimeMillis() + 30000;
            while (!stopRequested && System.currentTimeMillis() < deadline) {
                try {
                    sock = new Socket();
                    sock.connect(new InetSocketAddress(InetAddress.getByName("127.0.0.1"), pyPort), 1500);
                    break;
                } catch (Throwable t) {
                    if (sock != null) try { sock.close(); } catch (Throwable ignored) {}
                    sock = null;
                    Thread.sleep(200);
                }
            }
            if (sock == null) throw new Exception(rtFailed[0] ? failMsg[0] : "无法连接到实时引擎 TCP 端口");
            sock.setTcpNoDelay(true);
            sock.setSoTimeout(300000);
            controlSocket = sock;
            // Read only until first newline using single-byte reads so we never over-buffer audio replies.
            StringBuilder readySb = new StringBuilder();
            java.io.InputStream rawIn = sock.getInputStream();
            while (readySb.length() < 64) {
                int ch = rawIn.read();
                if (ch < 0 || ch == '\n') break;
                if (ch != '\r') readySb.append((char) ch);
            }
            String readyLine = readySb.toString();
            if (!"READY".equals(readyLine)) {
                throw new Exception("实时引擎初始化未成功：" + (rtFailed[0] ? failMsg[0] : (readyLine.isEmpty() ? "连接被对端关闭（未返回 READY）" : readyLine)));
            }

            int blockSamples = (sampleRate * blockMs) / 1000;
            blockSamples = (blockSamples / 64) * 64;
            if (blockSamples < 640) blockSamples = 640;
            final int bSamples = blockSamples;
            final int bBytes = bSamples * 2;

            int minBuf = AudioRecord.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT);
            int recBufSize = phraseMode ? Math.max(minBuf * 2, bBytes * 2) : Math.max(minBuf * 2, bBytes * 4);
            int srcPref = MediaRecorder.AudioSource.MIC;
            String srcLabel = "MIC 普通麦克风";
            if ("voice_comm".equals(micSource)) {
                srcPref = MediaRecorder.AudioSource.VOICE_COMMUNICATION; srcLabel = "VOICE_COMMUNICATION 通话降噪通道（带系统降噪/AEC）";
            } else if ("unprocessed".equals(micSource) && Build.VERSION.SDK_INT >= 24) {
                srcPref = MediaRecorder.AudioSource.UNPROCESSED; srcLabel = "UNPROCESSED 原始麦克风直录（不走系统降噪）";
            }
            AudioRecord ar = new AudioRecord(srcPref, sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, recBufSize);
            if (ar.getState() != AudioRecord.STATE_INITIALIZED && srcPref != MediaRecorder.AudioSource.MIC) {
                try { ar.release(); } catch (Throwable ignored) {}
                log("[实时变声] 所选麦克风源「" + srcLabel + "」初始化失败，已自动回退普通 MIC 麦克风");
                srcLabel = "MIC 普通麦克风（回退）";
                ar = new AudioRecord(MediaRecorder.AudioSource.MIC, sampleRate, AudioFormat.CHANNEL_IN_MONO, AudioFormat.ENCODING_PCM_16BIT, recBufSize);
            }
            audioRecord = ar;
            log("[实时变声] 输入音源：" + srcLabel);
            if (ar.getState() != AudioRecord.STATE_INITIALIZED) throw new Exception("麦克风初始化失败（AudioRecord 未就绪）");

            AudioTrack localAt = null;
            if (monitor) {
                int tMin = AudioTrack.getMinBufferSize(sampleRate, AudioFormat.CHANNEL_OUT_MONO, AudioFormat.ENCODING_PCM_16BIT);
                localAt = new AudioTrack.Builder()
                        .setAudioAttributes(new AudioAttributes.Builder().setUsage(AudioAttributes.USAGE_MEDIA).setContentType(AudioAttributes.CONTENT_TYPE_SPEECH).build())
                        .setAudioFormat(new AudioFormat.Builder().setSampleRate(sampleRate).setEncoding(AudioFormat.ENCODING_PCM_16BIT).setChannelMask(AudioFormat.CHANNEL_OUT_MONO).build())
                        .setBufferSizeInBytes(Math.max(tMin * 2, bBytes * 4))
                        .setTransferMode(AudioTrack.MODE_STREAM)
                        .build();
                audioTrack = localAt;
            }

            if (saveWav) {
                String ts = new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
                File outDir = new File(eng.sharedDir, "outputs");
                outDir.mkdirs();
                wavFile = new File(outDir, "rtvoice_" + ts + ".wav");
                wavOut = new FileOutputStream(wavFile);
                writeWavHeader(wavOut, 0, sampleRate);
            }

            if (extStreamPort > 0) {
                try {
                    final ServerSocket srvS = new ServerSocket(extStreamPort, 8, InetAddress.getByName("127.0.0.1"));
                    extStreamServer = srvS;
                    Thread acceptExt = new Thread(() -> {
                        while (!stopRequested && myGen == sessionSeq) {
                            try {
                                Socket c = srvS.accept();
                                c.setTcpNoDelay(true);
                                c.getOutputStream().write("RVC_PCM16_48000\n".getBytes(StandardCharsets.UTF_8));
                                c.getOutputStream().flush();
                                extClients.add(c);
                            } catch (Throwable t) { break; }
                        }
                    }, "rt-ext-accept");
                    acceptExt.setDaemon(true);
                    acceptExt.start();
                } catch (Throwable t) {
                    log("[实时变声] 外部 PCM 推流端口开启失败（不影响本地实时变声）：" + t.getMessage());
                }
            }

            if (stopRequested) throw new Exception("启动过程中被取消");
            ar.startRecording();
            if (localAt != null) localAt.play();

            DataInputStream in = new DataInputStream(rawIn);
            DataOutputStream out = new DataOutputStream(sock.getOutputStream());
            sock.setSoTimeout(120000);
            byte[] inBuf = new byte[bBytes];
            byte[] outBuf = new byte[Math.max(bBytes, 65536)];

            statusText = "实时变声中" + (monitor ? "（耳返开启）" : "（耳返关闭，正在录音/推流）") + (hlsEnable ? " · M3U8端口:" + hlsPort : "");
            log("[实时变声] 已开始实时采集与转换，块长 " + bSamples + " 样本（" + (bSamples * 1000 / sampleRate) + "ms），耳返=" + (monitor ? "开" : "关"));

            long lastUiMs = 0;
            while (!stopRequested && myGen == sessionSeq) {
                int got = 0;
                while (got < bBytes && !stopRequested && myGen == sessionSeq) {
                    int r = ar.read(inBuf, got, bBytes - got);
                    if (r < 0) throw new IOException("AudioRecord 读取异常码 " + r);
                    got += r;
                }
                if (stopRequested || myGen != sessionSeq) break;

                out.writeInt(bBytes);
                out.write(inBuf);
                out.flush();

                int retLen = in.readInt();
                if (retLen < 0 || retLen > 48000 * 2 * 30) throw new IOException("实时引擎返回帧长度异常：" + retLen);
                if (retLen > outBuf.length) outBuf = new byte[Math.min(retLen * 2, 48000 * 2 * 30)];
                int rg = 0;
                while (rg < retLen) {
                    int r = in.read(outBuf, rg, retLen - rg);
                    if (r < 0) throw new IOException("实时引擎连接断开（EOF）");
                    rg += r;
                }
                framesProcessed += retLen / 2;

                if (retLen > 0) {
                    if (localAt != null) {
                        int off = 0;
                        while (off < retLen) {
                            int w = localAt.write(outBuf, off, retLen - off);
                            if (w <= 0) break;
                            off += w;
                        }
                    }
                    if (wavOut != null) {
                        wavOut.write(outBuf, 0, retLen);
                    }
                    if (!extClients.isEmpty()) {
                        for (Socket ec : extClients) {
                            try {
                                ec.getOutputStream().write(outBuf, 0, retLen);
                                ec.getOutputStream().flush();
                            } catch (Throwable te) {
                                try { ec.close(); } catch (Throwable ignored) {}
                                extClients.remove(ec);
                            }
                        }
                    }
                }
                if (phraseMode && retLen > 0 && Build.VERSION.SDK_INT >= 23) {
                    drainStaleMic(ar, bBytes);
                }

                long now = System.currentTimeMillis();
                if (now - lastUiMs > 1000) {
                    lastUiMs = now;
                    eng.notifyChanged();
                }
            }
        } catch (Throwable t) {
            if (!stopRequested && myGen == sessionSeq) {
                statusText = "异常停止：" + String.valueOf(t.getMessage());
                log("[实时变声] 异常停止（" + t.getClass().getSimpleName() + "）：" + t.getMessage());
                stopAll("异常：" + t.getMessage());
            }
        } finally {
            // Always release per-run local pointers only if this run is still the current session.
            if (myGen == sessionSeq) {
                stopAll("工作线程结束");
            }
        }
    }

    private void drainStaleMic(AudioRecord ar, int bBytes) {
        try {
            byte[] tmp = new byte[Math.max(bBytes, 16384)];
            long disc = 0;
            while (!stopRequested) {
                int rr = ar.read(tmp, 0, tmp.length, AudioRecord.READ_NON_BLOCKING);
                if (rr <= 0) break;
                disc += rr;
                if (disc > 48000L * 2 * 20) break;
            }
            if (disc > (long) bBytes * 2) {
                log("[实时变声] 整段变声推理期间麦克风缓存积压了约 " + (disc / 96) + "ms 旧声音，已丢弃旧缓存保持最新输入（防延迟越滚越大）");
            }
        } catch (Throwable ignored) {}
    }

    private static int pickFreePort() throws IOException {
        try (ServerSocket ss = new ServerSocket(0, 1, InetAddress.getByName("127.0.0.1"))) {
            return ss.getLocalPort();
        }
    }

    private synchronized void stopAll(String reason) {
        if (cleanedUp) return;
        cleanedUp = true;
        stopRequested = true;
        try { if (controlSocket != null) controlSocket.close(); } catch (Throwable ignored) {}
        controlSocket = null;
        if (audioRecord != null) {
            try { if (audioRecord.getRecordingState() == AudioRecord.RECORDSTATE_RECORDING) audioRecord.stop(); } catch (Throwable ignored) {}
            try { audioRecord.release(); } catch (Throwable ignored) {}
            audioRecord = null;
        }
        if (audioTrack != null) {
            try { if (audioTrack.getPlayState() == AudioTrack.PLAYSTATE_PLAYING) audioTrack.stop(); } catch (Throwable ignored) {}
            try { audioTrack.release(); } catch (Throwable ignored) {}
            audioTrack = null;
        }
        if (pyProcess != null) {
            try { pyProcess.destroy(); } catch (Throwable ignored) {}
            pyProcess = null;
        }
        try { if (extStreamServer != null) extStreamServer.close(); } catch (Throwable ignored) {}
        extStreamServer = null;
        for (Socket ec : extClients) try { ec.close(); } catch (Throwable ignored) {}
        extClients.clear();

        if (wavOut != null) {
            try { wavOut.flush(); wavOut.close(); } catch (Throwable ignored) {}
            wavOut = null;
        }
        String recInfo = "";
        if (wavFile != null && wavFile.isFile()) {
            try (RandomAccessFile raf = new RandomAccessFile(wavFile, "rw")) {
                long total = raf.length();
                long dataBytes = Math.max(0, total - 44);
                raf.seek(4); raf.writeInt(Integer.reverseBytes((int) (36 + dataBytes)));
                raf.seek(40); raf.writeInt(Integer.reverseBytes((int) dataBytes));
                lastRecordingPath = wavFile.getAbsolutePath();
                recInfo = "，最近录音：" + lastRecordingPath;
                EngineService eng = EngineService.sInstance;
                if (eng != null) eng.getPrefs().edit().putString("lastRtRecording", lastRecordingPath).apply();
            } catch (Throwable ignored) {}
        }
        if (wakeLock != null && wakeLock.isHeld()) {
            try { wakeLock.release(); } catch (Throwable ignored) {}
            wakeLock = null;
        }
        running = false;
        if (statusText.startsWith("正在") || statusText.startsWith("实时变声中") || statusText.startsWith("等待")) {
            statusText = "已停止";
        }
        log("[实时变声] 已停止（原因：" + reason + "）" + recInfo);
        EngineService eng = EngineService.sInstance;
        if (eng != null) eng.notifyChanged();
        try { stopForeground(true); } catch (Throwable ignored) {}
        try { stopSelf(currentStartId); } catch (Throwable ignored) {}
    }

    private static void writeWavHeader(OutputStream out, long dataLen, int sr) throws IOException {
        ByteArrayOutputStream b = new ByteArrayOutputStream(44);
        int byteRate = sr * 2;
        int dataSize = (int) dataLen;
        b.write(new byte[]{'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'A', 'V', 'E', 'f', 'm', 't', ' '});
        b.write(new byte[]{16, 0, 0, 0, 1, 0, 1, 0});
        b.write(new byte[]{(byte) (sr & 0xff), (byte) ((sr >> 8) & 0xff), (byte) ((sr >> 16) & 0xff), (byte) ((sr >> 24) & 0xff)});
        b.write(new byte[]{(byte) (byteRate & 0xff), (byte) ((byteRate >> 8) & 0xff), (byte) ((byteRate >> 16) & 0xff), (byte) ((byteRate >> 24) & 0xff)});
        b.write(new byte[]{2, 0, 16, 0});
        b.write(new byte[]{'d', 'a', 't', 'a'});
        b.write(new byte[]{(byte) (dataSize & 0xff), (byte) ((dataSize >> 8) & 0xff), (byte) ((dataSize >> 16) & 0xff), (byte) ((dataSize >> 24) & 0xff)});
        out.write(b.toByteArray());
    }

    @Override public void onDestroy() {
        log("[实时变声] 系统回调 onDestroy()");
        stopAll("系统回调 onDestroy()");
        super.onDestroy();
    }

    @Override public void onTaskRemoved(Intent rootIntent) {
        log("[实时变声] 系统回调 onTaskRemoved()");
        stopAll("最近任务被移除 onTaskRemoved()");
        super.onTaskRemoved(rootIntent);
    }
}
