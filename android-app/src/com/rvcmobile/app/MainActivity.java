package com.rvcmobile.app;

import org.json.JSONObject;

import android.app.Activity;
import android.app.AlertDialog;
import android.content.ComponentName;
import android.content.Context;
import android.content.Intent;
import android.content.ServiceConnection;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.media.MediaPlayer;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Handler;
import android.os.IBinder;
import android.os.Looper;
import android.os.PowerManager;
import android.provider.Settings;
import android.text.InputType;
import android.view.View;
import android.view.ViewGroup;
import android.widget.ArrayAdapter;
import android.widget.Button;
import android.widget.CheckBox;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.SeekBar;
import android.widget.Spinner;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.ArrayList;
import java.util.HashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;

public class MainActivity extends Activity {
    private EngineService engine;
    private boolean bound;
    private final Handler main = new Handler(Looper.getMainLooper());
    private FrameLayout content;
    private TextView statusHeader, envStatusView, audioLabel, lastOutLabel, modelEmptyView;
    private TextView logText;
    private ScrollView logScroll;
    private Spinner modelSpinner, formatSpinner;
    private Spinner sepModelSpin, sepTypeSpin, sepFmtSpin;
    private TextView sepInputTv, sepModelInfoTv, sepStatusTv;
    private LinearLayout sepResultsBox;
    private List<JSONObject> sepModels = new ArrayList<>();
    private String sepInputStored = "", sepInputHost = "", sepInputDisp = "", sepResultsSig = "";
    private final String[] sepTypeVals = {"", "bs_roformer", "mel_band_roformer", "vr", "htdemucs", "scnet", "bandit", "bandit_v2", "apollo", "demucs", "mdx", "waveform"};
    private final String[] sepTypeLabels = {"自动识别（优先用目录/模型默认识别结果）", "bs_roformer", "mel_band_roformer", "vr", "htdemucs", "scnet", "bandit", "bandit_v2", "apollo", "demucs", "ONNX MDX 频谱分离（自动识别输入维度）", "ONNX 波形直进直出分离"};
    private final Runnable sepTicker = new Runnable() {
        @Override public void run() {
            if (isFinishing()) return;
            if (currentTab == 7 && engine != null) {
                updateSepStatusAndResults(false);
                main.postDelayed(this, 1000);
            }
        }
    };
    private File[] modelFiles = new File[0];
    private String selectedModel = "", audioUri = "", audioName = "", selectedFormat = "wav";
    private boolean skipSeparation = false;
    private final int[] pitch = {0}, indexPct = {30}, rmsPct = {100}, protectPct = {33}, vocalGainPct = {100}, accompGainPct = {85};
    private int currentTab = 0;
    private boolean autoPromptShown = false;
    private MediaPlayer player;
    private LinearLayout segListBox;
    private TextView segStatusText;
    private String segRenderedSig = "";
    private long lastSegCheckMs = 0;
    private TextView accompLabel;
    private String accompInputName = "", accompDispName = "";
    private LinearLayout histListBox;
    private TextView histStatusText;
    private String histRenderedSig = "";
    private String segDirOverride = "";

    private static final int REQ_AUDIO = 101, REQ_MODEL = 102, REQ_EXPORT = 103, REQ_ACCOMP = 106;
    private static final int REQ_ORT_ENGINE_ZIP = 110, REQ_QNN_SDK_ZIP = 111, REQ_RT_PERM = 112;
    private static final int REQ_TRAIN_AUDIO = 120, REQ_TRAIN_ZIP = 121;
    private static final int REQ_SEP_AUDIO = 122, REQ_MODEL_SEP = 123, REQ_MODEL_ONNX_VOICE = 124;
    private String[] voiceChoiceLabels = new String[0], voiceChoiceVals = new String[0];
    private String synthBackend = "pytorch";
    private String rtSelectedPth = "";
    private final int[] rtPitch = {0}, rtFormant = {0}, rtBlockMs = {160};
    private Spinner rtModeSpinner, rtBackendSpinner, rtModelSpinner;
    private CheckBox rtMonitorBox, rtRecordBox;
    private EditText rtStreamPortEdit;
    private EditText rtHlsPortEdit;
    private TextView rtStatusText, rtStatsText, rtLastFileText;
    private boolean pendingStartRt = false;
    private final Runnable rtTicker = new Runnable() {
        public void run() {
            if (currentTab == 5) { refreshRtStatusViews(); main.postDelayed(this, 1000); }
        }
    };

    private final EngineService.Listener engineListener = new EngineService.Listener() {
        public void onLog(String line) { scheduleLogRender(); }
        public void onChanged() {
            main.post(() -> {
                refreshHeader(); refreshEnvStatus();
                if (currentTab == 1) { refreshHistoryList(false); refreshSegmentList(false); }
                if (currentTab == 5) refreshRtStatusViews();
            });
        }
    };

    private final ServiceConnection conn = new ServiceConnection() {
        public void onServiceConnected(ComponentName name, IBinder service) {
            engine = ((EngineService.EngineBinder) service).service();
            bound = true;
            engine.addListener(engineListener);
            logText.setText("");
            for (String s : engine.snapshotLogs()) logText.append(s + "\n");
            refreshHeader(); refreshEnvStatus();
            if (!engine.areBundlesExtracted() && !autoPromptShown) {
                autoPromptShown = true;
                new AlertDialog.Builder(MainActivity.this)
                        .setTitle("首次使用：离线初始化运行环境")
                        .setMessage("安装包内已包含 Ubuntu rootfs、Conda 环境、PyTorch、官方 RVC 与底模。\n\n首次使用需要把压缩分卷解压到应用私有目录（无需联网，预计耗时数分钟到十几分钟）。请确保剩余存储约 10 GB，并保持屏幕常亮或后台保活。")
                        .setPositiveButton("开始离线解包", (d, w) -> engine.startInstall(false))
                        .setNegativeButton("稍后手动", null)
                        .show();
            }
        }
        public void onServiceDisconnected(ComponentName name) { bound = false; engine = null; }
    };

    @Override protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        skipSeparation = prefs().getBoolean("skipSep", false);
        accompInputName = prefs().getString("accompInputName", "");
        accompDispName = prefs().getString("accompDispName", "");
        buildRootUi();
        int openTabExtra = getIntent().getIntExtra("openTab", 0);
        if (openTabExtra > 0 && openTabExtra <= 8) showTab(openTabExtra);
        Intent si = new Intent(this, EngineService.class);
        if (Build.VERSION.SDK_INT >= 26) startForegroundService(si); else startService(si);
        bindService(si, conn, Context.BIND_AUTO_CREATE);
        if (Build.VERSION.SDK_INT >= 33 && checkSelfPermission("android.permission.POST_NOTIFICATIONS") != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[]{"android.permission.POST_NOTIFICATIONS"}, 9);
        }
        main.postDelayed(dlTicker, 500);
        if (getIntent().getBooleanExtra("showDownloadProgress", false)) {
            getIntent().removeExtra("showDownloadProgress");
            showTab(8);
            main.postDelayed(() -> showDownloadProgressDialog(), 300);
        }
    }

    @Override protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        if (intent != null && intent.getBooleanExtra("showDownloadProgress", false)) {
            intent.removeExtra("showDownloadProgress");
            showTab(8);
            main.postDelayed(() -> showDownloadProgressDialog(), 150);
        }
    }

    @Override protected void onDestroy() {
        main.removeCallbacks(rtTicker);
        main.removeCallbacks(trainTicker);
        main.removeCallbacks(sepTicker);
        main.removeCallbacks(dlTicker);
        try { if (dlDialog != null && dlDialog.isShowing()) dlDialog.dismiss(); } catch (Throwable ignored) {}
        if (player != null) { try { player.release(); } catch (Throwable ignored) {} player = null; }
        if (bound && engine != null) { engine.removeListener(engineListener); unbindService(conn); bound = false; }
        super.onDestroy();
    }

    private void buildRootUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(Ui.BG);

        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.VERTICAL);
        header.setPadding(Ui.dp(this, 16), Ui.dp(this, 10), Ui.dp(this, 16), Ui.dp(this, 4));
        TextView title = Ui.text(this, "RVC · AI 翻唱", 22, Ui.TEXT);
        title.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        statusHeader = Ui.text(this, "本地离线推理引擎", 12, Ui.MUTED);
        header.addView(title); header.addView(statusHeader);
        root.addView(header);

        HorizontalScrollView hsv = new HorizontalScrollView(this);
        hsv.setHorizontalScrollBarEnabled(false);
        LinearLayout tabs = new LinearLayout(this);
        String[] names = {"环境", "AI翻唱", "模型", "完整WebUI", "终端", "实时变声", "训练", "分离", "关于"};
        for (int i = 0; i < names.length; i++) {
            final int tab = i;
            Button b = Ui.button(this, names[i], i == 0 ? Ui.ACCENT : Color.parseColor("#25304A"));
            b.setMinWidth(Ui.dp(this, 90));
            b.setOnClickListener(v -> showTab(tab));
            tabs.addView(b);
        }
        hsv.addView(tabs);
        root.addView(hsv);

        content = new FrameLayout(this);
        LinearLayout.LayoutParams clp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, 0, 1f);
        root.addView(content, clp);

        LinearLayout logHead = Ui.row(this);
        logHead.setPadding(Ui.dp(this, 14), 0, Ui.dp(this, 10), 0);
        TextView lt = Ui.text(this, "实时运行日志", 12, Ui.MUTED);
        logHead.addView(lt, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Button clearLog = Ui.button(this, "清屏", Color.parseColor("#25304A"));
        clearLog.setTextSize(11);
        clearLog.setOnClickListener(v -> { if (engine != null) engine.clearLogs(); logText.setText(""); });
        logHead.addView(clearLog);
        root.addView(logHead);

        logScroll = new ScrollView(this);
        logScroll.setBackgroundColor(Color.parseColor("#0A0E17"));
        logText = new TextView(this);
        logText.setTextColor(Color.parseColor("#B8C8E8"));
        logText.setTextSize(11);
        logText.setTypeface(android.graphics.Typeface.MONOSPACE);
        logText.setPadding(Ui.dp(this, 10), Ui.dp(this, 6), Ui.dp(this, 10), Ui.dp(this, 8));
        logScroll.addView(logText);
        LinearLayout.LayoutParams llp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Ui.dp(this, 165));
        root.addView(logScroll, llp);
        setContentView(root);
        showTab(0);
    }

    private void showTab(int tab) {
        main.removeCallbacks(rtTicker);
        main.removeCallbacks(trainTicker);
        main.removeCallbacks(sepTicker);
        currentTab = tab;
        content.removeAllViews();
        LinearLayout col = new LinearLayout(this);
        col.setOrientation(LinearLayout.VERTICAL);
        ScrollView sv = new ScrollView(this);
        sv.addView(col);
        content.addView(sv);
        if (tab == 0) buildEnvPage(col);
        else if (tab == 1) buildCoverPage(col);
        else if (tab == 2) buildModelsPage(col);
        else if (tab == 3) buildWebUiPage(col);
        else if (tab == 4) buildTerminalPage(col);
        else if (tab == 5) buildRealtimePage(col);
        else if (tab == 6) buildTrainingPage(col);
        else if (tab == 7) { buildSepPage(col); main.postDelayed(sepTicker, 1000); }
        else buildAboutPage(col);
        refreshHeader(); refreshEnvStatus();
        if (currentTab == 5) { refreshRtStatusViews(); main.postDelayed(rtTicker, 1000); }
        if (currentTab == 6) { refreshTrainLiveLabel(); main.postDelayed(trainTicker, 1500); }
    }

    private Button addBtn(LinearLayout parent, String text, int color, Runnable r) {
        Button b = Ui.button(this, text, color);
        b.setOnClickListener(v -> r.run());
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, Ui.dp(this, 46), 1f);
        lp.setMargins(Ui.dp(this, 4), Ui.dp(this, 4), Ui.dp(this, 4), Ui.dp(this, 4));
        b.setLayoutParams(lp);
        LinearLayout row = parent;
        if (row.getChildCount() == 0 || !(row.getChildAt(row.getChildCount() - 1) instanceof LinearLayout && ((LinearLayout) row.getChildAt(row.getChildCount() - 1)).getTag() instanceof String)) {
            LinearLayout rrow = Ui.row(this);
            rrow.setTag("btnrow");
            rrow.addView(b);
            row.addView(rrow);
        } else {
            ((LinearLayout) row.getChildAt(row.getChildCount() - 1)).addView(b);
        }
        return b;
    }

    private void buildEnvPage(LinearLayout col) {
        LinearLayout c1 = Ui.card(this);
        c1.addView(Ui.title(this, "运行环境与离线组件"));
        envStatusView = Ui.text(this, "", 14, Ui.TEXT);
        c1.addView(envStatusView);
        col.addView(c1);

        addBtn(col, "解包 / 继续初始化（离线）", Ui.ACCENT, () -> { if (engine != null) engine.startInstall(false); });
        addBtn(col, "自检 proot / loader / PyTorch", Ui.GREEN, () -> { if (engine != null) engine.runSelfCheckAsync(); });
        addBtn(col, "取消当前解包或翻唱", Color.parseColor("#A63B4F"), () -> { if (engine != null) engine.cancelTask(); });
        addBtn(col, "强制重新解包全部分卷", Color.parseColor("#7A3345"), () -> {
            new AlertDialog.Builder(this).setTitle("强制重新解包？")
                    .setMessage("将重新读取全部离线分卷并覆盖 rootfs 中的运行文件，已导入的模型文件保留。确认继续？")
                    .setPositiveButton("重新解包", (d, w) -> { if (engine != null) engine.startInstall(true); })
                    .setNegativeButton("取消", null).show();
        });

        LinearLayout c2 = Ui.card(this);
        c2.addView(Ui.title(this, "proot 与 loader 兼容设置"));
        final CheckBox noSeccomp = Ui.check(this, "禁用 seccomp（PROOT_NO_SECCOMP=1，国产 ROM 兼容性更好）", prefs().getBoolean("noSeccomp", true));
        noSeccomp.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("noSeccomp", v).apply());
        c2.addView(noSeccomp);
        int cores = Math.max(1, Runtime.getRuntime().availableProcessors());
        int curTh = prefs().getInt("threads", 0);
        if (curTh <= 0) curTh = engine != null ? engine.defaultThreads() : Math.min(8, Math.max(4, cores));
        attachIntSeek(c2, "CPU 推理线程数（手机逻辑核心 " + cores + " 个，大小核机型建议对比 4～8 线程）", 15, Math.min(15, curTh - 1), p -> {
            prefs().edit().putInt("threads", p + 1).apply();
            return (p + 1) + " 线程";
        });
        c2.addView(Ui.text(this, "启动器已内置：libproot.so + loader（64/32 位）+ libtalloc2 + libandroid-shmem，并绑定 native 目录到 guest 同名路径。", 12, Ui.MUTED));
        col.addView(c2);

        LinearLayout upd = Ui.card(this);
        upd.addView(Ui.title(this, "增量更新（无需重下几 GB 全量包）"));
        upd.addView(Ui.text(this, "方式 A（几 KB～几 MB，不重装 APK）：导入补丁 .zip，支持替换 opt/rvc/ 代码与脚本、Python site-packages 第三方库、以及 proot_extra.conf（追加 proot 挂载/环境变量），SHA-256 校验后原子替换。\n方式 B（修原生 Java 界面或 proot 固定挂载）：安装同签名精简增量 APK（约 1.5MB，不含模型分卷）覆盖即可。", 12, Ui.MUTED));
        addBtn(upd, "导入脚本增量补丁 (.zip)", Ui.GREEN, () -> {
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE);
            it.setType("*/*");
            startActivityForResult(it, 104);
        });
        addBtn(upd, "指定本地全量APK（精简包解包用）", Ui.ACCENT, () -> {
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE);
            it.setType("*/*");
            startActivityForResult(it, 105);
        });
        upd.addView(Ui.text(this, "提示：若是在全量包解包途中就覆盖安装了精简包，精简包内不含 tar.xz 分卷，点上面按钮选中手机里原先下载的 RVC_AI翻唱 全量 .apk 文件即可直接继续解包（不重下、不复制）。", 12, Ui.MUTED));
        addBtn(upd, "选择本地离线分卷（多选 .tar.xz）", Ui.GREEN, () -> {
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE);
            it.setType("*/*");
            it.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            startActivityForResult(it, 108);
        });
        addBtn(upd, "在线下载离线分卷（每个分卷可单独下载）", Ui.GREEN, () -> {
            showTab(8);
            main.postDelayed(() -> showBundlePickerDialog(), 200);
        });
        String tarStat = engine != null ? engine.localTarXzStatus() : "";
        upd.addView(Ui.text(this, tarStat.isEmpty() ? "从 GitHub Releases 下载 6 个 .tar.xz 分卷后，点上方按钮一次性多选这 6 个文件即可离线解包（无需全量 APK）。" : tarStat + "。解包完成后分卷原文件保留在下载目录不会被动。", 12, Ui.MUTED));
        col.addView(upd);
        addBtn(col, "允许后台保活（避免系统杀进程）", Color.parseColor("#2E5B88"), () -> {
            try {
                Intent it = new Intent(Settings.ACTION_REQUEST_IGNORE_BATTERY_OPTIMIZATIONS, Uri.parse("package:" + getPackageName()));
                startActivity(it);
            } catch (Throwable t) { toast("请在系统设置里将本应用设为无限制后台运行"); }
        });
    }

    private LinearLayout makeSeek(LinearLayout parent, String label, int max, int initial, final java.util.function.IntFunction<String> fmt) {
        LinearLayout wrap = new LinearLayout(this); wrap.setOrientation(LinearLayout.VERTICAL);
        final TextView tv = Ui.text(this, label + "：" + fmt.apply(initial), 14, Ui.TEXT);
        SeekBar sb = new SeekBar(this); sb.setMax(max); sb.setProgress(initial); sb.setContentDescription(label);
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar s, int p, boolean u) { tv.setText(label + "：" + fmt.apply(p)); }
            public void onStartTrackingTouch(SeekBar s) {} public void onStopTrackingTouch(SeekBar s) {}
        });
        wrap.addView(tv); wrap.addView(sb);
        parent.addView(wrap);
        return wrap;
    }

    private void buildCoverPage(LinearLayout col) {
        refreshModels();
        LinearLayout c1 = Ui.card(this);
        c1.addView(Ui.title(this, "1. 歌曲与音色模型"));
        Button pick = Ui.button(this, "选择歌曲音频", Ui.ACCENT);
        pick.setOnClickListener(v -> { Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT); it.addCategory(Intent.CATEGORY_OPENABLE); it.setType("audio/*"); startActivityForResult(it, REQ_AUDIO); });
        c1.addView(pick);
        audioLabel = Ui.text(this, audioUri.isEmpty() ? "尚未选择音频（mp3/wav/flac/m4a 均可）" : ("已选：" + audioName), 13, Ui.TEXT);
        c1.addView(audioLabel);

        LinearLayout mr = Ui.row(this);
        refreshVoiceChoices();
        modelSpinner = new Spinner(this);
        ArrayAdapter<String> ad = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, voiceChoiceLabels.length > 0 ? voiceChoiceLabels : new String[]{"（无音色模型，可导入 .pth 或纯 .onnx）"});
        ad.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        modelSpinner.setAdapter(ad);
        modelSpinner.setContentDescription("选择音色模型（.pth 或导入的纯 ONNX 音色模型）");
        mr.addView(modelSpinner, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        Button importBtn = Ui.button(this, "导入音色", Ui.GREEN);
        importBtn.setContentDescription("导入音色模型（支持 .pth、.index、ONNX 音色模型及压缩包）");
        importBtn.setOnClickListener(v -> pickModelFiles(REQ_MODEL));
        mr.addView(importBtn);
        c1.addView(mr);
        modelSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) {
                if (voiceChoiceVals.length > 0 && pos >= 0 && pos < voiceChoiceVals.length) selectedModel = voiceChoiceVals[pos];
            }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        if (voiceChoiceVals.length > 0) selectedModel = voiceChoiceVals[0];
        c1.addView(Ui.text(this, "支持导入 .pth 音色或纯 .onnx 音色合成模型（纯 ONNX 模型自动走 ONNX 声码器，无需 .pth；索引对纯 ONNX 模型不适用，开启索引失败会自动按索引率 0 重试）。没有对应索引时把索引混合率设为 0。", 12, Ui.MUTED));
        col.addView(c1);

        LinearLayout c2 = Ui.card(this);
        c2.addView(Ui.title(this, "2. 官方 RVC 推理参数"));
        attachIntSeek(c2, "变调（半音，女声/男声跨八度常用 ±12）", 24, pitch[0] + 12, p -> { pitch[0] = p - 12; return String.valueOf(p - 12); });
        attachIntSeek(c2, "索引混合率（无索引设为 0）", 100, indexPct[0], p -> { indexPct[0] = p; return p + "%"; });
        attachIntSeek(c2, "RMS 响度包络混合", 100, rmsPct[0], p -> { rmsPct[0] = p; return p + "%"; });
        attachIntSeek(c2, "清辅音保护 protect", 50, protectPct[0], p -> { protectPct[0] = p; return String.format(Locale.CHINA, "%.2f", p / 100.0); });
        final int[] segChoices = {10, 15, 20, 30};
        final String[] segLabels = {"10 秒（最省内存）", "15 秒（默认推荐）", "20 秒", "30 秒（官方原值）"};
        Spinner segSpinner = new Spinner(this);
        ArrayAdapter<String> segAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, segLabels);
        segAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        segSpinner.setAdapter(segAd);
        segSpinner.setContentDescription("低内存分段时长");
        int savedSeg = prefs().getInt("segSec", 15);
        int segIdx = 1;
        for (int i = 0; i < segChoices.length; i++) if (segChoices[i] == savedSeg) segIdx = i;
        segSpinner.setSelection(segIdx);
        segSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { prefs().edit().putInt("segSec", segChoices[pos]).apply(); }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        c2.addView(Ui.text(this, "低内存分段时长（段越短越省运行内存，段间自动重叠衔接）", 13, Ui.MUTED));
        c2.addView(segSpinner);

        final String[] sbVals = {"pytorch", "onnx_cpu", "onnx_qnn", "onnx_nnapi"};
        String[] sbLabels = {
            "官方 PyTorch（原版行为，最稳）",
            "ONNX 合成器（CPU 推理，免额外原生库）",
            "ONNX 合成器 + 宿主 QNN NPU（需高通 QNN SDK 库）",
            "ONNX 合成器 + 宿主 NNAPI（系统硬件加速）"
        };
        synthBackend = prefs().getString("synthBackend", "pytorch");
        Spinner sbSpinner = new Spinner(this);
        ArrayAdapter<String> sbAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, sbLabels);
        sbAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        sbSpinner.setAdapter(sbAd);
        sbSpinner.setContentDescription("声码器合成后端选择");
        int sbSel = 0;
        for (int i = 0; i < sbVals.length; i++) if (sbVals[i].equals(synthBackend)) sbSel = i;
        sbSpinner.setSelection(sbSel);
        sbSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { synthBackend = sbVals[pos]; prefs().edit().putString("synthBackend", synthBackend).apply(); }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        c2.addView(Ui.text(this, "声码器合成后端（选 ONNX 会自动把所选 .pth 转为合成器 ONNX，已转换且哈希一致则秒复用）", 13, Ui.MUTED));
        c2.addView(sbSpinner);
        c2.addView(Ui.text(this, "说明：ONNX 合成短内容通常比原版分段 PyTorch 更快，具体提速倍数因手机芯片而异。选 QNN NPU 需先在「模型」页安装加速引擎并导入高通 QNN SDK 库（本开源包不含高通专有库）；QNN 失败会明确回退 CPU 并在日志标明，绝不假装加速生效。", 12, Ui.MUTED));
        LinearLayout optCard = Ui.card(this);
        optCard.addView(Ui.title(this, "独立加速优化开关（默认关闭，防负优化）"));
        optCard.addView(Ui.text(this, "以下两个开关相互独立，可按需单独开启做对比测试。若开启后音质异常、速度反而变慢或设备不兼容，关闭对应开关即可恢复原行为；两种模式的分段缓存互相隔离，不会串用。", 12, Ui.MUTED));
        final CheckBox cbBucket = Ui.check(this, "开关①：ONNX 定长桶补齐（减少 NNAPI 换形状重编译，仅对 ONNX 声码器生效）", prefs().getBoolean("onnxBucketPad", false));
        cbBucket.setContentDescription("开关一，ONNX 声码器定长桶补齐加速，勾选开启");
        cbBucket.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("onnxBucketPad", v).apply());
        optCard.addView(cbBucket);

        final CheckBox cbHub = Ui.check(this, "开关②：HuBERT 特征提取改用宿主 ONNX 加速（首次开启自动导出约 360MB）", prefs().getBoolean("hubertOnnx", false));
        cbHub.setContentDescription("开关二，HuBERT 特征提取改用宿主 ONNX 加速，勾选开启");
        cbHub.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("hubertOnnx", v).apply());
        optCard.addView(cbHub);

        final String[] hubBeVals = {"cpu", "nnapi"};
        String[] hubBeLabels = {"HuBERT ONNX 后端：宿主 CPU（推荐默认，稳且快）", "HuBERT ONNX 后端：宿主 NNAPI（实验，适合 NPU 兼容好的机型）"};
        String savedHubBe = prefs().getString("hubertOnnxBackend", "cpu");
        Spinner hubBeSpin = new Spinner(this);
        ArrayAdapter<String> hubBeAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, hubBeLabels);
        hubBeAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        hubBeSpin.setAdapter(hubBeAd);
        hubBeSpin.setSelection("nnapi".equals(savedHubBe) ? 1 : 0);
        hubBeSpin.setContentDescription("HuBERT ONNX 推理后端选择");
        hubBeSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { prefs().edit().putString("hubertOnnxBackend", hubBeVals[pos]).apply(); }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        optCard.addView(hubBeSpin);

        final String[] hubVerVals = {"auto", "v1", "v2"};
        String[] hubVerLabels = {"HuBERT 版本：自动匹配模型（推荐）", "HuBERT 版本：v1（256维特征模型）", "HuBERT 版本：v2（768维特征模型）"};
        String savedHubVer = prefs().getString("hubertOnnxVersion", "auto");
        Spinner hubVerSpin = new Spinner(this);
        ArrayAdapter<String> hubVerAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, hubVerLabels);
        hubVerAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        hubVerSpin.setAdapter(hubVerAd);
        int hvIdx = 0;
        for (int i = 0; i < hubVerVals.length; i++) if (hubVerVals[i].equals(savedHubVer)) hvIdx = i;
        hubVerSpin.setSelection(hvIdx);
        hubVerSpin.setContentDescription("HuBERT 版本选择");
        hubVerSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { prefs().edit().putString("hubertOnnxVersion", hubVerVals[pos]).apply(); }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        optCard.addView(hubVerSpin);
        optCard.addView(Ui.text(this, "说明：开启 HuBERT ONNX 后若推理异常会自动回退官方 PyTorch HuBERT 并在日志写明，不会直接中断翻唱。", 12, Ui.MUTED));
        col.addView(optCard);

        attachIntSeek(c2, "人声增益", 200, vocalGainPct[0], p -> { vocalGainPct[0] = p; return p + "%"; });
        attachIntSeek(c2, "伴奏增益", 150, accompGainPct[0], p -> { accompGainPct[0] = p; return p + "%"; });
        col.addView(c2);

        LinearLayout c3 = Ui.card(this);
        c3.addView(Ui.title(this, "3. 一键翻唱（分离 → 官方 RVC → 混音）"));
        formatSpinner = new Spinner(this);
        String[] fmts = {"wav", "mp3", "flac", "m4a"};
        ArrayAdapter<String> fad = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, fmts);
        fad.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        formatSpinner.setAdapter(fad);
        c3.addView(formatSpinner);
        formatSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { selectedFormat = fmts[pos]; }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        final CheckBox skip = Ui.check(this, "纯人声模式：输入已是纯人声（勾选后跳过分离）", skipSeparation);
        skip.setContentDescription("勾选纯人声模式，输入为纯人声时跳过伴奏分离");
        skip.setOnCheckedChangeListener((b, v) -> { skipSeparation = v; prefs().edit().putBoolean("skipSep", v).apply(); refreshAccompLabel(); });
        c3.addView(skip);
        accompLabel = Ui.text(this, "", 13, Ui.TEXT);
        c3.addView(accompLabel);
        addBtn(c3, "选择伴奏音频", Ui.ACCENT, () -> {
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE); it.setType("audio/*");
            startActivityForResult(it, REQ_ACCOMP);
        });
        addBtn(c3, "清除伴奏选择", Color.parseColor("#A63B4F"), () -> {
            accompInputName = ""; accompDispName = "";
            prefs().edit().remove("accompInputName").remove("accompDispName").apply();
            refreshAccompLabel();
        });
        c3.addView(Ui.text(this, "伴奏规则：未勾选纯人声时，选了伴奏就用你的伴奏混音，不选则用分离出的伴奏；勾选纯人声时跳过分离，若选了伴奏会在合成完后把新声与伴奏按分段长度逐段对齐混合成完整成品（不选伴奏则只输出纯人声）。", 12, Ui.MUTED));
        refreshAccompLabel();
        col.addView(c3);

        addBtn(col, "开始生成 AI 翻唱", Ui.GREEN, () -> {
            if (engine == null) return;
            if (audioUri.isEmpty()) { toast("请先选择歌曲音频"); return; }
            if (voiceChoiceVals.length == 0) { toast("请先导入一个音色模型（.pth 或纯 .onnx）"); showTab(2); return; }
            segDirOverride = "";
            Map<String, Object> p = new HashMap<>();
            p.put("audioUri", audioUri); p.put("audioName", audioName); p.put("model", selectedModel);
            p.put("pitch", pitch[0]); p.put("indexRate", indexPct[0] / 100.0f); p.put("rmsMix", rmsPct[0] / 100.0f);
            p.put("protect", protectPct[0] / 100.0f); p.put("vocalGain", vocalGainPct[0] / 100.0f);
            p.put("accompGain", accompGainPct[0] / 100.0f); p.put("format", selectedFormat); p.put("skipSeparation", skipSeparation);
            p.put("segSec", prefs().getInt("segSec", 15));
            p.put("synthBackend", synthBackend);
            p.put("bucketPad", prefs().getBoolean("onnxBucketPad", false));
            p.put("hubertOnnx", prefs().getBoolean("hubertOnnx", false));
            p.put("hubertOnnxBackend", prefs().getString("hubertOnnxBackend", "cpu"));
            p.put("hubertOnnxVersion", prefs().getString("hubertOnnxVersion", "auto"));
            p.put("accompInputName", accompInputName);
            engine.startCover(p);
        });
        addBtn(col, "取消翻唱", Color.parseColor("#A63B4F"), () -> { if (engine != null) engine.cancelTask(); });
        addBtn(col, "试听最近成品", Ui.ACCENT, this::playLastOutput);
        addBtn(col, "导出最近成品", Ui.ACCENT, this::exportLastOutput);
        addBtn(col, "导出最近纯人声", Ui.GREEN, () -> {
            String last = prefs().getString("lastOutput", "");
            File f = last.isEmpty() ? null : new File(last).getParentFile() != null ? new File(new File(last).getParentFile(), "converted_vocal.wav") : null;
            if (f != null && f.isFile()) exportFile(f.getAbsolutePath(), "翻唱纯人声_" + System.currentTimeMillis() + ".wav");
            else toast("暂无可导出的纯人声文件（整首合成完成后生成 converted_vocal.wav）");
        });
        addBtn(col, "导出最近伴奏", Ui.GREEN, () -> {
            String last = prefs().getString("lastOutput", "");
            File d = last.isEmpty() ? null : new File(last).getParentFile();
            File f = d == null ? null : new File(d, "original_accompaniment.wav");
            if (f != null && !f.isFile() && d != null) f = new File(d, "used_accompaniment.wav");
            if (f != null && f.isFile()) exportFile(f.getAbsolutePath(), "伴奏_" + System.currentTimeMillis() + ".wav");
            else toast("暂无可导出的伴奏文件");
        });
        lastOutLabel = Ui.text(this, "最近成品：" + (prefs().getString("lastOutput", "无")), 12, Ui.MUTED);
        col.addView(lastOutLabel);

        LinearLayout cSeg = Ui.card(this);
        cSeg.addView(Ui.title(this, "分段试听（边算边出，点片段即播）"));
        cSeg.addView(Ui.text(this, "每算完一段就立即生成裁剪好重叠区的纯人声片段。切出去再回来、甚至进程被系统杀掉后，已生成的片段也都能点听。进程中断时重选同一音频与参数点开始，已算完的段会走断点缓存直接续算。", 12, Ui.MUTED));
        segStatusText = Ui.text(this, "正在检查已生成片段…", 13, Ui.TEXT);
        cSeg.addView(segStatusText);
        addBtn(cSeg, "刷新分段列表", Ui.ACCENT, () -> refreshSegmentList(true));
        addBtn(cSeg, "看最新任务分段", Color.parseColor("#3B5B92"), () -> { segDirOverride = ""; refreshSegmentList(true); });
        addBtn(cSeg, "停止片段播放", Color.parseColor("#A63B4F"), () -> { if (player != null) { try { player.stop(); } catch (Throwable ignored) {} player.release(); player = null; } });
        segListBox = new LinearLayout(this);
        segListBox.setOrientation(LinearLayout.VERTICAL);
        cSeg.addView(segListBox);
        col.addView(cSeg);
        refreshSegmentList(true);

        LinearLayout cHist = Ui.card(this);
        cHist.addView(Ui.title(this, "历史记录（未完成可继续推理 · 长按删除）"));
        cHist.addView(Ui.text(this, "每次任务（含未推完中断的）都会保留在这里。点「继续推理」会沿用原来的音频、参数和任务目录，已分离的人声与已算完的分段自动复用。长按卡片或点删除按钮可连同断点缓存一起清除。", 12, Ui.MUTED));
        histStatusText = Ui.text(this, "", 13, Ui.TEXT);
        cHist.addView(histStatusText);
        addBtn(cHist, "刷新历史记录", Ui.ACCENT, () -> refreshHistoryList(true));
        histListBox = new LinearLayout(this);
        histListBox.setOrientation(LinearLayout.VERTICAL);
        cHist.addView(histListBox);
        col.addView(cHist);
        refreshHistoryList(true);
    }

    private void refreshAccompLabel() {
        if (accompLabel == null) return;
        String base = (accompInputName == null || accompInputName.isEmpty())
                ? "当前未选伴奏" : ("当前伴奏：" + (accompDispName.isEmpty() ? accompInputName : accompDispName));
        if (skipSeparation) {
            accompLabel.setText(base + (accompInputName.isEmpty() ? "（纯人声输入：跳过分离，输出纯人声）" : "（纯人声输入：跳过分离，合成后与伴奏混合）"));
        } else {
            accompLabel.setText(base + (accompInputName.isEmpty() ? "（整曲输入：使用自动分离出的伴奏）" : "（整曲输入：使用你选的伴奏代替分离伴奏混音）"));
        }
    }

    private void playFile(String path, String label) {
        if (path == null || path.isEmpty() || !new File(path).isFile()) { toast("文件不存在：" + label); return; }
        try {
            if (player != null) { try { player.stop(); } catch (Throwable ignored) {} player.release(); }
            player = new MediaPlayer();
            player.setDataSource(path);
            player.setOnPreparedListener(MediaPlayer::start);
            player.prepareAsync();
            toast("正在播放：" + label);
        } catch (Throwable t) { toast("播放失败：" + t.getMessage()); }
    }

    private Button fullBtn(LinearLayout parent, String label, int color, Runnable r) {
        Button b = Ui.button(this, label, color);
        b.setOnClickListener(v -> r.run());
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Ui.dp(this, 44));
        lp.setMargins(0, Ui.dp(this, 3), 0, Ui.dp(this, 3));
        b.setLayoutParams(lp);
        parent.addView(b);
        return b;
    }

    private void refreshHistoryList(boolean force) {
        if (histListBox == null || engine == null) return;
        List<org.json.JSONObject> jobs = engine.listCoverHistory();
        StringBuilder sb = new StringBuilder();
        for (org.json.JSONObject o : jobs) {
            sb.append(o.optString("jobId")).append(':').append(o.optInt("segCount", 0))
              .append(':').append(o.optBoolean("finished", false)).append(';');
        }
        String sig = sb.toString();
        if (!force && sig.equals(histRenderedSig)) return;
        histRenderedSig = sig;
        histListBox.removeAllViews();
        int unfinished = 0;
        for (org.json.JSONObject o : jobs) if (!o.optBoolean("finished", false)) unfinished++;
        histStatusText.setText(jobs.isEmpty() ? "暂无历史任务。开始翻唱后会自动记录。" : ("共 " + jobs.size() + " 条记录，其中 " + unfinished + " 条未完成可继续推理："));
        for (org.json.JSONObject o : jobs) {
            String jobId = o.optString("jobId");
            String song = o.optString("audioName", jobId);
            boolean fin = o.optBoolean("finished", false);
            int segCount = o.optInt("segCount", 0);
            LinearLayout item = Ui.card(this);
            item.setPadding(Ui.dp(this, 12), Ui.dp(this, 8), Ui.dp(this, 12), Ui.dp(this, 8));
            String when = new java.text.SimpleDateFormat("MM-dd HH:mm", Locale.CHINA).format(new java.util.Date(o.optLong("startTime", System.currentTimeMillis())));
            TextView tvTitle = Ui.text(this, song + "  ·  " + when, 15, Ui.TEXT);
            tvTitle.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
            item.addView(tvTitle);
            TextView tvSt = Ui.text(this, fin ? ("✅ 已完成，已生成完整成品") : ("⏳ 未完成 · 已生成 " + segCount + " 个分段片段" + (o.optBoolean("hasMeta", true) ? "" : "（旧版任务，续推需重选同音频参数）")), 13, fin ? Ui.GREEN : Color.parseColor("#E8B85C"));
            item.addView(tvSt);
            item.addView(Ui.text(this, "音色 " + o.optString("model", "") + " | 变调 " + o.optInt("pitch", 0) + " | " + o.optInt("segSec", 15) + "s分段 | " + (o.optBoolean("skipSeparation", false) ? "纯人声模式" : "分离模式"), 12, Ui.MUTED));

            if (fin) {
                fullBtn(item, "▶ 播放成品", Ui.ACCENT, () -> playFile(o.optString("outPath"), "翻唱成品"));
                fullBtn(item, "导出成品到手机目录", Ui.ACCENT, () -> exportFile(o.optString("outPath"), "AI翻唱成品_" + jobId + "." + extOf(o.optString("outPath"), "wav")));
            } else {
                fullBtn(item, "继续推理（从断点自动接上）", Ui.GREEN, () -> {
                    segDirOverride = "";
                    if (engine != null) engine.resumeCoverJob(jobId);
                });
            }
            if (segCount > 0) {
                fullBtn(item, "在上方「分段试听」列表查看本任务片段", Ui.ACCENT, () -> {
                    segDirOverride = o.optString("segDir");
                    refreshSegmentList(true);
                    toast("已切换分段列表到该任务，往上滑到「分段试听」卡片即可点听");
                });
            }
            String vp = o.optString("vocalPath");
            if (!vp.isEmpty()) fullBtn(item, "单独下载人声（导出纯人声 WAV）", Ui.GREEN, () -> exportFile(vp, "纯人声_" + jobId + ".wav"));
            String ap = o.optString("accompPath");
            if (!ap.isEmpty()) fullBtn(item, "导出该任务伴奏", Ui.ACCENT, () -> exportFile(ap, "伴奏_" + jobId + ".wav"));
            fullBtn(item, "删除此历史（含缓存）", Color.parseColor("#7A3345"), () -> confirmDeleteJob(jobId, song));

            item.setOnLongClickListener(v -> { confirmDeleteJob(jobId, song); return true; });
            item.setContentDescription(song + "，" + (fin ? "已完成" : "未完成") + "，长按可删除该历史");
            histListBox.addView(item);
        }
    }

    private static String extOf(String path, String def) {
        int i = path != null ? path.lastIndexOf('.') : -1;
        return i >= 0 && i < path.length() - 1 ? path.substring(i + 1) : def;
    }

    private void confirmDeleteJob(String jobId, String song) {
        new AlertDialog.Builder(this)
                .setTitle("删除这条历史记录？")
                .setMessage("将删除「" + song + "」对应任务目录内的成品、试听片段和未用完的分段断点缓存，不可恢复。\n\n确定删除吗？")
                .setPositiveButton("删除", (d, w) -> {
                    if (engine == null) return;
                    new Thread(() -> {
                        boolean ok = engine.deleteCoverJob(jobId);
                        main.post(() -> {
                            toast(ok ? "已删除该历史与缓存" : "删除未完成，请稍后重试");
                            refreshHistoryList(true);
                            refreshSegmentList(true);
                        });
                    }).start();
                })
                .setNegativeButton("取消", null)
                .show();
    }

    private void refreshSegmentList(boolean force) {
        if (segListBox == null) return;
        String dirPath = (segDirOverride != null && !segDirOverride.isEmpty())
                ? segDirOverride
                : ((engine != null && engine.currentSegmentsDir != null && !engine.currentSegmentsDir.isEmpty())
                ? engine.currentSegmentsDir : prefs().getString("lastSegmentsDir", ""));
        File dir = dirPath.isEmpty() ? null : new File(dirPath);
        File[] files = (dir != null && dir.isDirectory()) ? dir.listFiles((d, name) -> name.startsWith("seg_") && name.endsWith(".wav")) : null;
        int count = files != null ? files.length : 0;
        long lastLen = (files != null && count > 0) ? files[count - 1].length() : 0;
        String sig = dirPath + "|" + count + "|" + lastLen;
        if (!force && sig.equals(segRenderedSig)) return;
        segRenderedSig = sig;
        segListBox.removeAllViews();
        if (count == 0) {
            segStatusText.setText("暂无已生成分段片段。开始推理后，每完成一段这里会自动出现播放按钮。");
            return;
        }
        java.util.Arrays.sort(files, (a, b) -> a.getName().compareTo(b.getName()));
        for (File f : files) {
            String nm = f.getName();
            int n = 0;
            try { n = Integer.parseInt(nm.substring(4, 8)); } catch (Throwable ignored) { n = files.length; }
            segListBox.addView(makeSegButton(n, f.getAbsolutePath()));
        }
        segStatusText.setText("已生成 " + count + " 个可试听片段" + ((segDirOverride != null && !segDirOverride.isEmpty()) ? "（正在查看历史任务分段）" : "（更新中会自动追加）") + "：");
    }

    private android.widget.Button makeSegButton(int index, String path) {
        android.widget.Button b = Ui.button(this, "▶ 第 " + index + " 段片段（点击播放）", Ui.ACCENT);
        b.setContentDescription("播放第" + index + "段翻唱片段");
        b.setOnClickListener(v -> playSegmentFile(path, index));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(ViewGroup.LayoutParams.MATCH_PARENT, Ui.dp(this, 44));
        lp.setMargins(0, Ui.dp(this, 3), 0, Ui.dp(this, 3));
        b.setLayoutParams(lp);
        return b;
    }

    private void playSegmentFile(String path, int index) {
        try {
            if (player != null) { try { player.stop(); } catch (Throwable ignored) {} player.release(); }
            player = new MediaPlayer();
            player.setDataSource(path);
            player.setOnPreparedListener(MediaPlayer::start);
            player.prepareAsync();
            toast("正在播放第 " + index + " 段片段");
        } catch (Throwable t) { toast("片段播放失败：" + t.getMessage()); }
    }

    private void attachIntSeek(LinearLayout parent, String label, int max, int initial, final java.util.function.IntFunction<String> onChange) {
        LinearLayout wrap = new LinearLayout(this); wrap.setOrientation(LinearLayout.VERTICAL);
        final TextView tv = Ui.text(this, label + "：" + onChange.apply(initial), 14, Ui.TEXT);
        SeekBar sb = new SeekBar(this); sb.setMax(max); sb.setProgress(initial);
        sb.setContentDescription(label);
        sb.setOnSeekBarChangeListener(new SeekBar.OnSeekBarChangeListener() {
            public void onProgressChanged(SeekBar s, int p, boolean u) { tv.setText(label + "：" + onChange.apply(p)); }
            public void onStartTrackingTouch(SeekBar s) {} public void onStopTrackingTouch(SeekBar s) {}
        });
        wrap.addView(tv); wrap.addView(sb); parent.addView(wrap);
    }

    private void buildModelsPage(LinearLayout col) {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.title(this, "RVC 音色与索引管理"));
        c.addView(Ui.text(this, "支持导入：\n• 散文件：.pth → assets/weights/（音色模型）、.index → assets/indices/、.ckpt / .yaml → assets/pymss_weights/（PyMSS 分离权重）\n• 压缩包：支持 7z、zip、rar（含 RAR5）、tar、tar.gz / tgz、tar.xz、tar.bz2 等，自动解压并递归识别包内（含子文件夹、中文文件名）的上述模型文件，按类型自动放入对应目录。\n\nzip 优先用原生秒解；7z / rar / tar 等压缩包内置 7-Zip 引擎并优先放进 proot 沙箱内解压（兼容系统严格 seccomp 拦截，失败再自动回退直接运行）。带密码加密的压缩包请先手动解压再导入散文件。\n官方底模、HuBERT、AstraF0 与默认去伴奏模型已在初始化时离线装入对应官方目录。", 13, Ui.MUTED));
        addBtn(c, "导入模型（支持 .pth/.index/.7z/.zip/.rar/tar 等）", Ui.ACCENT, this::pickModelFiles);
        col.addView(c);

        LinearLayout listCard = Ui.card(this);
        listCard.addView(Ui.title(this, "assets/weights（音色 .pth）"));
        if (engine != null) {
            File[] weights = engine.listVoiceModels();
            if (weights.length == 0) listCard.addView(Ui.text(this, "暂无音色模型。官方底模用于训练初始化，不是某个歌手的音色；请导入你自己的 RVC .pth 音色。", 13, Ui.TEXT));
            for (File f : weights) {
                LinearLayout r = Ui.row(this);
                TextView t = Ui.text(this, f.getName() + "\n" + String.format(Locale.CHINA, "%.1f MB", f.length() / 1048576.0), 13, Ui.TEXT);
                r.addView(t, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
                Button del = Ui.button(this, "删除", Color.parseColor("#7A3345"));
                del.setTextSize(12);
                del.setOnClickListener(v -> new AlertDialog.Builder(this).setTitle("删除 " + f.getName() + "？").setPositiveButton("删除", (d, w) -> { f.delete(); showTab(2); }).setNegativeButton("取消", null).show());
                r.addView(del);
                listCard.addView(r);
            }
            File[] idx = engine.listIndices();
            listCard.addView(Ui.title(this, "assets/indices（" + idx.length + " 个）"));
            for (File f : idx) listCard.addView(Ui.text(this, f.getName() + "（" + (f.length() / 1048576) + " MB）", 13, Ui.TEXT));
        }
        col.addView(listCard);

        LinearLayout cOnnx = Ui.card(this);
        cOnnx.addView(Ui.title(this, "导入外部 ONNX 模型 / ONNX 合成器转换"));
        cOnnx.addView(Ui.text(this, "支持直接导入别人导好的 RVC 合成器 .onnx（无需同名 .pth 即可翻唱和实时方案 A 变声），以及导入 MDX / 波形类分离模型 .onnx（放到「分离」页使用）。外部音色 ONNX 若按官方签名（phone/pitch/pitchf/sid）导出可直接适配；音色对应默认 tgt_sr=48000，如模型采样率/元数据不同请连同 <模型名>.onnx.json 一起导入。", 12, Ui.MUTED));
        fullBtn(cOnnx, "导入 ONNX 音色模型（用于 AI翻唱 / 实时变声）", Ui.GREEN, () -> {
            prefs().edit().putInt("lastOnnxImportTarget", 0).apply();
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE); it.setType("*/*");
            it.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            startActivityForResult(it, REQ_MODEL_ONNX_VOICE);
        });
        fullBtn(cOnnx, "导入 ONNX 分离模型（跳转到「分离」页使用）", Ui.ACCENT, () -> {
            prefs().edit().putInt("lastOnnxImportTarget", REQ_MODEL_SEP).apply();
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE); it.setType("*/*");
            it.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            startActivityForResult(it, REQ_MODEL_ONNX_VOICE);
        });
        cOnnx.addView(Ui.title(this, "ONNX 合成器模型转换（.pth → 合成器 .onnx）"));
        cOnnx.addView(Ui.text(this, "把官方 RVC 声码器（net_g.infer 全分支）导出为动态长度 ONNX 图。已处理相对位置注意力的定长追踪问题，并用显式噪声输入替代随机算子（更适合 NPU/QNN 图编译）；实测输出与官方 .pth 推理误差约 1e-7（纯浮点舍入级）。\n支持 v1/v2、带 F0 与 nono 模型；手机端直接导出，无需联网安装 onnx 包（使用 PyTorch 内置导出 + ORT 自检）。导出文件保存在 onnx_models/ 目录，供 AI翻唱的 ONNX 后端与实时变声 A 模式使用。", 12, Ui.MUTED));
        refreshModels();
        final Spinner pthPick = new Spinner(this);
        List<String> pthNames = new ArrayList<>();
        for (File f : modelFiles) pthNames.add(f.getName());
        ArrayAdapter<String> pa = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, pthNames.isEmpty() ? java.util.Collections.singletonList("（暂无 .pth 音色模型）") : pthNames);
        pa.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        pthPick.setAdapter(pa);
        pthPick.setContentDescription("选择要转换为 ONNX 的音色模型");
        cOnnx.addView(pthPick);
        fullBtn(cOnnx, "将所选音色转换为 ONNX 合成器", Ui.GREEN, () -> {
            if (engine == null) return;
            if (modelFiles.length == 0 || pthPick.getSelectedItemPosition() < 0 || pthPick.getSelectedItemPosition() >= modelFiles.length) { toast("请先导入 .pth 音色模型"); return; }
            engine.exportOnnxModelAsync(modelFiles[pthPick.getSelectedItemPosition()].getName());
            toast("已开始转换/校验，进度请看下方日志");
        });
        File[] onnxList = engine != null ? engine.listOnnxModels() : new File[0];
        if (onnxList.length == 0) {
            cOnnx.addView(Ui.text(this, "尚未生成 ONNX 合成器模型。", 13, Ui.TEXT));
        } else {
            for (File of : onnxList) {
                LinearLayout r = Ui.row(this);
                TextView t = Ui.text(this, of.getName() + "\n" + String.format(Locale.CHINA, "%.1f MB", of.length() / 1048576.0), 13, Ui.TEXT);
                r.addView(t, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
                Button del = Ui.button(this, "删除", Color.parseColor("#7A3345"));
                del.setTextSize(12);
                del.setOnClickListener(v -> new AlertDialog.Builder(this).setTitle("删除 " + of.getName() + "？").setPositiveButton("删除", (d, w) -> { File side = new File(of.getAbsolutePath() + ".json"); side.delete(); of.delete(); showTab(2); }).setNegativeButton("取消", null).show());
                r.addView(del);
                cOnnx.addView(r);
            }
        }
        col.addView(cOnnx);

        LinearLayout cQnn = Ui.card(this);
        cQnn.addView(Ui.title(this, "应用内 QNN API / NNAPI 加速设置"));
        TextView qSt = Ui.text(this, engine != null ? engine.getOrtBridge().statusSummary() : "引擎连接中…", 13, Ui.TEXT);
        cQnn.addView(qSt);
        cQnn.addView(Ui.text(this, "原理：宿主 Android 进程内直接调用官方 ONNX Runtime QNN Execution Provider API（addQnn）挂载 libQnnHtp.so 到高通 NPU（HTP），NNAPI 选项挂载系统 NNAPI。\n1）先安装「加速引擎」（含支持 QNN 与 NNAPI 的两份原生 ORT 库，约 14.1MB，含 NNAPI 标准版与 QNN 版两份原生库，保持精简 APK 小体积）。\n2）QNN NPU 还需要高通 QNN SDK 的专有原生库（libQnnHtp.so 及对应芯片的 Skel 库）。因高通专有许可证限制，本开源仓库不内置这些库，请从你自己的高通官方 QNN SDK 中选择打包 zip 后导入（也支持直接选完整 SDK zip，会自动筛出 Android ARM64 与 Hexagon 的 .so）。", 12, Ui.MUTED));
        fullBtn(cQnn, "在线下载/升级加速引擎 v2（约 14.1MB）", Ui.ACCENT, () -> {
            if (engine == null) return;
            toast("开始后台下载加速引擎…");
            new Thread(() -> {
                try {
                    final String msg = engine.getOrtBridge().downloadAndInstallEngine();
                    main.post(() -> { toast(msg); if (currentTab == 2) showTab(2); });
                } catch (Throwable t) {
                    main.post(() -> toast("下载失败：" + t.getMessage() + "（可手动下载 Release 的 ort-qnn-engine-arm64.zip 后用本地导入）"));
                }
            }).start();
        });
        fullBtn(cQnn, "从本地 zip 导入加速引擎", Ui.GREEN, () -> {
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE); it.setType("*/*");
            startActivityForResult(it, REQ_ORT_ENGINE_ZIP);
        });
        fullBtn(cQnn, "导入高通 QNN SDK 库 zip（含 libQnnHtp.so）", Ui.ACCENT, () -> {
            new AlertDialog.Builder(this).setTitle("导入高通 QNN SDK 原生库")
                .setMessage("高通 QNN SDK 受高通专有许可证约束，需由你自行合法获取并遵守其许可条款。\n\n建议把 SDK 中 lib/aarch64-android 下的 .so 以及所用芯片对应的 hexagon-vxx Skel 库（如 libQnnHtpV68/V69/V73/V75/V79Skel.so）与 libcdsprpc.so 打包成 zip（或直接选官方完整 zip，会自动过滤 .so）。")
                .setPositiveButton("选择 zip 导入", (d, w) -> {
                    Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
                    it.addCategory(Intent.CATEGORY_OPENABLE); it.setType("*/*");
                    startActivityForResult(it, REQ_QNN_SDK_ZIP);
                }).setNegativeButton("取消", null).show();
        });
        fullBtn(cQnn, "刷新加速引擎状态", Color.parseColor("#25304A"), () -> { if (engine != null) { engine.getOrtBridge(); } showTab(2); });
        col.addView(cQnn);
    }

    // --- Official full-feature training page (tab index 6) ---
    private EditText trExpEdit;
    private TextView trMatLabel, expDetailLabel, trainLiveLabel;

    private void refreshTrainLiveLabel() {
        if (trainLiveLabel == null || engine == null) return;
        StringBuilder sb = new StringBuilder();
        sb.append(engine.isBusy() ? ("正在运行：" + engine.getBusyLabel()) : "当前空闲（无后台翻唱/训练任务）");
        if (engine.trainStartMs > 0 && (!engine.trainStageText.isEmpty() || engine.isBusy())) {
            long sec = Math.max(0, (System.currentTimeMillis() - engine.trainStartMs) / 1000);
            sb.append(" | 本次训练用时 ").append(sec / 60).append(" 分 ").append(sec % 60).append(" 秒");
        }
        if (!engine.trainStageText.isEmpty()) sb.append("\n当前阶段：").append(engine.trainStageText);
        if (!engine.trainProgressText.isEmpty()) sb.append("\n训练进度：").append(engine.trainProgressText);
        if (!engine.trainLossText.isEmpty()) sb.append("\n最新损失：").append(engine.trainLossText);
        trainLiveLabel.setText(sb.toString());
    }

    private final Runnable trainTicker = new Runnable() {
        @Override public void run() {
            if (currentTab == 6) { refreshTrainLiveLabel(); main.postDelayed(this, 1500); }
        }
    };

    private EditText trEdit(LinearLayout parent, String label, String key, String defVal, boolean numeric, boolean decimal) {
        TextView tv = Ui.text(this, label, 13, Ui.TEXT);
        tv.setContentDescription(label);
        parent.addView(tv);
        final EditText et = new EditText(this);
        et.setText(prefs().getString(key, defVal));
        et.setSingleLine(true);
        if (numeric) et.setInputType(decimal ? (InputType.TYPE_CLASS_NUMBER | InputType.TYPE_NUMBER_FLAG_DECIMAL) : InputType.TYPE_CLASS_NUMBER);
        et.setTextColor(Ui.TEXT); et.setHintTextColor(Ui.MUTED);
        et.setContentDescription(label + "，当前值 " + et.getText().toString());
        et.setTag(key);
        et.addTextChangedListener(new android.text.TextWatcher() {
            public void beforeTextChanged(CharSequence s, int a, int c, int d) {}
            public void onTextChanged(CharSequence s, int a, int b, int c) { prefs().edit().putString(key, s.toString()).apply(); }
            public void afterTextChanged(android.text.Editable e) {}
        });
        parent.addView(et);
        return et;
    }

    private Spinner trSpin(LinearLayout parent, String label, String[] vals, String[] labels, String key, String defVal) {
        TextView tv = Ui.text(this, label, 13, Ui.MUTED);
        parent.addView(tv);
        Spinner sp = new Spinner(this);
        ArrayAdapter<String> ad = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, labels);
        ad.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        sp.setAdapter(ad);
        sp.setContentDescription(label);
        String cur = prefs().getString(key, defVal);
        int idx = 0;
        for (int i = 0; i < vals.length; i++) if (vals[i].equals(cur)) idx = i;
        sp.setSelection(idx);
        sp.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { prefs().edit().putString(key, vals[pos]).apply(); }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        parent.addView(sp);
        return sp;
    }

    private int trInt(String key, int defVal, int min, int max) {
        String s = prefs().getString(key, String.valueOf(defVal)).trim();
        try { int v = Integer.parseInt(s); return Math.max(min, Math.min(max, v)); }
        catch (Throwable t) { return defVal; }
    }

    private float trFloat(String key, float defVal, float min, float max) {
        String s = prefs().getString(key, String.valueOf(defVal)).trim();
        try { float v = Float.parseFloat(s); return Math.max(min, Math.min(max, v)); }
        catch (Throwable t) { return defVal; }
    }

    private void startTrainingMode(String expName, int stPre, int stF0, int stHub, int stTrain, int stIdx, boolean ifF0Val) {
        if (engine == null) return;
        if (engine.isBusy()) { toast("已有任务在运行：" + engine.getBusyLabel() + "，请先停止或等待完成"); return; }
        File dir = engine.getTrainingInputsDir(expName);
        if (stPre == 1) {
            File[] fs = dir.listFiles();
            if (fs == null || fs.length == 0) { toast("尚未导入训练音频素材，请先点上方「导入训练音频」或「导入训练数据集 ZIP」"); return; }
        }
        String preMode = prefs().getString("trPreMode", "auto");
        String pg = "auto", pd = "auto";
        if ("none".equals(preMode)) { pg = ""; pd = ""; }
        else if ("custom".equals(preMode)) {
            pg = prefs().getString("trCustomG", "").trim();
            pd = prefs().getString("trCustomD", "").trim();
            if (pg.isEmpty() || pd.isEmpty()) { toast("自定义底模模式下，请把自定义 G 和 D 底模的 guest 路径都填完整（或改回自动匹配）"); return; }
        }
        Map<String, Object> m = new HashMap<>();
        m.put("expName", expName);
        m.put("sr", prefs().getString("trSr", "40k"));
        m.put("version", prefs().getString("trVersion", "v2"));
        m.put("spkId", trInt("trSpkId", 0, 0, 109));
        m.put("batchSize", trInt("trBatchSize", 4, 1, 128));
        m.put("totalEpoch", trInt("trTotalEpoch", 100, 1, 10000));
        m.put("saveEpoch", trInt("trSaveEpoch", 10, 1, 10000));
        m.put("ifLatest", prefs().getBoolean("trIfLatest", true) ? 1 : 0);
        m.put("saveEveryWeights", prefs().getBoolean("trSaveWeights", true) ? 1 : 0);
        m.put("ifF0", ifF0Val ? 1 : 0);
        m.put("workers", trInt("trWorkers", 2, 1, 16));
        m.put("seconds", trFloat("trSeconds", 3.7f, 0.5f, 30f));
        m.put("indexWorkers", trInt("trIndexWorkers", 4, 1, 32));
        m.put("forceFeatures", prefs().getBoolean("trForceFeat", false) ? 1 : 0);
        m.put("pretrainG", pg); m.put("pretrainD", pd);
        m.put("stagePreprocess", stPre); m.put("stageF0", stF0); m.put("stageHubert", stHub);
        m.put("stageTrain", stTrain); m.put("stageIndex", stIdx);
        m.put("dataloaderWorkers", trInt("trDlWorkers", 0, 0, 8));
        prefs().edit().putString("trExpName", expName).apply();
        engine.startTraining(m);
        toast("已启动官方训练任务：实验「" + expName + "」（详细进度见下方日志与上方状态卡）");
    }

    private void buildTrainingPage(LinearLayout col) {
        LinearLayout top = Ui.card(this);
        top.addView(Ui.title(this, "官方全功能模型训练（完整官方流程，非简化版）"));
        top.addView(Ui.text(this,
            "直接调用 rootfs 里的官方 RVC 训练模块，与官方 WebUI 完全同源：\n" +
            "① train.preprocess 切片切分 → ② train.dataset.extract_f0 官方 AstraF0 音高 → ③ extract_hubert_feature 官方 HuBERT 特征 → ④ train.train 官方完整训练（含判别器/生成器/优化器状态与断点续训） → ⑤ train_index 官方 FAISS 特征索引。\n\n" +
            "【断点续训】直接以相同「实验名」再次执行训练即可，官方 train.py 会自动在 logs/实验名 下匹配最新 G/D 检查点恢复优化器与 epoch，无需手动指定文件。\n" +
            "【速度预期，请如实了解】手机纯 CPU 训练包含反向传播，比推理慢得多，几百轮完整训练可能需要数小时到数天。强烈建议先用 1~3 分钟干净人声、batch_size 2~4、总轮数 5~20 试跑通流程，之后分批续训。训练出的音色 .pth 会直接出现在「AI翻唱」音色列表。", 13, Ui.TEXT));
        trainLiveLabel = Ui.text(this, "", 13, Ui.GREEN);
        trainLiveLabel.setContentDescription("训练实时状态");
        top.addView(trainLiveLabel);
        refreshTrainLiveLabel();
        col.addView(top);

        LinearLayout c1 = Ui.card(this);
        c1.addView(Ui.title(this, "1. 实验名与训练素材"));
        trExpEdit = trEdit(c1, "实验名（中英文/数字/下划线，同名即续训；只允许文字数字下划线短横线）", "trExpName", "myvoice", false, false);
        trMatLabel = Ui.text(this, engine != null ? engine.describeTrainingInputs(prefs().getString("trExpName", "myvoice")) : "服务连接中…", 13, Ui.TEXT);
        trMatLabel.setContentDescription("当前训练素材列表");
        c1.addView(trMatLabel);
        fullBtn(c1, "导入训练音频（可多选 wav / mp3 / flac / m4a / ogg）", Ui.ACCENT, () -> {
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE); it.setType("audio/*");
            it.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
            startActivityForResult(it, REQ_TRAIN_AUDIO);
        });
        fullBtn(c1, "导入训练数据集压缩包（支持 zip / 7z / rar / tar 等，自动解压包内音频）", Ui.ACCENT, () -> {
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE); it.setType("*/*");
            startActivityForResult(it, REQ_TRAIN_ZIP);
        });
        fullBtn(c1, "清空当前实验名对应的已导入素材", Color.parseColor("#A63B4F"), () -> {
            if (engine == null) return;
            String exp = EngineService.cleanExpName(trExpEdit.getText().toString());
            engine.clearTrainingInputs(exp);
            trMatLabel.setText(engine.describeTrainingInputs(exp));
            toast("已清空该实验的已导入素材");
        });
        c1.addView(Ui.text(this, "提示：导入素材存放在 shared/training_inputs/实验名/，训练时会用 ffmpeg 自动统一转成目标采样率单声道 WAV 再交给官方切片，兼容 mp3/m4a 等格式。", 12, Ui.MUTED));
        col.addView(c1);

        LinearLayout c2 = Ui.card(this);
        c2.addView(Ui.title(this, "2. 已有训练实验与断点查询"));
        final List<String> exps = new ArrayList<>();
        if (engine != null) exps.addAll(engine.listTrainingExperiments());
        final String[] expArr = exps.isEmpty() ? new String[]{"（暂无已有实验，刷新重试）"} : exps.toArray(new String[0]);
        final Spinner expSpin = new Spinner(this);
        ArrayAdapter<String> expAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, expArr);
        expAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        expSpin.setAdapter(expAd);
        expSpin.setContentDescription("已有训练实验下拉列表");
        c2.addView(expSpin);
        expDetailLabel = Ui.text(this, exps.isEmpty() ? "logs/ 下暂未发现已有训练实验。" : engine.describeExperiment(exps.get(0)), 12, Ui.MUTED);
        c2.addView(expDetailLabel);
        expSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) {
                if (engine != null && pos < exps.size()) expDetailLabel.setText(engine.describeExperiment(exps.get(pos)));
            }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        fullBtn(c2, "把下拉框选中的实验填入上方实验名（用于查看断点 / 续训）", Ui.GREEN, () -> {
            int pos = expSpin.getSelectedItemPosition();
            if (pos >= 0 && pos < exps.size()) {
                trExpEdit.setText(exps.get(pos));
                if (engine != null) trMatLabel.setText(engine.describeTrainingInputs(exps.get(pos)));
                expDetailLabel.setText(engine.describeExperiment(exps.get(pos)));
                toast("已填入实验名「" + exps.get(pos) + "」，点下方「直接训练 / 断点续训」即可接着训");
            } else toast("暂无已有实验可选");
        });
        fullBtn(c2, "刷新已有实验列表", Ui.ACCENT, () -> showTab(6));
        col.addView(c2);

        LinearLayout c3 = Ui.card(this);
        c3.addView(Ui.title(this, "3. 官方训练参数（与官方 WebUI / train.py 一致）"));
        trSpin(c3, "模型版本 version", new String[]{"v2", "v1"}, new String[]{"v2（768维特征，主流音色）", "v1（256维特征，经典旧模型）"}, "trVersion", "v2");
        trSpin(c3, "采样率 sample_rate", new String[]{"32k", "40k", "48k"}, new String[]{"32k（更省内存）", "40k（推荐默认，兼顾音质与速度）", "48k（高采样率）"}, "trSr", "40k");
        // Fix sr spinner labels/values mapping consistency: use values array matching labels order below.
        final String[] ifF0Vals = {"1", "0"};
        trSpin(c3, "是否启用音高引导（if_f0）", new String[]{"1", "0"}, new String[]{"开启音高 NSF（官方默认，翻唱音色必选）", "关闭音高（非 F0 模式，特殊场景）"}, "trIfF0Str", "1");

        trSpin(c3, "预训练底模（pretrainG / pretrainD）", new String[]{"auto", "none", "custom"},
            new String[]{"自动匹配官方离线底模（推荐，assets/pretrained 或 pretrained_v2 对应采样率）", "不使用预训练底模（从零开始训练，收敛慢、不推荐小数据集）", "自定义底模 guest 路径（在下方填写）"}, "trPreMode", "auto");
        trEdit(c3, "自定义生成器底模 G 路径（guest 绝对路径，如 /mnt/rvc/... 或 /opt/rvc/...，仅自定义模式生效）", "trCustomG", "", false, false);
        trEdit(c3, "自定义判别器底模 D 路径（同上）", "trCustomD", "", false, false);

        trEdit(c3, "说话人 ID spk_id（单说话人默认 0）", "trSpkId", "0", true, false);
        trEdit(c3, "批大小 batch_size（手机 CPU 建议 2~4，内存不足降到 1~2）", "trBatchSize", "4", true, false);
        trEdit(c3, "总训练轮数 total_epoch（试跑建议 5~20，正式训练如 100~500）", "trTotalEpoch", "100", true, false);
        trEdit(c3, "保存间隔轮数 save_every_epoch（每几轮保存一次 G/D 检查点）", "trSaveEpoch", "10", true, false);
        trEdit(c3, "预处理切片并行进程数 workers（内存紧张设 1）", "trWorkers", "2", true, false);
        trEdit(c3, "切片长度秒数 seconds（官方默认 3.7，必须 > 0.3）", "trSeconds", "3.7", true, true);
        trEdit(c3, "索引构建并行数 workers（默认 4）", "trIndexWorkers", "4", true, false);
        trEdit(c3, "训练 DataLoader 读取进程数 num_workers（默认 0 最稳：主进程读取，避开 /dev/shm 信号量权限限制；0 已修复训练启动失败）", "trDlWorkers", "0", true, false);

        final CheckBox cbLatest = Ui.check(this, "只保留最新 G/D 检查点（if_save_latest，官方默认开，省存储防撑爆空间）", prefs().getBoolean("trIfLatest", true));
        cbLatest.setContentDescription("只保留最新训练检查点开关");
        cbLatest.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("trIfLatest", v).apply());
        c3.addView(cbLatest);
        final CheckBox cbW = Ui.check(this, "每次保存时额外导出可直接推理的音色小 .pth 到 assets/weights（if_save_every_weights）", prefs().getBoolean("trSaveWeights", true));
        cbW.setContentDescription("自动导出可推理音色权重开关");
        cbW.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("trSaveWeights", v).apply());
        c3.addView(cbW);
        final CheckBox cbForce = Ui.check(this, "强制重新生成 F0 与 HuBERT 特征缓存（换底模/重切素材后勾；普通续训不要勾）", prefs().getBoolean("trForceFeat", false));
        cbForce.setContentDescription("强制重提特征缓存开关");
        cbForce.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("trForceFeat", v).apply());
        c3.addView(cbForce);
        col.addView(c3);

        LinearLayout c4 = Ui.card(this);
        c4.addView(Ui.title(this, "4. 一键全流程 或 官方分步执行"));
        c4.addView(Ui.text(this, "「一键全流程」依次执行官方全部 5 步；「直接训练/断点续训」跳过切片与特征提取，适合切好素材后反复续训（最省时间）。多说话人 manifest 训练请切到「完整WebUI」页启动官方 WebUI 训练页操作。", 12, Ui.MUTED));

        fullBtn(c4, "▶ 一键全流程训练（切片 → F0 → HuBERT → 训练 → 索引）", Ui.GREEN, () -> {
            String exp = EngineService.cleanExpName(trExpEdit.getText().toString());
            boolean f0 = "1".equals(prefs().getString("trIfF0Str", "1"));
            startTrainingMode(exp, 1, 1, 1, 1, 1, f0);
        });
        fullBtn(c4, "① 只跑官方切片预处理（重新切分已导入素材）", Ui.ACCENT, () -> {
            startTrainingMode(EngineService.cleanExpName(trExpEdit.getText().toString()), 1, 0, 0, 0, 0, "1".equals(prefs().getString("trIfF0Str", "1")));
        });
        fullBtn(c4, "②③ 只跑特征提取（官方 AstraF0 + HuBERT）", Ui.ACCENT, () -> {
            startTrainingMode(EngineService.cleanExpName(trExpEdit.getText().toString()), 0, 1, 1, 0, 0, "1".equals(prefs().getString("trIfF0Str", "1")));
        });
        fullBtn(c4, "④ 直接训练 / 断点续训（跳过切片与特征提取，接着上次进度）", Ui.GREEN, () -> {
            startTrainingMode(EngineService.cleanExpName(trExpEdit.getText().toString()), 0, 0, 0, 1, 0, "1".equals(prefs().getString("trIfF0Str", "1")));
        });
        fullBtn(c4, "④+⑤ 训练/续训完成后接着训练特征索引（推荐日常续训用）", Ui.GREEN, () -> {
            startTrainingMode(EngineService.cleanExpName(trExpEdit.getText().toString()), 0, 0, 0, 1, 1, "1".equals(prefs().getString("trIfF0Str", "1")));
        });
        fullBtn(c4, "⑤ 只训练 FAISS 特征索引（索引用于翻唱时改善音色还原度）", Ui.ACCENT, () -> {
            startTrainingMode(EngineService.cleanExpName(trExpEdit.getText().toString()), 0, 0, 0, 0, 1, "1".equals(prefs().getString("trIfF0Str", "1")));
        });
        fullBtn(c4, "■ 停止当前训练 / 取消任务（已保存断点与切片全部保留）", Color.parseColor("#A63B4F"), () -> {
            if (engine != null) engine.cancelTask("训练页停止按钮");
            main.postDelayed(this::refreshTrainLiveLabel, 1000);
        });
        fullBtn(c4, "去「AI翻唱」选用训练出的音色模型", Ui.ACCENT, () -> showTab(1));
        fullBtn(c4, "去「模型」页查看已生成的 .pth / .index", Ui.ACCENT, () -> showTab(2));
        fullBtn(c4, "打开「完整WebUI」页（含官方 Gradio 训练面板入口）", Color.parseColor("#25304A"), () -> {
            toast("提示：启动完整 WebUI 后，在顶部切换到「训练」标签即可使用官方网页训练面板（与当前任务互斥，勿同时跑）");
            showTab(3);
        });
        col.addView(c4);
    }

    private void buildRealtimePage(LinearLayout col) {
        refreshModels();
        LinearLayout c1 = Ui.card(this);
        c1.addView(Ui.title(this, "实时变声（方案 A + 方案 B）"));
        c1.addView(Ui.text(this, "• 方案 B（低延迟 DSP）：WSOLA 实时变调 + 共振峰偏移，纯信号处理、不需要模型，延迟约几十毫秒，适合说话变声。\n• 方案 A（RVC 音色变声）：HuBERT 特征 + AstraF0 音高 + ONNX 合成器（可选 ONNX CPU / 宿主 QNN NPU / NNAPI），音色变成所选模型，但计算量大，延迟通常在 1 秒级（以真机实测为准），适合慢节奏对话/翻唱。\n• 默认关闭本地外放耳返（防止外放啸叫），转换后声音会实时录音保存，并可通过外部 PCM 推流端口输出。", 12, Ui.MUTED));

        rtModeSpinner = new Spinner(this);
        String[] mLabels = {"方案 B：低延迟 DSP 变调/共振峰（免音色模型，延迟最低）", "方案 A：RVC 音色实时变声（HuBERT + F0 + ONNX）"};
        ArrayAdapter<String> mAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, mLabels);
        mAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        rtModeSpinner.setAdapter(mAd);
        rtModeSpinner.setContentDescription("选择实时变声方案 A 或方案 B");
        c1.addView(rtModeSpinner);

        refreshVoiceChoices();
        rtModelSpinner = new Spinner(this);
        ArrayAdapter<String> aAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, voiceChoiceLabels.length > 0 ? voiceChoiceLabels : new String[]{"（暂无音色模型，请先去模型页导入 .pth 或 .onnx）"});
        aAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        rtModelSpinner.setAdapter(aAd);
        rtModelSpinner.setContentDescription("方案 A 使用的音色模型（支持 .pth 或导入的纯 ONNX 模型）");
        int selM = 0;
        for (int i = 0; i < voiceChoiceLabels.length; i++) if (voiceChoiceLabels[i].equals(rtSelectedPth) || voiceChoiceVals[i].equals(rtSelectedPth)) selM = i;
        rtModelSpinner.setSelection(selM);
        rtModelSpinner.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) {
                if (voiceChoiceVals.length > 0 && pos >= 0 && pos < voiceChoiceVals.length) rtSelectedPth = voiceChoiceVals[pos];
            }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        c1.addView(Ui.text(this, "音色模型（方案 A 使用；.pth 会自动转 ONNX 并带缓存，导入的纯 ONNX 音色直接使用无需转换）", 13, Ui.MUTED));
        c1.addView(rtModelSpinner);

        rtBackendSpinner = new Spinner(this);
        String[] bLabels = {"合成后端：ONNX Runtime CPU（proot 内直接跑，最省心）", "合成后端：宿主 QNN NPU（需先装加速引擎+QNN SDK 库）", "合成后端：宿主 NNAPI（系统硬件加速）"};
        ArrayAdapter<String> bAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, bLabels);
        bAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        rtBackendSpinner.setAdapter(bAd);
        rtBackendSpinner.setContentDescription("方案 A 的 ONNX 推理后端");
        c1.addView(rtBackendSpinner);
        attachIntSeek(c1, "变调（半音）", 24, rtPitch[0] + 12, p -> { rtPitch[0] = p - 12; return String.valueOf(p - 12); });
        attachIntSeek(c1, "共振峰偏移（半音，方案 B 生效；音色改变粗细）", 24, rtFormant[0] + 12, p -> { rtFormant[0] = p - 12; return String.valueOf(p - 12); });
        attachIntSeek(c1, "处理块长 ms（DSP 建议 60-100，方案 A 建议 120-240）", 300, rtBlockMs[0], p -> { rtBlockMs[0] = Math.max(40, p); return rtBlockMs[0] + " ms"; });
        col.addView(c1);

        LinearLayout micCard = Ui.card(this);
        micCard.addView(Ui.title(this, "输入麦克风音源选择（AudioRecord 通道）"));
        final String[] msVals = {"mic", "voice_comm", "unprocessed"};
        String[] msLabels = {
            "普通麦克风 MIC（系统默认处理）",
            "通话降噪通道 VOICE_COMMUNICATION（打电话用的通道，带系统降噪/AEC）",
            "原始麦克风直录 UNPROCESSED（不走系统降噪/处理，不支持自动回退 MIC）"
        };
        String savedMs = prefs().getString("rtMicSource", "mic");
        Spinner msSpin = new Spinner(this);
        ArrayAdapter<String> msAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, msLabels);
        msAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        msSpin.setAdapter(msAd);
        msSpin.setSelection("voice_comm".equals(savedMs) ? 1 : ("unprocessed".equals(savedMs) ? 2 : 0));
        msSpin.setContentDescription("选择实时变声输入麦克风通道");
        msSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { prefs().edit().putString("rtMicSource", msVals[pos]).apply(); }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        micCard.addView(msSpin);
        micCard.addView(Ui.text(this, "说明：通话降噪通道会启用系统通话降噪/回声消除，适合嘈杂环境说话，但系统降噪有时会把句首轻音当噪声压掉一点；原始直录保留全部细节适合安静环境；普通麦克风介于两者之间。三种音源都不会强制切换手机音频模式，避免外放被切到听筒。", 12, Ui.MUTED));
        col.addView(micCard);

        LinearLayout phCard = Ui.card(this);
        phCard.addView(Ui.title(this, "攒句整段变声（小块只用于检测，整段送模型）"));
        final CheckBox cbPhrase = Ui.check(this, "开启攒句整段变声（仅方案 A 生效）：小块只跑说话检测，把整句话攒起来一次性送模型（推荐手机性能有限时用）", prefs().getBoolean("rtPhraseEnable", true));
        cbPhrase.setContentDescription("攒句整段变声开关，开启后静音期不推理，说话结束后整句送模型");
        cbPhrase.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("rtPhraseEnable", v).apply());
        phCard.addView(cbPhrase);
        attachIntSeek(phCard, "判句停顿时间（停顿多久算一句话说完，然后整段送模型）", 20, prefs().getInt("rtPhraseHoldMs", 800) / 100, p -> {
            int ms = Math.max(200, p * 100); prefs().edit().putInt("rtPhraseHoldMs", ms).apply(); return ms + " ms"; });
        attachIntSeek(phCard, "单句最长上限（连续不停说话超过该长度强制切一段先变声，防一句太长卡死）", 80, Math.max(15, prefs().getInt("rtPhraseMaxMs", 4000) / 100), p -> {
            int ms = Math.max(1500, p * 100); prefs().edit().putInt("rtPhraseMaxMs", ms).apply(); return ms + " ms"; });
        phCard.addView(Ui.text(this, "为什么这样更适合手机：160ms 小块每次都带约 700ms 上下文重复跑模型，开销放大好几倍，而且模型算得比说得慢时麦克风旧声音越攒越多。整段模式只在 10ms 级小帧上跑极轻的说话检测，静音期 0 次模型调用；检测到说话后整句（含句首 250ms 预卷防丢字头，句尾自动裁掉多余空白留 180ms 尾音）只推理一次，模型看到完整句子上下文更连贯自然。输出完一段会自动丢弃推理期间积压的旧麦克风缓存，延迟不会越滚越大。开启时本卡生效（灵敏度沿用上方 VAD 灵敏度），上方「块级 VAD 门控开关」不影响本模式；关闭本开关即回到逐块连续/门控模式。延迟=句尾停顿+整段模型耗时。", 12, Ui.MUTED));
        col.addView(phCard);

        LinearLayout vadCard = Ui.card(this);
        vadCard.addView(Ui.title(this, "模型变声·说话检测门控（VAD，仅方案 A 生效）"));
        final CheckBox cbRtVad = Ui.check(this, "只把说话片段丢给模型变声，无人说话/静音段直接跳过模型推理（省算力防延迟堆积）", prefs().getBoolean("rtVadEnable", true));
        cbRtVad.setContentDescription("开启说话检测门控，勾选后方案 A 只在检测到说话时调用模型");
        cbRtVad.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("rtVadEnable", v).apply());
        vadCard.addView(cbRtVad);
        attachIntSeek(vadCard, "说话检测灵敏度（1 最迟钝~10 最灵敏，环境吵调小、声音轻调大）", 10, prefs().getInt("rtVadSens", 6), p -> {
            int s2 = Math.max(1, p); prefs().edit().putInt("rtVadSens", s2).apply(); return s2 + " / 10"; });
        attachIntSeek(vadCard, "句间停顿保持时间（停顿多久内仍连续送模型，避免一句话被切断，0~2000ms）", 40, Math.round(prefs().getInt("rtVadHoldMs", 700) / 50.0f), p -> {
            int ms = p * 50; prefs().edit().putInt("rtVadHoldMs", ms).apply(); return ms + " ms"; });
        final String[] vsmVals = {"mute", "pass"};
        String[] vsmLabels = {"无人说话时输出：静音（默认，过滤底噪/呼吸声，最干净）", "无人说话时输出：原麦克风声音透传（保留环境原声）"};
        String savedVsm = prefs().getString("rtVadSilenceMode", "mute");
        Spinner vsmSpin = new Spinner(this);
        ArrayAdapter<String> vsmAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, vsmLabels);
        vsmAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        vsmSpin.setAdapter(vsmAd);
        vsmSpin.setSelection("pass".equals(savedVsm) ? 1 : 0);
        vsmSpin.setContentDescription("未检测到说话时的输出方式");
        vsmSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { prefs().edit().putString("rtVadSilenceMode", vsmVals[pos]).apply(); }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        vadCard.addView(vsmSpin);
        vadCard.addView(Ui.text(this, "原理：纯轻量算法检测（10ms 帧能量 + 自适应噪声底 + 250~4000Hz 语音频段占比 + 过零率），不下载额外检测模型、不占额外内存，检测开销不到 1ms。静音块仍会把音频写入上下文缓存，所以下次开口时模型能立刻看到前文上下文；运行指标里会实时显示「说话推理中 / 静音跳过」和累计推理/跳过块数。关闭开关即恢复逐块连续推理原行为。方案 B（DSP）不受此门控影响。", 12, Ui.MUTED));
        col.addView(vadCard);

        LinearLayout c2 = Ui.card(this);
        c2.addView(Ui.title(this, "输出、录音与权限"));
        rtMonitorBox = Ui.check(this, "开启本地扬声器/耳机耳返（外放容易啸叫，建议戴耳机）", prefs().getBoolean("rtMonitor", false));
        rtMonitorBox.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("rtMonitor", v).apply());
        c2.addView(rtMonitorBox);
        rtRecordBox = Ui.check(this, "实时保存转换后的人声为 WAV 文件", prefs().getBoolean("rtRecord", true));
        rtRecordBox.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("rtRecord", v).apply());
        c2.addView(rtRecordBox);
        rtStreamPortEdit = Ui.edit(this, "外部 PCM 推流端口（0=关闭，如 17890）");
        rtStreamPortEdit.setInputType(InputType.TYPE_CLASS_NUMBER);
        rtStreamPortEdit.setText(prefs().getString("rtStreamPort", "0"));
        rtStreamPortEdit.setContentDescription("外部 PCM 推流端口，填 0 关闭");
        c2.addView(rtStreamPortEdit);
        c2.addView(Ui.text(this, "外部推流说明：开启后服务监听 127.0.0.1:端口，客户端连上先收到一行 \"RVC_PCM16_48000\\n\"，随后持续收到实时转换后的 48kHz 单声道 PCM16 裸数据，可用于对接虚拟麦或自写转发工具。", 12, Ui.MUTED));
        fullBtn(c2, "授予麦克风录音权限", Ui.ACCENT, () -> {
            if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
                requestPermissions(new String[]{android.Manifest.permission.RECORD_AUDIO}, REQ_RT_PERM);
            } else toast("麦克风权限已授予");
        });
        col.addView(c2);

        LinearLayout hlsCard = Ui.card(this);
        hlsCard.addView(Ui.title(this, "标准 M3U8（HLS）推流（给 VLC / OBS / 直播伴侣拉流）"));
        final CheckBox cbRtHls = Ui.check(this, "启用 M3U8（HLS）标准直播推流（AAC 编码 + .ts 分段 + live.m3u8 清单，HTTP 服务）", prefs().getBoolean("rtHlsEnable", false));
        cbRtHls.setContentDescription("启用 M3U8 标准直播推流开关，勾选后开始实时变声时会开启 HTTP 推流服务");
        cbRtHls.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("rtHlsEnable", v).apply());
        hlsCard.addView(cbRtHls);
        rtHlsPortEdit = Ui.edit(this, "M3U8 HTTP 服务端口（默认 47455，不要与上方 PCM 端口相同）");
        rtHlsPortEdit.setInputType(InputType.TYPE_CLASS_NUMBER);
        rtHlsPortEdit.setText(prefs().getString("rtHlsPort", "47455"));
        rtHlsPortEdit.setContentDescription("M3U8 推流 HTTP 端口，默认 47455");
        hlsCard.addView(rtHlsPortEdit);
        final String[] brVals = {"96k", "128k", "192k"};
        String[] brLabels = {"推流音质：96 kbps（省流量，局域网/Wi-Fi 都够语音）", "推流音质：128 kbps（默认推荐）", "推流音质：192 kbps（更高码率）"};
        String savedBr = prefs().getString("rtHlsBitrate", "128k");
        Spinner brSpin = new Spinner(this);
        ArrayAdapter<String> brAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, brLabels);
        brAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        brSpin.setAdapter(brAd);
        brSpin.setSelection("96k".equals(savedBr) ? 0 : ("192k".equals(savedBr) ? 2 : 1));
        brSpin.setContentDescription("M3U8 推流音频码率");
        brSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { prefs().edit().putString("rtHlsBitrate", brVals[pos]).apply(); }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        hlsCard.addView(brSpin);
        final String[] hpVals = {"stable", "ultra", "fast"};
        String[] hpLabels = {
            "推流抗卡顿档位：稳定 2秒分段×8段窗口（默认推荐，手机慢模型不易断）",
            "推流抗卡顿档位：超稳 3秒分段×10段窗口（最抗抖动，延迟约 10~18 秒）",
            "推流抗卡顿档位：轻快 1秒分段×6段窗口（仅模型很快时尝试，延迟最低）"
        };
        String savedHp = prefs().getString("rtHlsProfile", "stable");
        Spinner hpSpin = new Spinner(this);
        ArrayAdapter<String> hpAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, hpLabels);
        hpAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        hpSpin.setAdapter(hpAd);
        hpSpin.setSelection("ultra".equals(savedHp) ? 1 : ("fast".equals(savedHp) ? 2 : 0));
        hpSpin.setContentDescription("M3U8 推流抗卡顿档位");
        hpSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) { prefs().edit().putString("rtHlsProfile", hpVals[pos]).apply(); }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        hlsCard.addView(hpSpin);
        hlsCard.addView(Ui.text(this, "拉流方式：标准 HLS 地址为 http://手机IP:端口/live.m3u8（本机播放器用 http://127.0.0.1:端口/live.m3u8），开始实时变声后完整地址会打印在日志里。电脑 OBS 添加「媒体源」取消本地文件、填入该地址即可拉流；手机/电脑用 VLC、支持 M3U8 的播放器直接打开该地址即可收听。说明：① 已升级为墙钟匀速喂流（模型卡顿欠载时补静音保持切片节奏不断）+ 不在播放期间删除旧分片（防播放器慢半拍拉片 404 报播放失败）+ 清单损坏回退缓存。HLS 切片天然有几秒到十几秒延迟（看所选档位），不适合当零延迟耳返，耳返请用本地扬声器/耳机；② 开关默认关闭（防额外编码开销与负优化），开启后独立后台线程编码推流，不会卡住实时变声；③ 与上方原始 PCM 推流端口互不影响，可同时开启。", 12, Ui.MUTED));
        col.addView(hlsCard);

        LinearLayout c3 = Ui.card(this);
        c3.addView(Ui.title(this, "运行状态"));
        rtStatusText = Ui.text(this, "", 14, Ui.TEXT);
        rtStatsText = Ui.text(this, "", 12, Ui.MUTED);
        rtLastFileText = Ui.text(this, "", 12, Ui.MUTED);
        c3.addView(rtStatusText); c3.addView(rtStatsText); c3.addView(rtLastFileText);
        col.addView(c3);

        fullBtn(col, "开始实时变声", Ui.GREEN, this::startRealtimeVoiceNow);
        fullBtn(col, "停止实时变声", Color.parseColor("#A63B4F"), () -> {
            Intent it = new Intent(this, RealtimeVoiceService.class);
            it.setAction(RealtimeVoiceService.ACTION_STOP);
            startService(it);
            statusTextSafe("正在停止实时变声…");
        });
        fullBtn(col, "试听最近实时录音", Ui.ACCENT, () -> {
            String p = lastRtFile();
            playFile(p, "最近实时变声录音");
        });
        fullBtn(col, "导出最近实时录音", Ui.GREEN, () -> {
            String p = lastRtFile();
            if (p == null || p.isEmpty()) toast("还没有生成实时录音");
            else exportFile(p, "实时变声录音.wav");
        });
    }

    private void statusTextSafe(String s) { if (rtStatusText != null) rtStatusText.setText(s); }

    private String lastRtFile() {
        String p = RealtimeVoiceService.lastRecordingPath;
        if (p == null || p.isEmpty()) p = prefs().getString("lastRtRecording", "");
        return p;
    }

    private void refreshRtStatusViews() {
        if (rtStatusText != null) rtStatusText.setText("状态：" + RealtimeVoiceService.statusText + (RealtimeVoiceService.running ? "" : "（当前未运行）"));
        if (rtStatsText != null) rtStatsText.setText("指标：" + RealtimeVoiceService.statsText + " · 已处理 " + (RealtimeVoiceService.framesProcessed / 48000.0f) + " 秒音频");
        if (rtLastFileText != null) {
            String f = lastRtFile();
            rtLastFileText.setText("最近实时录音：" + (f.isEmpty() ? "暂无" : f));
        }
    }

    private void startRealtimeVoiceNow() {
        if (engine == null) { toast("引擎服务连接中，请稍候"); return; }
        if (!engine.areBundlesExtracted()) { toast("请先在「环境」页完成离线初始化"); return; }
        if (checkSelfPermission(android.Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingStartRt = true;
            requestPermissions(new String[]{android.Manifest.permission.RECORD_AUDIO}, REQ_RT_PERM);
            toast("需要麦克风权限，请在弹窗中允许后自动开始");
            return;
        }
        boolean isOnnxMode = rtModeSpinner != null && rtModeSpinner.getSelectedItemPosition() == 1;
        if (isOnnxMode) {
            if (voiceChoiceVals.length == 0) { toast("方案 A 需要先导入一个音色模型（.pth 或纯 .onnx）"); showTab(2); return; }
        }
        int pitchS = rtPitch[0], formantS = rtFormant[0], blockMs = rtBlockMs[0];
        int modePos = rtModeSpinner != null ? rtModeSpinner.getSelectedItemPosition() : 0;
        int backPos = rtBackendSpinner != null ? rtBackendSpinner.getSelectedItemPosition() : 0;
        String backend = backPos == 1 ? "onnx_qnn" : (backPos == 2 ? "onnx_nnapi" : "onnx_cpu");
        int port = 0;
        try { port = Integer.parseInt(rtStreamPortEdit.getText().toString().trim()); } catch (Throwable ignored) {}
        if (port < 0 || port > 65535) port = 0;
        prefs().edit().putString("rtStreamPort", String.valueOf(port)).apply();

        Intent it = new Intent(this, RealtimeVoiceService.class);
        it.setAction(RealtimeVoiceService.ACTION_START);
        boolean pickPureOnnx = voiceChoiceVals.length > 0 && rtModelSpinner != null && rtModelSpinner.getSelectedItemPosition() >= 0 && rtModelSpinner.getSelectedItemPosition() < voiceChoiceVals.length && voiceChoiceVals[rtModelSpinner.getSelectedItemPosition()].startsWith("onnx:");
        it.putExtra("mode", (modePos == 1 || pickPureOnnx) ? "onnx" : "dsp");
        it.putExtra("pthName", voiceChoiceVals.length > 0 && rtModelSpinner != null && rtModelSpinner.getSelectedItemPosition() >= 0 && rtModelSpinner.getSelectedItemPosition() < voiceChoiceVals.length ? voiceChoiceVals[rtModelSpinner.getSelectedItemPosition()] : "");
        it.putExtra("backend", backend);
        it.putExtra("pitchSemi", pitchS);
        it.putExtra("formantSemi", formantS);
        it.putExtra("blockMs", modePos == 1 ? Math.max(100, blockMs) : Math.max(40, blockMs));
        it.putExtra("extraMs", 700);
        it.putExtra("vadEnable", prefs().getBoolean("rtVadEnable", true));
        it.putExtra("vadSensitivity", Math.max(1, prefs().getInt("rtVadSens", 6)));
        it.putExtra("vadHoldMs", prefs().getInt("rtVadHoldMs", 700));
        it.putExtra("vadSilenceMode", prefs().getString("rtVadSilenceMode", "mute"));
        it.putExtra("monitor", rtMonitorBox != null && rtMonitorBox.isChecked());
        it.putExtra("record", rtRecordBox == null || rtRecordBox.isChecked());
        it.putExtra("extStreamPort", port);
        int hlsPort = 47455;
        try { if (rtHlsPortEdit != null) hlsPort = Integer.parseInt(rtHlsPortEdit.getText().toString().trim()); } catch (Throwable ignored) {}
        if (hlsPort <= 0 || hlsPort > 65535 || (port > 0 && hlsPort == port)) hlsPort = 47455;
        prefs().edit().putString("rtHlsPort", String.valueOf(hlsPort)).apply();
        it.putExtra("hlsEnable", prefs().getBoolean("rtHlsEnable", false));
        it.putExtra("hlsPort", hlsPort);
        it.putExtra("hlsBitrate", prefs().getString("rtHlsBitrate", "128k"));
        it.putExtra("hlsProfile", prefs().getString("rtHlsProfile", "stable"));
        it.putExtra("micSource", prefs().getString("rtMicSource", "mic"));
        it.putExtra("phraseMode", prefs().getBoolean("rtPhraseEnable", true));
        it.putExtra("phraseHoldMs", Math.max(250, prefs().getInt("rtPhraseHoldMs", 800)));
        it.putExtra("phraseMaxMs", Math.max(1500, prefs().getInt("rtPhraseMaxMs", 4000)));
        if (Build.VERSION.SDK_INT >= 26) startForegroundService(it); else startService(it);
        toast("正在启动实时变声，模型加载与 QNN 编译进度请见日志");
        statusTextSafe("正在启动…");
    }

    @Override public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_RT_PERM) {
            boolean ok = grantResults != null && grantResults.length > 0 && grantResults[0] == PackageManager.PERMISSION_GRANTED;
            if (ok && pendingStartRt) { pendingStartRt = false; startRealtimeVoiceNow(); }
            else if (!ok) { pendingStartRt = false; toast("未授予麦克风权限，无法采集实时声音"); }
        }
    }

    private void buildWebUiPage(LinearLayout col) {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.title(this, "官方 RVC WebUI（完整推理功能）"));
        c.addView(Ui.text(this, "直接运行随包官方 webui.py，不修改推理代码。包含：模型选择与说话人、变调、索引混合、响度混合、清辅音保护、批量推理、PyMSS 人声/伴奏/去混响/主旋律分离、模型融合与信息查看等。", 13, Ui.MUTED));
        c.addView(Ui.text(this, "已内置默认“去伴奏”分离模型；在分离页下拉框手动选择“去伴奏”即可离线使用。其他四个分离大权重可在“模型”页导入对应 ckpt+yaml。", 12, Ui.GREEN));
        if (engine != null && engine.webUiRunning) c.addView(Ui.text(this, "运行地址：" + engine.webUiUrl, 14, Ui.GREEN));
        col.addView(c);
        addBtn(col, "启动官方 WebUI 并自动打开", Ui.ACCENT, () -> { if (engine != null) engine.startWebUi(true); });
        addBtn(col, "打开已运行的 WebUI", Ui.GREEN, () -> {
            if (engine != null && engine.webUiRunning && !engine.webUiUrl.isEmpty()) openWebUiUrl(engine.webUiUrl);
            else toast("WebUI 尚未启动或仍在加载");
        });
        addBtn(col, "停止官方 WebUI", Color.parseColor("#A63B4F"), () -> { if (engine != null) engine.stopWebUi(); });
        addBtn(col, "用系统浏览器打开", Color.parseColor("#2E5B88"), () -> {
            if (engine != null && !engine.webUiUrl.isEmpty()) startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(engine.webUiUrl)));
            else toast("WebUI 尚未启动");
        });
    }

    private void openWebUiUrl(String url) {
        Intent it = new Intent(this, WebUiActivity.class);
        it.putExtra("url", url);
        startActivity(it);
    }

    private void buildTerminalPage(LinearLayout col) {
        LinearLayout c = Ui.card(this);
        c.addView(Ui.title(this, "proot 终端调试（guest 内执行）"));
        c.addView(Ui.text(this, "命令在官方 rootfs 内以 root（proot -0）身份执行，工作目录 /opt/rvc/RVC。例如：\npython -c \"import torch;print(torch.__version__)\"\nls -lh assets/weights", 12, Ui.MUTED));
        final EditText cmd = Ui.edit(this, "输入 bash 命令，如 ls -la assets/");
        c.addView(cmd);
        col.addView(c);
        addBtn(col, "执行命令并输出到日志", Ui.ACCENT, () -> {
            if (engine == null || cmd.getText().toString().trim().isEmpty()) return;
            final String s = cmd.getText().toString();
            new Thread(() -> {
                try {
                    engine.log("> " + s);
                    List<String> g = new ArrayList<>(); g.add("/usr/bin/bash"); g.add("-c"); g.add(s);
                    int rc = engine.runProotGuest(g, 120000, true);
                    engine.log("命令退出码：" + rc);
                } catch (Throwable t) { engine.log("终端执行失败：" + t.getMessage()); }
            }).start();
        });
    }

    private void refreshModels() {
        if (engine != null) modelFiles = engine.listVoiceModels();
    }

    private void buildSepPage(LinearLayout col) {
        if (engine == null) { col.addView(Ui.text(this, "引擎服务连接中，请稍候…", 14, Ui.MUTED)); return; }
        sepInputStored = prefs().getString("sepInputStored", "");
        sepInputDisp = prefs().getString("sepInputDisp", "");
        sepInputHost = prefs().getString("sepInputHost", "");
        if (!sepInputStored.isEmpty() && engine != null) sepInputHost = engine.getInputAudioFile(sepInputStored).getAbsolutePath();
        sepResultsSig = "";

        LinearLayout c1 = Ui.card(this);
        c1.addView(Ui.title(this, "1. 选择要分离的歌曲 / 音频"));
        c1.addView(Ui.text(this, "把音乐里的人声与伴奏分开，也可以跑自己导入的其他 PyMSS 分离模型（去混响、提主旋律等）。模型会一次性处理整首歌并输出全部音轨。", 12, Ui.MUTED));
        sepInputTv = Ui.text(this, sepInputDisp.isEmpty() ? "尚未选择音频" : "已选音频：" + sepInputDisp + "\n（可点「试听原声」核对）", 14, Ui.TEXT);
        c1.addView(sepInputTv);
        LinearLayout r1 = Ui.row(this);
        Button pickB = Ui.button(this, "选择音频", Ui.ACCENT);
        pickB.setOnClickListener(v -> { Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT); it.addCategory(Intent.CATEGORY_OPENABLE); it.setType("audio/*"); startActivityForResult(it, REQ_SEP_AUDIO); });
        Button origB = Ui.button(this, "试听原声", Color.parseColor("#25304A"));
        origB.setOnClickListener(v -> {
            if (engine != null && sepInputStored != null && !sepInputStored.isEmpty()) {
                sepInputHost = engine.getInputAudioFile(sepInputStored).getAbsolutePath();
            }
            if (sepInputHost.isEmpty() || !new File(sepInputHost).isFile()) {
                if (!sepInputStored.isEmpty() && engine != null) {
                    File realF = engine.getInputAudioFile(sepInputStored);
                    if (realF.isFile()) { playFile(realF.getAbsolutePath(), "原始音频"); return; }
                }
                toast("原音频文件已不存在，请重新选择音频");
            } else {
                playFile(sepInputHost, "原始音频");
            }
        });
        Button stopOrigB = Ui.button(this, "停止试听", Color.parseColor("#7A3345"));
        stopOrigB.setContentDescription("停止播放原声音频");
        stopOrigB.setOnClickListener(v -> {
            if (player != null) {
                try { player.stop(); } catch (Throwable ignored) {}
                try { player.release(); } catch (Throwable ignored) {}
                player = null;
                toast("已停止播放");
            } else {
                toast("当前没有正在播放的音频");
            }
        });
        r1.addView(pickB, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        r1.addView(origB, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        r1.addView(stopOrigB, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        c1.addView(r1);
        col.addView(c1);

        LinearLayout c2 = Ui.card(this);
        c2.addView(Ui.title(this, "2. 分离模型（内置 + 支持自己导入）"));
        c2.addView(Ui.text(this, "默认使用离线包内置的 BS-RoFormer 人声/伴奏模型。也可导入网上下载的 PyMSS 模型：.ckpt 权重 + 配套 .yaml 配置会放进 assets/pymss_weights，程序按官方模型目录自动识别网络结构与音轨名。", 12, Ui.MUTED));
        sepModelSpin = new Spinner(this);
        sepModelSpin.setContentDescription("分离模型选择下拉框，含内置模型与自己导入的模型");
        c2.addView(sepModelSpin);
        sepModelInfoTv = Ui.text(this, "", 12, Ui.MUTED);
        c2.addView(sepModelInfoTv);

        LinearLayout r2 = Ui.row(this);
        Button impB = Ui.button(this, "导入分离模型(.ckpt/.th/.yaml/压缩包)", Ui.GREEN);
        impB.setText("导入分离模型（.ckpt/.th/.onnx）");
        impB.setContentDescription("导入 PyTorch 分离模型 ckpt/th 或 ONNX 分离模型 onnx，可多选配套 yaml/json 配置文件或压缩包");
        impB.setOnClickListener(v -> { toast("可导入 .ckpt/.th 或 .onnx；ONNX 可同时多选同名 .yaml/.json 参数配置；支持 zip/7z/rar 压缩包"); pickModelFiles(REQ_MODEL_SEP); });
        r2.addView(impB, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 2f));
        LinearLayout r2b = Ui.row(this);
        Button refB = Ui.button(this, "刷新模型列表", Color.parseColor("#25304A"));
        refB.setOnClickListener(v -> { refreshSepModels(null); toast("已刷新分离模型列表"); });
        Button pairB = Ui.button(this, "手动配对 .yaml", Color.parseColor("#25304A"));
        pairB.setOnClickListener(v -> showSepYamlPicker());
        r2b.addView(refB, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
        r2b.addView(pairB, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));

        c2.addView(Ui.text(this, "网络结构 model_type（自动识别不准时才需要手动改）：", 12, Ui.MUTED));
        sepTypeSpin = new Spinner(this);
        sepTypeSpin.setContentDescription("模型网络结构 model_type 选择，默认自动识别");
        ArrayAdapter<String> ta = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, sepTypeLabels);
        ta.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        sepTypeSpin.setAdapter(ta);
        int savedT = prefs().getInt("sepTypeIdx", 0);
        sepTypeSpin.setSelection(savedT >= 0 && savedT < sepTypeVals.length ? savedT : 0);
        sepTypeSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(android.widget.AdapterView<?> p, android.view.View v, int pos, long id) {
                prefs().edit().putInt("sepTypeIdx", pos).apply();
                updateSepModelInfo();
            }
            @Override public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        c2.addView(sepTypeSpin);

        c2.addView(Ui.text(this, "ONNX 分离分段时长（调小可降低单次推理内存占用）：", 12, Ui.MUTED));
        final Spinner onnxSegSpin = new Spinner(this);
        onnxSegSpin.setContentDescription("ONNX 分离分段时长选择，降低单次推理内存占用");
        final String[] segLabels = {"2秒分段（省内存，默认）", "1秒分段（最省内存）", "4秒分段（均衡）", "8秒分段（大段）", "自动（模型默认块长）"};
        final String[] segVals = {"2", "1", "4", "8", "0"};
        ArrayAdapter<String> sa = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, segLabels);
        sa.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        onnxSegSpin.setAdapter(sa);
        String savedSeg = prefs().getString("sepOnnxSegSec", "2");
        int si = java.util.Arrays.asList(segVals).indexOf(savedSeg);
        onnxSegSpin.setSelection(si >= 0 ? si : 0);
        onnxSegSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(android.widget.AdapterView<?> p, android.view.View v, int pos, long id) {
                prefs().edit().putString("sepOnnxSegSec", segVals[pos]).apply();
            }
            @Override public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        c2.addView(onnxSegSpin);
        c2.addView(Ui.text(this, "说明：对输入长度不固定的波形模型按所选秒数切小段送模型；对固定输入长度（如 7.8 秒）的模型，单次长度由模型锁定，程序会自动关闭 ORT 内存计划/内存池并改用顺序执行压低峰值，若首次被系统以 137 杀掉还会自动用单线程再重试一次。", 12, Ui.MUTED));

        c2.addView(Ui.text(this, "导出音频格式（手机端推荐 wav，无损且通用）：", 12, Ui.MUTED));
        sepFmtSpin = new Spinner(this);
        sepFmtSpin.setContentDescription("分离输出音频格式选择");
        String[] fmts = {"wav", "flac", "mp3", "m4a"};
        ArrayAdapter<String> fa = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, fmts);
        fa.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        sepFmtSpin.setAdapter(fa);
        String savedFmt = prefs().getString("sepFmt", "wav");
        int fi = java.util.Arrays.asList(fmts).indexOf(savedFmt);
        sepFmtSpin.setSelection(fi >= 0 ? fi : 0);
        c2.addView(sepFmtSpin);
        c2.addView(r2);
        c2.addView(r2b);

        col.addView(c2);

        LinearLayout c3 = Ui.card(this);
        c3.addView(Ui.title(this, "3. 开始分离、试听与保存"));
        sepStatusTv = Ui.text(this, engine.sepStatus, 13, Ui.TEXT);
        c3.addView(sepStatusTv);
        Button startB = fullBtn(c3, "开始人声 / 伴奏分离", Color.parseColor("#1F7A4D"), () -> startSepFromUi());
        startB.setContentDescription("开始运行所选模型的音频分离");
        Button cancelB = fullBtn(c3, "取消当前分离任务", Color.parseColor("#A63B4F"), () -> { if (engine != null) engine.cancelSeparation(); });
        sepResultsBox = new LinearLayout(this);
        sepResultsBox.setOrientation(LinearLayout.VERTICAL);
        c3.addView(sepResultsBox);
        col.addView(c3);

        // Restore last results list if present on disk
        if (engine.sepLastFiles.isEmpty()) {
            String lastDir = prefs().getString("sepLastDir", "");
            File ld = lastDir.isEmpty() ? null : new File(lastDir);
            if (ld != null && ld.isDirectory()) {
                File[] fs = ld.listFiles((d, n) -> n.matches("(?i).*\\.(wav|flac|mp3|m4a)$") && !n.startsWith("."));
                if (fs != null && fs.length > 0) {
                    java.util.Arrays.sort(fs, (a, b) -> a.getName().compareTo(b.getName()));
                    List<String> paths = new ArrayList<>();
                    for (File f : fs) paths.add(f.getAbsolutePath());
                    engine.sepLastFiles = paths;
                }
            }
        }
        refreshSepModels(prefs().getString("sepSelCkpt", ""));
        updateSepStatusAndResults(true);
    }

    private void refreshSepModels(String preferCkpt) {
        if (engine == null || sepModelSpin == null) return;
        sepModels = engine.listSeparationModels();
        List<String> labels = new ArrayList<>();
        int sel = 0;
        String wantCkpt = preferCkpt != null && !preferCkpt.isEmpty() ? preferCkpt : prefs().getString("sepSelCkpt", "");
        for (int i = 0; i < sepModels.size(); i++) {
            JSONObject o = sepModels.get(i);
            labels.add("【" + o.optString("tag", "") + "】" + o.optString("label", "") + "（" + o.optString("modelType", "auto") + "）");
            if (!wantCkpt.isEmpty() && wantCkpt.equals(o.optString("ckpt", ""))) sel = i;
        }
        ArrayAdapter<String> ad = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, labels.isEmpty() ? java.util.Collections.singletonList("（未找到分离模型）") : labels);
        ad.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        sepModelSpin.setAdapter(ad);
        sepModelSpin.setSelection(Math.min(sel, Math.max(0, sepModels.size() - 1)));
        sepModelSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            @Override public void onItemSelected(android.widget.AdapterView<?> p, android.view.View v, int pos, long id) {
                if (pos >= 0 && pos < sepModels.size()) {
                    prefs().edit().putString("sepSelCkpt", sepModels.get(pos).optString("ckpt", "")).apply();
                    updateSepModelInfo();
                }
            }
            @Override public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        updateSepModelInfo();
    }

    private JSONObject currentSepModel() {
        int pos = sepModelSpin != null ? sepModelSpin.getSelectedItemPosition() : 0;
        if (pos < 0 || pos >= sepModels.size()) return sepModels.isEmpty() ? null : sepModels.get(0);
        return sepModels.get(pos);
    }

    private void updateSepModelInfo() {
        if (sepModelInfoTv == null) return;
        JSONObject m = currentSepModel();
        if (m == null) { sepModelInfoTv.setText("暂无模型信息"); return; }
        if ("onnx".equals(m.optString("engine", "pymss"))) {
            String onnxPath = engine != null ? new File(engine.getOnnxSepModelsDir(), m.optString("onnx", "")).getAbsolutePath() : "";
            boolean ok = !onnxPath.isEmpty() && new File(onnxPath).isFile();
            StringBuilder osb = new StringBuilder();
            osb.append("ONNX 分离模型：").append(m.optString("onnx", "")).append(ok ? "（已就绪）" : "（未找到文件）").append("\n");
            osb.append("类型识别：").append(sepTypeSpin != null && sepTypeSpin.getSelectedItemPosition() >= 0 && "mdx".equals(sepTypeVals[sepTypeSpin.getSelectedItemPosition()]) ? "手动指定 MDX 频谱模型" : (sepTypeSpin != null && sepTypeSpin.getSelectedItemPosition() >= 0 && "waveform".equals(sepTypeVals[sepTypeSpin.getSelectedItemPosition()]) ? "手动指定波形直出模型" : "自动按 ONNX 输入形状识别（4D 频谱=MDX，3D/2D 音频=波形模型）")).append("\n");
            osb.append("音轨输出：MDX 模型导出「主输出」与「残差」两轨（文件名含 Inst 时主输出判为伴奏，否则判为人声）；波形模型支持多路输出与 4 分轨（默认顺序 [鼓组, 贝斯, 其他, 人声]，自动额外合成「伴奏（非人声合并）」，也可在同名 yaml/json 用 stems 列表指定顺序）。已采用超低内存运行（关闭 ORT 内存计划/内存池、流式读入音频、限制推理线程、分段累加），若仍被系统以 137 杀掉会自动切单线程再重试一次；也可在下方把分段时长调为 1 秒。\n");
            osb.append("旁车参数（可选）：若同时导入同名 .yaml / .json（放在模型同目录），自动读取 n_fft/dim_f/dim_t/hop_length/compensate/sample_rate 等参数。");
            sepModelInfoTv.setText(osb.toString());
            return;
        }
        String dir = engine != null ? new File(new File(getFilesDir(), "rvc-rootfs/opt/rvc/RVC"), "assets/pymss_weights").getAbsolutePath() : "";
        boolean ckOk = !dir.isEmpty() && new File(dir, m.optString("ckpt", "")).isFile();
        String y = m.optString("yaml", "");
        boolean yOk = !dir.isEmpty() && !y.isEmpty() && new File(dir, y).isFile();
        StringBuilder sb = new StringBuilder();
        sb.append("权重：").append(m.optString("ckpt", "")).append(ckOk ? "（已就绪）" : "（文件尚未就位，请先完成离线初始化或导入模型）").append("\n");
        sb.append("配套配置 .yaml：").append(y.isEmpty() ? "未匹配到" : y + (yOk ? "（已就绪）" : "（未找到文件）")).append("\n");
        int tIdx = sepTypeSpin != null ? sepTypeSpin.getSelectedItemPosition() : 0;
        String ov = tIdx >= 0 && tIdx < sepTypeVals.length ? sepTypeVals[tIdx] : "";
        sb.append("模型类型 model_type：").append(!ov.isEmpty() ? ov + "（手动指定）" : m.optString("modelType", "auto"));
        if (!m.optBoolean("installed", true)) sb.append("\n提示：模型文件或 .yaml 未就绪。若你导入的 .ckpt 与 .yaml 文件名不一样，点「手动配对 .yaml」指定配置文件即可。");
        sepModelInfoTv.setText(sb.toString());
    }

    private void showSepYamlPicker() {
        JSONObject m = currentSepModel();
        if (m == null || engine == null) { toast("请先选择模型"); return; }
        List<String> ys = engine.listSeparationYamls();
        if (ys.isEmpty()) { toast("assets/pymss_weights 中还没有 .yaml 文件，请先点「导入分离模型」导入 .yaml 配置文件"); return; }
        String ck = m.optString("ckpt", "");
        new android.app.AlertDialog.Builder(this)
                .setTitle("为「" + ck + "」选择配套 .yaml")
                .setItems(ys.toArray(new String[0]), (d, which) -> {
                    engine.rememberSepYamlPair(ck, ys.get(which));
                    refreshSepModels(ck);
                    toast("已配对 " + ck + " → " + ys.get(which));
                })
                .setNegativeButton("取消", null)
                .show();
    }

    private void startSepFromUi() {
        if (engine == null) return;
        if (sepInputStored.isEmpty()) { toast("请先选择要分离的音频"); return; }
        if (engine.sepBusy) { toast("分离任务正在运行中"); return; }
        JSONObject m = currentSepModel();
        if (m == null) { toast("请选择分离模型"); return; }
        int tIdx = sepTypeSpin != null ? sepTypeSpin.getSelectedItemPosition() : 0;
        String mtOverride = tIdx >= 0 && tIdx < sepTypeVals.length ? sepTypeVals[tIdx] : "";
        String fmt = sepFmtSpin != null && sepFmtSpin.getSelectedItem() != null ? sepFmtSpin.getSelectedItem().toString() : "wav";
        prefs().edit().putString("sepFmt", fmt).apply();
        engine.startSeparation(sepInputStored, m, mtOverride, fmt, sepInputDisp.isEmpty() ? "audio" : sepInputDisp);
        updateSepStatusAndResults(true);
    }

    private void updateSepStatusAndResults(boolean force) {
        if (engine == null || sepStatusTv == null) return;
        if (!sepStatusTv.getText().toString().equals(engine.sepStatus)) sepStatusTv.setText(engine.sepStatus);
        List<String> files = engine.sepLastFiles;
        StringBuilder sig = new StringBuilder();
        for (String p : files) sig.append(p).append("|");
        String s = sig.toString();
        if (!force && s.equals(sepResultsSig)) return;
        sepResultsSig = s;
        if (sepResultsBox == null) return;
        sepResultsBox.removeAllViews();
        if (files.isEmpty()) return;
        Button saveAll = fullBtn(sepResultsBox, "一键全部保存到系统音乐目录（Music/RVCMobile）", Ui.ACCENT, () -> saveSepTracksToMusic(files));
        saveAll.setContentDescription("一键将全部 " + files.size() + " 个分离音轨保存到系统音乐文件夹");
        for (String path : files) {
            File f = new File(path);
            LinearLayout box = new LinearLayout(this);
            box.setOrientation(LinearLayout.VERTICAL);
            box.setPadding(Ui.dp(this, 8), Ui.dp(this, 6), Ui.dp(this, 8), Ui.dp(this, 6));
            String pretty = f.getName();
            box.addView(Ui.text(this, pretty + "\n大小：" + String.format(java.util.Locale.ROOT, "%.2f", f.length() / 1048576.0) + " MB", 14, Ui.TEXT));
            LinearLayout rr = Ui.row(this);
            Button pb = Ui.button(this, "试听此音轨", Ui.ACCENT);
            pb.setOnClickListener(v -> playFile(path, pretty));
            Button sb = Ui.button(this, "另存为到指定位置…", Color.parseColor("#25304A"));
            sb.setOnClickListener(v -> exportFile(path, f.getName()));
            rr.addView(pb, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1f));
            rr.addView(sb, new LinearLayout.LayoutParams(0, ViewGroup.LayoutParams.WRAP_CONTENT, 1.3f));
            box.addView(rr);
            sepResultsBox.addView(box);
        }
    }

    private void saveSepTracksToMusic(List<String> paths) {
        if (paths == null || paths.isEmpty()) { toast("暂无可保存的分离音轨"); return; }
        if (Build.VERSION.SDK_INT < 29) { toast("当前安卓版本请用每个音轨下方的「另存为到指定位置…」逐个保存"); return; }
        toast("正在写入系统 Music/RVCMobile 目录…");
        new Thread(() -> {
            int ok = 0;
            String err = "";
            for (String p : paths) {
                File f = new File(p);
                if (!f.isFile()) continue;
                android.net.Uri u = null;
                try {
                    android.content.ContentValues cv = new android.content.ContentValues();
                    String nm = f.getName();
                    cv.put(android.provider.MediaStore.Audio.Media.DISPLAY_NAME, nm);
                    String ext = extOf(nm, "wav");
                    cv.put(android.provider.MediaStore.Audio.Media.MIME_TYPE, "flac".equals(ext) ? "audio/flac" : ("mp3".equals(ext) ? "audio/mpeg" : ("m4a".equals(ext) ? "audio/mp4" : "audio/wav")));
                    cv.put(android.provider.MediaStore.Audio.Media.RELATIVE_PATH, android.os.Environment.DIRECTORY_MUSIC + "/RVCMobile");
                    cv.put(android.provider.MediaStore.Audio.Media.IS_PENDING, 1);
                    u = getContentResolver().insert(android.provider.MediaStore.Audio.Media.getContentUri(android.provider.MediaStore.VOLUME_EXTERNAL_PRIMARY), cv);
                    if (u == null) throw new java.io.IOException("无法创建媒体文件");
                    try (InputStream in = new FileInputStream(f); OutputStream out = getContentResolver().openOutputStream(u)) {
                        byte[] b = new byte[65536]; int n;
                        while ((n = in.read(b)) > 0) out.write(b, 0, n);
                    }
                    android.content.ContentValues done = new android.content.ContentValues();
                    done.put(android.provider.MediaStore.Audio.Media.IS_PENDING, 0);
                    getContentResolver().update(u, done, null, null);
                    ok++;
                } catch (Throwable t) {
                    err = String.valueOf(t.getMessage());
                    try { if (u != null) getContentResolver().delete(u, null, null); } catch (Throwable ignored) {}
                }
            }
            final int okF = ok; final String errF = err;
            main.post(() -> toast(okF > 0 ? "已保存 " + okF + " 个音轨到「内部存储/Music/RVCMobile」（文件管理/音乐 App 可见）" : "保存失败：" + errF));
        }).start();
    }

    private static void logSafe(String s) { android.util.Log.i("RVCMobileImport", s == null ? "" : s); }

    private void pickModelFiles() { pickModelFiles(REQ_MODEL); }

    private void pickModelFiles(int reqCode) {
        Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        it.addCategory(Intent.CATEGORY_OPENABLE);
        it.setType("*/*");
        it.putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true);
        startActivityForResult(it, reqCode);
    }

    private void refreshVoiceChoices() {
        refreshModels();
        List<String> lbls = new ArrayList<>(), vals = new ArrayList<>();
        for (File f : modelFiles) { vals.add(f.getName()); lbls.add(f.getName()); }
        if (engine != null) {
            for (String onnxN : engine.listOnnxVoiceModels()) {
                vals.add("onnx:" + onnxN);
                lbls.add("[纯ONNX音色] " + onnxN);
            }
        }
        voiceChoiceLabels = lbls.toArray(new String[0]);
        voiceChoiceVals = vals.toArray(new String[0]);
    }

    private void playLastOutput() {
        String path = prefs().getString("lastOutput", "");
        if (path.isEmpty() || !new File(path).isFile()) { toast("尚无已生成的翻唱成品"); return; }
        try {
            if (player != null) player.release();
            player = new MediaPlayer();
            player.setDataSource(path);
            player.setOnPreparedListener(MediaPlayer::start);
            player.prepareAsync();
        } catch (Throwable t) { toast("播放失败：" + t.getMessage()); }
    }

    private void exportLastOutput() {
        String path = prefs().getString("lastOutput", "");
        if (path.isEmpty() || !new File(path).isFile()) { toast("尚无已生成的翻唱成品"); return; }
        exportFile(path, "AI翻唱_" + System.currentTimeMillis() + "." + extOf(path, "wav"));
    }

    private void exportFile(String path, String suggestedName) {
        if (path == null || path.isEmpty() || !new File(path).isFile()) { toast("文件不存在或尚未生成"); return; }
        prefs().edit().putString("pendingExportSrc", path).putString("pendingExportName", suggestedName).apply();
        Intent it = new Intent(Intent.ACTION_CREATE_DOCUMENT);
        it.addCategory(Intent.CATEGORY_OPENABLE);
        String ext = extOf(path, "wav");
        it.setType("mp3".equals(ext) ? "audio/mpeg" : ("wav".equals(ext) ? "audio/wav" : "audio/*"));
        it.putExtra(Intent.EXTRA_TITLE, suggestedName);
        startActivityForResult(it, REQ_EXPORT);
    }

    @Override protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (resultCode != RESULT_OK || data == null) return;
        if (requestCode == REQ_AUDIO) {
            Uri u = data.getData();
            if (u != null) {
                try { getContentResolver().takePersistableUriPermission(u, data.getFlags() & Intent.FLAG_GRANT_READ_URI_PERMISSION); } catch (Throwable ignored) {}
                audioUri = u.toString();
                audioName = engine != null ? engine.queryDisplayName(u) : "audio";
                if (audioLabel != null) audioLabel.setText("已选：" + audioName);
            }
        } else if (requestCode == REQ_SEP_AUDIO) {
            Uri u = data.getData();
            if (u != null && engine != null) {
                final String disp = engine.queryDisplayName(u);
                toast("正在复制所选音频到本地工作目录…");
                new Thread(() -> {
                    try {
                        String stored = engine.copyUriToSharedInputs(u, "sep_in");
                        sepInputStored = stored; sepInputDisp = disp;
                        sepInputHost = (engine != null ? engine.getInputAudioFile(stored) : new File(new File(getFilesDir(), "shared/inputs"), stored)).getAbsolutePath();
                        prefs().edit().putString("sepInputStored", stored).putString("sepInputDisp", disp).putString("sepInputHost", sepInputHost).apply();
                        main.post(() -> { if (sepInputTv != null) sepInputTv.setText("已选音频：" + disp + "\n（可点右侧「试听原声」核对）"); });
                    } catch (Throwable t) {
                        main.post(() -> toast("音频读取失败：" + t.getMessage()));
                    }
                }).start();
            }
        } else if (requestCode == REQ_ACCOMP) {
            Uri u = data.getData();
            if (u != null && engine != null) {
                final String disp = engine.queryDisplayName(u);
                toast("正在保存伴奏到本地…");
                new Thread(() -> {
                    try {
                        String stored = engine.copyUriToSharedInputs(u, "accomp");
                        accompInputName = stored; accompDispName = disp;
                        prefs().edit().putString("accompInputName", stored).putString("accompDispName", disp).apply();
                        main.post(() -> { refreshAccompLabel(); toast("伴奏已就绪：" + disp); });
                    } catch (Throwable t) {
                        main.post(() -> toast("伴奏读取失败：" + t.getMessage()));
                    }
                }).start();
            }
        } else if (requestCode == 104) {
            Uri u = data.getData();
            if (u != null && engine != null) {
                new Thread(() -> {
                    try {
                        String res = engine.applyPatchZip(u);
                        main.post(() -> new AlertDialog.Builder(this).setTitle("增量补丁完成").setMessage(res).setPositiveButton("好的", null).show());
                    } catch (Throwable t) {
                        main.post(() -> new AlertDialog.Builder(this).setTitle("补丁失败").setMessage(String.valueOf(t.getMessage())).setPositiveButton("关闭", null).show());
                    }
                }).start();
            }
        } else if (requestCode == 105) {
            Uri u = data.getData();
            if (u != null && engine != null) {
                new Thread(() -> {
                    try {
                        String res = engine.setLocalFullApk(u);
                        main.post(() -> new AlertDialog.Builder(this).setTitle("本地全量包已就绪").setMessage(res + "\n现在请返回点击「解包 / 继续初始化（离线）」。").setPositiveButton("好的", null).show());
                    } catch (Throwable t) {
                        main.post(() -> new AlertDialog.Builder(this).setTitle("读取失败").setMessage(String.valueOf(t.getMessage())).setPositiveButton("关闭", null).show());
                    }
                }).start();
            }
        } else if (requestCode == 108) {
            final List<Uri> tUris = new ArrayList<>();
            if (data.getClipData() != null) {
                for (int i = 0; i < data.getClipData().getItemCount(); i++) tUris.add(data.getClipData().getItemAt(i).getUri());
            } else if (data.getData() != null) tUris.add(data.getData());
            if (!tUris.isEmpty() && engine != null) {
                new Thread(() -> {
                    try {
                        String res = engine.setLocalTarXzBundles(tUris);
                        main.post(() -> new AlertDialog.Builder(this).setTitle("离线分卷绑定结果").setMessage(res).setPositiveButton("好的", null).show());
                    } catch (Throwable t) {
                        main.post(() -> new AlertDialog.Builder(this).setTitle("分卷绑定失败").setMessage(String.valueOf(t.getMessage())).setPositiveButton("关闭", null).show());
                    }
                }).start();
            }
        } else if ((requestCode == REQ_MODEL || requestCode == REQ_MODEL_SEP || requestCode == REQ_MODEL_ONNX_VOICE) && engine != null) {
            final List<Uri> uris = new ArrayList<>();
            if (data.getClipData() != null) {
                for (int i = 0; i < data.getClipData().getItemCount(); i++) uris.add(data.getClipData().getItemAt(i).getUri());
            } else if (data.getData() != null) uris.add(data.getData());
            final String impKind;
            final boolean goSepTab;
            if (requestCode == REQ_MODEL_SEP) {
                impKind = "sep";
                goSepTab = true;
            } else if (requestCode == REQ_MODEL_ONNX_VOICE) {
                int target = prefs().getInt("lastOnnxImportTarget", 0);
                prefs().edit().putInt("lastOnnxImportTarget", 0).apply();
                if (target == REQ_MODEL_SEP) { impKind = "sep"; goSepTab = true; }
                else { impKind = "voice"; goSepTab = false; }
            } else {
                impKind = "voice";
                goSepTab = false;
            }
            toast("开始导入 " + uris.size() + " 个文件…");
            new Thread(() -> {
                int okCnt = 0, failCnt = 0;
                for (Uri u : uris) {
                    try {
                        try { getContentResolver().takePersistableUriPermission(u, data.getFlags() & Intent.FLAG_GRANT_READ_URI_PERMISSION); } catch (Throwable ignored) {}
                        String res = engine.importUri(u, engine.queryDisplayName(u), impKind);
                        okCnt++;
                        logSafe(res);
                    } catch (Throwable t) {
                        failCnt++;
                        engine.log("导入失败：" + t.getMessage());
                        main.post(() -> toast("导入失败：" + String.valueOf(t.getMessage())));
                    }
                }
                final int okF = okCnt, failF = failCnt;
                main.post(() -> {
                    refreshModels();
                    if (goSepTab) {
                        if (currentTab != 7) showTab(7);
                        else { refreshSepModels(null); toast("分离模型列表已刷新"); }
                    } else if (currentTab == 2 || currentTab == 0) {
                        showTab(2);
                    } else {
                        refreshModels();
                    }
                    toast("导入完成：" + okF + " 个成功" + (failF > 0 ? ("，" + failF + " 个失败（详情见日志）") : ""));
                });
            }).start();
        } else if (requestCode == REQ_TRAIN_AUDIO || requestCode == REQ_TRAIN_ZIP) {
            final List<Uri> uris = new ArrayList<>();
            if (data.getClipData() != null) {
                for (int i = 0; i < data.getClipData().getItemCount(); i++) uris.add(data.getClipData().getItemAt(i).getUri());
            } else if (data.getData() != null) uris.add(data.getData());
            final String exp = EngineService.cleanExpName(trExpEdit != null ? trExpEdit.getText().toString() : prefs().getString("trExpName", "myvoice"));
            prefs().edit().putString("trExpName", exp).apply();
            if (!uris.isEmpty() && engine != null) {
                toast("正在导入 " + uris.size() + " 个训练素材文件到实验「" + exp + "」…");
                new Thread(() -> {
                    try {
                        final String msg = engine.importTrainingUris(uris, exp);
                        main.post(() -> {
                            toast("训练素材导入完成");
                            if (trMatLabel != null) trMatLabel.setText(msg);
                            if (currentTab == 6) refreshTrainLiveLabel();
                        });
                    } catch (Throwable t) {
                        main.post(() -> toast("训练素材导入失败：" + t.getMessage()));
                    }
                }).start();
            }
        } else if (requestCode == REQ_ORT_ENGINE_ZIP) {
            Uri u = data.getData();
            if (u != null && engine != null) {
                toast("正在导入加速引擎 zip…");
                new Thread(() -> {
                    try (InputStream in = getContentResolver().openInputStream(u)) {
                        final String msg = engine.getOrtBridge().installEngineFromZip(in);
                        main.post(() -> { new AlertDialog.Builder(this).setTitle("加速引擎安装成功").setMessage(msg).setPositiveButton("好的", null).show(); if (currentTab == 2) showTab(2); });
                    } catch (Throwable t) {
                        main.post(() -> new AlertDialog.Builder(this).setTitle("加速引擎导入失败").setMessage(String.valueOf(t.getMessage())).setPositiveButton("关闭", null).show());
                    }
                }).start();
            }
        } else if (requestCode == REQ_QNN_SDK_ZIP) {
            Uri u = data.getData();
            if (u != null && engine != null) {
                toast("正在扫描并导入 QNN 原生库…");
                new Thread(() -> {
                    try (InputStream in = getContentResolver().openInputStream(u)) {
                        final String msg = engine.getOrtBridge().installQnnSdkZip(in);
                        main.post(() -> { new AlertDialog.Builder(this).setTitle("QNN 库导入结果").setMessage(msg).setPositiveButton("好的", null).show(); if (currentTab == 2) showTab(2); });
                    } catch (Throwable t) {
                        main.post(() -> new AlertDialog.Builder(this).setTitle("QNN 库导入失败").setMessage(String.valueOf(t.getMessage())).setPositiveButton("关闭", null).show());
                    }
                }).start();
            }
        } else if (requestCode == REQ_EXPORT) {
            Uri dst = data.getData();
            String src = prefs().getString("pendingExportSrc", prefs().getString("lastOutput", ""));
            if (dst != null && !src.isEmpty()) {
                new Thread(() -> {
                    try (InputStream in = new FileInputStream(src); OutputStream out = getContentResolver().openOutputStream(dst)) {
                        byte[] b = new byte[65536]; int n;
                        while ((n = in.read(b)) > 0) out.write(b, 0, n);
                        main.post(() -> toast("已导出到所选位置"));
                    } catch (Throwable t) { main.post(() -> toast("导出失败：" + t.getMessage())); }
                }).start();
            }
        }
    }

    private void refreshHeader() {
        if (engine == null) { statusHeader.setText("引擎服务连接中…"); return; }
        String s = engine.areBundlesExtracted() ? "环境已就绪" : "待离线初始化";
        statusHeader.setText(s + "  |  " + (engine.webUiRunning ? "WebUI 运行中" : "本地 proot + Conda + PyTorch") + (engine.isBusy() ? "  |  " + engine.getBusyLabel() : ""));
    }

    private void refreshEnvStatus() {
        if (envStatusView != null && engine != null) envStatusView.setText(engine.statusSummary());
    }

    private int renderedLines = 0;
    private boolean renderPosted = false;
    private void scheduleLogRender() {
        if (renderPosted) return;
        renderPosted = true;
        main.postDelayed(() -> {
            renderPosted = false;
            List<String> all = engine != null ? engine.snapshotLogs() : null;
            if (all == null) return;
            if (logText.getText().length() == 0 || renderedLines > all.size()) { logText.setText(""); renderedLines = 0; }
            for (int i = renderedLines; i < all.size(); i++) logText.append(all.get(i) + "\n");
            renderedLines = all.size();
            logScroll.post(() -> logScroll.fullScroll(View.FOCUS_DOWN));
            long now = System.currentTimeMillis();
            if (currentTab == 1 && segListBox != null && now - lastSegCheckMs > 3000) {
                lastSegCheckMs = now;
                refreshSegmentList(false);
                refreshHistoryList(false);
            }
        }, 350);
    }

    // ---- About & GitHub update (v1.0.20) ----
    private TextView upStatusText, upNotesText, patchStatusText, dlStatusTv, bundleOnlineTv;
    private AlertDialog dlDialog;
    private android.widget.ProgressBar dlBar;
    private TextView dlInfoTv;
    private android.widget.Button dlPosBtn, dlNeuBtn, dlNegBtn;
    private static final String BUNDLE_RELEASE_TAG = "offline-env";
    private final Runnable dlTicker = new Runnable() {
        @Override public void run() {
            if (isFinishing() || isDestroyed()) return;
            onTickDownloadUi();
            main.postDelayed(this, 600);
        }
    };
    private android.widget.EditText gpProxyEdit;
    private String upStatusStr = "尚未检查更新（通过 GitHub Releases 在线检查与下载）";
    private String upNotesStr = "";
    private volatile boolean upBusy = false;
    private volatile int upToken = 0;
    private UpdateManager.ReleaseInfo lastRel = null;
    private UpdateManager.AssetInfo lastAsset = null;

    private String currentVersionName() {
        try { return getPackageManager().getPackageInfo(getPackageName(), 0).versionName; } catch (Throwable t) { return "1.0.33"; }
    }

    private long currentVersionCode() {
        try {
            android.content.pm.PackageInfo pi = getPackageManager().getPackageInfo(getPackageName(), 0);
            return Build.VERSION.SDK_INT >= 28 ? pi.getLongVersionCode() : pi.versionCode;
        } catch (Throwable t) { return 21; }
    }

    private String getInstalledCertSha256() {
        try {
            android.content.pm.Signature[] sigs = null;
            if (Build.VERSION.SDK_INT >= 28) {
                android.content.pm.PackageInfo pi = getPackageManager().getPackageInfo(getPackageName(), PackageManager.GET_SIGNING_CERTIFICATES);
                if (pi.signingInfo != null) sigs = pi.signingInfo.getApkContentsSigners();
            } else {
                android.content.pm.PackageInfo pi = getPackageManager().getPackageInfo(getPackageName(), PackageManager.GET_SIGNATURES);
                sigs = pi.signatures;
            }
            if (sigs != null && sigs.length > 0) return UpdateManager.sha256OfBytes(sigs[0].toByteArray());
        } catch (Throwable ignored) {}
        return "";
    }

    private void copyTextToClip(String label, String text) {
        try {
            android.content.ClipboardManager cm = (android.content.ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            cm.setPrimaryClip(android.content.ClipData.newPlainText(label, text));
            toast("已复制：" + text);
        } catch (Throwable t) {
            toast("复制失败：" + t.getMessage());
        }
    }

    private void buildAboutPage(LinearLayout col) {
        LinearLayout c1 = Ui.card(this);
        c1.addView(Ui.title(this, "关于 RVC AI翻唱（RVCMobile）"));

        TextView nameTv = Ui.text(this, "RVC AI翻唱 · 安卓离线本地推理整合版", 17, Ui.TEXT);
        nameTv.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        c1.addView(nameTv);

        TextView authorTv = Ui.text(this, "作者：梦月（YumeLuna）", 16, Ui.TEXT);
        authorTv.setTypeface(android.graphics.Typeface.DEFAULT_BOLD);
        authorTv.setContentDescription("作者：梦月");
        c1.addView(authorTv);

        TextView mailTv = Ui.text(this, "联系方式：shuyve@qq.com", 14, Ui.TEXT);
        mailTv.setTextIsSelectable(true);
        mailTv.setContentDescription("联系方式邮箱 shuyve@qq.com");
        c1.addView(mailTv);
        fullBtn(c1, "复制联系邮箱（shuyve@qq.com）", Color.parseColor("#25304A"), () -> copyTextToClip("联系邮箱", "shuyve@qq.com"));

        TextView repoTv = Ui.text(this, "开源仓库：https://github.com/myylxc/RVCMobile", 14, Ui.TEXT);
        repoTv.setTextIsSelectable(true);
        repoTv.setContentDescription("开源仓库地址 https://github.com/myylxc/RVCMobile");
        c1.addView(repoTv);
        fullBtn(c1, "复制开源仓库地址", Color.parseColor("#25304A"), () -> copyTextToClip("开源仓库地址", UpdateManager.REPO_URL));
        fullBtn(c1, "用浏览器打开开源仓库", Ui.ACCENT, () -> {
            try { startActivity(new Intent(Intent.ACTION_VIEW, Uri.parse(UpdateManager.REPO_URL))); }
            catch (Throwable t) { toast("无法打开浏览器：" + t.getMessage()); }
        });
        c1.addView(Ui.text(this, "本项目基于官方 RVC（Retrieval-based Voice Conversion）及开源生态在安卓端本地离线移植整合，相关组件版权归原开源作者所有。当前安装版本：v" + currentVersionName() + "（versionCode " + currentVersionCode() + "）。", 12, Ui.MUTED));
        col.addView(c1);

        LinearLayout c2 = Ui.card(this);
        c2.addView(Ui.title(this, "检查更新与在线下载（通过 GitHub）"));
        String certSha = getInstalledCertSha256();
        String certDesc = certSha.equals(UpdateManager.CERT_LEGACY) ? "旧证书覆盖包签名（更新时自动下载 legacy-sign 覆盖包）"
                : (certSha.equals(UpdateManager.CERT_YLXC) ? "ylxc 正式签名（更新时自动下载正式签名覆盖包）" : "其他/自签签名（请手动确认选择的 APK 包与当前签名一致）");
        upStatusText = Ui.text(this, upStatusStr, 13, Ui.TEXT);
        upStatusText.setContentDescription("更新检查与下载状态");
        c2.addView(upStatusText);
        c2.addView(Ui.text(this, "当前版本：v" + currentVersionName() + "（" + currentVersionCode() + "）\n当前安装包签名：" + certDesc, 12, Ui.MUTED));

        final String[] gpVals = {"", "https://gh-proxy.com/", "https://gh.monlor.com/", "https://gh-proxy.org/", "https://edgeone.gh-proxy.org/"};
        String[] gpLabels = {
            "直连 GitHub（不使用代理）",
            "gh-proxy.com（推荐默认：实测支持下载+API 加速，1.7MB 约 3.8 秒）",
            "gh.monlor.com（实测下载最快：1.7MB 约 1.9 秒，仅文件下载加速）",
            "gh-proxy.org（Cloudflare CDN 公益加速，实测下载可用，支持 API）",
            "edgeone.gh-proxy.org（EdgeOne 节点加速，实测下载可用）"
        };
        String savedGp = prefs().getString("ghProxyPrefix", "https://gh-proxy.com/");
        Spinner gpSpin = new Spinner(this);
        final String[] gpFullLabels = new String[gpLabels.length + 1];
        System.arraycopy(gpLabels, 0, gpFullLabels, 0, gpLabels.length);
        gpFullLabels[gpLabels.length] = "自定义代理地址（直接在下方输入框填写/修改）";
        ArrayAdapter<String> gpAd = new ArrayAdapter<>(this, android.R.layout.simple_spinner_item, gpFullLabels);
        gpAd.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item);
        gpSpin.setAdapter(gpAd);
        int gpIdx = 5;
        for (int i = 0; i < gpVals.length; i++) if (gpVals[i].equals(savedGp)) gpIdx = i;
        gpSpin.setSelection(gpIdx);
        gpSpin.setContentDescription("选择 GitHub 下载代理预设");
        gpProxyEdit = Ui.edit(this, "GitHub 代理前缀（如 https://gh-proxy.com/，留空=直连）");
        gpProxyEdit.setSingleLine(true);
        gpProxyEdit.setText(savedGp);
        gpProxyEdit.setContentDescription("自定义 GitHub 代理前缀输入框，留空表示直连 GitHub");
        gpSpin.setOnItemSelectedListener(new android.widget.AdapterView.OnItemSelectedListener() {
            public void onItemSelected(android.widget.AdapterView<?> p, View v, int pos, long id) {
                if (pos < gpVals.length) {
                    gpProxyEdit.setText(gpVals[pos]);
                    prefs().edit().putString("ghProxyPrefix", gpVals[pos]).apply();
                }
            }
            public void onNothingSelected(android.widget.AdapterView<?> p) {}
        });
        gpProxyEdit.addTextChangedListener(new android.text.TextWatcher() {
            public void beforeTextChanged(CharSequence s, int st, int c, int a) {}
            public void onTextChanged(CharSequence s, int st, int b, int c) { prefs().edit().putString("ghProxyPrefix", s.toString()).apply(); }
            public void afterTextChanged(android.text.Editable s) {}
        });
        c2.addView(Ui.text(this, "GitHub 代理设置（作用于更新包下载；官方 SHA256SUMS 优先直连校验防篡改）", 13, Ui.TEXT));
        c2.addView(gpSpin);
        c2.addView(gpProxyEdit);
        final CheckBox cbProxyFb = Ui.check(this, "代理下载/连接失败时自动回退直连重试（防公益代理失效或超时）", prefs().getBoolean("upProxyFallback", true));
        cbProxyFb.setOnCheckedChangeListener((b, v) -> prefs().edit().putBoolean("upProxyFallback", v).apply());
        c2.addView(cbProxyFb);

        fullBtn(c2, "检查更新（访问 GitHub 最新 Release）", Ui.ACCENT, this::checkAppUpdate);
        fullBtn(c2, "立即下载更新包", Ui.GREEN, () -> {
            if (lastRel != null && lastAsset != null) startDownloadUpdate(lastRel, lastAsset);
            else { toast("正在先为你检查更新…"); checkAppUpdate(); }
        });
        fullBtn(c2, "安装已下载的更新包", Ui.GREEN, () -> {
            String p = prefs().getString("lastUpdateApkPath", "");
            File f = p.isEmpty() ? null : new File(p);
            if (f != null && f.isFile()) installApkFile(f);
            else toast("还没有已下载完成的更新包，请先下载更新包");
        });
        fullBtn(c2, "手动选择其他 APK 包 / 更换签名包", Color.parseColor("#25304A"), () -> {
            if (lastRel == null) toast("请先点击「检查更新」获取 GitHub Release 列表");
            else showReleaseAssetPicker();
        });
        fullBtn(c2, "复制更新包下载直链（可用浏览器/下载器下载）", Color.parseColor("#25304A"), () -> {
            if (lastAsset != null && lastAsset.url != null && !lastAsset.url.isEmpty()) copyTextToClip("更新包下载直链", lastAsset.url);
            else toast("请先检查更新或选择一个 APK 包，获取下载链接后再复制");
        });
        fullBtn(c2, "取消当前检查或下载", Color.parseColor("#A63B4F"), () -> {
            upBusy = false;
            upToken++;
            setUpStatus("已请求取消当前检查/下载任务");
        });

        c2.addView(Ui.text(this, "更新说明与日志（来自 GitHub Release）", 13, Ui.TEXT));
        upNotesText = Ui.text(this, upNotesStr.isEmpty() ? "点上方「检查更新」后会在这里显示最新版本更新内容。" : upNotesStr, 12, Ui.MUTED);
        upNotesText.setTextIsSelectable(true);
        upNotesText.setContentDescription("GitHub 最新版本更新日志");
        c2.addView(upNotesText);
        c2.addView(Ui.text(this, "代理说明：上方输入框里的前缀就是最终生效代理（填 http/https 前缀均可，自动补 /），留空即直连；也可在下拉里一键选实测可用的优质公益代理。「复制更新包下载直链」复制的是 GitHub 官方原始直链。公益代理由第三方维护、随时可能失效或变慢，失效时可换一个或选直连。", 12, Ui.MUTED));
        c2.addView(Ui.text(this, "更新安全说明：下载在后台线程进行（带进度与取消），完成后自动下载 Release 里的 SHA256SUMS.txt 并核对 APK 的 SHA-256 哈希，哈希不一致自动删除绝不安装。系统拉起安装器时若尚未允许「安装未知应用」，按提示授权后回到本页点「安装已下载的更新包」即可。覆盖安装请勿卸载旧版（卸载会清空离线环境）。", 12, Ui.MUTED));
        col.addView(c2);

        LinearLayout cPatch = Ui.card(this);
        cPatch.addView(Ui.title(this, "zip 脚本补丁更新（不重装 APK）"));
        cPatch.addView(Ui.text(this, "适合只改 Python 脚本/推理逻辑的小更新（几 KB～几百 KB）。直接从 GitHub 最新 Release 下载脚本补丁 zip，走上面配好的代理与失败回退开关，校验官方 SHA256SUMS 后由 App 内建补丁引擎逐文件核对哈希并原子替换 opt/rvc/ 与 Python 依赖目录，无需弹出系统安装器。补丁写入 overlay 持久化保存，重启后依然有效。注意：只改脚本能生效，涉及 Java 界面/权限/原生库的改动仍需用上方精简 APK 覆盖更新。", 12, Ui.MUTED));
        patchStatusText = Ui.text(this, prefs().getString("lastPatchResult", "尚未通过在线 zip 补丁更新过。应用补丁前请确保没有正在进行的翻唱或训练任务。"), 12, Ui.TEXT);
        patchStatusText.setTextIsSelectable(true);
        patchStatusText.setContentDescription("zip 脚本补丁应用状态");
        cPatch.addView(patchStatusText);
        fullBtn(cPatch, "在线检查并应用最新 zip 脚本补丁（不重装 APK）", Ui.GREEN, () -> checkAndApplyLatestPatchZip(false));
        fullBtn(cPatch, "手动选择 Release 中的补丁 zip 下载更新", Color.parseColor("#25304A"), () -> checkAndApplyLatestPatchZip(true));
        fullBtn(cPatch, "应用已下载到本地的补丁 zip", Ui.GREEN, () -> applySavedPatchZip());
        fullBtn(cPatch, "选择本地补丁 zip 导入（同环境页原功能）", Color.parseColor("#25304A"), () -> {
            Intent it = new Intent(Intent.ACTION_OPEN_DOCUMENT);
            it.addCategory(Intent.CATEGORY_OPENABLE);
            it.setType("*/*");
            startActivityForResult(it, 104);
        });
        cPatch.addView(Ui.text(this, "提示：补丁 zip 的文件名形如 RVCMobile-patch-vX.Y.Z.zip（排除了 ort-qnn-engine 加速引擎包）。应用后新启动的翻唱/训练立即使用新脚本；正在运行的实时变声需停止后重新开启一次以加载新脚本。", 12, Ui.MUTED));
        col.addView(cPatch);

        LinearLayout cDl = Ui.card(this);
        cDl.addView(Ui.title(this, "下载中心（后台下载 / 进度 / 暂停续传）"));
        cDl.addView(Ui.text(this, "所有在线下载（更新 APK、脚本补丁 zip、离线环境分卷）都支持进度弹窗、点「隐藏」后台继续、通知栏实时进度条，以及暂停与继续断点续传。进度弹窗不能用返回键关闭，只能点取消或隐藏。", 12, Ui.MUTED));
        dlStatusTv = Ui.text(this, "当前没有下载任务。", 13, Ui.TEXT);
        dlStatusTv.setTextIsSelectable(true);
        dlStatusTv.setContentDescription("当前下载任务实时进度");
        cDl.addView(dlStatusTv);
        fullBtn(cDl, "查看当前下载进度（重新弹出进度框）", Ui.GREEN, () -> showDownloadProgressDialog());
        fullBtn(cDl, "暂停 / 继续当前下载（断点续传）", Color.parseColor("#25304A"), () -> {
            DownloadService.Task t = DownloadService.sTask;
            if (t == null) { toast("当前没有下载任务"); return; }
            if (DownloadService.ST_RUNNING.equals(t.status)) DownloadService.sendAction(this, DownloadService.ACTION_PAUSE);
            else if (DownloadService.ST_PAUSED.equals(t.status) || DownloadService.ST_FAILED.equals(t.status)) DownloadService.sendAction(this, DownloadService.ACTION_RESUME);
            else toast("当前状态（" + DownloadService.stateLabel(t.status) + "）无需暂停/继续");
        });
        fullBtn(cDl, "取消当前下载", Color.parseColor("#A63B4F"), () -> DownloadService.sendAction(this, DownloadService.ACTION_CANCEL));
        col.addView(cDl);

        LinearLayout cBun = Ui.card(this);
        cBun.addView(Ui.title(this, "离线环境分卷在线下载（每个分卷可单独下载）"));
        cBun.addView(Ui.text(this, "装了精简/增量 APK 还没解包离线环境的用户：不必去浏览器手动下载 6 个大文件，在这里直接从 GitHub Releases 列表里专门固定托管离线分卷的独立 Release「offline-env（离线环境分卷包）」逐个下载 .tar.xz 分卷（地址永久固定，支持代理前缀、自动回退直连与断点续传）。每个分卷下载后自动核对内置官方大小和 SHA-256 并自动绑定到本地解包列表，累积下完所需分卷后去「环境」页点「解包 / 继续初始化（离线）」即可。", 12, Ui.MUTED));
        bundleOnlineTv = Ui.text(this, bundleOnlineSummaryText(), 12, Ui.TEXT);
        bundleOnlineTv.setTextIsSelectable(true);
        bundleOnlineTv.setContentDescription("各离线分卷下载与绑定状态");
        cBun.addView(bundleOnlineTv);
        fullBtn(cBun, "选择单个分卷在线下载（6 选 1，逐个下载）", Ui.GREEN, () -> showBundlePickerDialog());
        fullBtn(cBun, "前往「环境」页开始离线解包", Ui.ACCENT, () -> { showTab(0); toast("点击「解包 / 继续初始化（离线）」即可解包已下载绑定的分卷"); });
        col.addView(cBun);
    }

    private void setUpStatus(String s) {
        if (s != null && (s.contains("失败") || s.contains("已是最新") || s.contains("发现新版本") || s.contains("已就绪") || s.contains("已取消"))) upBusy = false;
        upStatusStr = s;
        runOnUiThread(() -> { if (upStatusText != null) upStatusText.setText(upStatusStr); });
    }

    private void setUpNotes(String s) {
        upNotesStr = s == null ? "" : s;
        runOnUiThread(() -> { if (upNotesText != null) upNotesText.setText(upNotesStr.isEmpty() ? "（Release 未填写更新说明）" : upNotesStr); });
    }

    private void checkAppUpdate() {
        if (upBusy) { toast("正在检查或下载中，如需重来请先点「取消」"); return; }
        upBusy = true;
        final int myT = ++upToken;
        final String proxyUsed = UpdateManager.normalizeProxyPrefix(gpProxyEdit != null ? gpProxyEdit.getText().toString() : prefs().getString("ghProxyPrefix", ""));
        setUpStatus("正在连接 GitHub 检查最新 Release…\n当前代理设置：" + (proxyUsed.isEmpty() ? "直连" : proxyUsed));
        new Thread(() -> {
            try {
                UpdateManager.ReleaseInfo rel = UpdateManager.fetchLatestRelease(proxyUsed);
                if (myT != upToken) return;
                lastRel = rel;
                lastAsset = UpdateManager.selectMatchingAsset(rel, getInstalledCertSha256(), new StringBuilder());
                setUpNotes(rel.notes);
                String cur = currentVersionName();
                String tagShort = UpdateManager.tagShort(rel.tag);
                boolean newer = UpdateManager.isVersionNewer(rel.tag, cur);
                setUpStatus((newer ? "发现新版本：" + tagShort + "（当前 v" + cur + "）" : "当前已是最新版本（GitHub 最新 " + tagShort + "，本机 v" + cur + "）")
                        + (lastAsset != null ? "\n默认匹配安装包：" + lastAsset.name : ""));
                runOnUiThread(() -> {
                    if (myT != upToken || lastAsset == null) return;
                    final UpdateManager.AssetInfo chosen = lastAsset;
                    long szMb = chosen.size / 1048576;
                    String sizeStr = chosen.size > 0 ? String.format(java.util.Locale.US, "%.2f MB（约 %.0f MB）", szMb / 1.0, (double) szMb) : "大小未知";
                    String msg = "GitHub 最新版本：" + tagShort + "\n当前版本：v" + cur + "\n推荐包：" + chosen.name + "（" + sizeStr + "）\n\n更新内容摘要：\n"
                            + (rel.notes == null || rel.notes.isEmpty() ? "（见 Release 页面）" : (rel.notes.length() > 1600 ? rel.notes.substring(0, 1600) + "…" : rel.notes));
                    AlertDialog.Builder b = new AlertDialog.Builder(this)
                            .setTitle(newer ? "发现新版本 " + tagShort : "当前已是最新版本")
                            .setMessage(msg)
                            .setPositiveButton(newer ? "立即下载更新包" : "仍下载此最新包", (d, w) -> startDownloadUpdate(rel, chosen))
                            .setNegativeButton("稍后", null);
                    if (!newer) b.setNeutralButton("取消", null);
                    b.show();
                });
            } catch (Exception e) {
                if (myT != upToken) return;
                setUpStatus("检查更新失败：" + e.getClass().getSimpleName() + ": " + e.getMessage() + "\n提示：检查网络是否能访问 GitHub，或稍后重试。");
            }
        }, "rvc-check-update").start();
    }

    private void showReleaseAssetPicker() {
        try {
            if (lastRel == null) { toast("请先点击「检查更新」获取 GitHub Release 列表"); return; }
            final UpdateManager.ReleaseInfo relSnap = lastRel;
            final java.util.List<UpdateManager.AssetInfo> apks = new java.util.ArrayList<>();
            for (UpdateManager.AssetInfo a : relSnap.assets) {
                if (a != null && a.name != null && a.name.toLowerCase(java.util.Locale.US).endsWith(".apk")) apks.add(a);
            }
            if (apks.isEmpty()) { toast("该 Release 中没有 APK 附件"); return; }
            UpdateManager.AssetInfo rec = null;
            try { rec = UpdateManager.selectMatchingAsset(relSnap, getInstalledCertSha256(), new StringBuilder()); } catch (Throwable ignored) {}
            final java.util.List<String> labelList = new java.util.ArrayList<>();
            for (int i = 0; i < apks.size(); i++) {
                UpdateManager.AssetInfo a = apks.get(i);
                String nm = (a.name != null && !a.name.isEmpty()) ? a.name : ("安装包 " + (i + 1));
                String sz = a.size > 0 ? String.format(java.util.Locale.US, "%.2f MB", a.size / 1048576.0) : "大小未知";
                String tag = (rec != null && rec.name != null && rec.name.equals(a.name)) ? "【推荐·匹配当前签名】" : "【其他签名包】";
                labelList.add(tag + "\n" + nm + "\n" + sz);
            }
            final String[] labels = labelList.toArray(new String[0]);
            for (int i = 0; i < labels.length; i++) { if (labels[i] == null) labels[i] = "安装包 " + (i + 1); }
            AlertDialog.Builder b = new AlertDialog.Builder(this).setTitle("选择要下载的 APK（注意签名需与当前一致）");
            b.setItems(labels, (d, which) -> {
                try {
                    if (which < 0 || which >= apks.size()) return;
                    UpdateManager.AssetInfo chosen = apks.get(which);
                    if (chosen == null) return;
                    lastAsset = chosen;
                    setUpStatus("已选择安装包：" + chosen.name);
                    startDownloadUpdate(relSnap, chosen);
                } catch (Throwable t2) {
                    try { toast("选择安装包失败：" + t2.getMessage()); } catch (Throwable ignored) {}
                }
            });
            b.setNegativeButton("取消", null);
            b.show();
        } catch (Throwable t) {
            try {
                toast("打开选包列表异常：" + t.getMessage());
                setUpStatus("打开选包列表异常：" + t.getClass().getSimpleName() + ": " + t.getMessage());
            } catch (Throwable ignored) {}
        }
    }

    private void startDownloadUpdate(UpdateManager.ReleaseInfo rel, UpdateManager.AssetInfo asset) {
        if (asset == null || asset.url == null) return;
        if (DownloadService.isActive()) {
            toast("已有下载任务正在进行，请先在下载中心完成、暂停或取消");
            showDownloadProgressDialog();
            return;
        }
        String sumsUrl = UpdateManager.REPO_URL + "/releases/download/" + rel.tag + "/SHA256SUMS.txt";
        for (UpdateManager.AssetInfo a : rel.assets) if ("SHA256SUMS.txt".equals(a.name)) sumsUrl = a.url;
        DownloadService.Task t = new DownloadService.Task();
        t.id = "apk-" + System.currentTimeMillis();
        t.kind = "apk";
        t.name = asset.name;
        t.directUrl = asset.url;
        t.proxyPrefix = UpdateManager.normalizeProxyPrefix(gpProxyEdit != null ? gpProxyEdit.getText().toString() : prefs().getString("ghProxyPrefix", ""));
        t.fallbackDirect = prefs().getBoolean("upProxyFallback", true);
        t.expectedSize = asset.size;
        t.sumsUrl = sumsUrl;
        File dir = getExternalFilesDir("updates");
        if (dir == null) dir = new File(getFilesDir(), "updates");
        if (!dir.exists()) dir.mkdirs();
        t.outFile = new File(dir, asset.name);
        t.partFile = new File(dir, asset.name + ".part");
        lastAsset = asset;
        DownloadService.startNew(this, t);
        showDownloadProgressDialog();
    }

    // ---- Unified download center UI (v1.0.23) ----
    private String currentProxyPrefix() {
        return UpdateManager.normalizeProxyPrefix(gpProxyEdit != null ? gpProxyEdit.getText().toString() : prefs().getString("ghProxyPrefix", ""));
    }

    private void onTickDownloadUi() {
        DownloadService.Task t = DownloadService.sTask;
        if (dlStatusTv != null) {
            dlStatusTv.setText(t == null ? "当前没有下载任务。下载更新包、脚本补丁或离线分卷时会在这里实时显示进度。" : DownloadService.statusSummary(t));
        }
        if (bundleOnlineTv != null && currentTab == 8) bundleOnlineTv.setText(bundleOnlineSummaryText());
        if (t != null && DownloadService.ST_SUCCESS.equals(t.status) && !t.uiHandled) {
            t.uiHandled = true;
            handleDownloadSuccess(t);
        }
        if (dlDialog != null && dlDialog.isShowing()) refreshDownloadDialog();
    }

    private void handleDownloadSuccess(final DownloadService.Task t) {
        if (t.outFile == null) return;
        if ("apk".equals(t.kind)) {
            prefs().edit().putString("lastUpdateApkPath", t.outFile.getAbsolutePath()).apply();
            toast("更新包下载与校验完成");
            if (dlDialog != null && dlDialog.isShowing()) {
                // User is watching the dialog: launch system installer directly as before.
                installApkFile(t.outFile);
            } else {
                // Hidden background download: notification & About page offer install without surprise popups.
                setUpStatus("更新包已下载完成并校验：" + t.outFile.getName() + "\n点「安装已下载的更新包」即可覆盖安装。");
            }
        } else if ("patch".equals(t.kind)) {
            prefs().edit().putString("lastPatchZipPath", t.outFile.getAbsolutePath()).apply();
            try { if (dlDialog != null && dlDialog.isShowing()) dlDialog.dismiss(); } catch (Throwable ignored) {}
            applyDownloadedPatchZip(t.outFile, t.shaVerified);
        } else if ("bundle".equals(t.kind)) {
            new Thread(() -> {
                String bindMsg;
                try {
                    if (engine != null) bindMsg = engine.setLocalTarXzBundles(java.util.Collections.singletonList(android.net.Uri.fromFile(t.outFile)));
                    else bindMsg = "已下载到 " + t.outFile.getAbsolutePath() + "（引擎未连接，请点「环境」页绑定本地分卷）";
                } catch (Throwable e) { bindMsg = "自动绑定异常：" + e.getMessage(); }
                final String msg = "分卷下载与 SHA-256 校验完成，并已自动绑定！\n" + bindMsg + "\n\n可继续点「继续下载下一分卷」逐个下载剩余分卷；所需分卷都绑定好后去「环境」页点「解包 / 继续初始化（离线）」。";
                main.post(() -> {
                    if (bundleOnlineTv != null) bundleOnlineTv.setText(bundleOnlineSummaryText());
                    setUpStatus("离线分卷已就绪：" + t.name);
                    toast("分卷 " + t.name + " 已下载并自动绑定");
                    new AlertDialog.Builder(this).setTitle("分卷下载完成并已自动绑定").setMessage(msg)
                            .setPositiveButton("继续下载下一分卷", (d, w) -> { if (dlDialog != null) dlDialog.dismiss(); showBundlePickerDialog(); })
                            .setNegativeButton("去环境页解包", (d, w) -> { if (dlDialog != null) dlDialog.dismiss(); showTab(0); })
                            .setNeutralButton("关闭", null).show();
                });
            }).start();
        }
    }

    private void showDownloadProgressDialog() {
        try {
            if (dlDialog != null && dlDialog.isShowing()) { refreshDownloadDialog(); return; }
            DownloadService.Task t = DownloadService.sTask;
            if (t == null) { toast("当前没有下载任务"); return; }
            LinearLayout box = new LinearLayout(this);
            box.setOrientation(LinearLayout.VERTICAL);
            int pad = (int) (18 * getResources().getDisplayMetrics().density);
            box.setPadding(pad, pad / 3, pad, 0);
            dlBar = new android.widget.ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
            dlBar.setMax(1000);
            box.addView(dlBar);
            dlInfoTv = Ui.text(this, "", 13, Ui.TEXT);
            dlInfoTv.setTextIsSelectable(true);
            box.addView(dlInfoTv);
            TextView hint = Ui.text(this, "提示：进度框不能用返回键关闭，只能点下方「取消」或「隐藏」。隐藏后可在「关于 → 下载中心」或通知栏查看进度，支持暂停与断点续传。", 11, Ui.MUTED);
            box.addView(hint);
            AlertDialog d = new AlertDialog.Builder(this)
                    .setTitle("下载任务进度")
                    .setView(box)
                    .setCancelable(false)
                    .setPositiveButton("暂停", null)
                    .setNeutralButton("隐藏", null)
                    .setNegativeButton("取消下载", null)
                    .create();
            d.show();
            dlDialog = d;
            dlPosBtn = d.getButton(AlertDialog.BUTTON_POSITIVE);
            dlNeuBtn = d.getButton(AlertDialog.BUTTON_NEUTRAL);
            dlNegBtn = d.getButton(AlertDialog.BUTTON_NEGATIVE);
            if (dlPosBtn != null) dlPosBtn.setOnClickListener(v -> {
                DownloadService.Task task = DownloadService.sTask;
                if (task == null) return;
                if (DownloadService.ST_RUNNING.equals(task.status)) DownloadService.sendAction(this, DownloadService.ACTION_PAUSE);
                else if (DownloadService.ST_PAUSED.equals(task.status) || DownloadService.ST_FAILED.equals(task.status)) DownloadService.sendAction(this, DownloadService.ACTION_RESUME);
                else if (DownloadService.ST_SUCCESS.equals(task.status)) {
                    try { d.dismiss(); } catch (Throwable ignored) {}
                    if ("apk".equals(task.kind) && task.outFile != null) installApkFile(task.outFile);
                    else if ("bundle".equals(task.kind)) showBundlePickerDialog();
                    else if (!task.uiHandled) { task.uiHandled = true; handleDownloadSuccess(task); }
                }
            });
            if (dlNeuBtn != null) dlNeuBtn.setOnClickListener(v -> { try { d.dismiss(); } catch (Throwable ignored) {} toast("已隐藏进度框，下载在后台继续，可在「关于 → 下载中心」或通知栏查看"); });
            if (dlNegBtn != null) dlNegBtn.setOnClickListener(v -> {
                DownloadService.Task task = DownloadService.sTask;
                if (task != null && (DownloadService.ST_RUNNING.equals(task.status) || DownloadService.ST_PAUSED.equals(task.status) || DownloadService.ST_VERIFYING.equals(task.status) || DownloadService.ST_FAILED.equals(task.status))) {
                    DownloadService.sendAction(this, DownloadService.ACTION_CANCEL);
                }
                try { d.dismiss(); } catch (Throwable ignored) {}
            });
            refreshDownloadDialog();
        } catch (Throwable e) {
            toast("打开进度框失败：" + e.getMessage());
        }
    }

    private void refreshDownloadDialog() {
        DownloadService.Task t = DownloadService.sTask;
        if (t == null || dlInfoTv == null) return;
        long tot = t.total > 0 ? t.total : t.expectedSize;
        if (dlBar != null) {
            if (tot > 0 && (DownloadService.ST_RUNNING.equals(t.status) || DownloadService.ST_PAUSED.equals(t.status))) {
                int p = (int) Math.min(1000, Math.max(0, t.downloaded * 1000L / tot));
                dlBar.setProgress(p);
            } else if (DownloadService.ST_SUCCESS.equals(t.status)) dlBar.setProgress(1000);
            else dlBar.setProgress(0);
        }
        StringBuilder sb = new StringBuilder();
        sb.append("文件：").append(t.name == null ? "" : t.name).append("\n");
        sb.append(DownloadService.statusSummary(t));
        dlInfoTv.setText(sb.toString());
        if (dlPosBtn != null) {
            if (DownloadService.ST_RUNNING.equals(t.status)) { dlPosBtn.setVisibility(android.view.View.VISIBLE); dlPosBtn.setText("暂停"); }
            else if (DownloadService.ST_PAUSED.equals(t.status)) { dlPosBtn.setVisibility(android.view.View.VISIBLE); dlPosBtn.setText("继续下载"); }
            else if (DownloadService.ST_FAILED.equals(t.status)) { dlPosBtn.setVisibility(android.view.View.VISIBLE); dlPosBtn.setText("继续下载"); }
            else if (DownloadService.ST_SUCCESS.equals(t.status)) { dlPosBtn.setVisibility(android.view.View.VISIBLE); dlPosBtn.setText("apk".equals(t.kind) ? "立即安装" : ("bundle".equals(t.kind) ? "下载下一分卷" : "关闭")); }
            else dlPosBtn.setVisibility(android.view.View.GONE);
        }
        if (dlNeuBtn != null) dlNeuBtn.setText("隐藏");
        if (dlNegBtn != null) {
            dlNegBtn.setText(DownloadService.ST_SUCCESS.equals(t.status) || DownloadService.ST_CANCELED.equals(t.status) ? "关闭" : "取消下载");
        }
    }

    private File bundleDir() {
        File d = getExternalFilesDir("bundles");
        if (d == null) d = new File(getFilesDir(), "bundles");
        if (!d.exists()) d.mkdirs();
        return d;
    }

    private boolean isBundleFileReady(org.json.JSONObject b) {
        try {
            File f = new File(bundleDir(), b.getString("file"));
            return f.isFile() && f.length() == b.getLong("size");
        } catch (Throwable t) { return false; }
    }

    private String bundleOnlineSummaryText() {
        StringBuilder sb = new StringBuilder();
        int ready = 0;
        try {
            java.util.List<org.json.JSONObject> bs = engine != null ? engine.getBundles() : new java.util.ArrayList<>();
            if (bs.isEmpty()) return "正在读取内置分卷清单，请稍后刷新。";
            for (org.json.JSONObject b : bs) {
                boolean doneStage = engine != null && engine.isStageDone(b);
                boolean localOk = isBundleFileReady(b);
                if (doneStage) ready++;
                String st = doneStage ? "已解包 ✔" : (localOk ? "已下载待解包 ✔" : "未下载");
                DownloadService.Task cur = DownloadService.sTask;
                if (cur != null && "bundle".equals(cur.kind) && b.getString("file").equals(cur.name) && DownloadService.ST_RUNNING.equals(cur.status)) {
                    long tot = cur.total > 0 ? cur.total : b.getLong("size");
                    st = "正在下载 " + String.format(java.util.Locale.US, "%.1f%%", cur.downloaded * 100.0 / Math.max(1, tot));
                } else if (cur != null && "bundle".equals(cur.kind) && b.getString("file").equals(cur.name) && DownloadService.ST_PAUSED.equals(cur.status)) {
                    st = "已暂停（已下载部分已保留，可断点续传）";
                }
                sb.append(st).append("  ").append(b.getString("file")).append("（")
                  .append(String.format(java.util.Locale.US, "%.1f", b.getLong("size") / 1048576.0)).append(" MB）\n");
            }
            sb.append("\n已完成解包分卷 ").append(ready).append("/6 个。分卷文件下载保存在应用专属 bundles 目录，确认环境初始化成功后可自行清理以释放存储。");
        } catch (Throwable t) { sb.append("状态读取异常：").append(t.getMessage()); }
        return sb.toString().trim();
    }

    private void showBundlePickerDialog() {
        try {
            if (engine == null) { toast("引擎服务尚未连接，请稍候再试"); return; }
            java.util.List<org.json.JSONObject> bs = engine.getBundles();
            final java.util.List<org.json.JSONObject> list = new java.util.ArrayList<>(bs);
            if (list.isEmpty()) { toast("内置分卷清单为空"); return; }
            final String[] labels = new String[list.size()];
            for (int i = 0; i < list.size(); i++) {
                org.json.JSONObject b = list.get(i);
                String st = (engine.isStageDone(b) ? "已解包" : (isBundleFileReady(b) ? "已下载到本地" : "未下载"));
                labels[i] = "[" + st + "] " + b.getString("file") + "\n" + b.getString("desc") + "（" + String.format(java.util.Locale.US, "%.1f", b.getLong("size") / 1048576.0) + " MB）";
            }
            AlertDialog.Builder bld = new AlertDialog.Builder(this).setTitle("选择要下载的离线分卷（每次单独下载一个）");
            bld.setItems(labels, (d, which) -> {
                try { if (which >= 0 && which < list.size()) chooseBundleAction(list.get(which)); } catch (Throwable t2) { toast("选择分卷异常：" + t2.getMessage()); }
            });
            bld.setNegativeButton("取消", null);
            bld.show();
        } catch (Throwable t) { toast("打开分卷列表失败：" + t.getMessage()); }
    }

    private void chooseBundleAction(final org.json.JSONObject b) {
        try {
            final File f = new File(bundleDir(), b.getString("file"));
            if (isBundleFileReady(b)) {
                new AlertDialog.Builder(this).setTitle("该分卷已下载完整")
                        .setMessage(f.getName() + " 已存在且大小匹配（" + b.getLong("size") + " 字节）。可直接绑定使用，或重新下载。")
                        .setPositiveButton("直接绑定使用", (d, w) -> bindBundleFilesDirect(java.util.Collections.singletonList(f)))
                        .setNegativeButton("重新下载", (d, w) -> startBundleDownloadTask(b, f))
                        .setNeutralButton("取消", null).show();
            } else {
                startBundleDownloadTask(b, f);
            }
        } catch (Throwable t) { toast("处理分卷选择失败：" + t.getMessage()); }
    }

    private void startBundleDownloadTask(org.json.JSONObject b, File outF) {
        try {
            if (DownloadService.isActive()) {
                toast("已有下载任务正在进行，请先完成、暂停或取消当前下载");
                showDownloadProgressDialog();
                return;
            }
            DownloadService.Task t = new DownloadService.Task();
            t.id = "bundle-" + System.currentTimeMillis();
            t.kind = "bundle";
            t.name = b.getString("file");
            t.directUrl = "https://github.com/myylxc/RVCMobile/releases/download/" + BUNDLE_RELEASE_TAG + "/" + t.name;
            t.extraFallbackUrl = null;
            t.proxyPrefix = currentProxyPrefix();
            t.fallbackDirect = prefs().getBoolean("upProxyFallback", true);
            t.expectedSize = b.getLong("size");
            t.expectedSha256 = b.getString("sha256");
            t.outFile = outF;
            t.partFile = new File(outF.getParentFile(), outF.getName() + ".part");
            DownloadService.startNew(this, t);
            showDownloadProgressDialog();
        } catch (Throwable e) { toast("启动分卷下载失败：" + e.getMessage()); }
    }

    private void bindBundleFilesDirect(final java.util.List<File> files) {
        new Thread(() -> {
            String res;
            try {
                java.util.List<android.net.Uri> uris = new java.util.ArrayList<>();
                for (File f : files) uris.add(android.net.Uri.fromFile(f));
                res = engine != null ? engine.setLocalTarXzBundles(uris) : "引擎未连接";
            } catch (Throwable e) { res = "绑定失败：" + e.getMessage(); }
            final String msg = res;
            main.post(() -> {
                if (bundleOnlineTv != null) bundleOnlineTv.setText(bundleOnlineSummaryText());
                toast("分卷绑定完成");
                new AlertDialog.Builder(this).setTitle("本地离线分卷绑定结果").setMessage(msg).setPositiveButton("好的", null).show();
            });
        }).start();
    }

    private void installApkFile(File f) {
        try {
            if (Build.VERSION.SDK_INT >= 26 && !getPackageManager().canRequestPackageInstalls()) {
                toast("请先允许本应用「安装未知应用」，授权后回来点「安装已下载的更新包」");
                try {
                    Intent st = new Intent(Settings.ACTION_MANAGE_UNKNOWN_APP_SOURCES, Uri.parse("package:" + getPackageName()));
                    startActivity(st);
                } catch (Throwable t2) {
                    Intent st2 = new Intent(Settings.ACTION_SECURITY_SETTINGS);
                    startActivity(st2);
                }
                return;
            }
            Uri uri = ApkInstallProvider.uriFor(f);
            Intent it = new Intent(Intent.ACTION_VIEW);
            it.setDataAndType(uri, "application/vnd.android.package-archive");
            it.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_NEW_TASK);
            it.setClipData(android.content.ClipData.newRawUri("RVCMobile update apk", uri));
            startActivity(it);
        } catch (Throwable t) {
            toast("拉起安装器失败：" + t.getMessage() + "（文件在 " + f.getAbsolutePath() + "）");
        }
    }

    // ---- Online zip script patch update (v1.0.21, reuses EngineService.applyPatchZip) ----
    private boolean isPatchZipAsset(UpdateManager.AssetInfo a) {
        if (a == null || a.name == null) return false;
        String low = a.name.toLowerCase(java.util.Locale.US);
        return low.endsWith(".zip") && low.contains("patch");
    }

    private void setPatchStatus(String s) {
        final String msg = s == null ? "" : s;
        prefs().edit().putString("lastPatchResult", msg).apply();
        runOnUiThread(() -> { if (patchStatusText != null) patchStatusText.setText(msg); });
    }

    private void checkAndApplyLatestPatchZip(boolean manualPick) {
        if (upBusy) { toast("正在检查或下载中，如需重来请先点「取消」"); return; }
        if (manualPick && lastRel != null) {
            showPatchZipCandidates(lastRel, true);
            return;
        }
        upBusy = true;
        final int myT = ++upToken;
        final String proxy = UpdateManager.normalizeProxyPrefix(gpProxyEdit != null ? gpProxyEdit.getText().toString() : prefs().getString("ghProxyPrefix", ""));
        setUpStatus("正在查询 GitHub 最新 Release 中的脚本补丁 zip…（" + (proxy.isEmpty() ? "直连" : "代理 " + proxy) + "）");
        new Thread(() -> {
            try {
                UpdateManager.ReleaseInfo rel = UpdateManager.fetchLatestRelease(proxy);
                if (myT != upToken) return;
                lastRel = rel;
                setUpNotes(rel.notes);
                upBusy = false;
                showPatchZipCandidates(rel, manualPick);
            } catch (Exception e) {
                upBusy = false;
                if (myT != upToken) return;
                setUpStatus("查询补丁 zip 失败：" + e.getMessage());
            }
        }, "rvc-check-patch").start();
    }

    private void showPatchZipCandidates(final UpdateManager.ReleaseInfo rel, boolean manualPick) {
        final java.util.List<UpdateManager.AssetInfo> patches = new java.util.ArrayList<>();
        for (UpdateManager.AssetInfo a : rel.assets) if (isPatchZipAsset(a)) patches.add(a);
        if (patches.isEmpty()) {
            String msg = "GitHub 最新版本 " + rel.tag + " 的 Release 中没有找到脚本补丁 zip（文件名形如 RVCMobile-patch-vX.Y.Z.zip）。\n\n若本次更新涉及 Java 界面、权限或原生库，请直接用上方「精简覆盖 APK」更新包。";
            setPatchStatus(msg);
            new AlertDialog.Builder(this).setTitle("该版本暂无脚本补丁 zip").setMessage(msg).setPositiveButton("知道了", null).show();
            return;
        }
        if (!manualPick && patches.size() == 1) {
            confirmStartPatchZip(rel, patches.get(0));
            return;
        }
        if (!manualPick) {
            // Prefer asset matching the release tag version number.
            UpdateManager.AssetInfo tagged = null;
            String noV = rel.tag.startsWith("v") ? rel.tag.substring(1) : rel.tag;
            for (UpdateManager.AssetInfo a : patches) if (a.name.contains(rel.tag) || a.name.contains(noV)) { tagged = a; break; }
            if (tagged != null) { confirmStartPatchZip(rel, tagged); return; }
        }
        final String[] labels = new String[patches.size()];
        for (int i = 0; i < patches.size(); i++) {
            UpdateManager.AssetInfo a = patches.get(i);
            labels[i] = a.name + (a.size > 0 ? "（" + String.format(java.util.Locale.US, "%.0f", a.size / 1024.0) + " KB）" : "");
        }
        for (int i = 0; i < labels.length; i++) { if (labels[i] == null || labels[i].isEmpty()) labels[i] = "补丁包 " + (i + 1); }
        try {
            AlertDialog.Builder b = new AlertDialog.Builder(this).setTitle("选择要下载的脚本补丁 zip（Release " + rel.tag + "）");
            b.setItems(labels, (d, which) -> { try { if (which >= 0 && which < patches.size()) confirmStartPatchZip(rel, patches.get(which)); } catch (Throwable t2) { toast("选择补丁失败：" + t2.getMessage()); } });
            b.setNegativeButton("取消", null);
            b.show();
        } catch (Throwable t) { toast("打开补丁列表异常：" + t.getMessage()); }
    }

    private void confirmStartPatchZip(final UpdateManager.ReleaseInfo rel, final UpdateManager.AssetInfo asset) {
        if (engine != null && engine.isBusy()) {
            new AlertDialog.Builder(this).setTitle("引擎正忙，暂不能打补丁")
                    .setMessage("当前引擎正在执行：「" + engine.getBusyLabel() + "」。为避免覆盖正在使用的脚本导致异常，请先停止当前翻唱/训练任务，再重新点补丁更新。")
                    .setPositiveButton("知道了", null).show();
            return;
        }
        String sz = asset.size > 0 ? String.format(java.util.Locale.US, "%.1f KB", asset.size / 1024.0) : "大小未知";
        new AlertDialog.Builder(this)
                .setTitle("确认在线更新脚本补丁？")
                .setMessage("来源版本：" + rel.tag + "\n补丁包：" + asset.name + "（" + sz + "）\n\n应用方式：在线下载 zip → 核对官方 SHA256SUMS → App 内逐文件核对 SHA-256 并原子替换 opt/rvc/ 脚本/依赖。\n\n不重装 APK、不弹系统安装器。应用后新启动的翻唱/训练立即生效；正在运行的实时变声请之后手动重启一次。")
                .setPositiveButton("下载并应用", (d, w) -> startDownloadPatchZip(rel, asset))
                .setNegativeButton("取消", null)
                .show();
    }

    private void startDownloadPatchZip(UpdateManager.ReleaseInfo rel, UpdateManager.AssetInfo asset) {
        if (asset == null || asset.url == null) return;
        if (DownloadService.isActive()) {
            toast("已有下载任务正在进行，请先在下载中心完成、暂停或取消");
            showDownloadProgressDialog();
            return;
        }
        String sumsUrl = UpdateManager.REPO_URL + "/releases/download/" + rel.tag + "/SHA256SUMS.txt";
        for (UpdateManager.AssetInfo a : rel.assets) if ("SHA256SUMS.txt".equals(a.name)) sumsUrl = a.url;
        DownloadService.Task t = new DownloadService.Task();
        t.id = "patch-" + System.currentTimeMillis();
        t.kind = "patch";
        t.name = asset.name;
        t.directUrl = asset.url;
        t.proxyPrefix = UpdateManager.normalizeProxyPrefix(gpProxyEdit != null ? gpProxyEdit.getText().toString() : prefs().getString("ghProxyPrefix", ""));
        t.fallbackDirect = prefs().getBoolean("upProxyFallback", true);
        t.expectedSize = asset.size;
        t.sumsUrl = sumsUrl;
        File dir = getExternalFilesDir("updates");
        if (dir == null) dir = new File(getFilesDir(), "updates");
        if (!dir.exists()) dir.mkdirs();
        t.outFile = new File(dir, asset.name);
        t.partFile = new File(dir, asset.name + ".part");
        DownloadService.startNew(this, t);
        showDownloadProgressDialog();
    }

    private void applySavedPatchZip() {
        String p = prefs().getString("lastPatchZipPath", "");
        File f = p.isEmpty() ? null : new File(p);
        if (f == null || !f.isFile()) { toast("还没有已下载完成的补丁 zip，请先在线下载一个"); return; }
        applyDownloadedPatchZip(f, true);
    }

    private void applyDownloadedPatchZip(final File zipFile, boolean hashVerifiedNote) {
        if (engine == null || !engine.areBundlesExtracted()) {
            String msg = "补丁 zip 已下载到：" + zipFile.getAbsolutePath() + "\n\n但离线运行环境尚未完成初始化解包，现在写入会在初次解包时被覆盖。请先到「环境」页完成离线初始化，再回来点「应用已下载到本地的补丁 zip」。";
            setPatchStatus(msg);
            new AlertDialog.Builder(this).setTitle("环境尚未初始化，补丁已为你保留").setMessage(msg).setPositiveButton("知道了", null).show();
            return;
        }
        if (engine.isBusy()) {
            new AlertDialog.Builder(this).setTitle("引擎正忙")
                    .setMessage("当前引擎正在执行「" + engine.getBusyLabel() + "」，请先停止后再点「应用已下载到本地的补丁 zip」。")
                    .setPositiveButton("知道了", null).show();
            return;
        }
        try {
            setPatchStatus("正在校验并应用补丁 " + zipFile.getName() + "…");
            String res = engine.applyPatchZip(Uri.fromFile(zipFile));
            String full = res + "\n整体包 SHA-256：" + (hashVerifiedNote ? "已通过官方清单核对" : "按包内 manifest 逐文件核对") + "\n提示：下次启动翻唱/训练即使用新脚本；若实时变声正在运行，请到实时变声页停止后重开。";
            setPatchStatus(full);
            new AlertDialog.Builder(this).setTitle("zip 脚本补丁更新成功").setMessage(full).setPositiveButton("好的", null).show();
        } catch (Throwable t) {
            String msg = "补丁应用失败：" + t.getMessage() + "\n（原有文件仅在单个文件校验通过后才原子替换；如提示中途失败请重新应用完整补丁包）";
            setPatchStatus(msg);
            new AlertDialog.Builder(this).setTitle("补丁失败").setMessage(msg).setPositiveButton("关闭", null).show();
        }
    }

    private android.content.SharedPreferences prefs() { return getSharedPreferences("rvc_prefs", MODE_PRIVATE); }
    private void toast(String s) { Toast.makeText(this, s, Toast.LENGTH_LONG).show(); }
}
