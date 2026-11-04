"""Capture high-DPI screenshots of FreethrowEEG web app in Setup and Live Recording views."""
import base64
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path("/Users/fulkanjou/FreeThrowEEG")
HTML_PATH = ROOT / "freethrow_eeg_working.html"
FRAME_PATH = ROOT / "analysis" / "video_output" / "frames" / "shot_43_key_throw_mid.png"
OUT_DIR = ROOT / "manuscript" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

frame_b64 = base64.b64encode(FRAME_PATH.read_bytes()).decode("ascii")

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    context = browser.new_context(viewport={"width": 1280, "height": 2200}, device_scale_factor=2)
    page = context.new_page()
    page.goto(f"file://{HTML_PATH}")
    page.wait_for_timeout(500)

    # 1. Configure Setup View state
    page.evaluate("""() => {
        document.getElementById('player-name').value = 'Lukas';
        document.getElementById('shot-count').value = '40';
        document.getElementById('session-mode').value = 'real';
        state.eegConnected = true;
        state.realMuseConnected = true;
        state.cameraConnected = true;
        state.museClient = { connected: true, streaming: true, deviceName: 'Muse-2B74 (BLE 0xFE8D)' };
        document.getElementById('muse-status-text').textContent = 'Web Bluetooth GATT service bound (4 EEG @ 256 Hz + 6-axis IMU @ 52 Hz)';
        updateMuseStatusUI({ connected: true, streaming: true, deviceName: 'Muse-2B74 (BLE 0xFE8D)' });
        const sc = document.getElementById('muse-sample-counter');
        sc.style.display = 'block';
        sc.textContent = 'Packets received: 1,420 EEG (17,040 samples) | 852 IMU';
        updateStatusIndicators();
    }""")
    page.wait_for_timeout(200)

    # Screenshot 1: Setup View (Header + Setup Card)
    setup_clip = page.evaluate("""() => {
        const header = document.querySelector('.header').getBoundingClientRect();
        const setup = document.getElementById('setup-panel').getBoundingClientRect();
        return {
            x: Math.max(0, setup.x - 16),
            y: Math.max(0, header.y - 12),
            width: setup.width + 32,
            height: (setup.bottom - header.top) + 28
        };
    }""")
    page.screenshot(path=str(OUT_DIR / "app_view_setup.png"), clip=setup_clip)

    # 2. Configure Live Recording View state
    page.evaluate("""(frameB64) => {
        document.getElementById('setup-panel').classList.add('hidden');
        document.getElementById('analysis-panel').classList.add('hidden');
        const sp = document.getElementById('session-panel');
        sp.classList.remove('hidden');

        state.sessionActive = true;
        state.currentShot = 14;
        state.totalShots = 40;
        document.getElementById('current-shot').textContent = '14';
        document.getElementById('total-shots').textContent = '40';
        document.getElementById('progress-fill').style.width = '35%';

        const badge = document.getElementById('data-source-badge');
        badge.textContent = 'MUSE-2B74 LIVE (256 Hz)';
        badge.style.background = 'rgba(16, 185, 129, 0.2)';
        badge.style.color = '#10b981';
        badge.style.border = '1px solid #10b981';

        // Populate realistic 10s EEG & IMU buffers with deterministic PRNG
        resetEegFilterState();
        let seed = 42;
        function randn() {
            seed = (seed * 1664525 + 1013904223) % 4294967296;
            const u1 = (seed + 1) / 4294967297;
            seed = (seed * 1664525 + 1013904223) % 4294967296;
            const u2 = (seed + 1) / 4294967297;
            return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
        }

        const nSamples = 256 * 10;
        CONFIG.electrodes.forEach((ch, idx) => {
            channelArchive[ch] = [];
            channelDisplay[ch] = [];
            const arr = [];
            for (let i = 0; i < nSamples; i++) {
                const t = i / 256.0;
                const burst = t > 8.4 ? 1.8 : 1.0;
                const val = (
                    14 * Math.sin(2 * Math.PI * 10.2 * t + idx * 0.7) +
                    9 * Math.sin(2 * Math.PI * 6.1 * t + idx * 1.3) +
                    5 * Math.sin(2 * Math.PI * 21.0 * t + idx * 2.1) * burst +
                    8 * randn() * burst
                );
                arr.push(val);
            }
            pushSamples(ch, arr);
        });

        const nImu = 52 * 10;
        CONFIG.imuChannels.forEach((ch, idx) => {
            imuArchive[ch] = [];
            imuDisplay[ch] = [];
            const arr = [];
            for (let i = 0; i < nImu; i++) {
                const t = i / 52.0;
                const motion = (t > 8.2 && t < 9.6) ? Math.exp(-Math.pow((t - 8.9) / 0.35, 2)) * 45 : 1.0;
                const val = Math.sin(2 * Math.PI * 1.2 * t + idx) * motion + randn() * 1.2;
                arr.push(val);
            }
            pushImuSamples(ch, arr);
        });

        state.phaseStartSampleIdx = Math.floor(256 * 8.4);
        document.getElementById('timer').textContent = '1.6s';
        const pi = document.getElementById('phase-indicator');
        pi.textContent = 'Recording (Throw Window)';
        pi.className = 'phase-indicator phase-recording';

        phaseMarkers.length = 0;
        phaseMarkers.push({ sampleIdx: Math.floor(256 * 1.2), label: 'S14 prep', color: '#f59e0b' });
        phaseMarkers.push({ sampleIdx: Math.floor(256 * 4.2), label: 'preShot', color: '#ff7f0e' });
        phaseMarkers.push({ sampleIdx: Math.floor(256 * 8.4), label: 'recording', color: '#ef4444' });

        // Move Signal Quality head map to the right column beneath Shot Controls for balanced layout
        const rightCol = document.querySelector('.video-container').parentElement;
        const sqHeader = document.getElementById('electrode-grid').previousElementSibling;
        const sqMap = document.getElementById('electrode-grid');
        rightCol.appendChild(sqHeader);
        rightCol.appendChild(sqMap);

        const eegCanvas = document.getElementById('eeg-chart');
        eegCanvas.width = 560;
        eegCanvas.height = 280;
        const imuCanvas = document.getElementById('imu-chart');
        imuCanvas.width = 560;
        imuCanvas.height = 280;

        drawChart();
        drawImuChart();
        updateElectrodeQuality('live');

        // Replace video element with actual frame from Block 3 Shot 43
        const vc = document.querySelector('.video-container');
        vc.innerHTML = `<img src="data:image/png;base64,${frameB64}" style="width:100%; height:260px; object-fit:cover; display:block;" />
                        <div style="position:absolute; top:10px; left:10px; background:rgba(239,68,68,0.9); color:#fff; font-weight:700; font-size:0.78rem; padding:3px 10px; border-radius:4px; letter-spacing:0.05em;">● REC 30 FPS | SHOT 14 THROW</div>`;

        document.getElementById('start-shot').disabled = true;
        document.getElementById('mark-made').disabled = false;
        document.getElementById('mark-missed').disabled = false;
        document.getElementById('end-session').disabled = false;

        const slog = document.getElementById('session-log');
        slog.style.height = '135px';
        slog.innerHTML = '';
        const logs = [
            ['[16:14:20] Phase changed to: recording (1200 Hz cue played)', 'info'],
            ['[16:14:10] Phase changed to: preShot (900 Hz cue played)', 'info'],
            ['[16:14:05] Shot 14 initiated — Phase: prep (800 Hz cue)', 'info'],
            ['[16:13:58] Shot 13 recorded: MADE ✓ (9/13 made, 69.2%)', 'success'],
            ['[16:13:34] Shot 12 recorded: MISSED ✗ (8/12 made, 66.7%)', 'warning'],
            ['[16:13:10] Signal check: TP9 Great | AF7 Great | AF8 Great | TP10 Great', 'success'],
        ];
        logs.forEach(([msg, cls]) => {
            const d = document.createElement('div');
            d.className = 'log-entry ' + cls;
            d.textContent = msg;
            slog.appendChild(d);
        });

        const dsum = document.getElementById('data-summary');
        dsum.style.height = '95px';
        dsum.innerHTML = `
            <div class="log-entry success">Stream: freethrow_Lukas_Block3_2026-03-14.jsonl (LIVE)</div>
            <div class="log-entry info">Completed Shots: 13 / 40 (9 Made, 4 Missed)</div>
            <div class="log-entry info">Archived Samples: 86,528 EEG (256 Hz) | 17,576 IMU (52 Hz)</div>
            <div class="log-entry info">WebM Video Sync: Active (VP9 1920x1080 @ 30.0 fps)</div>
        `;
    }""", frame_b64)
    page.wait_for_timeout(300)

    rec_clip = page.evaluate("""() => {
        const sp = document.getElementById('session-panel').getBoundingClientRect();
        return {
            x: Math.max(0, sp.x - 16),
            y: Math.max(0, sp.y - 12),
            width: sp.width + 32,
            height: sp.height + 24
        };
    }""")
    page.screenshot(path=str(OUT_DIR / "app_view_recording.png"), clip=rec_clip)
    browser.close()
print("Updated app_view_setup.png and app_view_recording.png successfully.")
