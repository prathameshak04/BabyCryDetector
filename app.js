/**
 * BabyCry Guard — app.js
 * Core logic: microphone capture → YAMNet classification → notifications
 */

// ============================================================
// YAMNet class map — baby cry related class indices
// Full list: https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/yamnet_class_map.csv
// We'll load the class map dynamically, but these are the key indices:
// 20: "Baby cry, infant cry"
// 21: "Babbling"  
// 22: "Baby laughter"
// ============================================================

const YAMNET_MODEL_URL = 'https://tfhub.dev/google/tfjs-model/yamnet/tfjs/1';
const YAMNET_CLASSES_URL = 'https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv';

// Target classes and their indices in YAMNet
const BABY_CRY_KEYWORDS = [
    'baby cry', 'infant cry', 'crying', 'whimper', 'sobbing',
    'baby', 'wail', 'bawl', 'screaming'
];

const SAMPLE_RATE = 16000; // YAMNet expects 16kHz
const ANALYSIS_INTERVAL_MS = 1000; // Classify every 1 second
const NOTIFICATION_COOLDOWN_MS = 30000; // 30s between notifications

class BabyCryDetector {
    constructor() {
        // DOM elements
        this.toggleBtn = document.getElementById('toggleBtn');
        this.toggleBtnText = document.getElementById('toggleBtnText');
        this.toggleBtnIcon = document.getElementById('toggleBtnIcon');
        this.statusOrb = document.getElementById('statusOrb');
        this.statusIcon = document.getElementById('statusIcon');
        this.statusText = document.getElementById('statusText');
        this.statusDetail = document.getElementById('statusDetail');
        this.loadingSection = document.getElementById('loadingSection');
        this.loadingProgress = document.getElementById('loadingProgress');
        this.loadingText = document.getElementById('loadingText');
        this.visualizerSection = document.getElementById('visualizerSection');
        this.visualizerCanvas = document.getElementById('visualizer');
        this.sensitivitySlider = document.getElementById('sensitivitySlider');
        this.thresholdValue = document.getElementById('thresholdValue');
        this.logContainer = document.getElementById('logContainer');
        this.notifBtn = document.getElementById('enableNotifBtn');
        this.notifStatus = document.getElementById('notifStatus');

        // State
        this.model = null;
        this.classNames = [];
        this.babyCryIndices = [];
        this.isListening = false;
        this.audioContext = null;
        this.micStream = null;
        this.analyser = null;
        this.processor = null;
        this.audioBuffer = [];
        this.lastNotificationTime = 0;
        this.analysisTimer = null;
        this.visualizerAnimFrame = null;
        this.detectionCount = 0;
        this.threshold = 0.30;
        this.swRegistration = null;

        // Bind events
        this.toggleBtn.addEventListener('click', () => this.toggle());
        this.sensitivitySlider.addEventListener('input', (e) => {
            this.threshold = parseInt(e.target.value) / 100;
            this.thresholdValue.textContent = e.target.value;
        });

        // Notification permission button — must be triggered by user gesture on iOS
        if (this.notifBtn) {
            this.notifBtn.addEventListener('click', () => this.requestNotificationPermission());
        }

        // Init
        this.init();
    }

    async init() {
        // Register service worker and store registration for notifications
        if ('serviceWorker' in navigator) {
            try {
                this.swRegistration = await navigator.serviceWorker.register('sw.js');
                console.log('Service worker registered');
            } catch (e) {
                console.warn('SW registration failed:', e);
            }
        }

        // Update notification UI based on current permission state
        this.updateNotificationUI();

        // Load model
        await this.loadModel();
    }

    updateNotificationUI() {
        if (!('Notification' in window)) {
            // Notifications not supported at all
            if (this.notifBtn) {
                this.notifBtn.textContent = '🔕 Notifications Not Supported';
                this.notifBtn.disabled = true;
                this.notifBtn.classList.add('disabled');
            }
            if (this.notifStatus) {
                this.notifStatus.textContent = 'Your browser does not support notifications. On iOS, add this app to your Home Screen first.';
                this.notifStatus.className = 'notif-status warning';
            }
            return;
        }

        const perm = Notification.permission;
        if (perm === 'granted') {
            if (this.notifBtn) {
                this.notifBtn.textContent = '✅ Notifications Enabled';
                this.notifBtn.disabled = true;
                this.notifBtn.classList.add('granted');
            }
            if (this.notifStatus) {
                this.notifStatus.textContent = 'Notifications are active — you will receive alerts when baby crying is detected.';
                this.notifStatus.className = 'notif-status granted';
            }
        } else if (perm === 'denied') {
            if (this.notifBtn) {
                this.notifBtn.textContent = '🚫 Notifications Blocked';
                this.notifBtn.disabled = true;
                this.notifBtn.classList.add('disabled');
            }
            if (this.notifStatus) {
                this.notifStatus.textContent = 'Notifications are blocked. Go to Settings → Safari → Notifications to enable them for this app.';
                this.notifStatus.className = 'notif-status warning';
            }
        } else {
            // 'default' — not yet asked
            if (this.notifBtn) {
                this.notifBtn.textContent = '🔔 Enable Notifications';
                this.notifBtn.disabled = false;
            }
            if (this.notifStatus) {
                this.notifStatus.textContent = 'Tap the button above to allow notifications. This is required on iOS.';
                this.notifStatus.className = 'notif-status';
            }
        }
    }

    async requestNotificationPermission() {
        if (!('Notification' in window)) {
            alert('Notifications are not supported in this browser. On iOS, you must add this app to your Home Screen first (Share → Add to Home Screen), then open it from there.');
            return;
        }

        try {
            const permission = await Notification.requestPermission();
            console.log('Notification permission:', permission);
            this.updateNotificationUI();

            if (permission === 'granted') {
                // Send a test notification to confirm it works
                this.sendTestNotification();
            }
        } catch (err) {
            console.error('Notification permission error:', err);
            alert('Could not request notification permission. Make sure this app is installed to your Home Screen (Share → Add to Home Screen).');
        }
    }

    sendTestNotification() {
        if (this.swRegistration) {
            this.swRegistration.showNotification('🎉 Notifications Enabled!', {
                body: 'BabyCry Guard will alert you when baby crying is detected.',
                icon: 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><text y=".9em" font-size="90">👶</text></svg>',
                tag: 'baby-cry-test',
                vibrate: [200, 100, 200]
            });
        }
    }

    async loadModel() {
        this.loadingSection.classList.remove('hidden');
        this.loadingText.textContent = 'Loading AI model…';
        this.loadingProgress.style.width = '10%';

        try {
            // Load class names
            this.loadingText.textContent = 'Loading sound classes…';
            this.loadingProgress.style.width = '20%';
            await this.loadClassNames();

            // Load YAMNet model
            this.loadingText.textContent = 'Loading YAMNet model (this may take a moment)…';
            this.loadingProgress.style.width = '40%';
            this.model = await tf.loadGraphModel(YAMNET_MODEL_URL, {
                fromTFHub: true,
                onProgress: (fraction) => {
                    const pct = 40 + Math.round(fraction * 50);
                    this.loadingProgress.style.width = pct + '%';
                }
            });

            this.loadingProgress.style.width = '100%';
            this.loadingText.textContent = 'AI model ready!';

            // Find baby cry class indices
            this.findBabyCryIndices();

            setTimeout(() => {
                this.loadingSection.classList.add('hidden');
                this.toggleBtn.disabled = false;
                this.statusDetail.textContent = 'AI model loaded. Tap Start to begin monitoring.';
            }, 600);

            console.log('Model loaded. Baby cry indices:', this.babyCryIndices);
        } catch (err) {
            console.error('Model loading error:', err);
            this.loadingText.textContent = 'Failed to load model. Please refresh and try again.';
            this.loadingProgress.style.width = '100%';
            this.loadingProgress.style.background = 'var(--danger)';
        }
    }

    async loadClassNames() {
        try {
            const response = await fetch(YAMNET_CLASSES_URL);
            const csv = await response.text();
            const lines = csv.trim().split('\n').slice(1); // skip header
            this.classNames = lines.map(line => {
                // CSV format: index,mid,display_name
                const parts = line.split(',');
                return parts.slice(2).join(',').replace(/"/g, '').trim();
            });
            console.log(`Loaded ${this.classNames.length} sound classes`);
        } catch (e) {
            console.warn('Could not load class names, using defaults:', e);
            // Fallback — we know index 20 = Baby cry in YAMNet
            this.classNames = [];
            this.babyCryIndices = [20, 21];
        }
    }

    findBabyCryIndices() {
        this.babyCryIndices = [];
        this.classNames.forEach((name, idx) => {
            const lower = name.toLowerCase();
            if (BABY_CRY_KEYWORDS.some(keyword => lower.includes(keyword))) {
                this.babyCryIndices.push(idx);
                console.log(`  Target class [${idx}]: ${name}`);
            }
        });

        // Fallback if nothing found
        if (this.babyCryIndices.length === 0) {
            this.babyCryIndices = [20]; // Default YAMNet baby cry index
        }
    }

    async toggle() {
        if (this.isListening) {
            this.stopListening();
        } else {
            await this.startListening();
        }
    }

    async startListening() {
        try {
            // Request microphone
            this.micStream = await navigator.mediaDevices.getUserMedia({
                audio: {
                    sampleRate: SAMPLE_RATE,
                    channelCount: 1,
                    echoCancellation: false,
                    noiseSuppression: false,
                    autoGainControl: false
                }
            });

            // Create audio context at 16kHz for YAMNet
            this.audioContext = new (window.AudioContext || window.webkitAudioContext)({
                sampleRate: SAMPLE_RATE
            });

            const source = this.audioContext.createMediaStreamSource(this.micStream);

            // Analyser for visualization
            this.analyser = this.audioContext.createAnalyser();
            this.analyser.fftSize = 256;
            source.connect(this.analyser);

            // ScriptProcessor to capture raw audio samples
            // (using ScriptProcessor because AudioWorklet requires HTTPS for some browsers)
            const bufferSize = 4096;
            this.processor = this.audioContext.createScriptProcessor(bufferSize, 1, 1);
            this.audioBuffer = [];

            this.processor.onaudioprocess = (event) => {
                const data = event.inputBuffer.getChannelData(0);
                this.audioBuffer.push(new Float32Array(data));

                // Keep only last ~1.5 seconds of audio
                const maxChunks = Math.ceil((SAMPLE_RATE * 1.5) / bufferSize);
                if (this.audioBuffer.length > maxChunks) {
                    this.audioBuffer = this.audioBuffer.slice(-maxChunks);
                }
            };

            source.connect(this.processor);
            this.processor.connect(this.audioContext.destination);

            // Start analysis loop
            this.analysisTimer = setInterval(() => this.analyzeAudio(), ANALYSIS_INTERVAL_MS);

            // Start visualizer
            this.startVisualizer();

            // Update UI
            this.isListening = true;
            this.setUIState('listening');

        } catch (err) {
            console.error('Microphone access error:', err);
            this.statusText.textContent = 'Microphone Access Denied';
            this.statusDetail.textContent = 'Please allow microphone access and try again.';
        }
    }

    stopListening() {
        // Stop analysis
        if (this.analysisTimer) {
            clearInterval(this.analysisTimer);
            this.analysisTimer = null;
        }

        // Stop visualizer
        if (this.visualizerAnimFrame) {
            cancelAnimationFrame(this.visualizerAnimFrame);
            this.visualizerAnimFrame = null;
        }

        // Stop processor
        if (this.processor) {
            this.processor.disconnect();
            this.processor = null;
        }

        // Stop microphone
        if (this.micStream) {
            this.micStream.getTracks().forEach(t => t.stop());
            this.micStream = null;
        }

        // Close audio context
        if (this.audioContext) {
            this.audioContext.close();
            this.audioContext = null;
        }

        this.audioBuffer = [];
        this.isListening = false;
        this.setUIState('idle');
    }

    async analyzeAudio() {
        if (!this.model || this.audioBuffer.length === 0) return;

        try {
            // Concatenate buffered audio into a single Float32Array
            const totalLength = this.audioBuffer.reduce((sum, chunk) => sum + chunk.length, 0);
            const fullAudio = new Float32Array(totalLength);
            let offset = 0;
            for (const chunk of this.audioBuffer) {
                fullAudio.set(chunk, offset);
                offset += chunk.length;
            }

            // YAMNet expects >= 15600 samples (0.975s at 16kHz)
            if (fullAudio.length < 15600) return;

            // Take the last ~1 second
            const samples = fullAudio.slice(-SAMPLE_RATE);

            // Run inference
            const inputTensor = tf.tensor1d(samples);
            const results = await this.model.executeAsync(inputTensor);

            // YAMNet returns [scores, embeddings, spectrogram]
            // scores shape: [frames, 521]
            let scores;
            if (Array.isArray(results)) {
                scores = results[0];
            } else {
                scores = results;
            }

            const scoresData = await scores.data();
            const numClasses = 521;
            const numFrames = scoresData.length / numClasses;

            // Average scores across frames
            const avgScores = new Float32Array(numClasses);
            for (let i = 0; i < numFrames; i++) {
                for (let j = 0; j < numClasses; j++) {
                    avgScores[j] += scoresData[i * numClasses + j];
                }
            }
            for (let j = 0; j < numClasses; j++) {
                avgScores[j] /= numFrames;
            }

            // Check baby cry classes
            let maxBabyCryScore = 0;
            let maxClassName = '';
            for (const idx of this.babyCryIndices) {
                if (avgScores[idx] > maxBabyCryScore) {
                    maxBabyCryScore = avgScores[idx];
                    maxClassName = this.classNames[idx] || `Class ${idx}`;
                }
            }

            // Log top detected class (for debug)
            let topIdx = 0;
            for (let j = 1; j < numClasses; j++) {
                if (avgScores[j] > avgScores[topIdx]) topIdx = j;
            }
            const topClass = this.classNames[topIdx] || `Class ${topIdx}`;

            this.statusDetail.textContent = `Hearing: ${topClass} (${(avgScores[topIdx] * 100).toFixed(0)}%) | Baby cry: ${(maxBabyCryScore * 100).toFixed(0)}%`;

            // Detection!
            if (maxBabyCryScore >= this.threshold) {
                this.onCryDetected(maxClassName, maxBabyCryScore);
            } else {
                // Return to listening state if was in detected state
                if (this.statusOrb.classList.contains('detected')) {
                    this.setUIState('listening');
                }
            }

            // Cleanup tensors
            inputTensor.dispose();
            if (Array.isArray(results)) {
                results.forEach(t => t.dispose());
            } else {
                results.dispose();
            }

        } catch (err) {
            console.error('Analysis error:', err);
        }
    }

    onCryDetected(className, confidence) {
        this.detectionCount++;
        const now = Date.now();
        const confidencePct = (confidence * 100).toFixed(0);

        // Update UI to detected state
        this.setUIState('detected');
        this.statusText.textContent = '🚨 Baby Crying Detected!';
        this.statusDetail.textContent = `${className} — ${confidencePct}% confidence`;

        // Add to log
        this.addLogEntry(className, confidencePct);

        // Play alert sound
        this.playAlertSound();

        // Send notification (with cooldown)
        if (now - this.lastNotificationTime > NOTIFICATION_COOLDOWN_MS) {
            this.sendNotification(className, confidencePct);
            this.lastNotificationTime = now;
        }
    }

    sendNotification(className, confidencePct) {
        if ('Notification' in window && Notification.permission === 'granted') {
            // Use ServiceWorkerRegistration.showNotification() — required on iOS PWAs
            // The `new Notification()` constructor does NOT work in iOS Home Screen apps
            if (this.swRegistration) {
                this.swRegistration.showNotification('🚨 Baby Crying Detected!', {
                    body: `${className} detected with ${confidencePct}% confidence.`,
                    icon: 'data:image/svg+xml,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><text y=".9em" font-size="90">👶</text></svg>',
                    tag: 'baby-cry-alert',
                    renotify: true,
                    vibrate: [200, 100, 200, 100, 200],
                    requireInteraction: true
                });
            } else {
                // Fallback for non-SW browsers
                try {
                    new Notification('🚨 Baby Crying Detected!', {
                        body: `${className} detected with ${confidencePct}% confidence.`,
                        tag: 'baby-cry-alert'
                    });
                } catch (e) {
                    console.warn('Notification fallback failed:', e);
                }
            }
        }
        // Do NOT auto-request permission here — it must happen on a user gesture
    }

    playAlertSound() {
        try {
            // Generate a short alert tone using Web Audio API
            const ctx = new (window.AudioContext || window.webkitAudioContext)();
            const oscillator = ctx.createOscillator();
            const gainNode = ctx.createGain();

            oscillator.connect(gainNode);
            gainNode.connect(ctx.destination);

            oscillator.type = 'sine';
            oscillator.frequency.setValueAtTime(880, ctx.currentTime); // A5
            oscillator.frequency.setValueAtTime(1100, ctx.currentTime + 0.1);
            oscillator.frequency.setValueAtTime(880, ctx.currentTime + 0.2);

            gainNode.gain.setValueAtTime(0.3, ctx.currentTime);
            gainNode.gain.exponentialRampToValueAtTime(0.01, ctx.currentTime + 0.4);

            oscillator.start(ctx.currentTime);
            oscillator.stop(ctx.currentTime + 0.4);

            // Cleanup
            setTimeout(() => ctx.close(), 500);
        } catch (e) {
            // Ignore audio playback errors
        }
    }

    addLogEntry(className, confidencePct) {
        // Remove empty state
        const emptyMsg = this.logContainer.querySelector('.log-empty');
        if (emptyMsg) emptyMsg.remove();

        const now = new Date();
        const timeStr = now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });

        const entry = document.createElement('div');
        entry.className = 'log-entry';
        entry.innerHTML = `
      <span class="log-entry-icon">🚨</span>
      <div class="log-entry-info">
        <div class="log-entry-title">${className}</div>
        <div class="log-entry-time">${timeStr}</div>
      </div>
      <span class="log-entry-confidence">${confidencePct}%</span>
    `;

        this.logContainer.insertBefore(entry, this.logContainer.firstChild);

        // Keep max 50 entries
        while (this.logContainer.children.length > 50) {
            this.logContainer.removeChild(this.logContainer.lastChild);
        }
    }

    setUIState(state) {
        this.statusOrb.className = `status-orb ${state}`;

        switch (state) {
            case 'idle':
                this.statusIcon.textContent = '🎤';
                this.statusText.textContent = 'Ready to Monitor';
                this.statusDetail.textContent = 'Tap Start to begin listening';
                this.toggleBtnText.textContent = 'Start Monitoring';
                this.toggleBtnIcon.textContent = '▶';
                this.toggleBtn.classList.remove('active');
                this.visualizerSection.classList.add('hidden');
                break;

            case 'listening':
                this.statusIcon.textContent = '👂';
                this.statusText.textContent = 'Listening…';
                this.statusDetail.textContent = 'Analyzing ambient sounds for baby crying';
                this.toggleBtnText.textContent = 'Stop Monitoring';
                this.toggleBtnIcon.textContent = '⏹';
                this.toggleBtn.classList.add('active');
                this.visualizerSection.classList.remove('hidden');
                break;

            case 'detected':
                this.statusIcon.textContent = '🚨';
                // statusText and statusDetail set by caller
                break;
        }
    }

    startVisualizer() {
        const canvas = this.visualizerCanvas;
        const ctx = canvas.getContext('2d');

        // Set canvas resolution
        const rect = canvas.getBoundingClientRect();
        canvas.width = rect.width * 2;
        canvas.height = rect.height * 2;
        ctx.scale(2, 2);

        const width = rect.width;
        const height = rect.height;
        const bufferLength = this.analyser.frequencyBinCount;
        const dataArray = new Uint8Array(bufferLength);

        const draw = () => {
            this.visualizerAnimFrame = requestAnimationFrame(draw);

            this.analyser.getByteFrequencyData(dataArray);

            // Clear
            ctx.fillStyle = 'rgba(10, 10, 26, 0.85)';
            ctx.fillRect(0, 0, width, height);

            // Draw bars
            const barCount = 48;
            const barWidth = (width / barCount) - 2;
            const step = Math.floor(bufferLength / barCount);

            for (let i = 0; i < barCount; i++) {
                const value = dataArray[i * step];
                const barHeight = (value / 255) * height * 0.85;

                // Gradient color based on whether cry is detected
                const isDetected = this.statusOrb.classList.contains('detected');
                const hue = isDetected ? 340 + (i * 0.5) : 250 + (i * 2);
                const saturation = isDetected ? '85%' : '65%';
                const lightness = 45 + (value / 255) * 25;

                ctx.fillStyle = `hsl(${hue}, ${saturation}, ${lightness}%)`;

                const x = i * (barWidth + 2) + 1;
                const radius = Math.min(barWidth / 2, 3);

                // Rounded bar
                ctx.beginPath();
                ctx.moveTo(x + radius, height);
                ctx.lineTo(x + barWidth - radius, height);
                ctx.lineTo(x + barWidth - radius, height - barHeight + radius);
                ctx.quadraticCurveTo(x + barWidth - radius, height - barHeight, x + barWidth - radius * 2, height - barHeight);
                ctx.lineTo(x + radius, height - barHeight);
                ctx.quadraticCurveTo(x, height - barHeight, x, height - barHeight + radius);
                ctx.lineTo(x, height);
                ctx.fill();
            }
        };

        draw();
    }
}

// ============================================================
// Boot
// ============================================================
document.addEventListener('DOMContentLoaded', () => {
    new BabyCryDetector();
});
