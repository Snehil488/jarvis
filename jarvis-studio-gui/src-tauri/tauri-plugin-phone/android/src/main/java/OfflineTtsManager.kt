package com.jarvis.phone

import android.content.Context
import android.media.AudioAttributes
import android.media.AudioFormat
import android.media.AudioTrack
import android.util.Log
import com.k2fsa.sherpa.onnx.OfflineTts
import com.k2fsa.sherpa.onnx.OfflineTtsConfig
import com.k2fsa.sherpa.onnx.OfflineTtsKokoroModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsModelConfig
import com.k2fsa.sherpa.onnx.OfflineTtsVitsModelConfig
import okhttp3.OkHttpClient
import okhttp3.Request
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.BufferedInputStream
import java.io.File
import java.io.FileOutputStream
import java.util.Locale
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Offline neural TTS powered by Sherpa-ONNX (Kokoro-82M + Piper VITS).
 * Downloads the selected voice archive once into filesDir/offline_tts/<preset>
 * on first use, then synthesizes and streams audio 100% offline.
 */
internal object OfflineTtsManager {
    private const val TAG = "JarvisOfflineTts"

    data class VoiceSpec(
        val id: String,
        val archiveUrl: String,
        val isKokoro: Boolean,
        val modelFile: String,
        val sid: Int = 0,
    )

    private val PRESETS = mapOf(
        "kokoro_lewis" to VoiceSpec(
            id = "kokoro_lewis",
            archiveUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-en-v0_19.tar.bz2",
            isKokoro = true,
            modelFile = "model.int8.onnx",
            sid = 10, // bm_lewis
        ),
        "piper_northern" to VoiceSpec(
            id = "piper_northern",
            archiveUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_GB-northern_english_male-medium.tar.bz2",
            isKokoro = false,
            modelFile = "en_GB-northern_english_male-medium.onnx",
        ),
        "piper_cori" to VoiceSpec(
            id = "piper_cori",
            archiveUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_GB-cori-high.tar.bz2",
            isKokoro = false,
            modelFile = "en_GB-cori-high.onnx",
        ),
        "piper_alba" to VoiceSpec(
            id = "piper_alba",
            archiveUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_GB-alba-medium.tar.bz2",
            isKokoro = false,
            modelFile = "en_GB-alba-medium.onnx",
        ),
    )

    private val downloadClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(120, TimeUnit.SECONDS)
            .followRedirects(true)
            .build()
    }

    private const val PERF = "JarvisPerf" // TEMP perf logs — remove before release
    private const val PREFS = "jarvis_offline_tts"
    private const val KEY_LAST = "last_preset"

    private val lock = Any()
    // sherpa's OfflineTts is not thread-safe; an interrupted turn's generator can still
    // be mid-sentence when the next turn starts.
    private val genLock = Any()
    private var loadedId: String? = null
    private var engine: OfflineTts? = null
    private val downloading = HashSet<String>()
    private val stopFlag = AtomicBoolean(false)
    @Volatile
    private var activeTrack: AudioTrack? = null

    private val END = ShortArray(0)

    fun isOfflinePreset(preset: String): Boolean =
        PRESETS.containsKey(preset.lowercase(Locale.ROOT))

    fun stopPlayback() {
        stopFlag.set(true)
        val t = activeTrack
        activeTrack = null
        if (t != null) {
            try {
                t.pause()
                t.flush()
                t.stop()
            } catch (_: Exception) {
            }
            try {
                t.release()
            } catch (_: Exception) {
            }
        }
    }

    /** Loads the last-used voice in the background so the first reply skips model load. */
    fun warmUpLastUsed(context: Context) {
        val preset = context.getSharedPreferences(PREFS, Context.MODE_PRIVATE)
            .getString(KEY_LAST, null) ?: return
        val spec = PRESETS[preset] ?: return
        Thread {
            val dir = modelDirFor(context, spec) ?: return@Thread
            val t0 = System.currentTimeMillis()
            val tts = engineFor(spec, dir) ?: return@Thread
            try {
                synchronized(genLock) { tts.generate(text = "Hi.", sid = spec.sid, speed = 1.0f) }
            } catch (_: Exception) {
            }
            Log.i(PERF, "warm-up ${spec.id} ${System.currentTimeMillis() - t0}ms")
        }.start()
    }

    private fun engineFor(spec: VoiceSpec, dir: File): OfflineTts? = synchronized(lock) {
        if (loadedId == spec.id && engine != null) {
            engine
        } else {
            engine = null
            loadedId = null
            val t0 = System.currentTimeMillis()
            createEngine(spec, dir)?.also {
                engine = it
                loadedId = spec.id
                Log.i(PERF, "engine load ${spec.id} ${System.currentTimeMillis() - t0}ms")
            }
        }
    }

    /** Splits into sentences so the first one can play while the rest is generated. */
    internal fun splitSentences(text: String): List<String> {
        val raw = text.split(Regex("(?<=[.!?;:…।])\\s+|\\n+"))
            .map { it.trim() }
            .filter { it.isNotEmpty() }
        val out = ArrayList<String>()
        var pending = ""
        for (part in raw) {
            pending = if (pending.isEmpty()) part else "$pending $part"
            // Very short fragments ("Sure." / "1.") sound clipped on their own.
            if (pending.length >= 20) {
                out.add(pending)
                pending = ""
            }
        }
        if (pending.isNotEmpty()) {
            if (out.isNotEmpty() && pending.length < 20) out[out.size - 1] = out.last() + " " + pending
            else out.add(pending)
        }
        return out
    }

    /**
     * Synthesizes and plays [text] using the offline [preset], sentence by sentence:
     * sentence N+1 is generated while sentence N plays.
     * Returns true if any audio played (or the turn was stopped), false if the model
     * is not downloaded yet or produced nothing (caller falls back to Android TTS).
     */
    fun speakBlocking(
        context: Context,
        preset: String,
        text: String,
        isCancelled: () -> Boolean,
    ): Boolean {
        val spec = PRESETS[preset.lowercase(Locale.ROOT)] ?: return false
        val modelDir = modelDirFor(context, spec)
        if (modelDir == null) {
            triggerDownloadAsync(context.applicationContext, spec)
            return false
        }
        context.getSharedPreferences(PREFS, Context.MODE_PRIVATE).edit()
            .putString(KEY_LAST, spec.id).apply()

        val t0 = System.currentTimeMillis()
        val tts = engineFor(spec, modelDir) ?: return false
        if (isCancelled()) return true

        stopFlag.set(false)
        val cancelled = { stopFlag.get() || isCancelled() }
        val sentences = splitSentences(text)
        val queue = java.util.concurrent.LinkedBlockingQueue<ShortArray>()
        val sampleRate = java.util.concurrent.atomic.AtomicInteger(0)

        val producer = Thread {
            try {
                for ((i, s) in sentences.withIndex()) {
                    if (cancelled()) break
                    val g0 = System.currentTimeMillis()
                    val audio = try {
                        synchronized(genLock) { tts.generate(text = s, sid = spec.sid, speed = 1.0f) }
                    } catch (e: Exception) {
                        Log.w(TAG, "Offline TTS synthesis failed for ${spec.id}: ${e.message}")
                        break
                    }
                    Log.i(PERF, "gen #$i ${s.length}ch -> ${audio.samples.size} samples in ${System.currentTimeMillis() - g0}ms")
                    if (audio.samples.isEmpty()) continue
                    sampleRate.set(audio.sampleRate)
                    queue.put(toPcm16(audio.samples))
                }
            } finally {
                queue.put(END)
            }
        }
        producer.start()

        var track: AudioTrack? = null
        var framesWritten = 0L
        try {
            while (true) {
                val pcm = queue.poll(200, java.util.concurrent.TimeUnit.MILLISECONDS)
                if (cancelled()) return true
                if (pcm == null) continue
                if (pcm === END) break
                val t = track ?: openTrack(sampleRate.get()).also {
                    track = it
                    activeTrack = it
                    it.play()
                    Log.i(PERF, "first audio after ${System.currentTimeMillis() - t0}ms (${sentences.size} sentences)")
                }
                var off = 0
                while (off < pcm.size && !cancelled()) {
                    val n = t.write(pcm, off, pcm.size - off)
                    if (n <= 0) {
                        Log.w(TAG, "AudioTrack.write returned $n")
                        return framesWritten > 0
                    }
                    off += n
                }
                framesWritten += pcm.size
            }
            val t = track
            if (t == null) {
                Log.w(TAG, "Offline TTS generated 0 samples for ${spec.id}, falling back")
                return false
            }
            // MODE_STREAM: write() returns once data is buffered, not played. Wait for
            // the head to reach the end so "speaking" tracks real audio.
            val drainDeadline = System.currentTimeMillis() + 3000L
            while (!cancelled() && System.currentTimeMillis() < drainDeadline) {
                if ((t.playbackHeadPosition.toLong() and 0xFFFFFFFFL) >= framesWritten) break
                Thread.sleep(30L)
            }
            Log.i(PERF, "done total ${System.currentTimeMillis() - t0}ms")
            return true
        } catch (e: Exception) {
            Log.w(TAG, "Offline TTS playback failed for ${spec.id}: ${e.message}")
            return framesWritten > 0
        } finally {
            val t = track
            if (t != null) {
                if (activeTrack === t) activeTrack = null
                try {
                    t.stop()
                } catch (_: Exception) {
                }
                try {
                    t.release()
                } catch (_: Exception) {
                }
            }
        }
    }

    private fun toPcm16(samples: FloatArray): ShortArray = ShortArray(samples.size) { i ->
        (samples[i] * 32767.0f).toInt()
            .coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt()).toShort()
    }

    private fun openTrack(sampleRate: Int): AudioTrack {
        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        return AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    // USAGE_MEDIA, not USAGE_ASSISTANT: Samsung reroutes/attenuates the
                    // assistant stream around call-mode switches (silent "speaking").
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build(),
            )
            .setAudioFormat(
                AudioFormat.Builder()
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setSampleRate(sampleRate)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build(),
            )
            // ~0.5s buffer: big enough to ride out a GC pause, small enough to start fast.
            .setBufferSizeInBytes(maxOf(minBuf * 2, sampleRate))
            .setTransferMode(AudioTrack.MODE_STREAM)
            .build()
    }

    private fun createEngine(spec: VoiceSpec, dir: File): OfflineTts? {
        return try {
            val espeakDir = File(dir, "espeak-ng-data").absolutePath
            val tokens = File(dir, "tokens.txt").absolutePath
            val modelPath = File(dir, spec.modelFile).absolutePath
            val modelCfg = if (spec.isKokoro) {
                OfflineTtsModelConfig(
                    kokoro = OfflineTtsKokoroModelConfig(
                        model = modelPath,
                        voices = File(dir, "voices.bin").absolutePath,
                        tokens = tokens,
                        dataDir = espeakDir,
                    ),
                    numThreads = 4,
                    provider = "cpu",
                )
            } else {
                OfflineTtsModelConfig(
                    vits = OfflineTtsVitsModelConfig(
                        model = modelPath,
                        tokens = tokens,
                        dataDir = espeakDir,
                    ),
                    numThreads = 4,
                    provider = "cpu",
                )
            }
            OfflineTts(assetManager = null, config = OfflineTtsConfig(model = modelCfg))
        } catch (e: Exception) {
            Log.e(TAG, "Failed to init OfflineTts for ${spec.id}: ${e.message}", e)
            null
        }
    }

    private fun modelDirFor(context: Context, spec: VoiceSpec): File? {
        val base = File(context.filesDir, "offline_tts/${spec.id}")
        val readyMarker = File(base, ".ready")
        if (!readyMarker.exists()) return null
        val modelFile = File(base, spec.modelFile)
        return if (modelFile.exists()) base else null
    }

    private fun triggerDownloadAsync(context: Context, spec: VoiceSpec) {
        synchronized(downloading) {
            if (!downloading.add(spec.id)) return
        }
        Thread {
            try {
                val base = File(context.filesDir, "offline_tts/${spec.id}")
                val tmpDir = File(context.filesDir, "offline_tts/${spec.id}.tmp")
                tmpDir.deleteRecursively()
                tmpDir.mkdirs()

                Log.i(TAG, "Downloading offline voice ${spec.id} from ${spec.archiveUrl}")
                val req = Request.Builder().url(spec.archiveUrl).build()
                downloadClient.newCall(req).execute().use { resp ->
                    if (!resp.isSuccessful) {
                        Log.w(TAG, "Download failed (${resp.code}) for ${spec.id}")
                        return@Thread
                    }
                    val body = resp.body ?: return@Thread
                    BufferedInputStream(body.byteStream(), 65536).use { bis ->
                        BZip2CompressorInputStream(bis).use { bz ->
                            TarArchiveInputStream(bz).use { tar ->
                                var entry = tar.nextEntry
                                while (entry != null) {
                                    // Strip top-level archive folder so files land directly in tmpDir
                                    val rel = entry.name.substringAfter('/', "")
                                    if (rel.isNotEmpty()) {
                                        val out = File(tmpDir, rel)
                                        if (out.canonicalPath.startsWith(tmpDir.canonicalPath)) {
                                            if (entry.isDirectory) {
                                                out.mkdirs()
                                            } else {
                                                out.parentFile?.mkdirs()
                                                FileOutputStream(out).use { fos ->
                                                    tar.copyTo(fos)
                                                }
                                            }
                                        }
                                    }
                                    entry = tar.nextEntry
                                }
                            }
                        }
                    }
                }

                if (File(tmpDir, spec.modelFile).exists()) {
                    base.deleteRecursively()
                    tmpDir.renameTo(base)
                    File(base, ".ready").writeText("ok")
                    Log.i(TAG, "Offline voice ${spec.id} ready")
                } else {
                    Log.w(TAG, "Extracted archive missing ${spec.modelFile} for ${spec.id}")
                    tmpDir.deleteRecursively()
                }
            } catch (e: Exception) {
                Log.w(TAG, "Failed downloading ${spec.id}: ${e.message}")
            } finally {
                synchronized(downloading) {
                    downloading.remove(spec.id)
                }
            }
        }.start()
    }
}
