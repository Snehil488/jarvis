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

    private val lock = Any()
    private var loadedId: String? = null
    private var engine: OfflineTts? = null
    private val downloading = HashSet<String>()
    private val stopFlag = AtomicBoolean(false)
    @Volatile
    private var activeTrack: AudioTrack? = null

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

    /**
     * Synthesizes and plays [text] using the offline [preset].
     * Returns true if playback completed (or was stopped), false if the model
     * is not downloaded yet or failed (caller should fall back to Android TTS).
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

        val tts = synchronized(lock) {
            if (loadedId == spec.id && engine != null) {
                engine
            } else {
                engine = null
                loadedId = null
                createEngine(spec, modelDir)?.also {
                    engine = it
                    loadedId = spec.id
                }
            }
        } ?: return false

        if (isCancelled()) return true

        return try {
            val audio = tts.generate(text = text, sid = spec.sid, speed = 1.0f)
            if (isCancelled()) return true
            if (audio.samples.isEmpty()) {
                Log.w(TAG, "Offline TTS generated 0 samples for ${spec.id}, falling back")
                return false
            }
            playFloatPcm(audio.samples, audio.sampleRate, isCancelled)
            true
        } catch (e: Exception) {
            Log.w(TAG, "Offline TTS synthesis failed for ${spec.id}: ${e.message}")
            false
        }
    }

    private fun playFloatPcm(samples: FloatArray, sampleRate: Int, isCancelled: () -> Boolean) {
        stopPlayback()
        stopFlag.set(false)

        val pcm = ShortArray(samples.size) { i ->
            val v = (samples[i] * 32767.0f).toInt().coerceIn(Short.MIN_VALUE.toInt(), Short.MAX_VALUE.toInt())
            v.toShort()
        }

        val minBuf = AudioTrack.getMinBufferSize(
            sampleRate,
            AudioFormat.CHANNEL_OUT_MONO,
            AudioFormat.ENCODING_PCM_16BIT,
        )
        val bufBytes = maxOf(minBuf, pcm.size * 2)
        val track = AudioTrack.Builder()
            .setAudioAttributes(
                AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_ASSISTANT)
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
            .setBufferSizeInBytes(bufBytes)
            .setTransferMode(AudioTrack.MODE_STATIC)
            .build()

        activeTrack = track
        try {
            track.write(pcm, 0, pcm.size)
            if (!stopFlag.get() && !isCancelled()) {
                track.play()
                val durationMs = (pcm.size * 1000L) / sampleRate
                val deadline = System.currentTimeMillis() + durationMs + 300L
                while (!stopFlag.get() && !isCancelled() && System.currentTimeMillis() < deadline) {
                    if (track.playbackHeadPosition >= pcm.size) break
                    Thread.sleep(40L)
                }
            }
        } finally {
            if (activeTrack === track) activeTrack = null
            try {
                track.stop()
            } catch (_: Exception) {
            }
            try {
                track.release()
            } catch (_: Exception) {
            }
        }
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
