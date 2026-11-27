package com.jarvis.phone

import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import java.io.ByteArrayOutputStream
import java.io.File
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.TimeZone
import java.util.UUID
import java.util.concurrent.CountDownLatch
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Lightweight Microsoft Edge-TTS WebSocket client for neural voices
 * (e.g., en-GB-RyanNeural for JARVIS, en-IE-EmilyNeural for FRIDAY).
 * Caches synthesized MP3 clips in [cacheDir] for instant replay.
 */
internal object EdgeTtsClient {
    private const val TRUSTED_CLIENT_TOKEN = "6A5AA1D4EAFF4E9FB37E23D68491D6F4"
    private const val CHROMIUM_FULL_VERSION = "130.0.2849.68"
    private const val WIN_EPOCH_SECONDS = 11644473600L
    private const val MAX_CACHE_FILES = 50

    private val client by lazy {
        OkHttpClient.Builder()
            .connectTimeout(6, TimeUnit.SECONDS)
            .readTimeout(10, TimeUnit.SECONDS)
            .build()
    }

    fun voiceIdForPreset(preset: String): String? = when (preset.lowercase(Locale.ROOT)) {
        "jarvis" -> "en-GB-RyanNeural"
        "friday" -> "en-IE-EmilyNeural"
        else -> null
    }

    /** Returns a cached or freshly synthesized MP3 file, or null on failure/timeout. */
    fun synthesizeToFile(cacheDir: File, text: String, voiceName: String): File? {
        val dir = File(cacheDir, "edge_tts").apply { mkdirs() }
        val key = sha256Hex("$voiceName:$text").take(24)
        val outFile = File(dir, "$key.mp3")
        if (outFile.exists() && outFile.length() > 0L) {
            outFile.setLastModified(System.currentTimeMillis())
            return outFile
        }

        val mp3Bytes = fetchMp3(text, voiceName) ?: return null
        if (mp3Bytes.isEmpty()) return null

        return try {
            val tmp = File(dir, "$key.tmp")
            tmp.writeBytes(mp3Bytes)
            if (!tmp.renameTo(outFile)) {
                outFile.writeBytes(mp3Bytes)
                tmp.delete()
            }
            trimCache(dir)
            outFile
        } catch (_: Exception) {
            null
        }
    }

    private fun fetchMp3(text: String, voiceName: String): ByteArray? {
        val url =
            "wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1" +
                "?TrustedClientToken=$TRUSTED_CLIENT_TOKEN" +
                "&Sec-MS-GEC=${generateSecMsGec()}" +
                "&Sec-MS-GEC-Version=1-$CHROMIUM_FULL_VERSION"

        val muid = UUID.randomUUID().toString().replace("-", "").uppercase(Locale.ROOT)
        val request = Request.Builder()
            .url(url)
            .header("Pragma", "no-cache")
            .header("Cache-Control", "no-cache")
            .header("Origin", "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold")
            .header(
                "User-Agent",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 " +
                    "(KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36 Edg/130.0.0.0",
            )
            .header("Cookie", "muid=$muid;")
            .build()

        val audio = ByteArrayOutputStream()
        val latch = CountDownLatch(1)
        val failed = AtomicBoolean(false)

        val ws = client.newWebSocket(
            request,
            object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) {
                    val ts = isoUtcTimestamp()
                    val configMsg =
                        "X-Timestamp:$ts\r\n" +
                            "Content-Type:application/json; charset=utf-8\r\n" +
                            "Path:speech.config\r\n\r\n" +
                            """{"context":{"synthesis":{"audio":{"metadataoptions":{"sentenceBoundaryEnabled":"false","wordBoundaryEnabled":"false"},"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}"""
                    webSocket.send(configMsg)

                    val reqId = UUID.randomUUID().toString().replace("-", "")
                    val ssml =
                        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>" +
                            "<voice name='$voiceName'>" +
                            "<prosody pitch='+0Hz' rate='+0%' volume='+0%'>${escapeXml(text)}</prosody>" +
                            "</voice></speak>"
                    val ssmlMsg =
                        "X-RequestId:$reqId\r\n" +
                            "Content-Type:application/ssml+xml\r\n" +
                            "X-Timestamp:$ts\r\n" +
                            "Path:ssml\r\n\r\n$ssml"
                    webSocket.send(ssmlMsg)
                }

                override fun onMessage(webSocket: WebSocket, text: String) {
                    if (text.contains("Path:turn.end")) {
                        webSocket.close(1000, "done")
                        latch.countDown()
                    }
                }

                override fun onMessage(webSocket: WebSocket, bytes: ByteString) {
                    val raw = bytes.toByteArray()
                    if (raw.size < 2) return
                    val headerLen = ((raw[0].toInt() and 0xFF) shl 8) or (raw[1].toInt() and 0xFF)
                    val audioOffset = 2 + headerLen
                    if (audioOffset < raw.size) {
                        audio.write(raw, audioOffset, raw.size - audioOffset)
                    }
                }

                override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                    failed.set(true)
                    latch.countDown()
                }

                override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                    latch.countDown()
                }
            },
        )

        val finished = latch.await(10, TimeUnit.SECONDS)
        if (!finished || failed.get()) {
            ws.cancel()
            return null
        }
        return audio.toByteArray()
    }

    private fun generateSecMsGec(): String {
        var ticks = (System.currentTimeMillis() / 1000L) + WIN_EPOCH_SECONDS
        ticks -= ticks % 300L
        ticks *= 10_000_000L
        return sha256Hex("${ticks}$TRUSTED_CLIENT_TOKEN")
    }

    private fun sha256Hex(input: String): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(input.toByteArray(Charsets.UTF_8))
        return digest.joinToString("") { "%02X".format(Locale.ROOT, it) }
    }

    private fun isoUtcTimestamp(): String {
        val fmt = SimpleDateFormat("EEE MMM dd yyyy HH:mm:ss 'GMT+0000 (Coordinated Universal Time)'", Locale.US)
        fmt.timeZone = TimeZone.getTimeZone("UTC")
        return fmt.format(Date())
    }

    private fun escapeXml(s: String): String =
        s.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace("\"", "&quot;")
            .replace("'", "&apos;")

    private fun trimCache(dir: File) {
        val files = dir.listFiles { f -> f.isFile && f.name.endsWith(".mp3") } ?: return
        if (files.size <= MAX_CACHE_FILES) return
        files.sortedBy { it.lastModified() }.take(files.size - MAX_CACHE_FILES).forEach { it.delete() }
    }
}
