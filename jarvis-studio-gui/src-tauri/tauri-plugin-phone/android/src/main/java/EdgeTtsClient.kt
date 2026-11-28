package com.jarvis.phone

import android.util.Log
import okhttp3.ConnectionPool
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okio.ByteString
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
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
    private const val TAG = "JarvisEdgeTts"
    private const val TRUSTED_CLIENT_TOKEN = "6A5AA1D4EAFF4E9FB37E23D68491D6F4"
    private const val CHROMIUM_FULL_VERSION = "143.0.3650.75"
    private const val CHROMIUM_MAJOR_VERSION = "143"
    private const val WIN_EPOCH_SECONDS = 11644473600L
    private const val MAX_CACHE_FILES = 50

    private val client by lazy {
        OkHttpClient.Builder()
            .connectionPool(ConnectionPool(0, 1, TimeUnit.SECONDS))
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

        val mp3Bytes = fetchMp3(text, voiceName) ?: fetchMp3(text, voiceName) ?: return null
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
        val gec = generateSecMsGecV2(System.currentTimeMillis() / 1000.0)
        val url =
            "wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1" +
                "?TrustedClientToken=$TRUSTED_CLIENT_TOKEN" +
                "&Sec-MS-GEC=$gec" +
                "&Sec-MS-GEC-Version=2-$CHROMIUM_FULL_VERSION"

        val muid = UUID.randomUUID().toString().replace("-", "").uppercase(Locale.ROOT)
        val request = Request.Builder()
            .url(url)
            .header("Pragma", "no-cache")
            .header("Cache-Control", "no-cache")
            .header("Origin", "chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold")
            .header(
                "User-Agent",
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 " +
                    "(KHTML, like Gecko) Chrome/$CHROMIUM_MAJOR_VERSION.0.0.0 Safari/537.36 " +
                    "Edg/$CHROMIUM_MAJOR_VERSION.0.0.0",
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
                    Log.w(TAG, "Edge-TTS failed (${response?.code}): ${t.message}")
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

    // ── Sec-MS-GEC v2 token generation (matches rany2/edge-tts drm.py) ────────

    private val SHA256_INITIAL = uintArrayOf(
        0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
        0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u,
    )
    private val SHA256_STATE = uintArrayOf(
        0xFD9FBEA2u, 0x91243CE7u, 0xBE499094u, 0xCD2E1E0Au,
        0x6C006F49u, 0x04BD35ABu, 0xFEB0A7E4u, 0x03EFFBD2u,
    )
    private val SHA256_SCHEDULE = uintArrayOf(
        0xEB24BF9Eu, 0x1558691Fu, 0xA0C09EE2u, 0x0CFA32BAu,
        0xA622EE8Cu, 0xD1DD9491u, 0xC0DD25A0u, 0xF9E70AB6u,
        0xF0C31573u, 0x7058CE4Eu, 0x7188E606u, 0x00E5AB33u,
        0xD258B060u, 0x72766564u,
    )
    private val SHA256_K = uintArrayOf(
        0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u, 0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
        0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u, 0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
        0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu, 0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
        0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u, 0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
        0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u, 0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
        0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u, 0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
        0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u, 0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
        0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u, 0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u,
    )
    private const val SHA256_ADJUSTMENT = 0xC9DC06A7u
    private val SHA256_BLOCK_K = UIntArray(64) { i -> if (i == 14) SHA256_ADJUSTMENT else SHA256_K[i] }

    private val CS64_COEFFS = arrayOf(
        0xE82E91B1u to 0xB32700D0u, 0x44DE24C6u to 0x88DFF51Du,
        0x3BEB65BCu to 0x29514038u, 0xC89C5933u to 0xB328CBDFu,
        0x8D1EC211u to 0xD405B4D5u, 0x314EF5D5u to 0x26E55F3Cu,
        0xE92491B1u to 0x607801C6u, 0xF0A5B9D5u to 0x82B2C1FBu,
        0x06064CF3u to 0xFA51A3DAu, 0xDA79FA60u to 0x207CC464u,
        0xBED20560u to 0x3C3C74F3u, 0x89F9C9F8u to 0xD2D14B61u,
        0x35FA38C6u to 0xBB04A2C1u, 0xCB49E3C6u to 0xC5626167u,
    )

    internal fun generateSecMsGecV2(unixTimestampSec: Double): String {
        var ticks = unixTimestampSec + WIN_EPOCH_SECONDS
        ticks -= ticks % 300.0
        val fileTime = (ticks * 10_000_000.0).toLong()
        val data = "$fileTime$TRUSTED_CLIENT_TOKEN".toByteArray(Charsets.US_ASCII)
        val digest = sha256V2Digest(data)
        val (c0, c1) = cs64Digest(data, digest)
        val cs64Bytes = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
            .putInt(c0.toInt()).putInt(c1.toInt()).array()
        val cs64Hex = cs64Bytes.joinToString("") { "%02X".format(Locale.ROOT, it) }
        val shaHex = digest.joinToString("") { "%02X".format(Locale.ROOT, it) }
        return "$cs64Hex-$shaHex"
    }

    private fun rotr(v: UInt, n: Int): UInt = (v shr n) or (v shl (32 - n))
    private fun rol16(v: UInt): UInt = (v shl 16) or (v shr 16)
    private fun sigma0(v: UInt): UInt = rotr(v, 7) xor rotr(v, 18) xor (v shr 3)
    private fun sigma1(v: UInt): UInt = rotr(v, 17) xor rotr(v, 19) xor (v shr 10)

    private fun sha256Rounds(state: UIntArray, words: UIntArray, firstRound: Int): UIntArray {
        var a = state[0]; var b = state[1]; var c = state[2]; var d = state[3]
        var e = state[4]; var f = state[5]; var g = state[6]; var h = state[7]
        val k = if (firstRound == 14) SHA256_BLOCK_K else SHA256_K
        for (i in firstRound until 64) {
            val s1 = rotr(e, 6) xor rotr(e, 11) xor rotr(e, 25)
            val ch = g xor (e and (f xor g))
            val t1 = h + s1 + ch + k[i] + words[i]
            val s0 = rotr(a, 2) xor rotr(a, 13) xor rotr(a, 22)
            val maj = (a and b) or (c and (a or b))
            val t2 = s0 + maj
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2
        }
        return uintArrayOf(a, b, c, d, e, f, g, h)
    }

    private fun expandSchedule(words: UIntArray, firstWord: Int) {
        for (i in firstWord until 64) {
            words[i] = sigma1(words[i - 2]) + words[i - 7] + sigma0(words[i - 15]) + words[i - 16]
        }
    }

    private fun sha256Init(head7: ByteArray): UIntArray {
        val w = UIntArray(64)
        w[14] = ((head7[0].toUInt() and 0xFFu) shl 16) or
            ((head7[1].toUInt() and 0xFFu) shl 8) or
            (head7[2].toUInt() and 0xFFu)
        w[15] = ((head7[3].toUInt() and 0xFFu) shl 24) or
            ((head7[4].toUInt() and 0xFFu) shl 16) or
            ((head7[5].toUInt() and 0xFFu) shl 8) or
            (head7[6].toUInt() and 0xFFu)
        for (i in 16 until 30) {
            var v = SHA256_SCHEDULE[i - 16]
            if (i - 2 >= 14) {
                v += if (i == 16) (sigma1(w[i - 2]) xor 0x000B92C0u) else sigma1(w[i - 2])
            }
            if (i - 7 >= 14) v += w[i - 7]
            if (i - 15 >= 14) {
                v += if (i == 29) (sigma0(w[i - 15]) xor 0x059C0B80u) else sigma0(w[i - 15])
            }
            w[i] = v
        }
        w[30] = sigma1(w[28]) + w[23] + sigma0(w[15]) + w[14] + SHA256_ADJUSTMENT - SHA256_K[14]
        expandSchedule(w, 31)
        val working = sha256Rounds(SHA256_STATE, w, 14)
        return UIntArray(8) { i -> SHA256_INITIAL[i] + working[i] }
    }

    private fun sha256V2Digest(data: ByteArray): ByteArray {
        val length = 57 + data.size
        val zeroPad = ((55 - length) % 64 + 64) % 64
        val tailLen = (data.size - 7) + 1 + zeroPad + 8
        val padded = ByteArray(tailLen)
        System.arraycopy(data, 7, padded, 0, data.size - 7)
        padded[data.size - 7] = 0x80.toByte()
        ByteBuffer.wrap(padded, tailLen - 8, 8).order(ByteOrder.BIG_ENDIAN).putLong(length.toLong() * 8L)

        var state = sha256Init(data.copyOfRange(0, 7))
        val w = UIntArray(64)
        for (off in padded.indices step 64) {
            val bb = ByteBuffer.wrap(padded, off, 64).order(ByteOrder.BIG_ENDIAN)
            for (i in 0 until 16) w[i] = bb.getInt().toUInt()
            expandSchedule(w, 16)
            val working = sha256Rounds(state, w, 0)
            for (i in 0 until 8) state[i] = state[i] + working[i]
        }
        val out = ByteBuffer.allocate(32).order(ByteOrder.BIG_ENDIAN)
        for (s in state) out.putInt(s.toInt())
        return out.array()
    }

    private fun cs64Digest(data: ByteArray, digest: ByteArray): Pair<UInt, UInt> {
        val bb = ByteBuffer.wrap(digest).order(ByteOrder.LITTLE_ENDIAN)
        val keyA = bb.getInt().toUInt() or 1u
        val keyB = bb.getInt().toUInt() or 1u
        val f0 = keyA * 0x82893933u
        val f1 = keyB * 0x82893933u

        val raw = ByteArray(1 + data.size)
        System.arraycopy(data, 0, raw, 1, data.size)
        val padBytes = (-raw.size % 4 + 4) % 4
        val padded = raw.copyOf(raw.size + padBytes)
        val wordCount = padded.size / 4
        val evenWords = if (wordCount % 2 == 1) wordCount + 1 else wordCount
        val wbb = ByteBuffer.wrap(padded).order(ByteOrder.LITTLE_ENDIAN)
        val words = UIntArray(evenWords) { i -> if (i < wordCount) wbb.getInt().toUInt() else 0u }

        val terms = UIntArray(CS64_COEFFS.size + evenWords)
        val offsets = UIntArray(CS64_COEFFS.size + evenWords)
        for (i in CS64_COEFFS.indices) {
            terms[i] = CS64_COEFFS[i].first * (if (i % 2 == 0) f0 else f1)
            offsets[i] = CS64_COEFFS[i].second
        }
        for (i in 0 until evenWords) {
            var term = words[i] * (if (i % 2 == 0) keyA else keyB)
            var off = rol16(words[i]) * (if (i % 2 == 0) 0xEF0569FBu else 0xC31713DBu)
            if (i == 0) {
                term += 0xF2F90B1Au * f0
                off += 0x0B1A0000u
            }
            terms[CS64_COEFFS.size + i] = term
            offsets[CS64_COEFFS.size + i] = off
        }

        var swapAcc = 0u
        var swapLast = 0u
        var state = 0u
        var acc = 0u
        for (i in terms.indices step 2) {
            val x = terms[i]
            val y = terms[i + 1]
            var t = rol16(offsets[i] + x)
            var q = t * 0x76F50F34u
            swapAcc += rol16(q) * 0xC3EFEA97u + q
            t = rol16(offsets[i + 1] + y)
            q = t * 0x1881CE3Cu
            swapLast = rol16(q) * 0x35BD1EC9u + q
            swapAcc += swapLast

            state = state * keyA + x
            state = rol16(state) * 0xCF98B111u
            state = rol16(state) * 0x87085B9Fu
            state = rol16(state) * 0x12CEB96Du
            state = rol16(state) * 0x257E1D83u
            acc += state
            t = state * keyB + y
            t = rol16(t) * 0xA27416F5u
            t = rol16(t) * 0xD38396FFu
            state = rol16(rol16(t) * 0x7C932B89u) * 0xBFA49F69u
            acc += state
        }
        return (swapLast xor state) to (swapAcc xor acc)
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
