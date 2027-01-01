package com.thenewoneson.newway

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.os.Build
import android.os.Bundle
import android.os.ParcelFileDescriptor
import android.view.Gravity
import android.view.inputmethod.InputMethodManager
import android.graphics.Typeface
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import java.security.MessageDigest
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

class MainActivity : Activity() {
    private data class GenerationResult(
        val answer: String,
        val cacheHit: Boolean,
        val cacheMessage: String? = null,
    )

    private val worker: ExecutorService = Executors.newSingleThreadExecutor()
    private lateinit var status: TextView
    private lateinit var transcript: TextView
    private lateinit var messageInput: EditText
    private lateinit var chooseModelButton: Button
    private lateinit var sendButton: Button
    private lateinit var resetButton: Button
    private var modelLoaded = false
    private var busy = false
    private var transcriptText = ""
    private var radixCache: PyObject? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        buildScreen()
    }

    private fun buildScreen() {
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(18), dp(18), dp(18), dp(12))
        }
        val title = TextView(this).apply {
            text = "Newway Local Chat"
            textSize = 24f
            setTypeface(typeface, Typeface.BOLD)
        }
        status = TextView(this).apply {
            text = "Choose a compatible GGUF model to begin."
            textSize = 14f
            setPadding(0, dp(8), 0, dp(8))
        }
        chooseModelButton = Button(this).apply {
            text = "Choose GGUF model"
            setOnClickListener { openModelPicker() }
        }
        transcript = TextView(this).apply {
            textSize = 16f
            setTextIsSelectable(true)
            setPadding(dp(10), dp(10), dp(10), dp(10))
        }
        val scroll = ScrollView(this).apply {
            addView(
                transcript,
                ScrollView.LayoutParams(
                    ScrollView.LayoutParams.MATCH_PARENT,
                    ScrollView.LayoutParams.WRAP_CONTENT,
                ),
            )
        }
        messageInput = EditText(this).apply {
            hint = "Ask your model"
            minLines = 2
            maxLines = 5
            gravity = Gravity.TOP
        }
        sendButton = Button(this).apply {
            text = "Send"
            isEnabled = false
            setOnClickListener { sendMessage() }
        }
        resetButton = Button(this).apply {
            text = "New chat"
            isEnabled = false
            setOnClickListener { resetChat() }
        }
        val actions = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            addView(resetButton, LinearLayout.LayoutParams(0, dp(52), 1f))
            addView(sendButton, LinearLayout.LayoutParams(0, dp(52), 1f))
        }
        val privacyNote = TextView(this).apply {
            text = "Inference runs on-device with llama.cpp. No model or prompt is uploaded. " +
                "Exact prompt/response hits use HorizonKV's Python RadixColdStore. " +
                "MLX and CUDA engines are unavailable on Android."
            textSize = 12f
            setPadding(0, dp(8), 0, 0)
        }

        root.addView(title)
        root.addView(status)
        root.addView(chooseModelButton)
        root.addView(
            scroll,
            LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                0,
                1f,
            ),
        )
        root.addView(messageInput)
        root.addView(actions)
        root.addView(privacyNote)
        setContentView(root)
    }

    private fun openModelPicker() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            putExtra(
                Intent.EXTRA_MIME_TYPES,
                arrayOf("application/octet-stream", "application/x-gguf"),
            )
        }
        startActivityForResult(intent, REQUEST_MODEL)
    }

    @Deprecated("Uses the platform document picker to support Android 8+.")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode != REQUEST_MODEL || resultCode != RESULT_OK) return
        val uri = data?.data ?: return
        val descriptor = try {
            contentResolver.openFileDescriptor(uri, "r")
        } catch (error: Exception) {
            showStatus("Could not open the selected model: ${error.message}")
            return
        }
        if (descriptor == null) {
            showStatus("The selected document provider did not provide a readable file.")
            return
        }
        val modelIdentity = sha256("${uri}|${descriptor.statSize}")
        loadModel(descriptor, uri.lastPathSegment ?: "GGUF model", modelIdentity)
    }

    private fun loadModel(
        descriptor: ParcelFileDescriptor,
        displayName: String,
        modelIdentity: String,
    ) {
        setBusy(true)
        showStatus("Loading $displayName. Large models may take a while.")
        worker.execute {
            val result = try {
                NativeLlama.releaseModel()
                val loadError = NativeLlama.loadModel(
                    descriptor.fd,
                    DEFAULT_CONTEXT_SIZE,
                    Runtime.getRuntime().availableProcessors().coerceIn(2, 4),
                )
                if (loadError != null) {
                    loadError
                } else {
                    if (!Python.isStarted()) {
                        Python.start(AndroidPlatform(applicationContext))
                    }
                    radixCache = Python.getInstance()
                        .getModule("horizonkv.android_runtime")
                        .callAttr(
                            "open_android_cache",
                            filesDir.resolve("horizonkv-radix").absolutePath,
                            modelIdentity,
                            DEFAULT_CONTEXT_SIZE,
                            Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown",
                        )
                    null
                }
            } catch (error: Exception) {
                error.message ?: "Model load failed."
            } finally {
                descriptor.close()
            }
            runOnUiThread {
                setBusy(false)
                modelLoaded = result == null
                if (modelLoaded) {
                    transcriptText = ""
                    transcript.text = ""
                }
                chooseModelButton.text = if (modelLoaded) "Change GGUF model" else "Choose GGUF model"
                sendButton.isEnabled = modelLoaded
                resetButton.isEnabled = modelLoaded
                showStatus(result?.let { "Could not load model: $it" } ?: "Loaded $displayName.")
            }
        }
    }

    private fun sendMessage() {
        val message = messageInput.text.toString().trim()
        if (!modelLoaded || busy || message.isEmpty()) return
        messageInput.setText("")
        hideKeyboard()
        appendTranscript("You", message)
        setBusy(true)
        showStatus("Generating on device…")
        worker.execute {
            val result = runCatching {
                val cache = checkNotNull(radixCache) {
                    "HorizonKV RadixColdStore is not initialized."
                }
                val promptTokens = NativeLlama.promptTokens(message)
                val cachedState = cache
                    .callAttr("lookup_kv_state", promptTokens.toList())
                    ?.toJava(ByteArray::class.java)
                if (cachedState != null) {
                    NativeLlama.restorePromptState(promptTokens, cachedState)
                }
                val answer = NativeLlama.generate(message, MAX_NEW_TOKENS)
                val cacheMessage = if (cachedState != null) {
                    null
                } else {
                    try {
                        val stored = cache
                            .callAttr(
                                "store_kv_state",
                                promptTokens.toList(),
                                NativeLlama.snapshotPromptState(),
                            )
                            ?.toJava(Boolean::class.javaObjectType) == true
                        if (stored) null else "Prompt KV state exceeds the mobile cache limits."
                    } catch (error: Exception) {
                        "HorizonKV KV snapshot write failed: ${error.message ?: "unknown error"}"
                    }
                }
                GenerationResult(answer, cachedState != null, cacheMessage)
            }
            runOnUiThread {
                setBusy(false)
                result.onSuccess { generation ->
                    appendTranscript("Assistant", generation.answer)
                    showStatus(
                        when {
                            generation.cacheHit -> "Ready. HorizonKV KV restored; prompt prefill skipped."
                            generation.cacheMessage != null -> "Ready. ${generation.cacheMessage}"
                            else -> "Ready."
                        },
                    )
                }.onFailure { error ->
                    appendTranscript("Error", error.message ?: "Generation failed.")
                    showStatus("Generation failed.")
                }
            }
        }
    }

    private fun resetChat() {
        if (!modelLoaded || busy) return
        setBusy(true)
        worker.execute {
            val result = runCatching { NativeLlama.resetChat() }
            runOnUiThread {
                setBusy(false)
                result.onSuccess {
                    transcriptText = ""
                    transcript.text = ""
                    showStatus("Conversation cleared.")
                }.onFailure { error ->
                    showStatus(error.message ?: "Could not clear conversation.")
                }
            }
        }
    }

    private fun appendTranscript(speaker: String, message: String) {
        transcriptText += "$speaker:\n$message\n\n"
        transcript.text = transcriptText
    }

    private fun setBusy(value: Boolean) {
        busy = value
        chooseModelButton.isEnabled = !value
        sendButton.isEnabled = modelLoaded && !value
        resetButton.isEnabled = modelLoaded && !value
    }

    private fun showStatus(value: String) {
        status.text = value
    }

    private fun hideKeyboard() {
        val manager = getSystemService(Context.INPUT_METHOD_SERVICE) as InputMethodManager
        manager.hideSoftInputFromWindow(messageInput.windowToken, 0)
    }

    private fun dp(value: Int): Int = (value * resources.displayMetrics.density).toInt()

    override fun onDestroy() {
        if (::chooseModelButton.isInitialized) {
            chooseModelButton.isEnabled = false
        }
        worker.execute {
            try {
                radixCache?.callAttr("close")
            } finally {
                radixCache = null
                NativeLlama.releaseModel()
                worker.shutdown()
            }
        }
        super.onDestroy()
    }

    private fun sha256(value: String): String {
        val digest = MessageDigest.getInstance("SHA-256")
            .digest(value.toByteArray(Charsets.UTF_8))
        return digest.joinToString("") { byte -> "%02x".format(byte) }
    }

    companion object {
        private const val REQUEST_MODEL = 101
        private const val DEFAULT_CONTEXT_SIZE = 2048
        private const val MAX_NEW_TOKENS = 128
    }
}
