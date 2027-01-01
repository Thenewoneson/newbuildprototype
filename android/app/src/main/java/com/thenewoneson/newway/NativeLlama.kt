package com.thenewoneson.newway

object NativeLlama {
    init {
        System.loadLibrary("newway_llama")
    }

    external fun loadModel(fileDescriptor: Int, contextSize: Int, threads: Int): String?
    external fun promptTokens(userMessage: String): IntArray
    external fun restorePromptState(promptTokens: IntArray, state: ByteArray)
    external fun generate(userMessage: String, maxTokens: Int): String
    external fun snapshotPromptState(): ByteArray
    external fun resetChat()
    external fun releaseModel()
}
