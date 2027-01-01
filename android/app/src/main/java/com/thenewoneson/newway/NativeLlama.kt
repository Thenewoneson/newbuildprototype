package com.thenewoneson.newway

object NativeLlama {
    init {
        System.loadLibrary("newway_llama")
    }

    external fun loadModel(fileDescriptor: Int, contextSize: Int, threads: Int): String?
    external fun openCache(cacheDir: String, modelIdentity: String, abi: String, pageTokens: Int): String?
    external fun lookupCachedState(promptTokens: IntArray): ByteArray?
    external fun storeCachedState(promptTokens: IntArray, state: ByteArray): Boolean
    external fun promptTokens(userMessage: String): IntArray
    external fun restorePromptState(promptTokens: IntArray, state: ByteArray)
    external fun generate(userMessage: String, maxTokens: Int): String
    external fun snapshotPromptState(): ByteArray
    external fun resetChat()
    external fun releaseModel()
}
