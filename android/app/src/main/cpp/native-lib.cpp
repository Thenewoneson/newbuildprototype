#include <jni.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <sys/stat.h>
#include <unistd.h>

#include "llama.h"

namespace {

std::mutex g_mutex;
FILE * g_model_file = nullptr;
llama_model * g_model = nullptr;
llama_context * g_context = nullptr;
std::vector<std::pair<std::string, std::string>> g_history;
std::vector<llama_token> g_restored_prompt_tokens;
std::vector<uint8_t> g_prompt_state;
uint32_t g_context_size = 2048;
constexpr size_t kMaxPersistedStateBytes = 32u * 1024u * 1024u;

void release_model_locked() {
    g_history.clear();
    g_restored_prompt_tokens.clear();
    g_prompt_state.clear();
    if (g_context != nullptr) {
        llama_free(g_context);
        g_context = nullptr;
    }
    if (g_model != nullptr) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    if (g_model_file != nullptr) {
        std::fclose(g_model_file);
        g_model_file = nullptr;
    }
}

void throw_java(JNIEnv * env, const char * message) {
    jclass exception_class = env->FindClass("java/lang/IllegalStateException");
    if (exception_class != nullptr) {
        env->ThrowNew(exception_class, message);
    }
}

std::string java_string(JNIEnv * env, jstring value) {
    if (value == nullptr) {
        throw std::invalid_argument("Input text cannot be null.");
    }
    const jchar * chars = env->GetStringChars(value, nullptr);
    if (chars == nullptr) {
        throw std::runtime_error("Could not read input text.");
    }
    const jsize length = env->GetStringLength(value);
    std::string result;
    result.reserve(static_cast<size_t>(length) * 3);
    for (jsize i = 0; i < length; ++i) {
        uint32_t codepoint = chars[i];
        if (codepoint >= 0xD800 && codepoint <= 0xDBFF &&
            i + 1 < length && chars[i + 1] >= 0xDC00 && chars[i + 1] <= 0xDFFF) {
            codepoint = 0x10000 + ((codepoint - 0xD800) << 10) +
                (static_cast<uint32_t>(chars[++i]) - 0xDC00);
        } else if (codepoint >= 0xD800 && codepoint <= 0xDFFF) {
            codepoint = 0xFFFD;
        }
        if (codepoint <= 0x7F) {
            result.push_back(static_cast<char>(codepoint));
        } else if (codepoint <= 0x7FF) {
            result.push_back(static_cast<char>(0xC0 | (codepoint >> 6)));
            result.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
        } else if (codepoint <= 0xFFFF) {
            result.push_back(static_cast<char>(0xE0 | (codepoint >> 12)));
            result.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
            result.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
        } else {
            result.push_back(static_cast<char>(0xF0 | (codepoint >> 18)));
            result.push_back(static_cast<char>(0x80 | ((codepoint >> 12) & 0x3F)));
            result.push_back(static_cast<char>(0x80 | ((codepoint >> 6) & 0x3F)));
            result.push_back(static_cast<char>(0x80 | (codepoint & 0x3F)));
        }
    }
    env->ReleaseStringChars(value, chars);
    return result;
}

jstring new_java_string(JNIEnv * env, const std::string & value) {
    std::vector<jchar> utf16;
    utf16.reserve(value.size());
    for (size_t i = 0; i < value.size();) {
        const auto first = static_cast<uint8_t>(value[i++]);
        uint32_t codepoint;
        size_t continuation_count;
        if (first <= 0x7F) {
            codepoint = first;
            continuation_count = 0;
        } else if ((first & 0xE0) == 0xC0) {
            codepoint = first & 0x1F;
            continuation_count = 1;
        } else if ((first & 0xF0) == 0xE0) {
            codepoint = first & 0x0F;
            continuation_count = 2;
        } else if ((first & 0xF8) == 0xF0) {
            codepoint = first & 0x07;
            continuation_count = 3;
        } else {
            utf16.push_back(0xFFFD);
            continue;
        }
        bool valid = i + continuation_count <= value.size();
        for (size_t j = 0; valid && j < continuation_count; ++j) {
            const auto next = static_cast<uint8_t>(value[i++]);
            if ((next & 0xC0) != 0x80) {
                valid = false;
                --i;
                break;
            }
            codepoint = (codepoint << 6) | (next & 0x3F);
        }
        if (!valid || codepoint > 0x10FFFF ||
            (codepoint >= 0xD800 && codepoint <= 0xDFFF)) {
            utf16.push_back(0xFFFD);
        } else if (codepoint <= 0xFFFF) {
            utf16.push_back(static_cast<jchar>(codepoint));
        } else {
            codepoint -= 0x10000;
            utf16.push_back(static_cast<jchar>(0xD800 | (codepoint >> 10)));
            utf16.push_back(static_cast<jchar>(0xDC00 | (codepoint & 0x3FF)));
        }
    }
    if (utf16.size() > static_cast<size_t>(INT32_MAX)) {
        throw std::runtime_error("Generated response exceeds the Android string size limit.");
    }
    static constexpr jchar empty = 0;
    const jchar * chars = utf16.empty() ? &empty : utf16.data();
    return env->NewString(chars, static_cast<jsize>(utf16.size()));
}

std::string make_prompt(
    const llama_model * model,
    const std::vector<std::pair<std::string, std::string>> & history
) {
    const char * chat_template = llama_model_chat_template(model, nullptr);
    if (chat_template == nullptr || chat_template[0] == '\0') {
        std::string prompt;
        for (const auto & message : history) {
            prompt += message.first == "user" ? "User:\n" : "Assistant:\n";
            prompt += message.second;
            prompt += "\n";
        }
        prompt += "Assistant:\n";
        return prompt;
    }

    std::vector<llama_chat_message> messages;
    messages.reserve(history.size());
    for (const auto & item : history) {
        messages.push_back({item.first.c_str(), item.second.c_str()});
    }
    int32_t required = llama_chat_apply_template(
        chat_template, messages.data(), messages.size(), true, nullptr, 0
    );
    if (required <= 0) {
        throw std::runtime_error("The model's GGUF chat template could not format this conversation.");
    }
    std::vector<char> buffer(static_cast<size_t>(required) + 1);
    int32_t written = llama_chat_apply_template(
        chat_template, messages.data(), messages.size(), true,
        buffer.data(), static_cast<int32_t>(buffer.size())
    );
    if (written < 0 || static_cast<size_t>(written) > buffer.size()) {
        throw std::runtime_error("The model's chat template returned an invalid prompt.");
    }
    return std::string(buffer.data(), static_cast<size_t>(written));
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text) {
    if (text.size() > static_cast<size_t>(INT32_MAX)) {
        throw std::runtime_error("Prompt exceeds llama.cpp's tokenizer size limit.");
    }
    int32_t count = llama_tokenize(
        vocab, text.data(), static_cast<int32_t>(text.size()),
        nullptr, 0, true, true
    );
    if (count >= 0) {
        return {};
    }
    std::vector<llama_token> tokens(static_cast<size_t>(-count));
    count = llama_tokenize(
        vocab, text.data(), static_cast<int32_t>(text.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()), true, true
    );
    if (count < 0) {
        throw std::runtime_error("Could not tokenize the conversation.");
    }
    tokens.resize(static_cast<size_t>(count));
    return tokens;
}

std::string token_piece(const llama_vocab * vocab, llama_token token) {
    std::vector<char> buffer(256);
    int32_t count = llama_token_to_piece(
        vocab, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, false
    );
    if (count < 0) {
        buffer.resize(static_cast<size_t>(-count));
        count = llama_token_to_piece(
            vocab, token, buffer.data(), static_cast<int32_t>(buffer.size()), 0, false
        );
    }
    if (count < 0 || static_cast<size_t>(count) > buffer.size()) {
        throw std::runtime_error("Could not decode a generated token.");
    }
    return std::string(buffer.data(), static_cast<size_t>(count));
}

}  // namespace

extern "C" JNIEXPORT jstring JNICALL
Java_com_thenewoneson_newway_NativeLlama_loadModel(
    JNIEnv * env, jobject, jint file_descriptor, jint context_size, jint threads
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_model_locked();
    try {
        if (file_descriptor < 0) {
            throw std::invalid_argument("The selected model file descriptor is invalid.");
        }
        if (context_size < 256 || context_size > 32768) {
            throw std::invalid_argument("Context size must be between 256 and 32768 tokens.");
        }
        int owned_fd = dup(file_descriptor);
        if (owned_fd < 0) {
            throw std::runtime_error("Could not duplicate the selected model file descriptor.");
        }
        struct stat file_info {};
        if (fstat(owned_fd, &file_info) != 0 || !S_ISREG(file_info.st_mode)) {
            close(owned_fd);
            throw std::runtime_error(
                "Choose a local GGUF file from a document provider that exposes a seekable file."
            );
        }
        FILE * model_file = fdopen(owned_fd, "rb");
        if (model_file == nullptr) {
            close(owned_fd);
            throw std::runtime_error("Could not open the selected GGUF model.");
        }
        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = 0;
        llama_model * model = llama_model_load_from_file_ptr(model_file, model_params);
        if (model == nullptr) {
            std::fclose(model_file);
            throw std::runtime_error("llama.cpp could not load this GGUF model.");
        }
        llama_context_params context_params = llama_context_default_params();
        uint32_t trained_context = llama_model_n_ctx_train(model);
        uint32_t requested_context = static_cast<uint32_t>(context_size);
        g_context_size = trained_context > 0
            ? std::min(requested_context, trained_context)
            : requested_context;
        context_params.n_ctx = g_context_size;
        context_params.n_batch = std::min<uint32_t>(g_context_size, 512);
        context_params.n_ubatch = std::min<uint32_t>(context_params.n_batch, 128);
        context_params.n_threads = std::max(1, threads);
        context_params.n_threads_batch = std::max(1, threads);
        llama_context * context = llama_init_from_model(model, context_params);
        if (context == nullptr) {
            llama_model_free(model);
            std::fclose(model_file);
            throw std::runtime_error(
                "Could not allocate the model context. Try a smaller model or lower context size."
            );
        }
        g_model_file = model_file;
        g_model = model;
        g_context = context;
        return nullptr;
    } catch (const std::exception & error) {
        return env->NewStringUTF(error.what());
    }
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_thenewoneson_newway_NativeLlama_generate(
    JNIEnv * env, jobject, jstring user_message, jint max_tokens
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try {
        if (g_model == nullptr || g_context == nullptr) {
            throw std::runtime_error("Load a GGUF model before sending a message.");
        }
        if (max_tokens < 1 || max_tokens > 2048) {
            throw std::invalid_argument("Generation length must be between 1 and 2048 tokens.");
        }
        std::string message = java_string(env, user_message);
        if (message.empty()) {
            throw std::invalid_argument("Message cannot be empty.");
        }
        auto next_history = g_history;
        next_history.emplace_back("user", std::move(message));
        const std::string prompt = make_prompt(g_model, next_history);
        const llama_vocab * vocab = llama_model_get_vocab(g_model);
        std::vector<llama_token> prompt_tokens = tokenize(vocab, prompt);
        if (prompt_tokens.empty()) {
            throw std::runtime_error("The prompt produced no model tokens.");
        }
        if (prompt_tokens.size() + static_cast<size_t>(max_tokens) > g_context_size) {
            throw std::runtime_error(
                "Conversation is too long for the current context. Start a new chat or choose a larger context."
            );
        }

        const bool restored = !g_restored_prompt_tokens.empty();
        if (restored && g_restored_prompt_tokens != prompt_tokens) {
            g_restored_prompt_tokens.clear();
            g_prompt_state.clear();
            throw std::runtime_error("The restored HorizonKV KV state does not match this prompt.");
        }
        llama_batch batch{};
        if (!restored) {
            llama_memory_clear(llama_get_memory(g_context), true);
            batch = llama_batch_get_one(
                prompt_tokens.data(), static_cast<int32_t>(prompt_tokens.size())
            );
            if (llama_decode(g_context, batch) != 0) {
                throw std::runtime_error("llama.cpp failed while processing the prompt.");
            }
        }
        g_restored_prompt_tokens.clear();

        if (!restored) {
            g_prompt_state.clear();
            const size_t state_size = llama_state_get_size(g_context);
            if (state_size > 0 && state_size <= kMaxPersistedStateBytes) {
                std::vector<uint8_t> prompt_state(state_size);
                const size_t state_written = llama_state_get_data(
                    g_context, prompt_state.data(), prompt_state.size()
                );
                if (state_written != state_size) {
                    throw std::runtime_error("Could not serialize the prompt KV state.");
                }
                g_prompt_state = std::move(prompt_state);
            }
        }

        llama_sampler_chain_params sampler_params = llama_sampler_chain_default_params();
        std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)> sampler(
            llama_sampler_chain_init(sampler_params), llama_sampler_free
        );
        if (!sampler) {
            throw std::runtime_error("Could not initialize token sampling.");
        }
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(40));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(0.9f, 1));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(0.7f));
        const auto seed = static_cast<uint32_t>(
            std::chrono::steady_clock::now().time_since_epoch().count()
        );
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(seed));

        std::string answer;
        for (int token_index = 0; token_index < max_tokens; ++token_index) {
            const llama_token token = llama_sampler_sample(sampler.get(), g_context, -1);
            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }
            answer += token_piece(vocab, token);
            batch = llama_batch_get_one(const_cast<llama_token *>(&token), 1);
            if (llama_decode(g_context, batch) != 0) {
                throw std::runtime_error("llama.cpp failed while generating a response.");
            }
        }
        next_history.emplace_back("assistant", answer);
        g_history = std::move(next_history);
        return new_java_string(env, answer);
    } catch (const std::exception & error) {
        throw_java(env, error.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_thenewoneson_newway_NativeLlama_restorePromptState(
    JNIEnv * env, jobject, jintArray prompt_token_array, jbyteArray state_array
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try {
        if (g_model == nullptr || g_context == nullptr) {
            throw std::runtime_error("Load a GGUF model before restoring cached KV state.");
        }
        if (prompt_token_array == nullptr || state_array == nullptr) {
            throw std::invalid_argument("Prompt tokens and KV state cannot be null.");
        }
        const jsize token_count = env->GetArrayLength(prompt_token_array);
        const jsize state_size = env->GetArrayLength(state_array);
        if (token_count <= 0 || state_size <= 0 ||
            static_cast<size_t>(state_size) > kMaxPersistedStateBytes) {
            throw std::invalid_argument("Cached prompt KV state has an invalid size.");
        }

        std::vector<jint> java_tokens(static_cast<size_t>(token_count));
        env->GetIntArrayRegion(
            prompt_token_array, 0, token_count, java_tokens.data()
        );
        if (env->ExceptionCheck()) {
            return;
        }
        std::vector<llama_token> prompt_tokens;
        prompt_tokens.reserve(java_tokens.size());
        for (const jint token : java_tokens) {
            prompt_tokens.push_back(static_cast<llama_token>(token));
        }

        std::vector<uint8_t> state(static_cast<size_t>(state_size));
        env->GetByteArrayRegion(
            state_array, 0, state_size, reinterpret_cast<jbyte *>(state.data())
        );
        if (env->ExceptionCheck()) {
            return;
        }
        const size_t state_read = llama_state_set_data(
            g_context, state.data(), state.size()
        );
        if (state_read != state.size()) {
            llama_memory_clear(llama_get_memory(g_context), true);
            throw std::runtime_error("llama.cpp rejected the cached prompt KV state.");
        }
        g_prompt_state = std::move(state);
        g_restored_prompt_tokens = std::move(prompt_tokens);
    } catch (const std::exception & error) {
        throw_java(env, error.what());
    }
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_thenewoneson_newway_NativeLlama_snapshotPromptState(
    JNIEnv * env, jobject
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_prompt_state.empty()) {
        return env->NewByteArray(0);
    }
    if (g_prompt_state.size() > static_cast<size_t>(INT32_MAX)) {
        throw_java(env, "Prompt KV state exceeds Android's byte-array size limit.");
        return nullptr;
    }
    jbyteArray result = env->NewByteArray(static_cast<jsize>(g_prompt_state.size()));
    if (result == nullptr) {
        return nullptr;
    }
    env->SetByteArrayRegion(
        result,
        0,
        static_cast<jsize>(g_prompt_state.size()),
        reinterpret_cast<const jbyte *>(g_prompt_state.data())
    );
    return result;
}

extern "C" JNIEXPORT jintArray JNICALL
Java_com_thenewoneson_newway_NativeLlama_promptTokens(
    JNIEnv * env, jobject, jstring user_message
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try {
        if (g_model == nullptr) {
            throw std::runtime_error("Load a GGUF model before looking up cached KV state.");
        }
        auto next_history = g_history;
        next_history.emplace_back("user", java_string(env, user_message));
        const std::string prompt = make_prompt(g_model, next_history);
        const auto tokens = tokenize(llama_model_get_vocab(g_model), prompt);
        if (tokens.empty()) {
            throw std::runtime_error("The prompt produced no model tokens.");
        }
        if (tokens.size() > static_cast<size_t>(INT32_MAX)) {
            throw std::runtime_error("Prompt exceeds Android's token-array size limit.");
        }
        std::vector<jint> java_tokens;
        java_tokens.reserve(tokens.size());
        for (const llama_token token : tokens) {
            java_tokens.push_back(static_cast<jint>(token));
        }
        jintArray result = env->NewIntArray(static_cast<jsize>(java_tokens.size()));
        if (result == nullptr) {
            throw std::runtime_error("Could not allocate the prompt token array.");
        }
        env->SetIntArrayRegion(
            result, 0, static_cast<jsize>(java_tokens.size()), java_tokens.data()
        );
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        return result;
    } catch (const std::exception & error) {
        throw_java(env, error.what());
        return nullptr;
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_thenewoneson_newway_NativeLlama_resetChat(JNIEnv * env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_history.clear();
    g_restored_prompt_tokens.clear();
    g_prompt_state.clear();
    if (g_context != nullptr) {
        llama_memory_clear(llama_get_memory(g_context), true);
    }
}

extern "C" JNIEXPORT void JNICALL
Java_com_thenewoneson_newway_NativeLlama_releaseModel(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_model_locked();
}

extern "C" JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM *, void *) {
    llama_backend_init();
    return JNI_VERSION_1_6;
}

extern "C" JNIEXPORT void JNICALL JNI_OnUnload(JavaVM *, void *) {
    std::lock_guard<std::mutex> lock(g_mutex);
    release_model_locked();
    llama_backend_free();
}
