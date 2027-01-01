#include <jni.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <errno.h>
#include <fcntl.h>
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
std::string g_cache_dir;
uint32_t g_cache_page_tokens = 2048;
std::array<uint8_t, 32> g_cache_root{};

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

std::array<uint32_t, 64> sha256_k() {
    return {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
        0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
        0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
        0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
        0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
        0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
        0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
        0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
    };
}

uint32_t rotr32(uint32_t value, uint32_t bits) {
    return (value >> bits) | (value << (32u - bits));
}

std::array<uint8_t, 32> sha256(const uint8_t * data, size_t size) {
    std::array<uint32_t, 8> h = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    const auto k = sha256_k();
    size_t padded_size = size + 1;
    while ((padded_size % 64) != 56) {
        ++padded_size;
    }
    padded_size += 8;
    std::vector<uint8_t> padded(padded_size, 0);
    if (size > 0) {
        std::memcpy(padded.data(), data, size);
    }
    padded[size] = 0x80;
    uint64_t bit_size = static_cast<uint64_t>(size) * 8u;
    for (size_t i = 0; i < 8; ++i) {
        padded[padded_size - 1 - i] =
            static_cast<uint8_t>((bit_size >> (i * 8u)) & 0xffu);
    }
    for (size_t chunk = 0; chunk < padded_size; chunk += 64) {
        std::array<uint32_t, 64> w{};
        for (size_t i = 0; i < 16; ++i) {
            size_t offset = chunk + i * 4;
            w[i] = (static_cast<uint32_t>(padded[offset]) << 24) |
                (static_cast<uint32_t>(padded[offset + 1]) << 16) |
                (static_cast<uint32_t>(padded[offset + 2]) << 8) |
                static_cast<uint32_t>(padded[offset + 3]);
        }
        for (size_t i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (size_t i = 0; i < 64; ++i) {
            uint32_t s1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t temp1 = hh + s1 + ch + k[i] + w[i];
            uint32_t s0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t temp2 = s0 + maj;
            hh = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    std::array<uint8_t, 32> out{};
    for (size_t i = 0; i < 8; ++i) {
        out[i * 4] = static_cast<uint8_t>((h[i] >> 24) & 0xffu);
        out[i * 4 + 1] = static_cast<uint8_t>((h[i] >> 16) & 0xffu);
        out[i * 4 + 2] = static_cast<uint8_t>((h[i] >> 8) & 0xffu);
        out[i * 4 + 3] = static_cast<uint8_t>(h[i] & 0xffu);
    }
    return out;
}

std::array<uint8_t, 32> sha256(const std::string & value) {
    return sha256(
        reinterpret_cast<const uint8_t *>(value.data()),
        value.size()
    );
}

void write_le32(uint8_t * dst, uint32_t value) {
    dst[0] = static_cast<uint8_t>(value);
    dst[1] = static_cast<uint8_t>(value >> 8);
    dst[2] = static_cast<uint8_t>(value >> 16);
    dst[3] = static_cast<uint8_t>(value >> 24);
}

void write_le64(uint8_t * dst, uint64_t value) {
    for (size_t i = 0; i < 8; ++i) {
        dst[i] = static_cast<uint8_t>((value >> (i * 8u)) & 0xffu);
    }
}

std::array<uint8_t, 32> cache_chain_key(
    const std::array<uint8_t, 32> & parent,
    const std::vector<llama_token> & tokens
) {
    std::vector<uint8_t> input;
    static const uint8_t domain[] =
        {'h','k','v','-','r','a','d','i','x','-','n','o','d','e','-','v','1',0};
    input.insert(input.end(), domain, domain + sizeof(domain));
    input.insert(input.end(), parent.begin(), parent.end());
    uint8_t count[4];
    write_le32(count, static_cast<uint32_t>(tokens.size()));
    input.insert(input.end(), count, count + 4);
    for (const llama_token token : tokens) {
        uint8_t encoded[4];
        write_le32(encoded, static_cast<uint32_t>(token));
        input.insert(input.end(), encoded, encoded + 4);
    }
    return sha256(input.data(), input.size());
}

std::string cache_hex(const std::array<uint8_t, 32> & key) {
    static constexpr char digits[] = "0123456789abcdef";
    std::string out;
    out.reserve(64);
    for (uint8_t byte : key) {
        out.push_back(digits[(byte >> 4) & 0xf]);
        out.push_back(digits[byte & 0xf]);
    }
    return out;
}

bool ensure_directory(const std::string & path) {
    if (path.empty()) {
        return false;
    }
    if (mkdir(path.c_str(), 0700) == 0) {
        return true;
    }
    return errno == EEXIST;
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
Java_com_thenewoneson_newway_NativeLlama_openCache(
    JNIEnv * env, jobject, jstring cache_dir, jstring model_identity,
    jstring abi, jint page_tokens
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    try {
        if (page_tokens < 1 || page_tokens > 32768) {
            throw std::invalid_argument("Radix cache page size is out of range.");
        }
        g_cache_dir = java_string(env, cache_dir);
        const std::string model_identity_text = java_string(env, model_identity);
        const std::string abi_text = java_string(env, abi);
        if (g_cache_dir.empty() || model_identity_text.empty()) {
            throw std::invalid_argument("Cache path and model identity cannot be empty.");
        }
        ensure_directory(g_cache_dir);
        ensure_directory(g_cache_dir + "/nodes");
        g_cache_page_tokens = static_cast<uint32_t>(page_tokens);

        const auto model_fingerprint = sha256(model_identity_text);
        const std::string schema =
            "{\"abi\":\"" + abi_text +
            "\",\"cache_kind\":\"llama-context-state-v1\",\"runtime\":\"newway-android\"}";
        const auto schema_hash = sha256(schema);

        std::vector<uint8_t> root_input;
        static const uint8_t root_domain[] =
            {'h','k','v','-','r','a','d','i','x','-','v','1',0};
        root_input.insert(root_input.end(), root_domain, root_domain + sizeof(root_domain));
        uint8_t format_and_page[8];
        write_le32(format_and_page, 1);
        write_le32(format_and_page + 4, g_cache_page_tokens);
        root_input.insert(root_input.end(), format_and_page, format_and_page + 8);
        root_input.insert(root_input.end(), model_fingerprint.begin(), model_fingerprint.end());
        root_input.insert(root_input.end(), schema_hash.begin(), schema_hash.end());
        g_cache_root = sha256(root_input.data(), root_input.size());
        return nullptr;
    } catch (const std::exception & error) {
        return env->NewStringUTF(error.what());
    }
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_thenewoneson_newway_NativeLlama_lookupCachedState(
    JNIEnv * env, jobject, jintArray prompt_token_array
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_cache_dir.empty() || prompt_token_array == nullptr) {
        return nullptr;
    }
    try {
        const jsize count = env->GetArrayLength(prompt_token_array);
        if (count <= 0 || count > static_cast<jsize>(g_cache_page_tokens)) {
            return nullptr;
        }
        std::vector<jint> java_tokens(static_cast<size_t>(count));
        env->GetIntArrayRegion(prompt_token_array, 0, count, java_tokens.data());
        if (env->ExceptionCheck()) {
            return nullptr;
        }
        std::vector<llama_token> tokens;
        tokens.reserve(java_tokens.size());
        for (jint token : java_tokens) {
            tokens.push_back(static_cast<llama_token>(token));
        }
        const auto node_key = cache_chain_key(g_cache_root, tokens);
        const std::string path =
            g_cache_dir + "/nodes/" + cache_hex(node_key) + ".hkvnode";
        std::ifstream file(path, std::ios::binary);
        if (!file) {
            return nullptr;
        }
        file.seekg(0, std::ios::end);
        const std::streamoff length = file.tellg();
        file.seekg(0, std::ios::beg);
        if (length < 160) {
            return nullptr;
        }
        std::vector<uint8_t> record(static_cast<size_t>(length));
        file.read(reinterpret_cast<char *>(record.data()), length);
        if (!file) {
            return nullptr;
        }
        if (length < 160 || record[0] != 'H' || record[1] != 'K' ||
            record[2] != 'V' || record[3] != 'R') {
            return nullptr;
        }
        uint64_t kv_len;
        std::memcpy(&kv_len, record.data() + 32, sizeof(kv_len));
        if (kv_len > kMaxPersistedStateBytes ||
            static_cast<size_t>(length) != 160u + kv_len) {
            return nullptr;
        }
        const auto actual_sha = sha256(record.data() + 160, static_cast<size_t>(kv_len));
        if (!std::equal(actual_sha.begin(), actual_sha.end(), record.begin() + 128)) {
            return nullptr;
        }
        jbyteArray result = env->NewByteArray(static_cast<jsize>(kv_len));
        if (result == nullptr) {
            return nullptr;
        }
        env->SetByteArrayRegion(
            result, 0, static_cast<jsize>(kv_len),
            reinterpret_cast<const jbyte *>(record.data() + 160)
        );
        return result;
    } catch (...) {
        return nullptr;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_thenewoneson_newway_NativeLlama_storeCachedState(
    JNIEnv * env, jobject, jintArray prompt_token_array, jbyteArray state_array
) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_cache_dir.empty() || prompt_token_array == nullptr || state_array == nullptr) {
        return JNI_FALSE;
    }
    try {
        const jsize token_count = env->GetArrayLength(prompt_token_array);
        const jsize state_size = env->GetArrayLength(state_array);
        if (token_count <= 0 || token_count > static_cast<jsize>(g_cache_page_tokens) ||
            state_size <= 0 || state_size > static_cast<jsize>(kMaxPersistedStateBytes)) {
            return JNI_FALSE;
        }
        std::vector<jint> java_tokens(static_cast<size_t>(token_count));
        env->GetIntArrayRegion(prompt_token_array, 0, token_count, java_tokens.data());
        if (env->ExceptionCheck()) {
            return JNI_FALSE;
        }
        std::vector<llama_token> tokens;
        tokens.reserve(java_tokens.size());
        for (jint token : java_tokens) {
            tokens.push_back(static_cast<llama_token>(token));
        }
        std::vector<uint8_t> state(static_cast<size_t>(state_size));
        env->GetByteArrayRegion(
            state_array, 0, state_size, reinterpret_cast<jbyte *>(state.data())
        );
        if (env->ExceptionCheck()) {
            return JNI_FALSE;
        }
        const auto node_key = cache_chain_key(g_cache_root, tokens);
        std::array<uint8_t, 160> header{};
        std::memcpy(header.data(), "HKVR", 4);
        write_le32(header.data() + 4, 1);
        write_le32(header.data() + 8, g_cache_page_tokens);
        write_le32(header.data() + 12, static_cast<uint32_t>(tokens.size()));
        write_le32(header.data() + 16, 0);
        write_le32(header.data() + 20, 1);
        write_le64(header.data() + 24, static_cast<uint64_t>(tokens.size()));
        write_le64(header.data() + 32, static_cast<uint64_t>(state.size()));
        write_le64(header.data() + 40, 0);
        write_le64(header.data() + 48, 0);
        write_le64(header.data() + 56, 0);
        std::memcpy(header.data() + 64, node_key.data(), 32);
        std::memcpy(header.data() + 96, g_cache_root.data(), 32);
        const auto payload_sha = sha256(state.data(), state.size());
        std::memcpy(header.data() + 128, payload_sha.data(), 32);

        const std::string final_path =
            g_cache_dir + "/nodes/" + cache_hex(node_key) + ".hkvnode";
        const std::string temp_path = final_path + ".tmp";
        std::ofstream file(temp_path, std::ios::binary | std::ios::trunc);
        if (!file) {
            return JNI_FALSE;
        }
        file.write(reinterpret_cast<const char *>(header.data()), header.size());
        file.write(reinterpret_cast<const char *>(state.data()), state.size());
        file.flush();
        if (!file) {
            std::remove(temp_path.c_str());
            return JNI_FALSE;
        }
        file.close();
        if (rename(temp_path.c_str(), final_path.c_str()) != 0) {
            std::remove(temp_path.c_str());
            return JNI_FALSE;
        }
        return JNI_TRUE;
    } catch (...) {
        return JNI_FALSE;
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
