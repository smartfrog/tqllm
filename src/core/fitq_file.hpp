#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tqllm::os { class MappedFile; }

namespace tqllm::fitq {

using Bytes = std::span<const uint8_t>;

struct Record {
    std::string name, kind, code, role, dtype, effort;
    std::vector<size_t> shape;
    int64_t layer = -1;
    // These are also the identity defaults for kinds without rotation.
    size_t rot_in = 1, rot_out = 1;
    std::optional<std::string> sign_in;
    float unit = 1, centre = 128;
    size_t block = 1; // signs only; shape[0] is n
    std::map<std::string, Bytes, std::less<>> parts;

    // Immutable views into the file mapping; valid for the lifetime of the File.
    Bytes part(std::string_view key) const;
};

struct SourceFile {
    uint64_t bytes;
    std::string sha256;
};

struct OpenOptions {
    // Full scan: compare every tensor SHA-256 and validate encoded payload values.
    // Cheap open checks header integrity and layout; row and sign decoders check values they use.
    bool verify_payload = false;
    // By default every record is needed. Return false to skip an unknown record by name.
    // The layout and hash index still include skipped records; a referenced sign vector is needed.
    std::function<bool(std::string_view)> needs_record = {};
};

// FITQ 1.x container reader (known record definitions from 1.0).
// Opens a .fitq file or finds exactly one in the given folder. Errors name the offending field.
// The mapped file must remain unchanged while open. JSON nesting is bounded to 512 levels.
class File {
public:
    explicit File(const std::filesystem::path & path, OpenOptions options = {});
    ~File();
    File(const File &) = delete;
    File & operator=(const File &) = delete;

    const std::filesystem::path & path() const { return path_; }
    size_t size() const;
    const auto & records() const { return records_; } // includes signs
    const Record & record(std::string_view name) const;
    const auto & skipped_records() const { return skipped_; } // unknown names and refusal reasons
    const auto & names() const { return names_; } // explicit meta.names fields
    const std::string & weights_sha256() const { return weights_sha256_; }
    const auto & source_files() const { return source_files_; }

    // Read a listed sidecar and return the very bytes checked against its size and SHA-256.
    std::string read_source_file(std::string_view name) const;

private:
    std::filesystem::path path_;
    std::unique_ptr<os::MappedFile> mapping_;
    std::map<std::string, Record, std::less<>> records_;
    std::map<std::string, std::string, std::less<>> names_, skipped_;
    std::map<std::string, SourceFile, std::less<>> source_files_;
    std::string weights_sha256_;
};

} // namespace tqllm::fitq
