#include <algorithm>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <queue>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct CorpusRecord {
    int vector_row_id = -1;
    std::string chunk_id;
    std::string doc_id;
    std::string title;
    std::string source;
    std::string source_path;
    int paragraph_id = 0;
    int chunk_index = 0;
    std::string text;
    int char_count = 0;
};

struct QueryRecord {
    int vector_row_id = -1;
    std::string query_id;
    std::string text;
    int char_count = 0;
};

struct NpyArray {
    std::vector<float> data;
    std::size_t rows = 0;
    std::size_t cols = 0;
};

struct SearchHit {
    int rank = 0;
    float score = 0.0f;
    float distance = 0.0f;
    std::string chunk_id;
    std::string doc_id;
    std::string title;
    std::string source;
    std::string source_path;
    int paragraph_id = 0;
    int chunk_index = 0;
    std::string text;
};

struct SearchConfig {
    fs::path corpus_embeddings_path;
    fs::path corpus_metadata_path;
    fs::path query_embeddings_path;
    fs::path query_metadata_path;
    fs::path output_dir;
    std::string query_id;
    fs::path query_id_file;
    int top_k = 5;
};

struct BatchQueryStat {
    std::string query_id;
    double query_seconds = 0.0;
    fs::path result_file;
};

fs::path DefaultVectorStoreDir() {
    return fs::current_path() / "data" / "processed" / "medical_retrieval" / "vector_store";
}

fs::path DefaultOutputDir() {
    return fs::current_path() / "data" / "processed" / "medical_retrieval" / "retrieval_runs" / "brute_force";
}

struct HeapNode {
    float score = 0.0f;
    int index = -1;

    bool operator>(const HeapNode& other) const {
        if (score == other.score) {
            return index > other.index;
        }
        return score > other.score;
    }
};

std::string Trim(const std::string& s) {
    std::size_t left = 0;
    while (left < s.size() && std::isspace(static_cast<unsigned char>(s[left]))) {
        ++left;
    }
    std::size_t right = s.size();
    while (right > left && std::isspace(static_cast<unsigned char>(s[right - 1]))) {
        --right;
    }
    return s.substr(left, right - left);
}

std::size_t FindKeyStart(const std::string& line, const std::string& key) {
    const std::string pattern = "\"" + key + "\"";
    const std::size_t key_pos = line.find(pattern);
    if (key_pos == std::string::npos) {
        throw std::runtime_error("JSONL 缺少字段: " + key);
    }
    const std::size_t colon_pos = line.find(':', key_pos + pattern.size());
    if (colon_pos == std::string::npos) {
        throw std::runtime_error("JSONL 字段格式错误: " + key);
    }
    std::size_t value_pos = colon_pos + 1;
    while (value_pos < line.size() &&
           std::isspace(static_cast<unsigned char>(line[value_pos]))) {
        ++value_pos;
    }
    return value_pos;
}

std::string ParseJsonStringAt(const std::string& line, std::size_t pos) {
    if (pos >= line.size() || line[pos] != '"') {
        throw std::runtime_error("JSON 字符串起始位置错误");
    }

    std::string value;
    ++pos;
    while (pos < line.size()) {
        const char ch = line[pos];
        if (ch == '\\') {
            ++pos;
            if (pos >= line.size()) {
                break;
            }
            const char esc = line[pos];
            switch (esc) {
                case '"': value.push_back('"'); break;
                case '\\': value.push_back('\\'); break;
                case '/': value.push_back('/'); break;
                case 'b': value.push_back('\b'); break;
                case 'f': value.push_back('\f'); break;
                case 'n': value.push_back('\n'); break;
                case 'r': value.push_back('\r'); break;
                case 't': value.push_back('\t'); break;
                case 'u':
                    value += "\\u";
                    for (int i = 0; i < 4 && pos + 1 < line.size(); ++i) {
                        ++pos;
                        value.push_back(line[pos]);
                    }
                    break;
                default:
                    value.push_back(esc);
                    break;
            }
        } else if (ch == '"') {
            return value;
        } else {
            value.push_back(ch);
        }
        ++pos;
    }
    throw std::runtime_error("JSON 字符串未正常结束");
}

std::string ExtractStringField(const std::string& line, const std::string& key) {
    const std::size_t value_pos = FindKeyStart(line, key);
    return ParseJsonStringAt(line, value_pos);
}

int ExtractIntField(const std::string& line, const std::string& key) {
    const std::size_t value_pos = FindKeyStart(line, key);
    std::size_t end_pos = value_pos;
    while (end_pos < line.size() &&
           (std::isdigit(static_cast<unsigned char>(line[end_pos])) ||
            line[end_pos] == '-')) {
        ++end_pos;
    }
    return std::stoi(line.substr(value_pos, end_pos - value_pos));
}

std::string EscapeJson(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char ch : s) {
        switch (ch) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (ch < 0x20) {
                    std::ostringstream oss;
                    oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                        << static_cast<int>(ch);
                    out += oss.str();
                } else {
                    out.push_back(static_cast<char>(ch));
                }
                break;
        }
    }
    return out;
}

NpyArray LoadNpyFloat32(const fs::path& path) {
    std::ifstream fin(path, std::ios::binary);
    if (!fin) {
        throw std::runtime_error("无法打开向量文件: " + path.string());
    }

    char magic[6];
    fin.read(magic, 6);
    if (std::string(magic, 6) != "\x93NUMPY") {
        throw std::runtime_error("不是合法的 NPY 文件: " + path.string());
    }

    unsigned char major = 0;
    unsigned char minor = 0;
    fin.read(reinterpret_cast<char*>(&major), 1);
    fin.read(reinterpret_cast<char*>(&minor), 1);

    std::uint32_t header_len = 0;
    if (major == 1) {
        std::uint16_t len16 = 0;
        fin.read(reinterpret_cast<char*>(&len16), 2);
        header_len = len16;
    } else {
        fin.read(reinterpret_cast<char*>(&header_len), 4);
    }

    std::string header(header_len, '\0');
    fin.read(header.data(), static_cast<std::streamsize>(header_len));

    if (header.find("'descr': '<f4'") == std::string::npos &&
        header.find("\"descr\": \"<f4\"") == std::string::npos) {
        throw std::runtime_error("当前只支持 float32 小端 NPY 文件");
    }
    if (header.find("True") != std::string::npos &&
        header.find("fortran_order") != std::string::npos) {
        throw std::runtime_error("当前不支持 Fortran 顺序的 NPY 文件");
    }

    const std::size_t shape_pos = header.find("shape");
    const std::size_t left_paren = header.find('(', shape_pos);
    const std::size_t comma_pos = header.find(',', left_paren);
    const std::size_t right_paren = header.find(')', comma_pos);
    if (left_paren == std::string::npos || comma_pos == std::string::npos ||
        right_paren == std::string::npos) {
        throw std::runtime_error("无法解析 NPY 形状信息");
    }

    const std::size_t rows = static_cast<std::size_t>(
        std::stoull(Trim(header.substr(left_paren + 1, comma_pos - left_paren - 1))));
    const std::size_t cols = static_cast<std::size_t>(
        std::stoull(Trim(header.substr(comma_pos + 1, right_paren - comma_pos - 1))));

    std::vector<float> data(rows * cols);
    fin.read(reinterpret_cast<char*>(data.data()),
             static_cast<std::streamsize>(data.size() * sizeof(float)));
    if (!fin) {
        throw std::runtime_error("读取 NPY 数据区失败: " + path.string());
    }

    return {std::move(data), rows, cols};
}

std::vector<CorpusRecord> LoadCorpusMetadata(const fs::path& path) {
    std::ifstream fin(path);
    if (!fin) {
        throw std::runtime_error("无法打开语料元数据文件: " + path.string());
    }

    std::vector<CorpusRecord> records;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) {
            continue;
        }
        CorpusRecord record;
        record.vector_row_id = ExtractIntField(line, "vector_row_id");
        record.chunk_id = ExtractStringField(line, "chunk_id");
        record.doc_id = ExtractStringField(line, "doc_id");
        record.title = ExtractStringField(line, "title");
        record.source = ExtractStringField(line, "source");
        record.source_path = ExtractStringField(line, "source_path");
        record.paragraph_id = ExtractIntField(line, "paragraph_id");
        record.chunk_index = ExtractIntField(line, "chunk_index");
        record.text = ExtractStringField(line, "text");
        record.char_count = ExtractIntField(line, "char_count");
        records.push_back(std::move(record));
    }
    return records;
}

std::vector<QueryRecord> LoadQueryMetadata(const fs::path& path) {
    std::ifstream fin(path);
    if (!fin) {
        throw std::runtime_error("无法打开 query 元数据文件: " + path.string());
    }

    std::vector<QueryRecord> records;
    std::string line;
    while (std::getline(fin, line)) {
        if (line.empty()) {
            continue;
        }
        QueryRecord record;
        record.vector_row_id = ExtractIntField(line, "vector_row_id");
        record.query_id = ExtractStringField(line, "query_id");
        record.text = ExtractStringField(line, "text");
        record.char_count = ExtractIntField(line, "char_count");
        records.push_back(std::move(record));
    }
    return records;
}

std::vector<std::string> LoadQueryIdList(const fs::path& path) {
    std::ifstream fin(path);
    if (!fin) {
        throw std::runtime_error("无法打开 query_id 列表文件: " + path.string());
    }

    std::vector<std::string> query_ids;
    std::string line;
    while (std::getline(fin, line)) {
        std::string query_id = Trim(line);
        if (query_id.size() >= 3 &&
            static_cast<unsigned char>(query_id[0]) == 0xEF &&
            static_cast<unsigned char>(query_id[1]) == 0xBB &&
            static_cast<unsigned char>(query_id[2]) == 0xBF) {
            query_id = query_id.substr(3);
        }
        if (query_id.empty()) {
            continue;
        }
        query_ids.push_back(query_id);
    }
    if (query_ids.empty()) {
        throw std::runtime_error("query_id 列表为空: " + path.string());
    }
    return query_ids;
}

SearchConfig ParseArgs(int argc, char* argv[]) {
    SearchConfig config;
    const fs::path vector_store_dir = DefaultVectorStoreDir();
    config.corpus_embeddings_path = vector_store_dir / "corpus_embeddings.npy";
    config.corpus_metadata_path = vector_store_dir / "corpus_metadata.jsonl";
    config.query_embeddings_path = vector_store_dir / "query_embeddings.npy";
    config.query_metadata_path = vector_store_dir / "query_metadata.jsonl";
    config.output_dir = DefaultOutputDir();

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("参数缺少取值: " + flag);
            }
            return argv[++i];
        };

        if (arg == "--corpus-embeddings") {
            config.corpus_embeddings_path = require_value(arg);
        } else if (arg == "--corpus-metadata") {
            config.corpus_metadata_path = require_value(arg);
        } else if (arg == "--query-embeddings") {
            config.query_embeddings_path = require_value(arg);
        } else if (arg == "--query-metadata") {
            config.query_metadata_path = require_value(arg);
        } else if (arg == "--output-dir") {
            config.output_dir = require_value(arg);
        } else if (arg == "--query-id") {
            config.query_id = require_value(arg);
        } else if (arg == "--query-id-file") {
            config.query_id_file = require_value(arg);
        } else if (arg == "--top-k") {
            config.top_k = std::stoi(require_value(arg));
        } else if (arg == "--help" || arg == "-h") {
            std::cout
                << "用法:\n"
                << "  bruteforce_search.exe --query-id 1 --top-k 5\n"
                << "  bruteforce_search.exe --query-id-file query_ids.txt --top-k 10\n\n"
                << "可选参数:\n"
                << "  --corpus-embeddings <path>\n"
                << "  --corpus-metadata <path>\n"
                << "  --query-embeddings <path>\n"
                << "  --query-metadata <path>\n"
                << "  --output-dir <path>\n"
                << "  --query-id <id>\n"
                << "  --query-id-file <path>\n"
                << "  --top-k <k>\n";
            std::exit(0);
        } else {
            throw std::runtime_error("未知参数: " + arg);
        }
    }

    if (config.query_id.empty() && config.query_id_file.empty()) {
        throw std::runtime_error("必须提供 --query-id 或 --query-id-file");
    }
    if (config.top_k <= 0) {
        throw std::runtime_error("top-k 必须大于 0");
    }
    return config;
}

const QueryRecord& FindQueryById(
    const std::vector<QueryRecord>& queries,
    const std::string& query_id
) {
    for (const auto& query : queries) {
        if (query.query_id == query_id) {
            return query;
        }
    }
    throw std::runtime_error("未找到 query_id=" + query_id);
}

std::vector<SearchHit> RunBruteForce(
    const NpyArray& corpus_embeddings,
    const std::vector<CorpusRecord>& corpus_metadata,
    const NpyArray& query_embeddings,
    const QueryRecord& query,
    int top_k,
    double& elapsed_seconds
) {
    if (static_cast<std::size_t>(query.vector_row_id) >= query_embeddings.rows) {
        throw std::runtime_error("query 的 vector_row_id 越界");
    }

    const float* query_ptr =
        query_embeddings.data.data() + static_cast<std::size_t>(query.vector_row_id) * query_embeddings.cols;

    std::priority_queue<HeapNode, std::vector<HeapNode>, std::greater<HeapNode>> heap;

    const auto start = std::chrono::high_resolution_clock::now();
    for (std::size_t i = 0; i < corpus_embeddings.rows; ++i) {
        const float* doc_ptr = corpus_embeddings.data.data() + i * corpus_embeddings.cols;
        float score = 0.0f;
        for (std::size_t j = 0; j < corpus_embeddings.cols; ++j) {
            score += query_ptr[j] * doc_ptr[j];
        }

        if (static_cast<int>(heap.size()) < top_k) {
            heap.push({score, static_cast<int>(i)});
        } else if (score > heap.top().score) {
            heap.pop();
            heap.push({score, static_cast<int>(i)});
        }
    }
    const auto end = std::chrono::high_resolution_clock::now();
    elapsed_seconds =
        std::chrono::duration<double>(end - start).count();

    std::vector<HeapNode> sorted_nodes;
    while (!heap.empty()) {
        sorted_nodes.push_back(heap.top());
        heap.pop();
    }
    std::sort(sorted_nodes.begin(), sorted_nodes.end(),
              [](const HeapNode& a, const HeapNode& b) {
                  if (a.score == b.score) {
                      return a.index < b.index;
                  }
                  return a.score > b.score;
              });

    std::vector<SearchHit> hits;
    hits.reserve(sorted_nodes.size());
    for (std::size_t rank = 0; rank < sorted_nodes.size(); ++rank) {
        const auto& node = sorted_nodes[rank];
        const auto& metadata = corpus_metadata[static_cast<std::size_t>(node.index)];
        hits.push_back(SearchHit{
            static_cast<int>(rank + 1),
            node.score,
            1.0f - node.score,
            metadata.chunk_id,
            metadata.doc_id,
            metadata.title,
            metadata.source,
            metadata.source_path,
            metadata.paragraph_id,
            metadata.chunk_index,
            metadata.text
        });
    }
    return hits;
}

fs::path WriteResultJson(
    const SearchConfig& config,
    const QueryRecord& query,
    const std::vector<SearchHit>& hits,
    double query_seconds
) {
    fs::create_directories(config.output_dir);
    const fs::path output_path =
        config.output_dir / ("query_" + query.query_id + "_top" +
                             std::to_string(config.top_k) + ".json");

    std::ofstream fout(output_path);
    if (!fout) {
        throw std::runtime_error("无法写入结果文件: " + output_path.string());
    }

    fout << "{\n";
    fout << "  \"method\": \"brute_force\",\n";
    fout << "  \"query_id\": \"" << EscapeJson(query.query_id) << "\",\n";
    fout << "  \"query_text\": \"" << EscapeJson(query.text) << "\",\n";
    fout << "  \"top_k\": " << config.top_k << ",\n";
    fout << "  \"space\": \"cosine\",\n";
    fout << "  \"method_params\": {},\n";
    fout << "  \"build_seconds\": 0.0,\n";
    fout << std::fixed << std::setprecision(6);
    fout << "  \"query_seconds\": " << query_seconds << ",\n";
    fout << "  \"hit_count\": " << hits.size() << ",\n";
    fout << "  \"hits\": [\n";
    for (std::size_t i = 0; i < hits.size(); ++i) {
        const auto& hit = hits[i];
        fout << "    {\n";
        fout << "      \"rank\": " << hit.rank << ",\n";
        fout << "      \"score\": " << hit.score << ",\n";
        fout << "      \"distance\": " << hit.distance << ",\n";
        fout << "      \"chunk_id\": \"" << EscapeJson(hit.chunk_id) << "\",\n";
        fout << "      \"doc_id\": \"" << EscapeJson(hit.doc_id) << "\",\n";
        fout << "      \"title\": \"" << EscapeJson(hit.title) << "\",\n";
        fout << "      \"source\": \"" << EscapeJson(hit.source) << "\",\n";
        fout << "      \"source_path\": \"" << EscapeJson(hit.source_path) << "\",\n";
        fout << "      \"paragraph_id\": " << hit.paragraph_id << ",\n";
        fout << "      \"chunk_index\": " << hit.chunk_index << ",\n";
        fout << "      \"text\": \"" << EscapeJson(hit.text) << "\"\n";
        fout << "    }";
        if (i + 1 != hits.size()) {
            fout << ",";
        }
        fout << "\n";
    }
    fout << "  ]\n";
    fout << "}\n";

    return output_path;
}

void WriteBatchSummary(
    const SearchConfig& config,
    const std::vector<BatchQueryStat>& batch_stats
) {
    if (batch_stats.empty()) {
        return;
    }

    double total_query_seconds = 0.0;
    for (const auto& item : batch_stats) {
        total_query_seconds += item.query_seconds;
    }
    const double avg_query_seconds =
        total_query_seconds / static_cast<double>(batch_stats.size());

    const fs::path summary_path =
        config.output_dir / ("batch_summary_top" + std::to_string(config.top_k) + ".json");
    std::ofstream fout(summary_path);
    if (!fout) {
        throw std::runtime_error("无法写入批量结果文件: " + summary_path.string());
    }

    fout << "{\n";
    fout << "  \"method\": \"brute_force\",\n";
    fout << "  \"query_count\": " << batch_stats.size() << ",\n";
    fout << "  \"top_k\": " << config.top_k << ",\n";
    fout << "  \"build_seconds\": 0.0,\n";
    fout << std::fixed << std::setprecision(6);
    fout << "  \"avg_query_seconds\": " << avg_query_seconds << ",\n";
    fout << "  \"queries\": [\n";
    for (std::size_t i = 0; i < batch_stats.size(); ++i) {
        const auto& item = batch_stats[i];
        fout << "    {\n";
        fout << "      \"query_id\": \"" << EscapeJson(item.query_id) << "\",\n";
        fout << "      \"query_seconds\": " << item.query_seconds << ",\n";
        fout << "      \"result_file\": \"" << EscapeJson(item.result_file.string()) << "\"\n";
        fout << "    }";
        if (i + 1 != batch_stats.size()) {
            fout << ",";
        }
        fout << "\n";
    }
    fout << "  ]\n";
    fout << "}\n";
}

int main(int argc, char* argv[]) {
    try {
        const SearchConfig config = ParseArgs(argc, argv);

        std::cout << "[1/4] 读取语料向量...\n";
        const NpyArray corpus_embeddings = LoadNpyFloat32(config.corpus_embeddings_path);
        std::cout << "      语料矩阵形状: (" << corpus_embeddings.rows
                  << ", " << corpus_embeddings.cols << ")\n";

        std::cout << "[2/4] 读取 query 向量...\n";
        const NpyArray query_embeddings = LoadNpyFloat32(config.query_embeddings_path);
        std::cout << "      query 矩阵形状: (" << query_embeddings.rows
                  << ", " << query_embeddings.cols << ")\n";

        if (corpus_embeddings.cols != query_embeddings.cols) {
            throw std::runtime_error("语料向量维度与 query 向量维度不一致");
        }

        std::cout << "[3/4] 读取元数据...\n";
        const auto corpus_metadata = LoadCorpusMetadata(config.corpus_metadata_path);
        const auto query_metadata = LoadQueryMetadata(config.query_metadata_path);

        if (corpus_metadata.size() != corpus_embeddings.rows) {
            throw std::runtime_error("语料元数据数量与语料向量数量不一致");
        }
        if (query_metadata.size() != query_embeddings.rows) {
            throw std::runtime_error("query 元数据数量与 query 向量数量不一致");
        }

        std::cout << "[4/4] 运行 brute-force 检索...\n";
        std::vector<std::string> query_ids;
        if (!config.query_id_file.empty()) {
            query_ids = LoadQueryIdList(config.query_id_file);
        } else {
            query_ids.push_back(config.query_id);
        }

        std::vector<BatchQueryStat> batch_stats;
        batch_stats.reserve(query_ids.size());
        for (std::size_t i = 0; i < query_ids.size(); ++i) {
            const QueryRecord& query = FindQueryById(query_metadata, query_ids[i]);
            double query_seconds = 0.0;
            const auto hits = RunBruteForce(
                corpus_embeddings,
                corpus_metadata,
                query_embeddings,
                query,
                config.top_k,
                query_seconds
            );

            const fs::path result_path = WriteResultJson(config, query, hits, query_seconds);
            batch_stats.push_back(BatchQueryStat{query.query_id, query_seconds, result_path});

            std::cout << std::fixed << std::setprecision(6);
            std::cout << "[query] " << (i + 1) << "/" << query_ids.size()
                      << " id=" << query.query_id
                      << " query_seconds=" << query_seconds << "\n";

            if (config.query_id_file.empty()) {
                std::cout << "query_text: " << query.text << "\n";
                std::cout << "top_k: " << config.top_k << "\n";
                for (const auto& hit : hits) {
                    std::cout << "#" << hit.rank
                              << " score=" << hit.score
                              << " doc_id=" << hit.doc_id
                              << " title=" << hit.title << "\n";
                }
            }
        }

        if (!config.query_id_file.empty()) {
            WriteBatchSummary(config, batch_stats);
        }
    } catch (const std::exception& ex) {
        std::cerr << "错误: " << ex.what() << "\n";
        return 1;
    }

    return 0;
}
