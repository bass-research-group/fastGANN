#pragma once
// Params of the public API as config tables: the names of its enums, reading load_params files and writing the
// tables of build_index's manifest, and the checks of settings that must work together. Host-only.

#include <string>

#include "fastgann/fastgann.hpp"
#include "io/config_file.hpp"

namespace fastgann {

/** @brief Read a document's tables over the defaults; throws std::invalid_argument naming the line. */
Params params_from(const config::Document& doc);

/** @brief The settings of a build_index file as a manifest table: graph, codebook or cache rank. */
std::map<std::string, config::Value> graph_table(const GraphParams& params);
std::map<std::string, config::Value> codebook_table(const CodebookParams& params);
std::map<std::string, config::Value> rank_table(const CacheRankParams& params);

/** @brief Read a manifest's cache rank table back into its params. */
CacheRankParams rank_params(const config::Document& doc, const std::string& table);

/** @brief The config name of a layout or data type, as the manifest writes it. */
std::string layout_name(CodeLayout layout);
std::string type_name(DataType type);
DataType type_value(const config::Document& doc, const std::string& table, const std::string& key);

/** @brief Throw std::invalid_argument when the device, codes and graph of params do not work together. */
void check_index(const Params& params);

/** @brief The GpuLoadParams of params.index, with params.codebook for a codebook built at load. */
GpuLoadParams gpu_load_params(const Params& params);

}  // namespace fastgann
