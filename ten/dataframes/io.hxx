#ifndef TEN_DATAFRAMES_IO_HXX
#define TEN_DATAFRAMES_IO_HXX

#include <charconv>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <system_error>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <ten/dataframes/dataframe.hxx>

namespace ten {

struct csv_options {
  char sep = ',';
  bool index = true;
  bool header = true;
  std::string index_name = "index";
};

namespace csv_detail {

// CSV parsing
inline bool parse_record(const std::string &line, char sep,
                         std::vector<std::string> &fields) {
  fields.clear();

  std::string field;
  bool quoted = false;
  bool quote_closed = false;

  for (std::size_t i = 0; i < line.size(); ++i) {
    const char c = line[i];

    if (quoted) {
      if (c == '"') {
        if (i + 1 < line.size() && line[i + 1] == '"') {
          field.push_back('"');
          ++i;
        } else {
          quoted = false;
          quote_closed = true;
        }
      } else {
        field.push_back(c);
      }
      continue;
    }

    if (quote_closed) {
      if (c == sep) {
        fields.push_back(std::move(field));
        field.clear();
        quote_closed = false;
      } else {
        return false;
      }
      continue;
    }
    if (c == sep) {
      fields.push_back(std::move(field));
      field.clear();
    } else if (c == '"') {
      if (!field.empty())
        return false;

      quoted = true;
    } else {
      field.push_back(c);
    }
  }

  if (quoted)
    return false;

  fields.push_back(std::move(field));
  return true;
}

// Read records, including quoted fields containing newlines.
inline bool read_records(std::istream &stream, char sep,
                         std::vector<std::vector<std::string>> &records) {
  records.clear();

  std::string record;
  std::string field;
  std::vector<std::string> fields;

  bool quoted = false;
  bool quote_closed = false;
  bool record_started = false;

  char c;

  while (stream.get(c)) {
    record_started = true;

    if (quoted) {
      if (c == '"') {
        if (stream.peek() == '"') {
          stream.get(c);
          field.push_back('"');
        } else {
          quoted = false;
          quote_closed = true;
        }
      } else {
        field.push_back(c);
      }
      continue;
    }

    if (quote_closed) {
      if (c == sep) {
        fields.push_back(std::move(field));
        field.clear();
        quote_closed = false;
      } else if (c == '\n') {
        fields.push_back(std::move(field));
        field.clear();
        records.push_back(std::move(fields));
        fields.clear();
        quote_closed = false;
        record_started = false;
      } else if (c == '\r') {
        if (stream.peek() == '\n')
          stream.get(c);

        fields.push_back(std::move(field));
        field.clear();
        records.push_back(std::move(fields));
        fields.clear();
        quote_closed = false;
        record_started = false;
      } else {
        return false;
      }
      continue;
    }

    if (c == sep) {
      fields.push_back(std::move(field));
      field.clear();
    } else if (c == '"') {
      if (!field.empty())
        return false;

      quoted = true;
    } else if (c == '\n') {
      fields.push_back(std::move(field));
      field.clear();
      records.push_back(std::move(fields));
      fields.clear();
      record_started = false;
    } else if (c == '\r') {
      if (stream.peek() == '\n')
        stream.get(c);

      fields.push_back(std::move(field));
      field.clear();
      records.push_back(std::move(fields));
      fields.clear();
      record_started = false;
    } else {
      field.push_back(c);
    }
  }

  if (quoted)
    return false;

  if (record_started || !field.empty() || !fields.empty()) {
    fields.push_back(std::move(field));
    records.push_back(std::move(fields));
  }
  // Remove UTF-8 BOM from the first field.
  if (!records.empty() && !records.front().empty()) {
    auto &first = records.front().front();

    if (first.size() >= 3 && static_cast<unsigned char>(first[0]) == 0xEF &&
        static_cast<unsigned char>(first[1]) == 0xBB &&
        static_cast<unsigned char>(first[2]) == 0xBF) {
      first.erase(0, 3);
    }
  }

  return true;
}

// Type inference and conversion
inline bool parse_bool(const std::string &value, bool &result) {
  if (value == "true" || value == "TRUE" || value == "True" || value == "1") {
    result = true;
    return true;
  }

  if (value == "false" || value == "FALSE" || value == "False" ||
      value == "0") {
    result = false;
    return true;
  }

  return false;
}

template <typename T>
inline bool parse_number(const std::string &value, T &result) {
  if (value.empty())
    return false;

  const char *begin = value.data();
  const char *end = begin + value.size();

  const auto parsed = std::from_chars(begin, end, result);

  return parsed.ec == std::errc{} && parsed.ptr == end;
}

inline bool is_integer(const std::string &value) {
  if (value.empty())
    return false;

  std::int64_t signed_value{};
  if (parse_number(value, signed_value))
    return true;

  if (value.front() == '-')
    return false;

  std::uint64_t unsigned_value{};
  return parse_number(value, unsigned_value);
}

inline bool is_real(const std::string &value) {
  if (value.empty())
    return false;

  double result{};

  const char *begin = value.data();
  const char *end = begin + value.size();

  const auto parsed =
      std::from_chars(begin, end, result, std::chars_format::general);

  return parsed.ec == std::errc{} && parsed.ptr == end && std::isfinite(result);
}

inline data_type infer_type(const std::vector<std::string> &values) {
  if (values.empty())
    return data_type::string;

  bool all_bool = true;
  bool all_integer = true;
  bool all_signed = true;
  bool all_real = true;

  for (const auto &value : values) {
    bool bool_value{};
    std::int64_t signed_value{};
    std::uint64_t unsigned_value{};

    all_bool = all_bool && parse_bool(value, bool_value);

    const bool signed_ok = parse_number(value, signed_value);
    const bool unsigned_ok = value.empty() || value.front() == '-'
                                 ? false
                                 : parse_number(value, unsigned_value);

    all_integer = all_integer && (signed_ok || unsigned_ok);
    all_signed = all_signed && signed_ok;
    all_real = all_real && is_real(value);
  }

  if (all_bool)
    return data_type::boolean;

  if (all_integer) {
    if (all_signed)
      return data_type::int64;

    return data_type::uint64;
  }

  if (all_real)
    return data_type::float64;

  return data_type::string;
}

inline bool parse_cell(const std::string &value, data_type type,
                       cell_type &result) {
  switch (type) {
  case data_type::boolean: {
    bool parsed{};
    if (!parse_bool(value, parsed))
      return false;
    result = parsed;
    return true;
  }

  case data_type::int32: {
    std::int32_t parsed{};
    if (!parse_number(value, parsed))
      return false;
    result = parsed;
    return true;
  }

  case data_type::int64: {
    std::int64_t parsed{};
    if (!parse_number(value, parsed))
      return false;
    result = parsed;
    return true;
  }

  case data_type::uint32: {
    std::uint32_t parsed{};
    if (!parse_number(value, parsed))
      return false;
    result = parsed;
    return true;
  }

  case data_type::uint64: {
    std::uint64_t parsed{};
    if (!parse_number(value, parsed))
      return false;
    result = parsed;
    return true;
  }

  case data_type::float32: {
    float parsed{};
    if (!parse_number(value, parsed))
      return false;
    result = parsed;
    return true;
  }

  case data_type::float64: {
    double parsed{};
    if (!is_real(value) || !parse_number(value, parsed))
      return false;
    result = parsed;
    return true;
  }

  case data_type::string:
  default:
    result = value;
    return true;
  }
}

// CSV serialization
inline std::string quote(const std::string &value, char sep) {
  const bool needs_quotes = value.find(sep) != std::string::npos ||
                            value.find('"') != std::string::npos ||
                            value.find('\n') != std::string::npos ||
                            value.find('\r') != std::string::npos;

  if (!needs_quotes)
    return value;

  std::string result;
  result.reserve(value.size() + 2);
  result.push_back('"');

  for (const char c : value) {
    if (c == '"')
      result.push_back('"');

    result.push_back(c);
  }

  result.push_back('"');
  return result;
}

inline std::string format_cell(const cell_type &value) {
  return std::visit(
      [](const auto &item) -> std::string {
        using T = std::remove_cvref_t<decltype(item)>;

        if constexpr (std::is_same_v<T, std::string>) {
          return item;
        } else if constexpr (std::is_same_v<T, bool>) {
          return item ? "true" : "false";
        } else if constexpr (std::is_same_v<T, std::complex<float>> ||
                             std::is_same_v<T, std::complex<double>>) {
          std::ostringstream stream;
          stream
              << std::setprecision(
                     std::numeric_limits<typename T::value_type>::max_digits10)
              << item.real() << ',' << item.imag();
          return stream.str();
        } else if constexpr (std::is_floating_point_v<T>) {
          std::ostringstream stream;
          stream << std::setprecision(std::numeric_limits<T>::max_digits10)
                 << item;
          return stream.str();
        } else {
          return std::to_string(item);
        }
      },
      value);
}

inline void write_field(std::ostream &stream, const std::string &value,
                        char sep) {
  stream << quote(value, sep);
}

} // namespace csv_detail

// Read CSV
inline bool read_csv(const std::string &filename, dataframe &df,
                     const csv_options &options = csv_options()) {
  if (options.sep == '"' || options.sep == '\n' || options.sep == '\r')
    return false;

  std::ifstream stream(filename, std::ios::binary);
  if (!stream.is_open())
    return false;

  std::vector<std::vector<std::string>> records;

  if (!csv_detail::read_records(stream, options.sep, records))
    return false;

  if (records.empty())
    return false;

  std::size_t first_data_row = 0;
  std::vector<std::string> names;

  const std::size_t total_columns = records.front().size();

  if (total_columns == 0)
    return false;

  const std::size_t index_columns = options.index ? 1 : 0;

  if (total_columns < index_columns)
    return false;

  const std::size_t data_columns = total_columns - index_columns;

  if (options.header) {
    names.reserve(data_columns);

    for (std::size_t col = index_columns; col < total_columns; ++col)
      names.push_back(records.front()[col]);

    first_data_row = 1;
  } else {
    names.reserve(data_columns);

    for (std::size_t col = 0; col < data_columns; ++col)
      names.push_back(std::to_string(col));
  }

  // Validate column names.
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (names[i].empty())
      return false;

    for (std::size_t j = 0; j < i; ++j) {
      if (names[i] == names[j])
        return false;
    }
  }

  const std::size_t rows = records.size() - first_data_row;

  // Validate all record widths before constructing the dataframe.
  for (std::size_t row = first_data_row; row < records.size(); ++row) {
    if (records[row].size() != total_columns)
      return false;
  }

  std::vector<std::vector<std::string>> columns(data_columns);
  std::vector<std::string> index_values;

  for (auto &column : columns)
    column.reserve(rows);

  if (options.index)
    index_values.reserve(rows);

  for (std::size_t row = first_data_row; row < records.size(); ++row) {
    const auto &record = records[row];

    if (options.index)
      index_values.push_back(record[0]);

    for (std::size_t col = 0; col < data_columns; ++col)
      columns[col].push_back(record[col + index_columns]);
  }

  std::vector<data_type> types;
  types.reserve(data_columns);

  for (const auto &column : columns)
    types.push_back(csv_detail::infer_type(column));

  dataframe result;

  // Construct the data columns.
  for (std::size_t col = 0; col < data_columns; ++col) {
    std::vector<cell_type> values;
    values.reserve(rows);

    for (const auto &field : columns[col]) {
      cell_type value;

      if (!csv_detail::parse_cell(field, types[col], value))
        return false;

      values.push_back(std::move(value));
    }

    if (!result.add_col(names[col], types[col], values))
      return false;
  }

  // Restore the dataframe row index.
  if (options.index && rows != 0) {
    const data_type index_type = csv_detail::infer_type(index_values);

    std::vector<cell_type> indices;
    indices.reserve(rows);

    for (const auto &field : index_values) {
      cell_type value;

      if (!csv_detail::parse_cell(field, index_type, value))
        return false;

      indices.push_back(std::move(value));
    }

    if (!result.set_index(indices))
      return false;
  }

  df = std::move(result);
  return true;
}

inline dataframe read_csv(const std::string &filename,
                          const csv_options &options = csv_options()) {
  dataframe result;
  read_csv(filename, result, options);
  return result;
}

// Write CSV
inline bool write_csv(const dataframe &df, const std::string &filename,
                      const csv_options &options = csv_options()) {
  if (options.sep == '"' || options.sep == '\n' || options.sep == '\r')
    return false;

  std::ofstream stream(filename, std::ios::binary);
  if (!stream.is_open())
    return false;

  const std::size_t rows = df.rows();
  const std::size_t cols = df.cols();
  const auto names = df.names();

  // Header.
  if (options.header) {
    bool first = true;

    if (options.index) {
      csv_detail::write_field(stream, options.index_name, options.sep);
      first = false;
    }

    for (std::size_t col = 0; col < cols; ++col) {
      if (!first)
        stream.put(options.sep);

      csv_detail::write_field(stream, names[col], options.sep);
      first = false;
    }

    stream.put('\n');
  }

  // Data records.
  for (std::size_t row = 0; row < rows; ++row) {
    bool first = true;

    if (options.index) {
      csv_detail::write_field(stream, csv_detail::format_cell(df.index(row)),
                              options.sep);
      first = false;
    }

    for (std::size_t col = 0; col < cols; ++col) {
      if (!first)
        stream.put(options.sep);

      csv_detail::write_field(stream, csv_detail::format_cell(df(row, col)),
                              options.sep);

      first = false;
    }

    stream.put('\n');
  }

  stream.flush();
  return stream.good();
}

// Save
inline bool save(const dataframe &df, const std::string &filename) {
  const auto dot = filename.find_last_of('.');
  if (dot == std::string::npos)
    return write_csv(df, filename + ".csv");
  const std::string extension = filename.substr(dot + 1);
  if (extension == "csv")
    return write_csv(df, filename);
  // Binary ten serialization is not implemented here.
  return false;
}

} // namespace ten

#endif
