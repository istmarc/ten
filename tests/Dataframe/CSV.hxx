
#ifndef TEN_TESTS_DATAFRAME_CSV_HXX
#define TEN_TESTS_DATAFRAME_CSV_HXX

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <ten/dataframes/dataframe.hxx>
#include <ten/dataframes/io.hxx>

using ten::csv_options;
using ten::dataframe;
using ten::read_csv;
using ten::write_csv;

namespace dataframe_csv_test_detail {

inline std::filesystem::path temporary_file(const std::string &name) {
  return std::filesystem::temp_directory_path() /
         ("ten_dataframe_csv_" + name + ".csv");
}

inline void remove_file(const std::filesystem::path &path) {
  std::error_code error;
  std::filesystem::remove(path, error);
}

inline bool write_text(const std::filesystem::path &path,
                       const std::string &content) {
  std::ofstream stream(path, std::ios::binary);
  if (!stream.is_open())
    return false;

  stream << content;
  return stream.good();
}

} // namespace dataframe_csv_test_detail

TEST(DataframeCSV, WriteAndReadBasicDataframe) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("basic");

  dataframe df;

  ASSERT_TRUE(df.add_col(
      "name", std::vector<std::string>{"Jean", "Pierre", "Charlie"}));
  ASSERT_TRUE(df.add_col("age", std::vector<std::int64_t>{21, 25, 30}));
  ASSERT_TRUE(df.add_col("active", std::vector<bool>{true, false, true}));

  ASSERT_TRUE(write_csv(df, path.string()));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded));

  EXPECT_EQ(loaded.rows(), 3);
  EXPECT_EQ(loaded.cols(), 3);
  EXPECT_EQ(loaded.names(),
            (std::vector<std::string>{"name", "age", "active"}));

  EXPECT_EQ(loaded(0, 0), cell_type{std::string{"Jean"}});
  EXPECT_EQ(loaded(1, 0), cell_type{std::string{"Pierre"}});
  EXPECT_EQ(loaded(2, 0), cell_type{std::string{"Charlie"}});

  EXPECT_EQ(loaded(0, 1), cell_type{std::int64_t{21}});
  EXPECT_EQ(loaded(1, 1), cell_type{std::int64_t{25}});
  EXPECT_EQ(loaded(2, 1), cell_type{std::int64_t{30}});

  EXPECT_EQ(loaded(0, 2), cell_type{true});
  EXPECT_EQ(loaded(1, 2), cell_type{false});
  EXPECT_EQ(loaded(2, 2), cell_type{true});

  remove_file(path);
}

TEST(DataframeCSV, WriteAndReadFloatingPointValues) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("floating_point");

  dataframe df;

  ASSERT_TRUE(
      df.add_col("value", std::vector<double>{1.25, -3.5, 0.125, 1.0e-10}));

  ASSERT_TRUE(write_csv(df, path.string()));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded));

  ASSERT_EQ(loaded.rows(), 4);
  ASSERT_EQ(loaded.cols(), 1);
  EXPECT_EQ(loaded.type(0), data_type::float64);

  EXPECT_DOUBLE_EQ(std::get<double>(loaded(0, 0)), 1.25);
  EXPECT_DOUBLE_EQ(std::get<double>(loaded(1, 0)), -3.5);
  EXPECT_DOUBLE_EQ(std::get<double>(loaded(2, 0)), 0.125);
  EXPECT_DOUBLE_EQ(std::get<double>(loaded(3, 0)), 1.0e-10);

  remove_file(path);
}

TEST(DataframeCSV, WriteAndReadCustomRowIndex) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("custom_index");

  dataframe df;

  ASSERT_TRUE(df.add_col("value", std::vector<int>{10, 20, 30}));

  const std::vector<cell_type> indices{
      std::string{"row-a"}, std::string{"row-b"}, std::string{"row-c"}};

  ASSERT_TRUE(df.set_index(indices));
  ASSERT_TRUE(write_csv(df, path.string()));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded));

  ASSERT_EQ(loaded.rows(), 3);

  EXPECT_EQ(loaded.index(0), indices[0]);
  EXPECT_EQ(loaded.index(1), indices[1]);
  EXPECT_EQ(loaded.index(2), indices[2]);

  EXPECT_EQ(loaded(0, 0), cell_type{std::int64_t{10}});
  EXPECT_EQ(loaded(1, 0), cell_type{std::int64_t{20}});
  EXPECT_EQ(loaded(2, 0), cell_type{std::int64_t{30}});

  remove_file(path);
}

TEST(DataframeCSV, WriteAndReadQuotedFields) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("quoted");

  dataframe df;

  ASSERT_TRUE(df.add_col(
      "description",
      std::vector<std::string>{"simple text", "text, with comma",
                               "text with \"quotes\"", "text with\nnewline",
                               "text with\r\nwindows newline"}));

  ASSERT_TRUE(write_csv(df, path.string()));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded));

  ASSERT_EQ(loaded.rows(), 5);
  ASSERT_EQ(loaded.cols(), 1);

  EXPECT_EQ(std::get<std::string>(loaded(0, 0)), "simple text");
  EXPECT_EQ(std::get<std::string>(loaded(1, 0)), "text, with comma");
  EXPECT_EQ(std::get<std::string>(loaded(2, 0)), "text with \"quotes\"");
  EXPECT_EQ(std::get<std::string>(loaded(3, 0)), "text with\nnewline");
  EXPECT_EQ(std::get<std::string>(loaded(4, 0)),
            "text with\r\nwindows newline");

  remove_file(path);
}

TEST(DataframeCSV, WriteAndReadCustomSeparator) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("custom_separator");

  dataframe df;

  ASSERT_TRUE(df.add_col("name", std::vector<std::string>{"Alice", "Bob"}));
  ASSERT_TRUE(df.add_col("age", std::vector<int>{21, 25}));

  csv_options options;
  options.sep = ';';

  ASSERT_TRUE(write_csv(df, path.string(), options));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded, options));

  EXPECT_EQ(loaded.rows(), 2);
  EXPECT_EQ(loaded.cols(), 2);
  EXPECT_EQ(loaded.names(), (std::vector<std::string>{"name", "age"}));

  EXPECT_EQ(loaded(0, 0), cell_type{std::string{"Alice"}});
  EXPECT_EQ(loaded(1, 0), cell_type{std::string{"Bob"}});
  EXPECT_EQ(loaded(0, 1), cell_type{std::int64_t{21}});
  EXPECT_EQ(loaded(1, 1), cell_type{std::int64_t{25}});

  remove_file(path);
}

TEST(DataframeCSV, WriteAndReadWithoutIndex) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("without_index");

  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2, 3}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{4, 5, 6}));

  csv_options options;
  options.index = false;

  ASSERT_TRUE(write_csv(df, path.string(), options));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded, options));

  EXPECT_EQ(loaded.rows(), 3);
  EXPECT_EQ(loaded.cols(), 2);
  EXPECT_EQ(loaded.names(), (std::vector<std::string>{"x", "y"}));

  EXPECT_EQ(loaded(0, 0), cell_type{std::int64_t{1}});
  EXPECT_EQ(loaded(2, 1), cell_type{std::int64_t{6}});

  remove_file(path);
}

TEST(DataframeCSV, WriteAndReadWithoutHeader) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("without_header");

  dataframe df;

  ASSERT_TRUE(df.add_col("first", std::vector<int>{1, 2}));
  ASSERT_TRUE(df.add_col("second", std::vector<int>{3, 4}));

  csv_options options;
  options.index = false;
  options.header = false;

  ASSERT_TRUE(write_csv(df, path.string(), options));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded, options));

  EXPECT_EQ(loaded.rows(), 2);
  EXPECT_EQ(loaded.cols(), 2);
  EXPECT_EQ(loaded.names(), (std::vector<std::string>{"0", "1"}));

  EXPECT_EQ(loaded(0, 0), cell_type{std::int64_t{1}});
  EXPECT_EQ(loaded(0, 1), cell_type{std::int64_t{3}});
  EXPECT_EQ(loaded(1, 0), cell_type{std::int64_t{2}});
  EXPECT_EQ(loaded(1, 1), cell_type{std::int64_t{4}});

  remove_file(path);
}

TEST(DataframeCSV, WriteAndReadWithoutHeaderOrIndex) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("without_header_or_index");

  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{10, 20}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{30, 40}));

  csv_options options;
  options.index = false;
  options.header = false;

  ASSERT_TRUE(write_csv(df, path.string(), options));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded, options));

  EXPECT_EQ(loaded.rows(), 2);
  EXPECT_EQ(loaded.cols(), 2);
  EXPECT_EQ(loaded.names(), (std::vector<std::string>{"0", "1"}));

  EXPECT_EQ(loaded(0, 0), cell_type{std::int64_t{10}});
  EXPECT_EQ(loaded(1, 1), cell_type{std::int64_t{40}});

  remove_file(path);
}

TEST(DataframeCSV, ReadCSVWithCRLFLineEndings) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("crlf");

  ASSERT_TRUE(write_text(path, "index,name,value\r\n"
                               "0,Alice,10\r\n"
                               "1,Bob,20\r\n"));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded));

  EXPECT_EQ(loaded.rows(), 2);
  EXPECT_EQ(loaded.cols(), 2);
  EXPECT_EQ(loaded(0, 0), cell_type{std::string{"Alice"}});
  EXPECT_EQ(loaded(1, 0), cell_type{std::string{"Bob"}});
  EXPECT_EQ(loaded(0, 1), cell_type{std::int64_t{10}});
  EXPECT_EQ(loaded(1, 1), cell_type{std::int64_t{20}});

  remove_file(path);
}

TEST(DataframeCSV, ReadCSVWithUTF8BOM) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("bom");

  const std::string bom{"\xEF\xBB\xBF", 3};

  ASSERT_TRUE(write_text(path, bom + "index,name\n"
                                     "0,Alice\n"
                                     "1,Bob\n"));

  dataframe loaded;
  ASSERT_TRUE(read_csv(path.string(), loaded));

  EXPECT_EQ(loaded.names(), (std::vector<std::string>{"name"}));
  EXPECT_EQ(loaded(0, 0), cell_type{std::string{"Alice"}});
  EXPECT_EQ(loaded(1, 0), cell_type{std::string{"Bob"}});

  remove_file(path);
}

TEST(DataframeCSV, RejectMalformedQuotedField) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("malformed_quote");

  ASSERT_TRUE(write_text(path, "index,name\n"
                               "0,\"Alice\n"
                               "1,Bob\n"));

  dataframe loaded;

  EXPECT_FALSE(read_csv(path.string(), loaded));
  EXPECT_TRUE(loaded.empty());

  remove_file(path);
}

TEST(DataframeCSV, RejectInconsistentRecordWidth) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("invalid_width");

  ASSERT_TRUE(write_text(path, "index,name,age\n"
                               "0,Alice,21\n"
                               "1,Bob\n"));

  dataframe loaded;

  EXPECT_FALSE(read_csv(path.string(), loaded));
  EXPECT_TRUE(loaded.empty());

  remove_file(path);
}

TEST(DataframeCSV, RejectDuplicateColumnNames) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("duplicate_names");

  ASSERT_TRUE(write_text(path, "index,value,value\n"
                               "0,10,20\n"));

  dataframe loaded;

  EXPECT_FALSE(read_csv(path.string(), loaded));
  EXPECT_TRUE(loaded.empty());

  remove_file(path);
}

TEST(DataframeCSV, FailedReadPreservesExistingDataframe) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("preserve_existing");

  ASSERT_TRUE(write_text(path, "index,name\n"
                               "0,\"unterminated\n"));

  dataframe loaded;
  ASSERT_TRUE(loaded.add_col("original", std::vector<int>{10, 20}));

  EXPECT_FALSE(read_csv(path.string(), loaded));

  EXPECT_EQ(loaded.rows(), 2);
  EXPECT_EQ(loaded.cols(), 1);
  EXPECT_EQ(loaded.names(), (std::vector<std::string>{"original"}));
  EXPECT_EQ(loaded(0, 0), cell_type{std::int32_t{10}});
  EXPECT_EQ(loaded(1, 0), cell_type{std::int32_t{20}});

  remove_file(path);
}

TEST(DataframeCSV, RejectInvalidSeparator) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("invalid_separator");

  dataframe df;
  ASSERT_TRUE(df.add_col("value", std::vector<int>{1, 2}));

  csv_options options;
  options.sep = '"';

  EXPECT_FALSE(write_csv(df, path.string(), options));
  EXPECT_FALSE(read_csv(path.string(), df, options));

  remove_file(path);
}

TEST(DataframeCSV, RejectMissingInputFile) {
  using namespace dataframe_csv_test_detail;

  const auto path = temporary_file("missing");

  remove_file(path);

  dataframe loaded;
  EXPECT_FALSE(read_csv(path.string(), loaded));
}

TEST(DataframeCSV, RejectInvalidOutputPath) {
  using namespace dataframe_csv_test_detail;

  const auto path = std::filesystem::temp_directory_path() /
                    "ten_dataframe_csv_missing_directory" / "output.csv";

  dataframe df;
  ASSERT_TRUE(df.add_col("value", std::vector<int>{1, 2}));

  EXPECT_FALSE(write_csv(df, path.string()));
}

#endif
