#ifndef TEN_TESTS_DATAFRAME_DATAFRAME_HXX
#define TEN_TESTS_DATAFRAME_DATAFRAME_HXX

#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <ten/dataframes/dataframe.hxx>

using ten::cell_type;
using ten::data_type;
using ten::dataframe;

TEST(Dataframe, DefaultConstruction) {
  dataframe df;

  EXPECT_EQ(df.rows(), 0);
  EXPECT_EQ(df.cols(), 0);
  EXPECT_TRUE(df.empty());
  EXPECT_TRUE(df.names().empty());
}

TEST(Dataframe, AddColumnAndAccess) {
  dataframe df;

  const std::vector<std::int64_t> ages{21, 25, 30};

  ASSERT_TRUE(df.add_col("age", ages));

  EXPECT_EQ(df.rows(), 3);
  EXPECT_EQ(df.cols(), 1);
  EXPECT_FALSE(df.empty());

  EXPECT_EQ(df(0, 0), cell_type{std::int64_t{21}});
  EXPECT_EQ(df(1, 0), cell_type{std::int64_t{25}});
  EXPECT_EQ(df(2, 0), cell_type{std::int64_t{30}});

  EXPECT_EQ(df.type(0), data_type::int64);
  EXPECT_EQ(df.names(), (std::vector<std::string>{"age"}));
}

TEST(Dataframe, AddMultipleColumns) {
  dataframe df;

  ASSERT_TRUE(
      df.add_col("name", std::vector<std::string>{"Alice", "Bob", "Charlie"}));

  ASSERT_TRUE(df.add_col("age", std::vector<std::int64_t>{21, 25, 30}));

  ASSERT_TRUE(df.add_col("active", std::vector<bool>{true, false, true}));

  EXPECT_EQ(df.rows(), 3);
  EXPECT_EQ(df.cols(), 3);

  EXPECT_EQ(df(0, 0), cell_type{std::string{"Alice"}});
  EXPECT_EQ(df(1, 1), cell_type{std::int64_t{25}});
  EXPECT_EQ(df(2, 2), cell_type{true});

  EXPECT_EQ(df.type(0), data_type::string);
  EXPECT_EQ(df.type(1), data_type::int64);
  EXPECT_EQ(df.type(2), data_type::boolean);
}

TEST(Dataframe, RejectDuplicateColumn) {
  dataframe df;

  ASSERT_TRUE(df.add_col("value", std::vector<int>{1, 2, 3}));

  EXPECT_FALSE(df.add_col("value", std::vector<int>{4, 5, 6}));

  EXPECT_EQ(df.rows(), 3);
  EXPECT_EQ(df.cols(), 1);
  EXPECT_EQ(df(0, 0), cell_type{std::int32_t{1}});
}

TEST(Dataframe, RejectColumnWithDifferentRowCount) {
  dataframe df;

  ASSERT_TRUE(df.add_col("first", std::vector<int>{1, 2, 3}));

  EXPECT_FALSE(df.add_col("second", std::vector<int>{4, 5}));

  EXPECT_EQ(df.rows(), 3);
  EXPECT_EQ(df.cols(), 1);
  EXPECT_FALSE(df.has_column_name("second"));
}

TEST(Dataframe, RejectEmptyColumnName) {
  dataframe df;

  EXPECT_FALSE(df.add_col("", std::vector<int>{1, 2, 3}));

  EXPECT_EQ(df.cols(), 0);
}

TEST(Dataframe, ColumnLookup) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<double>{1.0, 2.0, 3.0}));
  ASSERT_TRUE(df.add_col("y", std::vector<double>{4.0, 5.0, 6.0}));

  EXPECT_TRUE(df.has_column_name("x"));
  EXPECT_TRUE(df.has_column_name("y"));
  EXPECT_FALSE(df.has_column_name("z"));

  EXPECT_EQ(df.index_from_name("x"), 0);
  EXPECT_EQ(df.index_from_name("y"), 1);
  EXPECT_EQ(df.index_from_name("z"), -1);

  ASSERT_NE(df.column("x"), nullptr);
  ASSERT_NE(df.column("y"), nullptr);
  EXPECT_EQ(df.column("z"), nullptr);
}

TEST(Dataframe, RenameColumns) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{3, 4}));

  ASSERT_TRUE(df.set_names({"first", "second"}));

  EXPECT_EQ(df.names(), (std::vector<std::string>{"first", "second"}));

  EXPECT_TRUE(df.has_column_name("first"));
  EXPECT_TRUE(df.has_column_name("second"));
  EXPECT_FALSE(df.has_column_name("x"));

  EXPECT_EQ(df(0, 0), cell_type{std::int32_t{1}});
  EXPECT_EQ(df(1, 1), cell_type{std::int32_t{4}});
}

TEST(Dataframe, RejectInvalidColumnNames) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{3, 4}));

  const auto original_names = df.names();

  EXPECT_FALSE(df.set_names({"first"}));
  EXPECT_FALSE(df.set_names({"first", "first"}));
  EXPECT_FALSE(df.set_names({"", "second"}));

  EXPECT_EQ(df.names(), original_names);
}

TEST(Dataframe, RemoveColumnByName) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{3, 4}));

  df.remove("x");

  EXPECT_EQ(df.cols(), 1);
  EXPECT_EQ(df.rows(), 2);
  EXPECT_FALSE(df.has_column_name("x"));
  EXPECT_TRUE(df.has_column_name("y"));
  EXPECT_EQ(df(0, 0), cell_type{std::int32_t{3}});
}

TEST(Dataframe, RemoveColumnByIndex) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{3, 4}));
  ASSERT_TRUE(df.add_col("z", std::vector<int>{5, 6}));

  df.remove(1);

  EXPECT_EQ(df.cols(), 2);
  EXPECT_EQ(df.names(), (std::vector<std::string>{"x", "z"}));
  EXPECT_EQ(df(0, 1), cell_type{std::int32_t{5}});
}

TEST(Dataframe, RemoveUnknownColumn) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2}));

  df.remove("unknown");

  EXPECT_EQ(df.cols(), 1);
  EXPECT_TRUE(df.has_column_name("x"));
}

TEST(Dataframe, SetCustomRowIndex) {
  dataframe df;

  ASSERT_TRUE(df.add_col("value", std::vector<int>{10, 20, 30}));

  const std::vector<cell_type> indices{
      std::string{"row-a"}, std::string{"row-b"}, std::string{"row-c"}};

  ASSERT_TRUE(df.set_index(indices));

  EXPECT_EQ(df.index(0), indices[0]);
  EXPECT_EQ(df.index(1), indices[1]);
  EXPECT_EQ(df.index(2), indices[2]);
}

TEST(Dataframe, RejectRowIndexWithWrongSize) {
  dataframe df;

  ASSERT_TRUE(df.add_col("value", std::vector<int>{10, 20, 30}));

  const std::vector<cell_type> indices{std::int64_t{100}, std::int64_t{200}};

  EXPECT_FALSE(df.set_index(indices));

  EXPECT_EQ(df.rows(), 3);
}

TEST(Dataframe, SetSequentialRowIndex) {
  dataframe df;

  ASSERT_TRUE(df.add_col("value", std::vector<int>{10, 20, 30}));

  ASSERT_TRUE(df.set_index(100));

  EXPECT_EQ(df.index(0), cell_type{std::int64_t{100}});
  EXPECT_EQ(df.index(1), cell_type{std::int64_t{101}});
  EXPECT_EQ(df.index(2), cell_type{std::int64_t{102}});
}

TEST(Dataframe, SelectRowsAndColumnsByName) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2, 3, 4}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{5, 6, 7, 8}));
  ASSERT_TRUE(df.add_col("z", std::vector<int>{9, 10, 11, 12}));

  const std::vector<std::size_t> rows{0, 2};
  const std::vector<std::string> columns{"x", "z"};

  auto view = df.select(rows, columns);

  EXPECT_EQ(view.rows(), 2);
  EXPECT_EQ(view.cols(), 2);
  EXPECT_EQ(view.names(), columns);

  EXPECT_EQ(view(0, 0), cell_type{std::int32_t{1}});
  EXPECT_EQ(view(0, 1), cell_type{std::int32_t{9}});
  EXPECT_EQ(view(1, 0), cell_type{std::int32_t{3}});
  EXPECT_EQ(view(1, 1), cell_type{std::int32_t{11}});
}

TEST(Dataframe, SelectRowsAndColumnsByIndex) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2, 3}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{4, 5, 6}));
  ASSERT_TRUE(df.add_col("z", std::vector<int>{7, 8, 9}));

  const std::vector<std::size_t> rows{1, 2};
  const std::vector<std::size_t> columns{0, 2};

  auto view = df.select(rows, columns);

  EXPECT_EQ(view.rows(), 2);
  EXPECT_EQ(view.cols(), 2);

  EXPECT_EQ(view(0, 0), cell_type{std::int32_t{2}});
  EXPECT_EQ(view(0, 1), cell_type{std::int32_t{8}});
  EXPECT_EQ(view(1, 0), cell_type{std::int32_t{3}});
  EXPECT_EQ(view(1, 1), cell_type{std::int32_t{9}});
}

TEST(Dataframe, SelectIgnoresInvalidRowsAndColumns) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2, 3}));

  auto view = df.select(std::vector<std::size_t>{0, 100, 2},
                        std::vector<std::string>{"x", "unknown"});

  EXPECT_EQ(view.rows(), 2);
  EXPECT_EQ(view.cols(), 1);
  EXPECT_EQ(view(0, 0), cell_type{std::int32_t{1}});
  EXPECT_EQ(view(1, 0), cell_type{std::int32_t{3}});
}

TEST(Dataframe, ViewScalarAssignment) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2, 3}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{4, 5, 6}));

  auto view = df.select(std::vector<std::size_t>{0, 2},
                        std::vector<std::string>{"x", "y"});

  view = std::int32_t{99};

  EXPECT_EQ(df(0, 0), cell_type{std::int32_t{99}});
  EXPECT_EQ(df(2, 0), cell_type{std::int32_t{99}});
  EXPECT_EQ(df(0, 1), cell_type{std::int32_t{99}});
  EXPECT_EQ(df(2, 1), cell_type{std::int32_t{99}});

  EXPECT_EQ(df(1, 0), cell_type{std::int32_t{2}});
  EXPECT_EQ(df(1, 1), cell_type{std::int32_t{5}});
}

TEST(Dataframe, ViewVectorAssignment) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2, 3}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{4, 5, 6}));

  auto view = df.select(std::vector<std::size_t>{0, 2},
                        std::vector<std::string>{"x", "y"});

  view = std::vector<std::int64_t>{10, 30};

  EXPECT_EQ(df(0, 0), cell_type{std::int64_t{10}});
  EXPECT_EQ(df(2, 0), cell_type{std::int64_t{30}});
  EXPECT_EQ(df(0, 1), cell_type{std::int64_t{10}});
  EXPECT_EQ(df(2, 1), cell_type{std::int64_t{30}});

  EXPECT_EQ(df(1, 0), cell_type{std::int32_t{2}});
  EXPECT_EQ(df(1, 1), cell_type{std::int32_t{5}});
}

TEST(Dataframe, ViewAssignmentWithWrongSizeDoesNothing) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2, 3}));

  auto view =
      df.select(std::vector<std::size_t>{0, 2}, std::vector<std::string>{"x"});

  view = std::vector<int>{10};

  EXPECT_EQ(df(0, 0), cell_type{std::int32_t{1}});
  EXPECT_EQ(df(2, 0), cell_type{std::int32_t{3}});
}

TEST(Dataframe, EmptySelection) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2, 3}));

  auto view =
      df.select(std::vector<std::size_t>{}, std::vector<std::string>{"x"});

  EXPECT_EQ(view.rows(), 0);
  EXPECT_EQ(view.cols(), 1);
  EXPECT_TRUE(view.empty());
}

TEST(Dataframe, StreamOutput) {
  dataframe df;

  ASSERT_TRUE(df.add_col("x", std::vector<int>{1, 2}));
  ASSERT_TRUE(df.add_col("y", std::vector<int>{3, 4}));

  std::ostringstream stream;
  stream << df;

  const std::string output = stream.str();

  EXPECT_NE(output.find("dataframe[2x2]"), std::string::npos);
  EXPECT_NE(output.find("x"), std::string::npos);
  EXPECT_NE(output.find("y"), std::string::npos);
  EXPECT_NE(output.find("1"), std::string::npos);
  EXPECT_NE(output.find("4"), std::string::npos);
}

#endif
