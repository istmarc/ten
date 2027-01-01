add_executable(TestDataframe TestDataframe.cxx)

target_link_libraries(TestDataframe gtest_main ten::ten)

target_include_directories(TestDataframe
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestDataframe)
