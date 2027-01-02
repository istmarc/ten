add_executable(TestTrees TestTrees.cxx)

target_link_libraries(TestTrees gtest_main ten::ten)

target_include_directories(TestTrees
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestTrees)
