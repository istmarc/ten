add_executable(TestMath TestMath.cxx)

target_link_libraries(TestMath gtest_main ten::ten)

target_include_directories(TestMath
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestMath)
