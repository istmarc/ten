add_executable(TestKDE TestKDE.cxx)

target_link_libraries(TestKDE gtest_main ten::ten)

target_include_directories(TestKDE
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestKDE)
