add_executable(TestBlas TestBlas.cxx)

target_link_libraries(TestBlas gtest_main ten::ten BLAS::BLAS)

target_include_directories(TestBlas
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestBlas)
