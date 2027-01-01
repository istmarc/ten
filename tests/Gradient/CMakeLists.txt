add_executable(TestGradient TestGradient.cxx)

target_link_libraries(TestGradient gtest_main ten::ten BLAS::BLAS)

target_include_directories(TestGradient
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestGradient)
