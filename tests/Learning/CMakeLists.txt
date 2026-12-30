add_executable(TestLearning TestLearning.cxx)

target_link_libraries(TestLearning gtest_main ten::ten BLAS::BLAS ${LAPACKE})

target_include_directories(TestLearning
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestLearning)
