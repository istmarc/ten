add_executable(TestExpr TestExpr.cxx)
target_link_libraries(TestExpr PRIVATE gtest_main ten::ten BLAS::BLAS)

target_include_directories(TestExpr
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestExpr)

