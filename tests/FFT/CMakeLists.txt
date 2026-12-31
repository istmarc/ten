add_executable(TestFFT TestFFT.cxx)

target_link_libraries(TestFFT gtest_main ten::ten)

target_include_directories(TestFFT
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestFFT)
