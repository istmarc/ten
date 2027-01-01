add_executable(TestImage TestImage.cxx)

target_link_libraries(TestImage gtest_main ten::ten)

target_include_directories(TestImage
   PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/tests
)
gtest_discover_tests(TestImage)
