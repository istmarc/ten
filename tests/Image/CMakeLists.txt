find_path(STB_INCLUDE_DIR
    NAMES stb_image.h
    PATH_SUFFIXES stb
    REQUIRED
)

add_executable(TestImage
    TestImage.cxx
)

target_link_libraries(TestImage
    PRIVATE
        gtest_main
        ten::ten
)

target_include_directories(TestImage
    PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/tests
        ${STB_INCLUDE_DIR}
)

gtest_discover_tests(TestImage)
