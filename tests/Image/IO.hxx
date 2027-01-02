#ifndef TEN_TESTS_IMAGE_IO_HXX
#define TEN_TESTS_IMAGE_IO_HXX

#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>

#include <ten/images/io.hxx>

namespace {

namespace fs = std::filesystem;

constexpr std::size_t image_width = 8;
constexpr std::size_t image_height = 6;

inline fs::path test_image_path(const char *filename) {
  return fs::temp_directory_path() / filename;
}

inline ten::image<std::uint8_t> make_rgb_image() {
  ten::image<std::uint8_t> image(image_width, image_height,
                                 ten::image_format::rgb);

  for (std::size_t y = 0; y < image.height(); ++y) {
    for (std::size_t x = 0; x < image.width(); ++x) {
      image(x, y, 0) = static_cast<std::uint8_t>(x * 20);
      image(x, y, 1) = static_cast<std::uint8_t>(y * 30);
      image(x, y, 2) = static_cast<std::uint8_t>((x + y) * 15);
    }
  }

  return image;
}

inline ten::image<std::uint8_t> make_grayscale_image() {
  ten::image<std::uint8_t> image(image_width, image_height,
                                 ten::image_format::grayscale);

  for (std::size_t y = 0; y < image.height(); ++y) {
    for (std::size_t x = 0; x < image.width(); ++x) {
      image(x, y) = static_cast<std::uint8_t>(x * 20 + y * 10);
    }
  }

  return image;
}

inline ten::image<std::uint8_t> make_rgba_image() {
  ten::image<std::uint8_t> image(image_width, image_height,
                                 ten::image_format::rgba);

  image.fill_rgba(120, 80, 200, 180);
  return image;
}

inline void expect_same_pixels(const ten::image<std::uint8_t> &expected,
                               const ten::image<std::uint8_t> &actual) {

  ASSERT_EQ(expected.width(), actual.width());
  ASSERT_EQ(expected.height(), actual.height());
  ASSERT_EQ(expected.channels(), actual.channels());

  for (std::size_t y = 0; y < expected.height(); ++y) {
    for (std::size_t x = 0; x < expected.width(); ++x) {
      for (std::size_t c = 0; c < expected.channels(); ++c) {
        EXPECT_EQ(expected(x, y, c), actual(x, y, c))
            << "Pixel (" << x << ", " << y << "), channel " << c;
      }
    }
  }
}

} // namespace

// PNG reading
TEST(ImageIO, ReadPNG) {
  const auto path = test_image_path("ten_image_io_read.png");
  const auto source = make_rgb_image();

  ASSERT_TRUE(ten::write_image(path, source));

  std::string error;
  auto result = ten::read_image<std::uint8_t>(
      path, ten::image_format::rgb, ten::image_layout::interleaved, &error);

  ASSERT_TRUE(result.has_value()) << error;
  EXPECT_TRUE(result->valid());
  EXPECT_EQ(result->width(), image_width);
  EXPECT_EQ(result->height(), image_height);

  expect_same_pixels(source, *result);

  fs::remove(path);
}

TEST(ImageIO, ReadPNGGrayscale) {
  const auto path = test_image_path("ten_image_io_gray.png");
  const auto source = make_grayscale_image();

  ASSERT_TRUE(ten::write_image(path, source));

  auto result =
      ten::read_image<std::uint8_t>(path, ten::image_format::grayscale);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->format(), ten::image_format::grayscale);

  expect_same_pixels(source, *result);

  fs::remove(path);
}

TEST(ImageIO, ReadPNGRGBA) {
  const auto path = test_image_path("ten_image_io_rgba.png");
  const auto source = make_rgba_image();

  ASSERT_TRUE(ten::write_image(path, source));

  auto result = ten::read_image<std::uint8_t>(path, ten::image_format::rgba);

  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->has_alpha());

  expect_same_pixels(source, *result);

  fs::remove(path);
}

TEST(ImageIO, ReadPNGPlanar) {
  const auto path = test_image_path("ten_image_io_planar.png");
  const auto source = make_rgb_image();

  ASSERT_TRUE(ten::write_image(path, source));

  auto result = ten::read_image<std::uint8_t>(path, ten::image_format::rgb,
                                              ten::image_layout::planar);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->layout(), ten::image_layout::planar);
  EXPECT_TRUE(result->valid());

  expect_same_pixels(source, *result);

  fs::remove(path);
}

// JPG and JPEG reading
TEST(ImageIO, ReadJPG) {
  const auto path = test_image_path("ten_image_io_read.jpg");
  const auto source = make_rgb_image();

  ASSERT_TRUE(ten::write_image(path, source, 100));

  auto result = ten::read_image<std::uint8_t>(path, ten::image_format::rgb);

  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->valid());
  EXPECT_EQ(result->width(), image_width);
  EXPECT_EQ(result->height(), image_height);

  fs::remove(path);
}

TEST(ImageIO, ReadJPEG) {
  const auto path = test_image_path("ten_image_io_read.jpeg");
  const auto source = make_rgb_image();

  ASSERT_TRUE(ten::write_image(path, source, 100));

  auto result = ten::read_image<std::uint8_t>(path, ten::image_format::rgb);

  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->valid());
  EXPECT_EQ(result->width(), image_width);
  EXPECT_EQ(result->height(), image_height);

  fs::remove(path);
}

TEST(ImageIO, ReadJPEGGrayscale) {
  const auto path = test_image_path("ten_image_io_gray.jpeg");
  const auto source = make_grayscale_image();

  ASSERT_TRUE(ten::write_image(path, source, 100));

  auto result =
      ten::read_image<std::uint8_t>(path, ten::image_format::grayscale);

  ASSERT_TRUE(result.has_value());
  EXPECT_TRUE(result->is_grayscale());
  EXPECT_EQ(result->channels(), 1);

  fs::remove(path);
}

// PNG writing
TEST(ImageIO, WritePNG) {
  const auto path = test_image_path("ten_image_io_write.png");
  const auto source = make_rgb_image();

  ASSERT_TRUE(ten::write_image(path, source));
  EXPECT_TRUE(fs::exists(path));
  EXPECT_GT(fs::file_size(path), 0);

  auto result = ten::read_image<std::uint8_t>(path, ten::image_format::rgb);

  ASSERT_TRUE(result.has_value());
  expect_same_pixels(source, *result);

  fs::remove(path);
}

TEST(ImageIO, WritePNGGrayscale) {
  const auto path = test_image_path("ten_image_io_write_gray.png");
  const auto source = make_grayscale_image();

  ASSERT_TRUE(ten::write_image(path, source));

  auto result =
      ten::read_image<std::uint8_t>(path, ten::image_format::grayscale);

  ASSERT_TRUE(result.has_value());
  expect_same_pixels(source, *result);

  fs::remove(path);
}

TEST(ImageIO, WritePNGRGBA) {
  const auto path = test_image_path("ten_image_io_write_rgba.png");
  const auto source = make_rgba_image();

  ASSERT_TRUE(ten::write_image(path, source));

  auto result = ten::read_image<std::uint8_t>(path, ten::image_format::rgba);

  ASSERT_TRUE(result.has_value());
  expect_same_pixels(source, *result);

  fs::remove(path);
}

TEST(ImageIO, WritePNGPlanar) {
  const auto path = test_image_path("ten_image_io_write_planar.png");

  ten::image<std::uint8_t> source(image_width, image_height,
                                  ten::image_format::rgb,
                                  ten::image_layout::planar);

  source.fill_rgb(30, 120, 220);

  ASSERT_TRUE(ten::write_image(path, source));

  auto result = ten::read_image<std::uint8_t>(path, ten::image_format::rgb,
                                              ten::image_layout::planar);

  ASSERT_TRUE(result.has_value());
  expect_same_pixels(source, *result);

  fs::remove(path);
}

// JPG and JPEG writing
TEST(ImageIO, WriteJPG) {
  const auto path = test_image_path("ten_image_io_write.jpg");
  const auto source = make_rgb_image();

  ASSERT_TRUE(ten::write_image(path, source, 100));
  EXPECT_TRUE(fs::exists(path));
  EXPECT_GT(fs::file_size(path), 0);

  auto result = ten::read_image<std::uint8_t>(path);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->width(), image_width);
  EXPECT_EQ(result->height(), image_height);
  EXPECT_EQ(result->channels(), 3);

  fs::remove(path);
}

TEST(ImageIO, WriteJPEG) {
  const auto path = test_image_path("ten_image_io_write.jpeg");
  const auto source = make_rgb_image();

  ASSERT_TRUE(ten::write_image(path, source, 95));
  EXPECT_TRUE(fs::exists(path));
  EXPECT_GT(fs::file_size(path), 0);

  auto result = ten::read_image<std::uint8_t>(path);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->width(), image_width);
  EXPECT_EQ(result->height(), image_height);

  fs::remove(path);
}

TEST(ImageIO, WriteJPEGGrayscale) {
  const auto path = test_image_path("ten_image_io_write_gray.jpeg");
  const auto source = make_grayscale_image();

  ASSERT_TRUE(ten::write_image(path, source, 100));

  auto result =
      ten::read_image<std::uint8_t>(path, ten::image_format::grayscale);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->channels(), 1);

  fs::remove(path);
}

TEST(ImageIO, WriteJPEGFromRGBA) {
  const auto path = test_image_path("ten_image_io_write_from_rgba.jpg");
  const auto source = make_rgba_image();

  ASSERT_TRUE(ten::write_image(path, source));

  auto result = ten::read_image<std::uint8_t>(path, ten::image_format::rgb);

  ASSERT_TRUE(result.has_value());
  EXPECT_EQ(result->channels(), 3);

  fs::remove(path);
}

// Floating-point images
TEST(ImageIO, ReadPNGFloat) {
  const auto path = test_image_path("ten_image_io_float.png");

  ten::image<std::uint8_t> source(2, 2, ten::image_format::grayscale);

  source(0, 0) = 0;
  source(1, 0) = 64;
  source(0, 1) = 128;
  source(1, 1) = 255;

  ASSERT_TRUE(ten::write_image(path, source));

  auto result = ten::read_image<float>(path, ten::image_format::grayscale);

  ASSERT_TRUE(result.has_value());

  EXPECT_FLOAT_EQ((*result)(0, 0), 0.0f);
  EXPECT_NEAR((*result)(1, 0), 64.0f / 255.0f, 1e-6f);
  EXPECT_NEAR((*result)(0, 1), 128.0f / 255.0f, 1e-6f);
  EXPECT_FLOAT_EQ((*result)(1, 1), 1.0f);

  fs::remove(path);
}

TEST(ImageIO, WritePNGFloat) {
  const auto path = test_image_path("ten_image_io_write_float.png");

  ten::image<float> source(2, 2, ten::image_format::grayscale);

  source(0, 0) = 0.0f;
  source(1, 0) = 0.25f;
  source(0, 1) = 0.5f;
  source(1, 1) = 1.0f;

  ASSERT_TRUE(ten::write_image(path, source));

  auto result =
      ten::read_image<std::uint8_t>(path, ten::image_format::grayscale);

  ASSERT_TRUE(result.has_value());

  EXPECT_EQ((*result)(0, 0), 0);
  EXPECT_EQ((*result)(1, 0), 64);
  EXPECT_EQ((*result)(0, 1), 128);
  EXPECT_EQ((*result)(1, 1), 255);

  fs::remove(path);
}

// Error handling
TEST(ImageIO, UnsupportedExtension) {
  const auto path = test_image_path("ten_image_io.unsupported");
  const auto source = make_rgb_image();

  std::string error;

  EXPECT_FALSE(ten::write_image(path, source, 95, &error));
  EXPECT_FALSE(error.empty());
}

TEST(ImageIO, ReadMissingFile) {
  const auto path = test_image_path("ten_image_io_missing.png");

  std::string error;

  auto result = ten::read_image<std::uint8_t>(
      path, ten::image_format::rgb, ten::image_layout::interleaved, &error);

  EXPECT_FALSE(result.has_value());
  EXPECT_FALSE(error.empty());
}

TEST(ImageIO, WriteEmptyImage) {
  const auto path = test_image_path("ten_image_io_empty.png");

  ten::image<std::uint8_t> source;

  std::string error;

  EXPECT_FALSE(ten::write_image(path, source, 95, &error));
  EXPECT_FALSE(error.empty());
}

#endif
