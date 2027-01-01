#ifndef TEN_TESTS_IMAGE_IMAGE_HXX
#define TEN_TESTS_IMAGE_IMAGE_HXX

#include <gtest/gtest.h>

#include <cstdint>

#include <ten/images/image.hxx>

TEST(Image, DefaultConstruction) {
  ten::image<std::uint8_t> image;

  EXPECT_TRUE(image.empty());
  EXPECT_EQ(image.width(), 0);
  EXPECT_EQ(image.height(), 0);
  EXPECT_EQ(image.channels(), 0);
}

TEST(Image, ConstructionWithDimensions) {
  ten::image<std::uint8_t> image(640, 480, ten::image_format::rgb);

  EXPECT_TRUE(image.valid());
  EXPECT_FALSE(image.empty());
  EXPECT_EQ(image.width(), 640);
  EXPECT_EQ(image.height(), 480);
  EXPECT_EQ(image.channels(), 3);
  EXPECT_EQ(image.pixel_count(), 640 * 480);
  EXPECT_EQ(image.size(), 640 * 480 * 3);
  EXPECT_TRUE(image.is_rgb());
  EXPECT_FALSE(image.has_alpha());
}

TEST(Image, GrayscaleFormat) {
  ten::image<std::uint8_t> image(16, 12, ten::image_format::grayscale);

  EXPECT_TRUE(image.valid());
  EXPECT_TRUE(image.is_grayscale());
  EXPECT_EQ(image.channels(), 1);
  EXPECT_FALSE(image.has_alpha());

  image(2, 3) = 127;

  EXPECT_EQ(image(2, 3), 127);
}

TEST(Image, GrayscaleAlphaFormat) {
  ten::image<std::uint8_t> image(16, 12, ten::image_format::grayscale_alpha);

  EXPECT_TRUE(image.valid());
  EXPECT_EQ(image.channels(), 2);
  EXPECT_TRUE(image.has_alpha());

  image(2, 3, 0) = 128;
  image(2, 3, 1) = 255;

  EXPECT_EQ(image(2, 3, 0), 128);
  EXPECT_EQ(image(2, 3, 1), 255);
}

TEST(Image, RGBFormat) {
  ten::image<std::uint8_t> image(8, 8, ten::image_format::rgb);

  image(1, 2, 0) = 255;
  image(1, 2, 1) = 128;
  image(1, 2, 2) = 64;

  EXPECT_EQ(image(1, 2, 0), 255);
  EXPECT_EQ(image(1, 2, 1), 128);
  EXPECT_EQ(image(1, 2, 2), 64);
  EXPECT_TRUE(image.is_rgb());
}

TEST(Image, RGBAFormat) {
  ten::image<std::uint8_t> image(8, 8, ten::image_format::rgba);

  EXPECT_TRUE(image.valid());
  EXPECT_EQ(image.channels(), 4);
  EXPECT_TRUE(image.has_alpha());

  image(1, 2, 0) = 255;
  image(1, 2, 1) = 128;
  image(1, 2, 2) = 64;
  image(1, 2, 3) = 200;

  EXPECT_EQ(image(1, 2, 0), 255);
  EXPECT_EQ(image(1, 2, 1), 128);
  EXPECT_EQ(image(1, 2, 2), 64);
  EXPECT_EQ(image(1, 2, 3), 200);
}

TEST(Image, InterleavedLayout) {
  ten::image<std::uint8_t> image(4, 3, ten::image_format::rgb,
                                 ten::image_layout::interleaved);

  EXPECT_TRUE(image.valid());
  EXPECT_EQ(image.layout(), ten::image_layout::interleaved);

  const auto shape = image.shape();

  ASSERT_EQ(shape.size(), 3);
  EXPECT_EQ(shape[0], 3);
  EXPECT_EQ(shape[1], 4);
  EXPECT_EQ(shape[2], 3);

  image(2, 1, 0) = 10;
  image(2, 1, 1) = 20;
  image(2, 1, 2) = 30;

  EXPECT_EQ(image(2, 1, 0), 10);
  EXPECT_EQ(image(2, 1, 1), 20);
  EXPECT_EQ(image(2, 1, 2), 30);
}

TEST(Image, PlanarLayout) {
  ten::image<std::uint8_t> image(4, 3, ten::image_format::rgb,
                                 ten::image_layout::planar);

  EXPECT_TRUE(image.valid());
  EXPECT_EQ(image.layout(), ten::image_layout::planar);

  const auto shape = image.shape();

  ASSERT_EQ(shape.size(), 3);
  EXPECT_EQ(shape[0], 3);
  EXPECT_EQ(shape[1], 3);
  EXPECT_EQ(shape[2], 4);

  image(2, 1, 0) = 10;
  image(2, 1, 1) = 20;
  image(2, 1, 2) = 30;

  EXPECT_EQ(image(2, 1, 0), 10);
  EXPECT_EQ(image(2, 1, 1), 20);
  EXPECT_EQ(image(2, 1, 2), 30);
}

TEST(Image, Fill) {
  ten::image<std::uint8_t> image(4, 4, ten::image_format::rgb);

  image.fill(42);

  for (std::size_t y = 0; y < image.height(); ++y) {
    for (std::size_t x = 0; x < image.width(); ++x) {
      for (std::size_t c = 0; c < image.channels(); ++c) {
        EXPECT_EQ(image(x, y, c), 42);
      }
    }
  }
}

TEST(Image, FillGrayscale) {
  ten::image<std::uint8_t> image(4, 4, ten::image_format::grayscale);

  image.fill_grayscale(128);

  for (std::size_t y = 0; y < image.height(); ++y) {
    for (std::size_t x = 0; x < image.width(); ++x) {
      EXPECT_EQ(image(x, y), 128);
    }
  }
}

TEST(Image, FillRGB) {
  ten::image<std::uint8_t> image(4, 4, ten::image_format::rgb);

  image.fill_rgb(10, 20, 30);

  for (std::size_t y = 0; y < image.height(); ++y) {
    for (std::size_t x = 0; x < image.width(); ++x) {
      EXPECT_EQ(image(x, y, 0), 10);
      EXPECT_EQ(image(x, y, 1), 20);
      EXPECT_EQ(image(x, y, 2), 30);
    }
  }
}

TEST(Image, FillRGBA) {
  ten::image<std::uint8_t> image(4, 4, ten::image_format::rgba);

  image.fill_rgba(10, 20, 30, 40);

  for (std::size_t y = 0; y < image.height(); ++y) {
    for (std::size_t x = 0; x < image.width(); ++x) {
      EXPECT_EQ(image(x, y, 0), 10);
      EXPECT_EQ(image(x, y, 1), 20);
      EXPECT_EQ(image(x, y, 2), 30);
      EXPECT_EQ(image(x, y, 3), 40);
    }
  }
}

TEST(Image, Resize) {
  ten::image<std::uint8_t> image(4, 3, ten::image_format::rgb);

  image.fill(10);
  image.resize(8, 6);

  EXPECT_TRUE(image.valid());
  EXPECT_EQ(image.width(), 8);
  EXPECT_EQ(image.height(), 6);
  EXPECT_EQ(image.channels(), 3);
  EXPECT_EQ(image.size(), 8 * 6 * 3);
}

TEST(Image, SetFormat) {
  ten::image<std::uint8_t> image(4, 3, ten::image_format::rgb);

  image.set_format(ten::image_format::rgba);

  EXPECT_TRUE(image.valid());
  EXPECT_EQ(image.format(), ten::image_format::rgba);
  EXPECT_EQ(image.channels(), 4);
  EXPECT_TRUE(image.has_alpha());
}

TEST(Image, SetLayout) {
  ten::image<std::uint8_t> image(4, 3, ten::image_format::rgb,
                                 ten::image_layout::interleaved);

  image.set_layout(ten::image_layout::planar);

  EXPECT_TRUE(image.valid());
  EXPECT_EQ(image.layout(), ten::image_layout::planar);
  EXPECT_EQ(image.width(), 4);
  EXPECT_EQ(image.height(), 3);
  EXPECT_EQ(image.channels(), 3);
}

TEST(Image, Reset) {
  ten::image<std::uint8_t> image(4, 3, ten::image_format::rgb);

  image.reset();

  EXPECT_TRUE(image.empty());
  EXPECT_EQ(image.width(), 0);
  EXPECT_EQ(image.height(), 0);
  EXPECT_EQ(image.channels(), 0);
}

TEST(Image, DataAccess) {
  ten::image<std::uint8_t> image(2, 2, ten::image_format::rgb);

  ASSERT_NE(image.data(), nullptr);

  image.data()[0] = 100;

  EXPECT_EQ(image.data()[0], 100);
}

TEST(Image, UInt8Pixels) {
  ten::image<std::uint8_t> image(2, 2, ten::image_format::grayscale);

  image(0, 0) = std::uint8_t{0};
  image(1, 0) = std::uint8_t{127};
  image(0, 1) = std::uint8_t{255};

  EXPECT_EQ(image(0, 0), 0);
  EXPECT_EQ(image(1, 0), 127);
  EXPECT_EQ(image(0, 1), 255);
}

TEST(Image, UInt16Pixels) {
  ten::image<std::uint16_t> image(2, 2, ten::image_format::grayscale);

  image(0, 0) = std::uint16_t{0};
  image(1, 0) = std::uint16_t{32768};
  image(0, 1) = std::uint16_t{65535};

  EXPECT_EQ(image(0, 0), 0);
  EXPECT_EQ(image(1, 0), 32768);
  EXPECT_EQ(image(0, 1), 65535);
}

TEST(Image, FloatPixels) {
  ten::image<float> image(2, 2, ten::image_format::rgb);

  image(0, 0, 0) = 0.25f;
  image(0, 0, 1) = 0.5f;
  image(0, 0, 2) = 1.0f;

  EXPECT_FLOAT_EQ(image(0, 0, 0), 0.25f);
  EXPECT_FLOAT_EQ(image(0, 0, 1), 0.5f);
  EXPECT_FLOAT_EQ(image(0, 0, 2), 1.0f);
}

TEST(Image, DoublePixels) {
  ten::image<double> image(2, 2, ten::image_format::rgb);

  image(0, 0, 0) = 0.125;
  image(0, 0, 1) = 0.5;
  image(0, 0, 2) = 0.875;

  EXPECT_DOUBLE_EQ(image(0, 0, 0), 0.125);
  EXPECT_DOUBLE_EQ(image(0, 0, 1), 0.5);
  EXPECT_DOUBLE_EQ(image(0, 0, 2), 0.875);
}

TEST(Image, TypeAliases) {
  static_assert(std::is_same_v<ten::image_u8, ten::image<std::uint8_t>>);
  static_assert(std::is_same_v<ten::image_u16, ten::image<std::uint16_t>>);
  static_assert(std::is_same_v<ten::image_f, ten::image<float>>);
  static_assert(std::is_same_v<ten::image_d, ten::image<double>>);
}

TEST(Image, PlanarAndInterleavedPixelValuesMatch) {
  ten::image<std::uint8_t> interleaved(3, 2, ten::image_format::rgb,
                                       ten::image_layout::interleaved);

  ten::image<std::uint8_t> planar(3, 2, ten::image_format::rgb,
                                  ten::image_layout::planar);

  for (std::size_t y = 0; y < 2; ++y) {
    for (std::size_t x = 0; x < 3; ++x) {
      for (std::size_t c = 0; c < 3; ++c) {
        const auto value = static_cast<std::uint8_t>(x + y * 3 + c * 20);

        interleaved(x, y, c) = value;
        planar(x, y, c) = value;
      }
    }
  }

  for (std::size_t y = 0; y < 2; ++y) {
    for (std::size_t x = 0; x < 3; ++x) {
      for (std::size_t c = 0; c < 3; ++c) {
        EXPECT_EQ(interleaved(x, y, c), planar(x, y, c));
      }
    }
  }
}

#endif
