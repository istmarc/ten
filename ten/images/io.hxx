/// \file ten/images/io.hxx
#ifndef TEN_IMAGES_IO_HXX
#define TEN_IMAGES_IO_HXX

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

// stb_image and stb_image_write are implemented as static functions
// so this header can safely be included in multiple translation units.
#ifndef STB_IMAGE_IMPLEMENTATION
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include <stb_image.h>
#endif

#ifndef STB_IMAGE_WRITE_IMPLEMENTATION
#define STB_IMAGE_WRITE_STATIC
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>
#endif

#include <ten/images/image.hxx>

namespace ten::images {

/// Supported image file formats.
enum class file_format : unsigned char { png, jpeg, unknown };

/// Returns the file format inferred from the extension.
[[nodiscard]] inline file_format
get_file_format(const std::filesystem::path &path) {
  std::string extension = path.extension().string();

  std::transform(
      extension.begin(), extension.end(), extension.begin(),
      [](unsigned char c) { return static_cast<char>(std::tolower(c)); });

  if (extension == ".png")
    return file_format::png;

  if (extension == ".jpg" || extension == ".jpeg")
    return file_format::jpeg;

  return file_format::unknown;
}

namespace detail {

template <typename T>
[[nodiscard]] constexpr unsigned char to_u8(T value) noexcept {
  if constexpr (std::is_floating_point_v<T>) {
    if (!std::isfinite(value))
      return 0;

    const T normalized = std::clamp(value, T{0}, T{1});
    return static_cast<unsigned char>(normalized * T{255} + T{0.5});
  } else {
    const T clamped = std::clamp(value, T{0}, static_cast<T>(255));

    return static_cast<unsigned char>(clamped);
  }
}

template <typename T>
[[nodiscard]] constexpr T from_u8(unsigned char value) noexcept {
  if constexpr (std::is_floating_point_v<T>) {
    return static_cast<T>(value) / T{255};
  } else {
    return static_cast<T>(value);
  }
}

[[nodiscard]] inline std::string
extension_error(const std::filesystem::path &path) {
  return "Unsupported image extension: " + path.extension().string();
}

} // namespace detail

/// Reads an image from disk.
///
/// Supported formats: PNG, JPG, JPEG.
///
/// Floating-point image types use normalized pixel values in [0, 1].
/// Integral image types use pixel values in [0, 255].
///
/// \param path Image filename.
/// \param format Desired pixel format.
/// \param layout Desired memory layout.
/// \param error Optional error message output.
///
/// \return The decoded image, or std::nullopt on failure.
template <typename T = unsigned char>
[[nodiscard]] inline std::optional<ten::image<T>>
read_image(const std::filesystem::path &path,
           image_format format = image_format::rgb,
           image_layout layout = image_layout::interleaved,
           std::string *error = nullptr) {

  static_assert(std::is_arithmetic_v<T>,
                "Image pixel type must be arithmetic.");

  if (error)
    error->clear();

  if (!valid_image_format(format)) {
    if (error)
      *error = "Invalid image pixel format.";
    return std::nullopt;
  }

  if (get_file_format(path) == file_format::unknown) {
    if (error)
      *error = detail::extension_error(path);
    return std::nullopt;
  }

  const std::string filename = path.string();

  int width = 0;
  int height = 0;
  int source_channels = 0;

  const int desired_channels = static_cast<int>(ten::channels(format));

  using image_ptr = std::unique_ptr<stbi_uc, decltype(&stbi_image_free)>;

  image_ptr pixels(stbi_load(filename.c_str(), &width, &height,
                             &source_channels, desired_channels),
                   &stbi_image_free);

  if (!pixels) {
    if (error) {
      const char *reason = stbi_failure_reason();
      *error = reason ? reason : "Failed to decode image.";
    }
    return std::nullopt;
  }

  if (width <= 0 || height <= 0) {
    if (error)
      *error = "Invalid image dimensions.";
    return std::nullopt;
  }

  ten::image<T> result(static_cast<std::size_t>(width),
                       static_cast<std::size_t>(height), format, layout);

  const std::size_t channel_count = ten::channels(format);

  // Convert the interleaved decoder output into the requested layout.
  for (std::size_t y = 0; y < result.height(); ++y) {
    for (std::size_t x = 0; x < result.width(); ++x) {
      const std::size_t offset = (y * result.width() + x) * channel_count;

      for (std::size_t c = 0; c < channel_count; ++c) {
        result(x, y, c) = detail::from_u8<T>(pixels.get()[offset + c]);
      }
    }
  }

  return result;
}

/// Writes an image to disk.
///
/// Supported formats: PNG, JPG, JPEG.
///
/// PNG preserves all four supported pixel formats.
/// JPEG does not support alpha; alpha is discarded.
///
/// Floating-point images are expected to contain normalized values
/// in [0, 1]. Integral images are expected to contain values in [0, 255].
///
/// \param path Output filename.
/// \param source Image to write.
/// \param jpeg_quality JPEG quality in [1, 100].
/// \param error Optional error message output.
///
/// \return true on success, false on failure.
template <typename T>
[[nodiscard]] inline bool
write_image(const std::filesystem::path &path, const ten::image<T> &source,
            int jpeg_quality = 95, std::string *error = nullptr) {

  static_assert(std::is_arithmetic_v<T>,
                "Image pixel type must be arithmetic.");

  if (error)
    error->clear();

  if (!source.valid() || source.empty()) {
    if (error)
      *error = "Invalid or empty source image.";
    return false;
  }

  const file_format format = get_file_format(path);

  if (format == file_format::unknown) {
    if (error)
      *error = detail::extension_error(path);
    return false;
  }

  jpeg_quality = std::clamp(jpeg_quality, 1, 100);

  // PNG supports grayscale, grayscale-alpha, RGB and RGBA.
  // JPEG supports grayscale and RGB.
  image_format output_format = source.format();

  if (format == file_format::jpeg) {
    if (source.is_grayscale())
      output_format = image_format::grayscale;
    else
      output_format = image_format::rgb;
  }

  const int output_channels = static_cast<int>(ten::channels(output_format));

  const std::size_t width = source.width();
  const std::size_t height = source.height();

  // stb_image_write expects interleaved pixel storage.
  std::vector<unsigned char> pixels(width * height *
                                    static_cast<std::size_t>(output_channels));

  for (std::size_t y = 0; y < height; ++y) {
    for (std::size_t x = 0; x < width; ++x) {
      const std::size_t offset =
          (y * width + x) * static_cast<std::size_t>(output_channels);

      for (int c = 0; c < output_channels; ++c) {
        pixels[offset + static_cast<std::size_t>(c)] =
            detail::to_u8(source(x, y, static_cast<std::size_t>(c)));
      }
    }
  }

  const std::string filename = path.string();

  int success = 0;

  if (format == file_format::png) {
    const int stride =
        static_cast<int>(width * static_cast<std::size_t>(output_channels));

    success = stbi_write_png(filename.c_str(), static_cast<int>(width),
                             static_cast<int>(height), output_channels,
                             pixels.data(), stride);
  } else {
    success = stbi_write_jpg(filename.c_str(), static_cast<int>(width),
                             static_cast<int>(height), output_channels,
                             pixels.data(), jpeg_quality);
  }

  if (!success && error)
    *error = "Failed to write image: " + filename;

  return success != 0;
}

} // namespace ten::images

namespace ten {

// Convenience aliases in the main TEN namespace.
using images::read_image;
using images::write_image;

} // namespace ten

#endif
