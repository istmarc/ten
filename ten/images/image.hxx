/// \file ten/images/image.hxx
#ifndef TEN_IMAGES_IMAGE_HXX
#define TEN_IMAGES_IMAGE_HXX

#include <algorithm>
#include <cstddef>
#include <type_traits>
#include <utility>
#include <vector>

#include <ten/tensor.hxx>

namespace ten {

/// Image pixel format.
enum class image_format : unsigned char {
  grayscale = 1,
  grayscale_alpha = 2,
  rgb = 3,
  rgba = 4
};

/// Image memory layout.
enum class image_layout : unsigned char {
  /// Interleaved channels: HWC.
  /// Example: RGB RGB RGB ...
  interleaved,

  /// Planar channels: CHW.
  /// Example: RRR... GGG... BBB...
  planar
};

/// Returns the number of channels in an image format.
[[nodiscard]] constexpr std::size_t channels(image_format format) noexcept {
  return static_cast<std::size_t>(format);
}

/// Checks whether an image format is supported.
[[nodiscard]] constexpr bool valid_image_format(image_format format) noexcept {
  return format == image_format::grayscale ||
         format == image_format::grayscale_alpha ||
         format == image_format::rgb || format == image_format::rgba;
}

/// Image container backed by ten::tensor.
template <typename T = unsigned char> class image {
  static_assert(std::is_arithmetic_v<T>,
                "Image pixel type must be arithmetic.");

public:
  using value_type = T;
  using tensor_type = ten::tensor<T>;

  /// Default constructor
  image() noexcept = default;

  /// Constructs an image with the requested dimensions and layout.
  ///
  /// Interleaved: tensor shape = {height, width, channels}
  /// Planar:      tensor shape = {channels, height, width}
  explicit image(std::size_t width, std::size_t height,
                 image_format format = image_format::rgb,
                 image_layout layout = image_layout::interleaved)
      : _width(width), _height(height), _format(format), _layout(layout),
        _data(make_shape(width, height, format, layout), false,
              ten::storage_order::row_major) {}

  /// Constructs an image from an existing tensor.
  ///
  /// The tensor must have rank 3 and dimensions compatible
  /// with the specified format and layout.
  explicit image(tensor_type data, image_format format,
                 image_layout layout = image_layout::interleaved)
      : _format(format), _layout(layout), _data(std::move(data)) {
    if (valid_image_format(format) && _data.rank() == 3) {
      if (layout == image_layout::interleaved) {
        _height = _data.dim(0);
        _width = _data.dim(1);
      } else {
        _height = _data.dim(1);
        _width = _data.dim(2);
      }
    }
  }

  /// Image dimensions.
  [[nodiscard]] std::size_t width() const noexcept { return _width; }

  [[nodiscard]] std::size_t height() const noexcept { return _height; }

  [[nodiscard]] std::size_t channels() const noexcept {
    return empty() ? 0 : ten::channels(_format);
  }

  [[nodiscard]] std::size_t size() const noexcept { return _data.size(); }

  [[nodiscard]] std::size_t pixel_count() const noexcept {
    return _width * _height;
  }

  [[nodiscard]] bool empty() const noexcept {
    return _width == 0 || _height == 0 || _data.empty();
  }

  [[nodiscard]] bool has_alpha() const noexcept {
    return _format == image_format::grayscale_alpha ||
           _format == image_format::rgba;
  }

  [[nodiscard]] bool is_grayscale() const noexcept {
    return _format == image_format::grayscale ||
           _format == image_format::grayscale_alpha;
  }

  [[nodiscard]] bool is_rgb() const noexcept {
    return _format == image_format::rgb || _format == image_format::rgba;
  }

  [[nodiscard]] image_format format() const noexcept { return _format; }

  [[nodiscard]] image_layout layout() const noexcept { return _layout; }

  /// Checks dimensions, format, and tensor storage layout.
  [[nodiscard]] bool valid() const noexcept {
    if (!valid_image_format(_format) || _data.rank() != 3)
      return false;

    if (_data.storage_order() != ten::storage_order::row_major)
      return false;

    if (_layout == image_layout::interleaved) {
      return _data.dim(0) == _height && _data.dim(1) == _width &&
             _data.dim(2) == channels();
    }

    return _data.dim(0) == channels() && _data.dim(1) == _height &&
           _data.dim(2) == _width;
  }

  /// Accesses a pixel channel using image coordinates.
  ///
  /// Coordinates are always (x, y, channel), independently
  /// of the underlying tensor layout.
  [[nodiscard]] T &operator()(std::size_t x, std::size_t y,
                              std::size_t channel) noexcept {
    if (_layout == image_layout::interleaved)
      return _data(y, x, channel);

    return _data(channel, y, x);
  }

  [[nodiscard]] const T &operator()(std::size_t x, std::size_t y,
                                    std::size_t channel) const noexcept {
    if (_layout == image_layout::interleaved)
      return _data(y, x, channel);

    return _data(channel, y, x);
  }

  /// Accesses a single-channel pixel.
  [[nodiscard]] T &operator()(std::size_t x, std::size_t y) noexcept {
    return (*this)(x, y, 0);
  }

  [[nodiscard]] const T &operator()(std::size_t x,
                                    std::size_t y) const noexcept {
    return (*this)(x, y, 0);
  }

  /// Returns the underlying tensor.
  [[nodiscard]] tensor_type &tensor() noexcept { return _data; }

  [[nodiscard]] const tensor_type &tensor() const noexcept { return _data; }

  /// Returns the underlying contiguous pixel storage.
  [[nodiscard]] T *data() noexcept { return _data.data(); }

  [[nodiscard]] const T *data() const noexcept { return _data.data(); }

  /// Returns the tensor shape.
  [[nodiscard]] const std::vector<std::size_t> &shape() const noexcept {
    return _data.shape();
  }

  /// Fills the entire image with a value.
  void fill(T value) noexcept {
    std::fill_n(_data.data(), _data.size(), value);
  }

  /// Fills a grayscale image.
  void fill_grayscale(T value) noexcept {
    if (channels() == 1)
      fill(value);
  }

  /// Fills an RGB image.
  void fill_rgb(T red, T green, T blue) noexcept {
    if (_format != image_format::rgb && _format != image_format::rgba)
      return;
    for (std::size_t y = 0; y < _height; ++y) {
      for (std::size_t x = 0; x < _width; ++x) {
        (*this)(x, y, 0) = red;
        (*this)(x, y, 1) = green;
        (*this)(x, y, 2) = blue;
      }
    }
  }

  /// Fills an RGBA image.
  void fill_rgba(T red, T green, T blue, T alpha) noexcept {
    if (_format != image_format::rgba)
      return;
    for (std::size_t y = 0; y < _height; ++y) {
      for (std::size_t x = 0; x < _width; ++x) {
        (*this)(x, y, 0) = red;
        (*this)(x, y, 1) = green;
        (*this)(x, y, 2) = blue;
        (*this)(x, y, 3) = alpha;
      }
    }
  }

  /// Resizes the image and reallocates its storage.
  /// Existing pixel values are not preserved.
  void resize(std::size_t width, std::size_t height) {
    _width = width;
    _height = height;
    _data = tensor_type(make_shape(width, height, _format, _layout), false,
                        ten::storage_order::row_major);
  }

  /// Changes the image format and reallocates its storage.
  void set_format(image_format format) {
    if (!valid_image_format(format))
      return;
    _format = format;
    _data = tensor_type(make_shape(_width, _height, _format, _layout), false,
                        ten::storage_order::row_major);
  }

  /// Changes the memory layout and reallocates its storage.
  void set_layout(image_layout layout) {
    _layout = layout;
    _data = tensor_type(make_shape(_width, _height, _format, _layout), false,
                        ten::storage_order::row_major);
  }

  /// Reallocates the image with a new format and layout.
  void reset(std::size_t width, std::size_t height,
             image_format format = image_format::rgb,
             image_layout layout = image_layout::interleaved) {
    if (width == 0 || height == 0 || !valid_image_format(format)) {
      reset();
      return;
    }

    _data = tensor_type(make_shape(width, height, format, layout), false,
                        ten::storage_order::row_major);

    _width = width;
    _height = height;
    _format = format;
    _layout = layout;
  }

  /// Clears the image and restores its default metadata.
  void reset() noexcept {
    _data = tensor_type::make_default();

    _width = 0;
    _height = 0;
    _format = image_format::rgb;
    _layout = image_layout::interleaved;
  }

private:
  [[nodiscard]] static std::vector<std::size_t>
  make_shape(std::size_t width, std::size_t height, image_format format,
             image_layout layout) {
    const std::size_t count = ten::channels(format);
    if (layout == image_layout::interleaved)
      return {height, width, count};
    return {count, height, width};
  }

  std::size_t _width = 0;
  std::size_t _height = 0;
  image_format _format = image_format::rgb;
  image_layout _layout = image_layout::interleaved;
  tensor_type _data = tensor_type::make_default();
};

/// Common image type aliases.
using image_u8 = image<unsigned char>;
using image_u16 = image<unsigned short>;
using image_f = image<float>;
using image_d = image<double>;

using grayscale_image = image<unsigned char>;
using rgb_image = image<unsigned char>;
using rgba_image = image<unsigned char>;

using grayscale_image_f = image<float>;
using rgb_image_f = image<float>;
using rgba_image_f = image<float>;

} // namespace ten

#endif
