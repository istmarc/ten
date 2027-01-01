#ifndef TEN_DATETIME_HXX
#define TEN_DATETIME_HXX

#include <chrono>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <optional>
#include <ostream>

namespace ten {

/// Month of the year (zero-based).
enum class month : unsigned char {
  jan = 0,
  feb = 1,
  mar = 2,
  apr = 3,
  may = 4,
  jun = 5,
  jul = 6,
  aug = 7,
  sep = 8,
  oct = 9,
  nov = 10,
  dec = 11
};

/// Day of the week (Monday-based).
enum class day : unsigned char {
  mon = 0,
  tue = 1,
  wed = 2,
  thu = 3,
  fri = 4,
  sat = 5,
  sun = 6
};

/// Returns whether a month value is valid.
[[nodiscard]] constexpr bool valid_month(month m) noexcept {
  return static_cast<unsigned char>(m) <=
         static_cast<unsigned char>(month::dec);
}

/// Returns the number of days in a year.
[[nodiscard]] constexpr bool is_leap_year(long year) noexcept {
  return year % 400 == 0 || (year % 4 == 0 && year % 100 != 0);
}

/// Returns the number of days in a month.
[[nodiscard]] constexpr std::size_t
days_in_month(long year, month m) noexcept {
  switch (m) {
  case month::jan:
  case month::mar:
  case month::may:
  case month::jul:
  case month::aug:
  case month::oct:
  case month::dec:
    return 31;

  case month::apr:
  case month::jun:
  case month::sep:
  case month::nov:
    return 30;

  case month::feb:
    return is_leap_year(year) ? 29 : 28;
  }

  return 0;
}

/// Writes a month abbreviation.
inline std::ostream &operator<<(std::ostream &os, month m) {
  constexpr const char *names[] = {
      "jan", "feb", "mar", "apr", "may", "jun",
      "jul", "aug", "sep", "oct", "nov", "dec"};

  if (!valid_month(m))
    return os << "unknown";

  return os << names[static_cast<unsigned char>(m)];
}

/// Writes a weekday abbreviation.
inline std::ostream &operator<<(std::ostream &os, day d) {
  constexpr const char *names[] = {
      "mon", "tue", "wed", "thu", "fri", "sat", "sun"};

  if (static_cast<unsigned char>(d) >
      static_cast<unsigned char>(day::sun))
    return os << "unknown";

  return os << names[static_cast<unsigned char>(d)];
}

/// Calendar date.
struct date {
  long year;
  ten::month month;
  std::size_t day;

  constexpr date(long y, ten::month m, std::size_t d) noexcept
      : year(y), month(m), day(d) {}

  /// Returns whether the year is within std::chrono's supported range.
  [[nodiscard]] constexpr bool valid_year() const noexcept {
    using chrono_year = std::chrono::year;

    return this->year >= static_cast<int>(chrono_year::min()) &&
           this->year <= static_cast<int>(chrono_year::max());
  }

  /// Returns whether the date represents a valid calendar day.
  [[nodiscard]] constexpr bool valid() const noexcept {
    return valid_year() && valid_month(month) && this->day >= 1 &&
           this->day <= ten::days_in_month(this->year, this->month);
  }

  /// Returns the number of days in this date's month.
  [[nodiscard]] constexpr std::size_t days_in_month() const noexcept {
    return ten::days_in_month(year, month);
  }

  /// Returns whether this date belongs to a leap year.
  [[nodiscard]] constexpr bool leap_year() const noexcept {
    return is_leap_year(year);
  }

  /// Returns the weekday, or std::nullopt for an invalid date.
  [[nodiscard]] std::optional<ten::day> weekday() const noexcept {
    if (!valid())
      return std::nullopt;

    const std::chrono::year_month_day ymd{
        std::chrono::year{static_cast<int>(year)},
        std::chrono::month{static_cast<unsigned>(month) + 1},
        std::chrono::day{static_cast<unsigned>(day)}};

    const std::chrono::weekday wd{
        std::chrono::sys_days{ymd}};

    return static_cast<ten::day>(wd.iso_encoding() - 1);
  }

  /// Converts the date to std::chrono::year_month_day.
  [[nodiscard]] std::optional<std::chrono::year_month_day>
  to_chrono() const noexcept {
    if (!valid())
      return std::nullopt;

    return std::chrono::year_month_day{
        std::chrono::year{static_cast<int>(year)},
        std::chrono::month{static_cast<unsigned>(month) + 1},
        std::chrono::day{static_cast<unsigned>(day)}};
  }

  /// Constructs a date from std::chrono::year_month_day.
  [[nodiscard]] static constexpr date
  from_chrono(std::chrono::year_month_day ymd) noexcept {
    return date{
        static_cast<int>(ymd.year()),
        static_cast<ten::month>(static_cast<unsigned>(ymd.month()) - 1),
        static_cast<unsigned>(ymd.day())};
  }

  /// Defaulted comparisons.
  constexpr bool operator==(const date &) const noexcept = default;
  constexpr auto operator<=>(const date &) const noexcept = default;
};

/// Writes a date in ISO 8601 format: YYYY-MM-DD.
inline std::ostream &operator<<(std::ostream &os, const date &d) {
  const auto old_fill = os.fill('0');

  os << std::setw(4) << d.year << '-'
     << std::setw(2) << static_cast<unsigned>(d.month) + 1 << '-'
     << std::setw(2) << d.day;

  os.fill(old_fill);
  return os;
}

} // namespace ten

#endif
