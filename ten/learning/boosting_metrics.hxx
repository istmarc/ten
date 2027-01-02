#ifndef TEN_LEARNING_BOOSTING_METRICS_HXX
#define TEN_LEARNING_BOOSTING_METRICS_HXX

#include <limits>

namespace ten::ml {

struct boosting_evaluation {
  double mean_squared_error =
      std::numeric_limits<double>::quiet_NaN();

  double root_mean_squared_error =
      std::numeric_limits<double>::quiet_NaN();

  double mean_absolute_error =
      std::numeric_limits<double>::quiet_NaN();

  double accuracy =
      std::numeric_limits<double>::quiet_NaN();

  double log_loss =
      std::numeric_limits<double>::quiet_NaN();
};

} // namespace ten::ml

#endif
