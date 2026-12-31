#ifndef TEN_LEARNING_GLM_HXX
#define TEN_LEARNING_GLM_HXX

#include <ten/linalg>
#include <ten/tensor>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace ten::ml {

enum class glm_family { gaussian, binomial, poisson, gamma, inverse_gaussian };

enum class glm_link {
  automatic,
  identity,
  log,
  inverse,
  sqrt,
  logit,
  probit,
  cloglog,
  inverse_square
};

enum class glm_algorithm { irls, coordinate_descent, lbfgs };

enum class glm_penalty { none, ridge, lasso, elastic_net };

struct glm_options {
  glm_family family = glm_family::gaussian;
  glm_link link = glm_link::automatic;
  glm_algorithm algorithm = glm_algorithm::irls;
  glm_penalty penalty = glm_penalty::none;

  double lambda = 0.0;
  double alpha = 0.5;

  bool fit_intercept = true;

  std::size_t max_iterations = 1000;
  std::size_t max_line_search_iterations = 40;
  std::size_t lbfgs_history = 10;

  double tolerance = 1e-8;
  double line_search_factor = 0.5;
  double armijo = 1e-4;

  double minimum_mean = 1e-12;
  double maximum_mean = 1e12;
};

namespace glm_details {

inline constexpr double pi = 3.141592653589793238462643383279502884;

inline double clamp(double x, double lo, double hi) noexcept {
  return std::max(lo, std::min(x, hi));
}

inline double soft_threshold(double x, double threshold) noexcept {
  if (x > threshold)
    return x - threshold;
  if (x < -threshold)
    return x + threshold;
  return 0.0;
}

inline glm_link default_link(glm_family family) noexcept {
  switch (family) {
  case glm_family::gaussian:
    return glm_link::identity;
  case glm_family::binomial:
    return glm_link::logit;
  case glm_family::poisson:
  case glm_family::gamma:
  case glm_family::inverse_gaussian:
    return glm_link::log;
  }
  return glm_link::identity;
}

inline double inverse_link(glm_link link, double eta) noexcept {
  switch (link) {
  case glm_link::identity:
    return eta;
  case glm_link::log:
    return std::exp(clamp(eta, -700.0, 700.0));
  case glm_link::inverse:
    return 1.0 / eta;
  case glm_link::sqrt:
    return eta * eta;
  case glm_link::inverse_square:
    return 1.0 / std::sqrt(eta);
  case glm_link::logit:
    if (eta >= 0.0) {
      const double e = std::exp(-std::min(eta, 700.0));
      return 1.0 / (1.0 + e);
    } else {
      const double e = std::exp(std::max(eta, -700.0));
      return e / (1.0 + e);
    }
  case glm_link::probit:
    return 0.5 * std::erfc(-eta / std::sqrt(2.0));
  case glm_link::cloglog:
    return -std::expm1(-std::exp(clamp(eta, -700.0, 700.0)));
  case glm_link::automatic:
    break;
  }
  return eta;
}

inline double link_derivative(glm_link link, double mu) noexcept {
  switch (link) {
  case glm_link::identity:
    return 1.0;
  case glm_link::log:
    return 1.0 / mu;
  case glm_link::inverse:
    return -1.0 / (mu * mu);
  case glm_link::sqrt:
    return 0.5 / std::sqrt(mu);
  case glm_link::inverse_square:
    return -2.0 / (mu * mu * mu);
  case glm_link::logit:
    return 1.0 / (mu * (1.0 - mu));
  case glm_link::probit: {
    const double z = std::sqrt(2.0) * std::erf(2.0 * mu - 1.0);
    const double density = std::exp(-0.5 * z * z) / std::sqrt(2.0 * pi);
    return 1.0 / std::max(density, 1e-300);
  }
  case glm_link::cloglog:
    return 1.0 / ((1.0 - mu) * -std::log1p(-mu));
  case glm_link::automatic:
    break;
  }
  return 1.0;
}

inline double variance(glm_family family, double mu) noexcept {
  switch (family) {
  case glm_family::gaussian:
    return 1.0;
  case glm_family::binomial:
    return mu * (1.0 - mu);
  case glm_family::poisson:
    return mu;
  case glm_family::gamma:
    return mu * mu;
  case glm_family::inverse_gaussian:
    return mu * mu * mu;
  }
  return 1.0;
}

inline double unit_deviance(glm_family family, double y, double mu) noexcept {
  switch (family) {
  case glm_family::gaussian:
    return (y - mu) * (y - mu);

  case glm_family::binomial:
    if (y == 0.0)
      return -2.0 * std::log1p(-mu);
    if (y == 1.0)
      return -2.0 * std::log(mu);
    return 2.0 * (y * std::log(y / mu) +
                  (1.0 - y) * std::log((1.0 - y) / (1.0 - mu)));

  case glm_family::poisson:
    return y == 0.0 ? 2.0 * mu : 2.0 * (y * std::log(y / mu) - (y - mu));

  case glm_family::gamma:
    return 2.0 * ((y - mu) / mu - std::log(y / mu));

  case glm_family::inverse_gaussian:
    return (y - mu) * (y - mu) / (y * mu * mu);
  }
  return 0.0;
}

inline double loss(glm_family family, double y, double mu) noexcept {
  switch (family) {
  case glm_family::gaussian:
    return 0.5 * (y - mu) * (y - mu);

  case glm_family::binomial:
    return -(y * std::log(mu) + (1.0 - y) * std::log1p(-mu));

  case glm_family::poisson:
    return mu - y * std::log(mu);

  case glm_family::gamma:
    return std::log(mu) + y / mu;

  case glm_family::inverse_gaussian:
    return 0.5 * (y - mu) * (y - mu) / (y * mu * mu * mu);
  }
  return 0.0;
}

inline double loss_derivative(glm_family family, double y, double mu) noexcept {
  switch (family) {
  case glm_family::gaussian:
    return mu - y;
  case glm_family::binomial:
    return (mu - y) / (mu * (1.0 - mu));
  case glm_family::poisson:
    return 1.0 - y / mu;
  case glm_family::gamma:
    return 1.0 / mu - y / (mu * mu);
  case glm_family::inverse_gaussian:
    return (mu - y) / (y * mu * mu * mu) -
           1.5 * (y - mu) * (y - mu) / (y * mu * mu * mu * mu);
  }
  return 0.0;
}

} // namespace glm_details

template <typename T = float> class glm {
  static_assert(std::is_floating_point_v<T>,
                "GLM requires a floating-point tensor type");

  using vector_type = ten::tensor<T>;
  using matrix_type = ten::tensor<T>;

  glm_options _options{};
  glm_link _link = glm_link::identity;

  vector_type _beta = vector_type::make_default();
  vector_type _fitted = vector_type::make_default();

  double _deviance = std::numeric_limits<double>::infinity();
  double _objective = std::numeric_limits<double>::infinity();

  std::size_t _iterations = 0;
  bool _is_fitted = false;

  [[nodiscard]] std::size_t
  parameter_count(const matrix_type &X) const noexcept {
    return X.dim(1) + (_options.fit_intercept ? 1 : 0);
  }

  [[nodiscard]] matrix_type design_matrix(const matrix_type &x) const {
    const std::size_t m = x.dim(0);
    const std::size_t n = x.dim(1);
    const std::size_t offset = _options.fit_intercept ? 1 : 0;

    matrix_type X({m, n + offset});

    for (std::size_t i = 0; i < m; ++i) {
      if (offset)
        X(i, 0) = T{1};

      for (std::size_t j = 0; j < n; ++j)
        X(i, j + offset) = x(i, j);
    }
    return X;
  }

  [[nodiscard]] double penalty_value(const vector_type &beta) const noexcept {
    const double l1 = _options.lambda * _options.alpha;
    const double l2 = _options.lambda * (1.0 - _options.alpha);

    double result = 0.0;
    for (std::size_t j = 0; j < beta.size(); ++j) {
      if (_options.fit_intercept && j == 0)
        continue;

      const double b = static_cast<double>(beta[j]);
      if (_options.penalty == glm_penalty::ridge ||
          _options.penalty == glm_penalty::elastic_net)
        result += 0.5 * l2 * b * b;

      if (_options.penalty == glm_penalty::lasso ||
          _options.penalty == glm_penalty::elastic_net)
        result += l1 * std::abs(b);
    }
    return result;
  }

  [[nodiscard]] double objective(const matrix_type &X, const vector_type &y,
                                 const vector_type &beta) const noexcept {
    const std::size_t m = X.dim(0);
    double result = 0.0;

    for (std::size_t i = 0; i < m; ++i) {
      double eta = 0.0;
      for (std::size_t j = 0; j < X.dim(1); ++j)
        eta += static_cast<double>(X(i, j)) * static_cast<double>(beta[j]);

      double mu = glm_details::inverse_link(_link, eta);
      mu = valid_mean(mu);

      result +=
          glm_details::loss(_options.family, static_cast<double>(y[i]), mu);
    }

    return result / static_cast<double>(m) + penalty_value(beta);
  }

  [[nodiscard]] double valid_mean(double mu) const noexcept {
    const double lo = _options.minimum_mean;
    const double hi = _options.maximum_mean;

    if (_options.family == glm_family::binomial)
      return glm_details::clamp(mu, lo, 1.0 - lo);

    if (_options.family == glm_family::poisson ||
        _options.family == glm_family::gamma ||
        _options.family == glm_family::inverse_gaussian)
      return glm_details::clamp(mu, lo, hi);

    return mu;
  }

  [[nodiscard]] bool valid_data(const matrix_type &X,
                                const vector_type &y) const noexcept {
    if (X.rank() != 2 || y.rank() != 1 || X.dim(0) == 0 || X.dim(1) == 0 ||
        X.dim(0) != y.size())
      return false;

    for (std::size_t i = 0; i < y.size(); ++i) {
      const double v = static_cast<double>(y[i]);
      if (!std::isfinite(v))
        return false;

      if (_options.family == glm_family::binomial && (v < 0.0 || v > 1.0))
        return false;

      if ((_options.family == glm_family::poisson ||
           _options.family == glm_family::gamma ||
           _options.family == glm_family::inverse_gaussian) &&
          v < 0.0)
        return false;

      if ((_options.family == glm_family::gamma ||
           _options.family == glm_family::inverse_gaussian) &&
          v == 0.0)
        return false;
    }

    return true;
  }

  void compute_eta_mu(const matrix_type &X, const vector_type &beta,
                      std::vector<double> &eta, std::vector<double> &mu) const {
    const std::size_t m = X.dim(0);
    const std::size_t n = X.dim(1);

    for (std::size_t i = 0; i < m; ++i) {
      double value = 0.0;
      for (std::size_t j = 0; j < n; ++j)
        value += static_cast<double>(X(i, j)) * static_cast<double>(beta[j]);

      eta[i] = value;
      mu[i] = valid_mean(glm_details::inverse_link(_link, value));
    }
  }

  [[nodiscard]] bool
  solve_weighted_least_squares(const matrix_type &X, const vector_type &y,
                               const std::vector<double> &weights,
                               const std::vector<double> &working,
                               vector_type &beta) const {
    const std::size_t m = X.dim(0);
    const std::size_t n = X.dim(1);

    const double root_lambda =
        std::sqrt(_options.lambda * (1.0 - _options.alpha));

    const bool ridge = _options.penalty == glm_penalty::ridge ||
                       _options.penalty == glm_penalty::elastic_net;

    const std::size_t extra = ridge && _options.lambda > 0.0 ? n : 0;

    matrix_type A({m + extra, n});
    vector_type b({m + extra});

    for (std::size_t i = 0; i < m; ++i) {
      const double sw = std::sqrt(weights[i]);
      b[i] = static_cast<T>(sw * working[i]);

      for (std::size_t j = 0; j < n; ++j)
        A(i, j) = static_cast<T>(sw * static_cast<double>(X(i, j)));
    }

    if (extra) {
      for (std::size_t j = 0; j < n; ++j) {
        const bool intercept = _options.fit_intercept && j == 0;
        A(m + j, j) = intercept ? T{0} : static_cast<T>(root_lambda);
        b[m + j] = T{0};
      }
    }

    auto result = ten::linalg::least_squares(A, b, ten::linalg::ls_method::qr);

    if (!result.success())
      return false;

    for (std::size_t j = 0; j < n; ++j)
      beta[j] = result.x[j];

    return true;
  }

  [[nodiscard]] bool coordinate_weighted_least_squares(
      const matrix_type &X, const std::vector<double> &weights,
      const std::vector<double> &working, vector_type &beta) const {
    const std::size_t m = X.dim(0);
    const std::size_t n = X.dim(1);

    const double l1 = _options.lambda * _options.alpha;
    const double l2 = _options.lambda * (1.0 - _options.alpha);

    std::vector<double> residual(m, 0.0);

    for (std::size_t i = 0; i < m; ++i) {
      double fitted = 0.0;
      for (std::size_t j = 0; j < n; ++j)
        fitted += static_cast<double>(X(i, j)) * static_cast<double>(beta[j]);
      residual[i] = working[i] - fitted;
    }

    for (std::size_t iteration = 0; iteration < _options.max_iterations;
         ++iteration) {
      double largest_change = 0.0;

      for (std::size_t j = 0; j < n; ++j) {
        double gradient = 0.0;
        double hessian = 0.0;

        for (std::size_t i = 0; i < m; ++i) {
          const double xij = static_cast<double>(X(i, j));
          gradient += weights[i] * xij * residual[i];
          hessian += weights[i] * xij * xij;
        }

        const bool intercept = _options.fit_intercept && j == 0;
        if (!intercept)
          hessian += l2;

        if (hessian <= 1e-20)
          continue;

        const double old_value = static_cast<double>(beta[j]);

        const double raw = old_value + gradient / hessian;

        const double new_value =
            intercept ? raw : glm_details::soft_threshold(raw, l1 / hessian);

        const double delta = new_value - old_value;

        if (!std::isfinite(new_value))
          return false;

        beta[j] = static_cast<T>(new_value);

        if (delta != 0.0) {
          for (std::size_t i = 0; i < m; ++i)
            residual[i] -= static_cast<double>(X(i, j)) * delta;
        }

        largest_change = std::max(largest_change, std::abs(delta));
      }

      if (largest_change <= _options.tolerance)
        return true;
    }

    return false;
  }

  [[nodiscard]] bool irls(const matrix_type &X, const vector_type &y) {
    const std::size_t m = X.dim(0);
    const std::size_t n = X.dim(1);

    std::vector<double> eta(m), mu(m);
    std::vector<double> weights(m), working(m);

    for (std::size_t iteration = 0; iteration < _options.max_iterations;
         ++iteration) {
      compute_eta_mu(X, _beta, eta, mu);

      for (std::size_t i = 0; i < m; ++i) {
        const double d = glm_details::link_derivative(_link, mu[i]);
        const double v = glm_details::variance(_options.family, mu[i]);

        const double denominator = v * d * d;

        if (!std::isfinite(denominator) || denominator <= 1e-20)
          return false;

        weights[i] = 1.0 / denominator;
        working[i] = eta[i] + (static_cast<double>(y[i]) - mu[i]) * d;

        if (!std::isfinite(weights[i]) || !std::isfinite(working[i]))
          return false;
      }

      vector_type candidate = _beta;

      const bool l1 = _options.penalty == glm_penalty::lasso ||
                      (_options.penalty == glm_penalty::elastic_net &&
                       _options.lambda > 0.0 && _options.alpha > 0.0);

      const bool success =
          l1 ? coordinate_weighted_least_squares(X, weights, working, candidate)
             : solve_weighted_least_squares(X, y, weights, working, candidate);

      if (!success)
        return false;

      double change = 0.0;
      for (std::size_t j = 0; j < n; ++j)
        change = std::max(change, std::abs(static_cast<double>(candidate[j]) -
                                           static_cast<double>(_beta[j])));

      _beta = candidate;
      _iterations = iteration + 1;

      if (change <= _options.tolerance)
        return true;
    }

    return false;
  }

  [[nodiscard]] bool coordinate_descent(const matrix_type &X,
                                        const vector_type &y) {
    const std::size_t m = X.dim(0);
    const std::size_t n = X.dim(1);

    std::vector<double> eta(m), mu(m);

    for (std::size_t iteration = 0; iteration < _options.max_iterations;
         ++iteration) {
      compute_eta_mu(X, _beta, eta, mu);

      std::vector<double> gradient(n, 0.0);
      std::vector<double> hessian(n, 0.0);

      for (std::size_t i = 0; i < m; ++i) {
        const double dmu = 1.0 / glm_details::link_derivative(_link, mu[i]);

        const double score =
            glm_details::loss_derivative(_options.family,
                                         static_cast<double>(y[i]), mu[i]) *
            dmu;

        const double curvature =
            1.0 / glm_details::variance(_options.family, mu[i]);

        for (std::size_t j = 0; j < n; ++j) {
          const double xij = static_cast<double>(X(i, j));
          gradient[j] += score * xij;
          hessian[j] += curvature * xij * xij;
        }
      }

      double largest_change = 0.0;

      for (std::size_t j = 0; j < n; ++j) {
        const bool intercept = _options.fit_intercept && j == 0;

        const double l1 = intercept ? 0.0 : _options.lambda * _options.alpha;
        const double l2 =
            intercept ? 0.0 : _options.lambda * (1.0 - _options.alpha);

        hessian[j] = std::max(hessian[j] / static_cast<double>(m) + l2, 1e-12);

        const double old_value = static_cast<double>(_beta[j]);

        const double raw = old_value - (gradient[j] / static_cast<double>(m) +
                                        l2 * old_value) /
                                           hessian[j];

        const double new_value =
            glm_details::soft_threshold(raw, l1 / hessian[j]);

        _beta[j] = static_cast<T>(new_value);

        largest_change =
            std::max(largest_change, std::abs(new_value - old_value));
      }

      _iterations = iteration + 1;

      if (largest_change <= _options.tolerance)
        return true;
    }

    return false;
  }

  [[nodiscard]] bool lbfgs(const matrix_type &X, const vector_type &y) {
    if (_options.penalty == glm_penalty::lasso ||
        _options.penalty == glm_penalty::elastic_net)
      return false;

    const std::size_t m = X.dim(0);
    const std::size_t n = X.dim(1);

    using work_vector = std::vector<double>;

    std::vector<work_vector> s_history;
    std::vector<work_vector> y_history;
    std::vector<double> rho_history;

    auto evaluate = [&](const work_vector &b, work_vector &g) -> double {
      double f = 0.0;
      g.assign(n, 0.0);

      for (std::size_t i = 0; i < m; ++i) {
        double eta = 0.0;
        for (std::size_t j = 0; j < n; ++j)
          eta += static_cast<double>(X(i, j)) * b[j];

        const double mu = valid_mean(glm_details::inverse_link(_link, eta));

        f += glm_details::loss(_options.family, static_cast<double>(y[i]), mu);

        const double dmu = 1.0 / glm_details::link_derivative(_link, mu);

        const double score =
            glm_details::loss_derivative(_options.family,
                                         static_cast<double>(y[i]), mu) *
            dmu;

        for (std::size_t j = 0; j < n; ++j)
          g[j] += score * static_cast<double>(X(i, j));
      }

      const double inv_m = 1.0 / static_cast<double>(m);
      f *= inv_m;

      for (std::size_t j = 0; j < n; ++j) {
        g[j] *= inv_m;

        if (!(_options.fit_intercept && j == 0) &&
            _options.penalty == glm_penalty::ridge) {
          f += 0.5 * _options.lambda * b[j] * b[j];
          g[j] += _options.lambda * b[j];
        }
      }

      return f;
    };

    work_vector b(n), g(n);
    for (std::size_t j = 0; j < n; ++j)
      b[j] = static_cast<double>(_beta[j]);

    double f = evaluate(b, g);

    for (std::size_t iteration = 0; iteration < _options.max_iterations;
         ++iteration) {
      double norm_squared = 0.0;
      for (double v : g)
        norm_squared += v * v;

      if (std::sqrt(norm_squared) <= _options.tolerance) {
        _iterations = iteration;
        return true;
      }

      work_vector q = g;
      const std::size_t h = s_history.size();
      std::vector<double> alpha(h);

      for (std::size_t k = h; k-- > 0;) {
        double dot = 0.0;
        for (std::size_t j = 0; j < n; ++j)
          dot += s_history[k][j] * q[j];

        alpha[k] = rho_history[k] * dot;

        for (std::size_t j = 0; j < n; ++j)
          q[j] -= alpha[k] * y_history[k][j];
      }

      double scale = 1.0;
      if (h) {
        double sy = 0.0;
        double yy = 0.0;
        for (std::size_t j = 0; j < n; ++j) {
          sy += s_history.back()[j] * y_history.back()[j];
          yy += y_history.back()[j] * y_history.back()[j];
        }
        if (yy > 1e-20)
          scale = sy / yy;
      }

      work_vector direction(n);
      for (std::size_t j = 0; j < n; ++j)
        direction[j] = scale * q[j];

      for (std::size_t k = 0; k < h; ++k) {
        double dot = 0.0;
        for (std::size_t j = 0; j < n; ++j)
          dot += y_history[k][j] * direction[j];

        const double coefficient = alpha[k] - rho_history[k] * dot;

        for (std::size_t j = 0; j < n; ++j)
          direction[j] += coefficient * s_history[k][j];
      }

      for (double &v : direction)
        v = -v;

      double slope = 0.0;
      for (std::size_t j = 0; j < n; ++j)
        slope += g[j] * direction[j];

      if (!(slope < 0.0))
        return false;

      double step = 1.0;
      work_vector candidate(n), new_gradient(n);
      double new_f = f;
      bool accepted = false;

      for (std::size_t trial = 0; trial < _options.max_line_search_iterations;
           ++trial) {
        for (std::size_t j = 0; j < n; ++j)
          candidate[j] = b[j] + step * direction[j];

        new_f = evaluate(candidate, new_gradient);

        if (std::isfinite(new_f) &&
            new_f <= f + _options.armijo * step * slope) {
          accepted = true;
          break;
        }

        step *= _options.line_search_factor;
      }

      if (!accepted)
        return false;

      work_vector s(n), difference(n);
      double sy = 0.0;

      for (std::size_t j = 0; j < n; ++j) {
        s[j] = candidate[j] - b[j];
        difference[j] = new_gradient[j] - g[j];
        sy += s[j] * difference[j];
      }

      if (sy > 1e-20) {
        if (s_history.size() == _options.lbfgs_history) {
          s_history.erase(s_history.begin());
          y_history.erase(y_history.begin());
          rho_history.erase(rho_history.begin());
        }

        s_history.push_back(s);
        y_history.push_back(difference);
        rho_history.push_back(1.0 / sy);
      }

      b = std::move(candidate);
      g = std::move(new_gradient);
      f = new_f;

      _iterations = iteration + 1;
    }

    return false;
  }

public:
  explicit glm(glm_options options = {}) : _options(options) {
    _link = options.link == glm_link::automatic
                ? glm_details::default_link(options.family)
                : options.link;
  }

  [[nodiscard]] bool fit(const matrix_type &x, const vector_type &y) {
    _is_fitted = false;
    _iterations = 0;
    _deviance = std::numeric_limits<double>::infinity();
    _objective = std::numeric_limits<double>::infinity();

    if (x.rank() != 2 || x.dim(0) != y.size() || x.dim(0) == 0 || x.dim(1) == 0)
      return false;

    if (!std::isfinite(_options.lambda) || _options.lambda < 0.0 ||
        !std::isfinite(_options.alpha) || _options.alpha < 0.0 ||
        _options.alpha > 1.0 || _options.max_iterations == 0 ||
        _options.tolerance <= 0.0)
      return false;

    matrix_type X = design_matrix(x);

    if (!valid_data(X, y))
      return false;

    if (_options.algorithm == glm_algorithm::lbfgs &&
        (_options.penalty == glm_penalty::lasso ||
         _options.penalty == glm_penalty::elastic_net))
      return false;

    _beta = vector_type({X.dim(1)});
    for (std::size_t j = 0; j < _beta.size(); ++j)
      _beta[j] = T{0};

    if (_options.fit_intercept) {
      double mean = 0.0;
      for (std::size_t i = 0; i < y.size(); ++i)
        mean += static_cast<double>(y[i]);
      mean /= static_cast<double>(y.size());
      const double eta =
          ten::ml::glm_details::inverse_link(_options.link, mean);
      if (!std::isfinite(eta))
        return false;
      _beta[0] = static_cast<T>(eta);
    }

    bool success = false;

    switch (_options.algorithm) {
    case glm_algorithm::irls:
      success = irls(X, y);
      break;
    case glm_algorithm::coordinate_descent:
      success = coordinate_descent(X, y);
      break;
    case glm_algorithm::lbfgs:
      success = lbfgs(X, y);
      break;
    }

    if (!success)
      return false;

    _fitted = vector_type({X.dim(0)});
    _deviance = 0.0;

    std::vector<double> eta(X.dim(0)), mu(X.dim(0));
    compute_eta_mu(X, _beta, eta, mu);

    for (std::size_t i = 0; i < X.dim(0); ++i) {
      _fitted[i] = static_cast<T>(mu[i]);
      _deviance += glm_details::unit_deviance(_options.family,
                                              static_cast<double>(y[i]), mu[i]);
    }

    _objective = objective(X, y, _beta);
    _is_fitted = true;
    return true;
  }

  [[nodiscard]] vector_type predict(const matrix_type &x) const {
    if (!_is_fitted || x.rank() != 2 ||
        x.dim(1) + (_options.fit_intercept ? 1 : 0) != _beta.size())
      return vector_type::make_default();

    matrix_type X = design_matrix(x);
    vector_type result({X.dim(0)});

    for (std::size_t i = 0; i < X.dim(0); ++i) {
      double eta = 0.0;
      for (std::size_t j = 0; j < X.dim(1); ++j)
        eta += static_cast<double>(X(i, j)) * static_cast<double>(_beta[j]);

      result[i] =
          static_cast<T>(valid_mean(glm_details::inverse_link(_link, eta)));
    }

    return result;
  }

  [[nodiscard]] vector_type linear_predictor(const matrix_type &x) const {
    if (!_is_fitted || x.rank() != 2 ||
        x.dim(1) + (_options.fit_intercept ? 1 : 0) != _beta.size())
      return vector_type::make_default();

    matrix_type X = design_matrix(x);
    vector_type result({X.dim(0)});

    for (std::size_t i = 0; i < X.dim(0); ++i) {
      double eta = 0.0;
      for (std::size_t j = 0; j < X.dim(1); ++j)
        eta += static_cast<double>(X(i, j)) * static_cast<double>(_beta[j]);
      result[i] = static_cast<T>(eta);
    }

    return result;
  }

  // Returns the coefficients
  [[nodiscard]] vector_type coef() const { return _beta; }

  // Returns the fitted values
  [[nodiscard]] vector_type fitted() const { return _fitted; }

  [[nodiscard]] double deviance() const noexcept { return _deviance; }

  [[nodiscard]] double objective_value() const noexcept { return _objective; }

  [[nodiscard]] std::size_t iterations() const noexcept { return _iterations; }

  [[nodiscard]] bool is_fitted() const noexcept { return _is_fitted; }

  [[nodiscard]] glm_family family() const noexcept { return _options.family; }

  [[nodiscard]] glm_link link() const noexcept { return _link; }

  [[nodiscard]] const glm_options &options() const noexcept { return _options; }
};

} // namespace ten::ml

#endif
