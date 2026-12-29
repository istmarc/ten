#ifndef TEN_MCMCS_MCMC
#define TEN_MCMCS_MCMC

#include "ten/distributions.hxx"
#include <ten/tensor>

#include <algorithm>
#include <cmath>

namespace ten {
/// Metropolis-Hastings step
/// log_q(from, to) = log(q(to | from))
template <typename T, class F, class G, class LogQ, class Distribution>
T mcmc_step(T xt, F f, G g, LogQ log_q, Distribution &dist) {
  const T fx = f(xt);

  // Positive target density
  if (!(fx > T{0}) || !std::isfinite(fx)) {
    return xt;
  }

  const T x = g(xt);
  const T fx_new = f(x);

  // Zero-density proposals
  if (fx_new == T{0}) {
    return xt;
  }

  // Negative or non-finite target densities
  if (!(fx_new > T{0}) || !std::isfinite(fx_new)) {
    return xt;
  }

  const T log_alpha =
      std::log(fx_new) - std::log(fx) + log_q(x, xt) - log_q(xt, x);

  if (std::isnan(log_alpha)) {
    return xt;
  }

  const T log_u = std::log(dist.sample());

  if (log_u < std::min(T{0}, log_alpha)) {
    return x;
  }

  return xt;
}

/// Metropolis-Hastings with an asymmetric proposal
template <typename T, class F, class G, class LogQ>
ten::tensor<T> mcmc(T xt, std::size_t n, F f, G g, LogQ log_q,
                    std::size_t burn = 0) {

  ten::tensor<T> sample({n});
  ten::uniform<T> dist;

  for (std::size_t i = 0; i < burn; ++i) {
    xt = mcmc_step(xt, f, g, log_q, dist);
  }

  for (std::size_t i = 0; i < n; ++i) {
    xt = mcmc_step(xt, f, g, log_q, dist);
    sample[i] = xt;
  }

  return sample;
}

/// Metropolis step for symmetric proposals
template <typename T, class F, class G, class Distribution>
T mcmc_step(T xt, F f, G g, Distribution &dist) {
  const auto log_q = [](T, T) { return T{0}; };
  return mcmc_step(xt, f, g, log_q, dist);
}

/// Markov Chain Monte Carlo for symmetric proposals
template <typename T, class F, class G>
ten::tensor<T> mcmc(T xt, std::size_t n, F f, G g, std::size_t burn = 0) {

  ten::tensor<T> sample({n});
  ten::uniform<T> dist;

  for (std::size_t i = 0; i < burn; ++i) {
    xt = mcmc_step(xt, f, g, dist);
  }

  for (std::size_t i = 0; i < n; ++i) {
    xt = mcmc_step(xt, f, g, dist);
    sample[i] = xt;
  }

  return sample;
}

/// MCMC with a symmetric uniform random-walk proposal
template <typename T, class F>
ten::tensor<T> mcmc(T xt, std::size_t n, F f, std::size_t burn = 0) {

  ten::uniform<T> proposal_dist(-1., 1.);

  auto g = [&proposal_dist](T y) { return y + proposal_dist.sample(); };

  return mcmc(xt, n, f, g, burn);
}

} // namespace ten

#endif
