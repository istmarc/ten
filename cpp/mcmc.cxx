#include "ten/tensor.hxx"
#include <ten/tensor>
#include <ten/io>
#include <ten/random>
#include <ten/mcmc>

template<typename T>
auto mcmc(T xt, std::size_t n, T mu, T sigma) {
  std::function<T(T)> f = [mu, sigma](T x){
    T v = x-mu;
    return std::exp((-1. / (2 * sigma * sigma)) * (v*v));
  };

  ten::uniform<T> dist(-1., 1.);

  std::function<T(T)> g = [&dist](T y){
    return y + dist.sample();
  };

  return ten::mcmc(xt, n, f, g);
}

template<typename T>
auto mcmc2(T xt, std::size_t n, T mu, T sigma) {
  std::function<T(T)> f = [mu, sigma](T x){
    T v = x-mu;
    return std::exp((-1. / (2 * sigma * sigma)) * (v*v));
  };

  return ten::mcmc(xt, n, f);
}

int main() {
  constexpr std::size_t n = 1000;

  auto s = mcmc<float>(0., n, .5, 1.);
  std::cout << s << std::endl;
  std::cout << "Mean = " << ten::mean(s).eval() << std::endl;
  std::cout << "Std = " << ten::stddev(s).eval() << std::endl;

  auto s2 = mcmc2<float>(0., n, .5, 1.);
  std::cout << s2 << std::endl;
  std::cout << "Mean = " << ten::mean(s2).eval() << std::endl;
  std::cout << "Std = " << ten::stddev(s2).eval() << std::endl;
}
