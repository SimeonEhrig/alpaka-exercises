#pragma once

#include <string>
#include <source_location>
#include <iostream>
#include <alpaka/alpaka.hpp>

// print data of a 1D DataSource
std::string dataSourceToStr(alpaka::concepts::IDataSource auto &data) {
  static_assert(data.dim() == 1);
  std::stringstream ss;
  ss << "[";
  for (auto i = 0; i < data.getExtents()[0]; ++i) {
    ss << data[i] << " ";
  }
  ss << "]";
  return ss.str();
}

#define check(expr) check_func(expr, #expr)

/// Same behavior like assert() on host, but independent of the compiler define
/// -DNDEBUG
void check_func(
    bool const value,
    char const* const expr_string,
    std::source_location const location = std::source_location::current())
{
    if (!value)
    {
        std::cerr << "file: " << location.file_name() << '(' << location.line() << ':' << location.column() << ") `"
            << location.function_name() << "`: "
            << "Assertion '" << expr_string << "' failed\n";
        std::abort();
    }
}
