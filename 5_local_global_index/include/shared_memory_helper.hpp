#pragma once

#include <source_location>
#include <iostream>

#define check_rt(expr) check_func(expr, #expr)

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
